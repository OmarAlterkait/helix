"""Training-step options (2026-12-03 profile and hyperparameter review): the K-bin heads' gather,
the shared per-step mask draw, batch-dependent optimizer scaling (``batch_scaling="sde"``), no
GradScaler under bf16, and the timed resume-state save."""
import importlib.util
import logging

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F                                      # noqa: E402

from helix.model import build_fm                                      # noqa: E402
from helix.model import fm as fm_mod                                  # noqa: E402
from helix.model import schedule as cadence                           # noqa: E402
from helix.model.loss import bucketize_bins, cat_head_sparse          # noqa: E402
from test_model import SMALL, _loc_batch, binned, make_batch          # noqa: E402


def _pimm_importable():
    try:
        if importlib.util.find_spec("pimm") is None:
            return False
        import pimm.datasets.builder  # noqa: F401
        return True
    except Exception:
        return False


needs_pimm = pytest.mark.skipif(not _pimm_importable(), reason="pimm not importable")


# ---- 1. the K-bin heads' gather: index_select is advanced indexing -------------------------

def _cat_head_advanced_indexing(model, feat, B, rows):
    """``cat_head_sparse`` as it was before 2026-12-03 (``feat[ci_s[flat]]``), verbatim."""
    NS, K = model.n_slot, model.n_bins
    valid, occ_t, tgt = B["valid"][rows], B["occ"][rows], B["tgt"][rows]
    occ = model.occ_head(feat) * model.readout_mult
    bce = (F.binary_cross_entropy_with_logits(occ, occ_t, reduction="none") * valid).sum()
    act = occ_t.bool() & valid
    n = act.sum()
    ci, si = act.nonzero(as_tuple=True)
    band = B["band_id"][rows][ci] + model.slot_band[si]
    binid = bucketize_bins(tgt[ci, si][:, None], band, model.bin_edges, K).squeeze(1)
    o = torch.argsort(si)
    ci_s, bin_s = ci[o], binid[o]
    cnt = torch.zeros(NS, dtype=torch.long, device=si.device).scatter_add_(0, si, torch.ones_like(si))
    mx = int(cnt.max())
    starts = torch.cat([cnt.new_zeros(1), cnt.cumsum(0)[:-1]])
    col = torch.arange(mx, device=feat.device)[None, :]
    keep = col < cnt[:, None]
    flat = (starts[:, None] + col).clamp(max=ci.numel() - 1)
    W = model.val_head.weight.view(NS, K, -1)
    bias = model.val_head.bias.view(NS, K)
    f = feat[ci_s[flat]]
    lg = torch.baddbmm(bias[:, None, :].to(f.dtype), f, W.transpose(1, 2).to(f.dtype)) * model.readout_mult
    ce = F.cross_entropy(lg.reshape(-1, K).float(), bin_s[flat].reshape(-1), reduction="none")
    return bce, (ce.view(NS, mx) * keep).sum(), n


def _head_loss_and_grads(head, model, feat0, B, rows, autocast=None):
    feat = feat0.clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    ctx = torch.autocast(**autocast) if autocast else torch.autocast("cpu", enabled=False)
    with ctx:
        occ, val, n = head(model, feat, B, rows)
        loss = (occ + val) / n.clamp(min=1)
    loss.backward()
    return (loss.detach(), feat.grad.clone(), model.val_head.weight.grad.clone(),
            model.val_head.bias.grad.clone(), model.occ_head.weight.grad.clone())


def _head_case(device, n_cells=400, seed=3):
    torch.manual_seed(seed)
    model = binned(build_fm(dict(SMALL, n_slot=8))).to(device)
    B = {k: (v.to(device) if torch.is_tensor(v) else v)
         for k, v in make_batch(n_cells=n_cells, seed=seed).items()}
    rows = torch.arange(0, n_cells, 2, device=device)            # the "masked" rows
    feat = torch.randn(rows.numel(), SMALL["d"], device=device)
    return model, B, rows, feat


def test_index_select_gather_is_bit_identical_to_advanced_indexing_in_fp32():
    """CPU fp32: the same loss and the same gradients, bit for bit (feat, both heads)."""
    model, B, rows, feat = _head_case("cpu")
    new = _head_loss_and_grads(cat_head_sparse, model, feat, B, rows)
    old = _head_loss_and_grads(_cat_head_advanced_indexing, model, feat, B, rows)
    for a, b in zip(new, old):
        assert torch.equal(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_index_select_gather_matches_advanced_indexing_under_bf16_on_gpu():
    """GPU, bf16 autocast (the training step): the loss is bit-identical (the forward gathers
    the same rows); the gradients agree to fp32 summation-order noise (both backward passes
    accumulate the same bf16 products with atomics, in different orders)."""
    model, B, rows, feat = _head_case("cuda", n_cells=4000)
    ac = dict(device_type="cuda", dtype=torch.bfloat16)
    new = _head_loss_and_grads(cat_head_sparse, model, feat, B, rows, ac)
    old = _head_loss_and_grads(_cat_head_advanced_indexing, model, feat, B, rows, ac)
    assert torch.equal(new[0], old[0])
    for a, b in zip(new[1:], old[1:]):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


# ---- 2. the shared mask draw -------------------------------------------------------------

def _record_draws(monkeypatch):
    """Capture the (mode, ratio) every make_mask call masks with."""
    seen = []
    real = fm_mod.make_mask

    def spy(B, mode, ratio, n_planes, gen=None, block_scales=0):
        seen.append((mode, ratio))
        return real(B, mode, ratio, n_planes, gen=gen, block_scales=block_scales)
    monkeypatch.setattr(fm_mod, "make_mask", spy)
    return seen


def _ms_model(**over):
    return build_fm(dict(SMALL, mask_mode="block", block_scales=3, plane_frac=0.3,
                         mask_ratio=(0.5, 0.95), **over))


def test_shared_draw_gives_every_rank_the_same_mode_and_share(monkeypatch):
    """Four simulated ranks (their own torch seeds) at one global step: one mode, one share;
    which tokens are hidden still differs per rank."""
    seen = _record_draws(monkeypatch)
    B = _loc_batch()
    model = _ms_model(shared_mask_draw=True)
    modes = set()
    for step in range(30):
        model.mask_step = step
        seen.clear()
        masks = []
        for rank in range(4):
            torch.manual_seed(1000 + 17 * rank + step)
            masks.append(model.make_mask(B))
        assert len(set(seen)) == 1, (step, seen)
        mode, ratio = seen[0]
        modes.add(mode)
        if mode != "plane":
            assert 0.5 <= ratio <= 0.95
            assert len({m.numpy().tobytes() for m in masks}) > 1, "positions must stay per rank"
    assert modes == {"plane", "block"}, "the whole-view coin is still drawn"
    shares = set()
    for step in range(30):
        model.mask_step = step
        seen.clear()
        model.make_mask(B)
        shares.add(round(seen[0][1], 6))
    assert len(shares) > 10, "the share varies from step to step"


def test_shared_draw_off_is_the_per_rank_draw(monkeypatch):
    """Off (the default), ``mask_step`` is ignored: each rank draws its own mode and share from
    its own RNG, exactly the masks of a model without the option."""
    seen = _record_draws(monkeypatch)
    B = _loc_batch()
    off, plain = _ms_model(), _ms_model()
    assert off.shared_mask_draw is False
    off.mask_step = 7
    draws = set()
    for rank in range(8):
        torch.manual_seed(1000 + 17 * rank)
        a = off.make_mask(B)
        torch.manual_seed(1000 + 17 * rank)
        b = plain.make_mask(B)
        assert torch.equal(a, b)
        draws.add((seen[-1][0], round(float(a.float().mean()), 2)))   # (mode, hidden share)
    assert len(draws) > 2, f"ranks draw their own mode and share when the option is off: {draws}"


def test_shared_draw_without_a_step_or_with_a_generator_draws_as_before():
    """Outside training (no ``mask_step``) or with an explicit generator (the evaluator), the
    option changes nothing."""
    B = _loc_batch()
    on, off = _ms_model(shared_mask_draw=True), _ms_model()
    torch.manual_seed(5); a = on.make_mask(B)
    torch.manual_seed(5); b = off.make_mask(B)
    assert torch.equal(a, b)
    on.mask_step = 3
    a = on.make_mask(B, gen=torch.Generator().manual_seed(9))
    b = off.make_mask(B, gen=torch.Generator().manual_seed(9))
    assert torch.equal(a, b)


# ---- 3. batch_scaling="sde" --------------------------------------------------------------

def test_sde_rule_is_the_identity_at_the_reference_batch():
    assert cadence.sde_adamw((0.9, 0.95), 1e-8, 0.05, 1.0) == ((0.9, 0.95), 1e-8, 0.05)
    assert cadence.sde_steps(1225, 1.0) == 1225 and cadence.sde_steps(0, 1.0) == 0
    assert cadence.sde_kappa(16, 16) == 1.0


@pytest.mark.parametrize("kappa", [0.25, 0.5, 2.0, 4.0])
def test_sde_rule_formulas(kappa):
    """beta2 ** kappa, wd x sqrt(kappa), beta1 and eps kept, lengths in events."""
    (b1, b2), eps, wd = cadence.sde_adamw((0.9, 0.95), 1e-8, 0.05, kappa)
    assert b1 == 0.9 and eps == 1e-8
    assert b2 == pytest.approx(0.95 ** kappa)
    assert wd == pytest.approx(0.05 * kappa ** 0.5)
    # beta2's half-life, in events (kappa * 16 per step), is fixed
    import math
    assert 16 * kappa * math.log(0.5) / math.log(b2) == pytest.approx(16 * math.log(0.5) / math.log(0.95))
    # lr (x sqrt(kappa)) * wd per step, over 1/kappa as many steps: the decay per event is fixed
    lr = 4.4e-3 * kappa ** 0.5
    assert lr * wd / kappa == pytest.approx(4.4e-3 * 0.05)
    assert cadence.sde_steps(1000, kappa) == round(1000 / kappa)


def test_sde_rule_at_batch_4_from_16():
    """The review's numbers: beta2 0.95 -> ~0.987, wd 0.05 -> 0.025."""
    (b1, b2), _, wd = cadence.sde_adamw((0.9, 0.95), 1e-8, 0.05, 0.25)
    assert round(b2, 3) == 0.987 and wd == pytest.approx(0.025)


def test_sde_rule_refuses_a_bad_beta2_or_a_missing_reference():
    with pytest.raises(ValueError, match="beta2"):
        cadence.sde_adamw((0.9, 1.0), 1e-8, 0.05, 0.25)
    with pytest.raises(ValueError, match="lr_ref_world"):
        cadence.sde_kappa(4, None)


def _stub_trainer(world, monkeypatch, **cfg):
    """An FMTrainer without __init__ (no loaders, no DDP), for its build methods."""
    from pimm.utils.config import ConfigDict
    from helix.integrations.pimm import trainer as tr
    monkeypatch.setattr(tr.comm, "get_world_size", lambda: world)
    t = tr.FMTrainer.__new__(tr.FMTrainer)
    t.logger = logging.getLogger("test_train_options")
    base = dict(optimizer=dict(type="AdamW", lr=4.4e-3, weight_decay=0.05, betas=(0.9, 0.95)),
                lr_ref_world=16, param_dicts=None, epoch=1, hooks=[],
                scheduler=dict(type="WSDStableLR", warmup="auto"),
                enable_amp=True, amp_dtype="bfloat16")
    base.update(cfg)
    t.cfg = ConfigDict(base)
    torch.manual_seed(0)
    t.model = build_fm(dict(SMALL, d=256, d_base=128, mup=True))
    t._iters_per_epoch = lambda: 40_000
    return t


@needs_pimm
@pytest.mark.parametrize("scaling", [None, "lr"])
def test_without_sde_the_optimizer_and_warmup_are_as_before(monkeypatch, scaling):
    extra = {} if scaling is None else dict(batch_scaling=scaling)
    t = _stub_trainer(4, monkeypatch, **extra)
    opt = t.build_optimizer()
    for g in opt.param_groups:
        assert g["betas"] == (0.9, 0.95) and g["eps"] == 1e-8
    assert {g["weight_decay"] for g in opt.param_groups} <= {0.0, 0.05, 0.05 * 2}
    assert opt.param_groups[0]["lr"] == pytest.approx(4.4e-3 * 0.5)
    t._resolve_cadence()
    assert t.cfg.scheduler.warmup == cadence.warmup_steps(40_000, 256, 128)


@needs_pimm
def test_sde_scales_every_group_and_the_warmup_in_events(monkeypatch):
    ref = _stub_trainer(16, monkeypatch)
    ref_opt = ref.build_optimizer()
    t = _stub_trainer(4, monkeypatch, batch_scaling="sde")
    opt = t.build_optimizer()
    k = 0.25
    for g, r in zip(opt.param_groups, ref_opt.param_groups):
        assert g["lr"] == pytest.approx(r["lr"] * k ** 0.5)               # unchanged rule
        assert g["betas"][0] == 0.9 and g["eps"] == 1e-8
        assert g["betas"][1] == pytest.approx(0.95 ** k)
        assert g["weight_decay"] == pytest.approx(r["weight_decay"] * k ** 0.5)  # muP's ratio kept
    # 40k steps at 4 ranks = 10k at 16: the warmup is 16-rank "auto" over those, in 4-rank steps
    t._resolve_cadence()
    w16 = cadence.warmup_steps(10_000, 256, 128)
    assert t.cfg.scheduler.warmup == round(w16 / k)
    # an explicit warmup is in steps at lr_ref_world
    t = _stub_trainer(4, monkeypatch, batch_scaling="sde",
                      scheduler=dict(type="WSDCooldownLR", warmup=100))
    t._resolve_cadence()
    assert t.cfg.scheduler.warmup == 400


@needs_pimm
def test_sde_counts_save_spacing_in_events(monkeypatch):
    """A written save_freq is steps at lr_ref_world; "auto" is the reference run's over the same
    events; "epoch" is an epoch (events already). Off, all three are as before."""
    hooks = lambda: [dict(type="CheckpointSaverIteration", save_freq=1000),
                     dict(type="CheckpointSaverIteration", save_freq="auto"),
                     dict(type="CheckpointSaverIteration", save_freq="epoch")]
    t = _stub_trainer(4, monkeypatch, batch_scaling="sde", hooks=hooks())
    t._resolve_cadence()
    assert [h["save_freq"] for h in t.cfg.hooks] == [
        4000, round(cadence.save_every(10_000) / 0.25), 40_000]
    t = _stub_trainer(4, monkeypatch, hooks=hooks())
    t._resolve_cadence()
    assert [h["save_freq"] for h in t.cfg.hooks] == [1000, cadence.save_every(40_000), 40_000]


@needs_pimm
def test_sde_at_the_reference_world_changes_nothing(monkeypatch):
    a = _stub_trainer(16, monkeypatch)
    b = _stub_trainer(16, monkeypatch, batch_scaling="sde")
    for ga, gb in zip(a.build_optimizer().param_groups, b.build_optimizer().param_groups):
        for key in ("lr", "betas", "eps", "weight_decay"):
            assert ga[key] == gb[key], key
    a._resolve_cadence(); b._resolve_cadence()
    assert a.cfg.scheduler.warmup == b.cfg.scheduler.warmup


@needs_pimm
def test_an_unknown_batch_scaling_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="batch_scaling"):
        _stub_trainer(4, monkeypatch, batch_scaling="linear").build_optimizer()


# ---- 5. no GradScaler under bf16 ---------------------------------------------------------

@needs_pimm
def test_bf16_builds_a_disabled_scaler_whose_state_loads_over_an_old_one(monkeypatch):
    t = _stub_trainer(1, monkeypatch)
    t.parallel_context = type("PC", (), {"device": torch.device("cpu")})()
    s = t.build_scaler()
    assert not s.is_enabled() and s.state_dict() == {}
    s.load_state_dict({"scale": 65536.0, "growth_factor": 2.0, "backoff_factor": 0.5,
                       "growth_interval": 2000, "_growth_tracker": 3})   # an older checkpoint's
    assert not s.is_enabled()


def test_loss_scaling_changes_no_bf16_training_step():
    """CPU bf16 autocast, AdamW with clipping, 4 steps: a GradScaler at 2**16 and a disabled one
    train bit-identical weights (a power-of-two scale is exact in bf16 and fp32)."""
    try:
        torch.amp.GradScaler("cpu")
    except Exception as e:                                       # pragma: no cover
        pytest.skip(f"no CPU GradScaler in this torch: {e}")

    def run(enabled):
        torch.manual_seed(0)
        m = binned(build_fm(dict(SMALL)))
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.05)
        sc = torch.amp.GradScaler("cpu", enabled=enabled)
        losses = []
        for i in range(4):
            B = make_batch(n_cells=64, seed=10 + i)
            mask = torch.zeros(64, dtype=torch.bool); mask[i % 2::2] = True
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss = m(B, tok_mask=mask)["loss"]
            opt.zero_grad()
            sc.scale(loss).backward()
            sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            sc.step(opt)
            sc.update()
            losses.append(float(loss.detach()))
        return losses, [p.detach().clone() for p in m.parameters()]

    la, pa = run(True)
    lb, pb = run(False)
    assert la == lb
    for a, b in zip(pa, pb):
        assert torch.equal(a, b)


# ---- 4. the timed resume-state save ------------------------------------------------------

class _Manager:
    def __init__(self):
        self.calls = []

    def save_iteration_checkpoint(self, **kw):
        self.calls.append(kw)


class _SaveTrainer:
    def __init__(self, iter_per_epoch=1000):
        self.comm_info = {"iter": 0, "iter_per_epoch": iter_per_epoch, "epoch": 0}
        self.global_step = 0
        self.logger = logging.getLogger("test_train_options")


@needs_pimm
def test_timed_save_fires_after_its_minutes_on_a_check_step_and_rearms(monkeypatch):
    from helix.integrations.pimm import hooks as hk
    clock = [0.0]
    monkeypatch.setattr(hk.time, "monotonic", lambda: clock[0])
    h = hk.TimedCheckpointSaver(minutes=2)
    h.trainer = _SaveTrainer()
    h.before_train()
    h.manager = _Manager()
    saved_at = []
    for step in range(1, 401):                 # 1 s per step
        clock[0] = float(step)
        h.trainer.comm_info["iter"] = step - 1
        h.trainer.global_step = step
        n = len(h.manager.calls)
        h.after_step()
        if len(h.manager.calls) > n:
            saved_at.append(step)
    # due from 120 s; checked every CHECK_EVERY (20) steps -> 120, then 120 s after that save
    assert saved_at == [120, 240, 360]
    c = h.manager.calls[0]
    assert c == dict(step_count=120, save_freq=None, save_iter_checkpoints=False)


@needs_pimm
def test_timed_save_leaves_an_epochs_last_step_to_the_epoch_save(monkeypatch):
    from helix.integrations.pimm import hooks as hk
    clock = [0.0]
    monkeypatch.setattr(hk.time, "monotonic", lambda: clock[0])
    h = hk.TimedCheckpointSaver(minutes=0.01)
    h.trainer = _SaveTrainer(iter_per_epoch=20)
    h.before_train()
    h.manager = _Manager()
    for step in range(1, 21):
        clock[0] = 100.0 * step
        h.trainer.comm_info["iter"] = step - 1
        h.after_step()
    assert h.manager.calls == []                # step 20 is the epoch's last
    with pytest.raises(ValueError):
        hk.TimedCheckpointSaver(minutes=0)


@needs_pimm
def test_save_every_minutes_adds_the_timed_saver_after_the_saver(monkeypatch):
    from helix.integrations.pimm.hooks import TimedCheckpointSaver
    hooks = [dict(type="CheckpointLoader"), dict(type="IterationTimer", warmup_iter=1),
             dict(type="CheckpointSaverIteration", save_freq=100),
             dict(type="StepWatchdog", timeout=300)]
    for minutes, want in ((None, None), (15, 3)):
        t = _stub_trainer(1, monkeypatch, save_every_minutes=minutes)
        t.hooks = []
        t.register_hooks([dict(h) for h in hooks])
        timed = [i for i, h in enumerate(t.hooks) if isinstance(h, TimedCheckpointSaver)]
        if want is None:
            assert timed == [] and len(t.hooks) == 4
        else:
            assert timed == [want] and t.hooks[want].minutes == 15.0


@needs_pimm
def test_the_trainer_tells_the_model_the_global_step(monkeypatch):
    t = _stub_trainer(1, monkeypatch)
    t.hooks, t._trace_hooks, t.epoch = [], False, 2
    t.comm_info = {"iter": 5, "iter_per_epoch": 100}
    t.before_step()
    assert t.model.mask_step == 205
