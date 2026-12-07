"""helix.model.fm: the model, its training contracts, and the muP ratios a scheduler keeps."""
import pytest

torch = pytest.importorskip("torch")

import numpy as np

from helix.model import build_fm, FMModel                          # noqa: E402
from helix.model.denoise import pad_input_columns                  # noqa: E402
from _fm_batch import make_batch                                   # noqa: E402
from helix.model.schedule import param_group_ratios  # noqa: E402


# ---- the model (helix.model.fm) ----------------------------------------------------------

# The FM's construction and its pimm Trainer contract.
#
# The arithmetic of the forward is pinned in tests/test_attention.py; this file pins
# what a caller relies on: ``model(batch)`` returns a loss dict, the head is
# categorical and refuses to run without its bin edges, and the config is strict.
# The masking is helix.model.mask's (tests/test_mask.py).

SMALL = dict(n_slot=8, slot_band=[0] * 8, n_band=4, n_plane=6, d=64, blocks=2, dec_blocks=1,
             n_bins=16)


def binned(model):
    """``model`` with bin edges registered, as every forward requires."""
    return model.set_bins(torch.linspace(-4, 4, model.n_bins + 1).repeat(SMALL["n_band"], 1))


# --------------------------------------------------------------------------
# the pimm Trainer contract
# --------------------------------------------------------------------------

def test_forward_returns_loss_dict():
    """pimm's Trainer calls ``model(batch)["loss"]``; the loss must carry grad."""
    model = binned(build_fm(SMALL))
    out = model(make_batch(n_slot=SMALL["n_slot"]))
    assert set(out) >= {"loss", "occ", "val"}
    assert out["loss"].ndim == 0 and torch.isfinite(out["loss"])
    assert out["loss"].requires_grad
    out["loss"].backward()
    assert any(p.grad is not None for p in model.parameters())


def test_forward_without_bins_is_refused():
    """A model whose edges were never registered must fail loudly, not silently
    score against a garbage buffer."""
    model = build_fm(SMALL)
    with pytest.raises(AssertionError, match="set_bins"):
        model(make_batch(n_slot=SMALL["n_slot"]))


def test_set_bins_rejects_wrong_k():
    model = build_fm(SMALL)
    with pytest.raises(AssertionError, match="n_bins"):
        model.set_bins(torch.linspace(-4, 4, 9).repeat(4, 1))    # K+1 = 9, not 17


def test_the_head_is_categorical_and_needs_bins():
    assert build_fm(SMALL).val_head.weight.shape[0] == SMALL["n_bins"] * SMALL["n_slot"]
    with pytest.raises(ValueError, match="n_bins"):
        build_fm(dict(SMALL, n_bins=0))
    with pytest.raises(TypeError, match="n_bins"):
        build_fm({k: v for k, v in SMALL.items() if k != "n_bins"})


def test_explicit_mask_is_honoured():
    """A supplied mask is the one scored: the loss is the heads' nats on exactly its rows."""
    from helix.model.loss import cat_head_sparse
    model = binned(build_fm(SMALL)).eval()
    B = make_batch(n_slot=SMALL["n_slot"])
    m = torch.zeros(B["plane_id"].shape[0], dtype=torch.bool)
    m[:4] = True
    with torch.no_grad():
        feat, rows = model.forward_feat(B, m, masked_only=True)
        occ, val, n = cat_head_sparse(model, feat, B, rows)
        assert rows.tolist() == [0, 1, 2, 3]
        assert float(model(B, mask=m)["loss"]) == pytest.approx(float((occ + val) / n), rel=1e-6)


def test_train_opts_are_not_constructor_params():
    """Training policy must stay off the arch signature: the constructor is the
    architecture a checkpoint records, so a training knob there would corrupt
    that record."""
    import inspect
    params = set(inspect.signature(FMModel.__init__).parameters)
    assert not params & {"p_view", "p_slab", "max_scale", "ratio_lo", "ratio_hi", "compile_blocks"}
    m = build_fm(dict(SMALL, ratio_lo=0.6, p_view=0.5))
    assert (m.ratio_lo, m.ratio_hi, m.p_view) == (0.6, 0.95, 0.5)


def test_build_fm_refuses_unknown_keys():
    """A key build_fm does not consume would otherwise do nothing, silently."""
    with pytest.raises(TypeError, match="some_trainer_key"):
        build_fm(dict(SMALL, some_trainer_key=1))


def test_missing_batch_keys_name_themselves():
    """A batch lacking what the objective reads must say which keys -- not raise
    a bare KeyError from inside the loss."""
    model = binned(build_fm(SMALL))
    B = make_batch(n_slot=SMALL["n_slot"])
    B.pop("tgt")
    with pytest.raises(KeyError, match="tgt"):
        model(B)


# ---- training contracts ------------------------------------------------------------------

# The training step's CONTRACTS: muP scaling, and that a step moves what it should.
#
# These assert invariants rather than recorded outputs: they are what has to stay
# true across a width change, a new masking policy, or a different bin grid.


# ---------------------------------------------------------------- muP contract

@pytest.mark.parametrize("d", [128, 256, 512])
def test_hidden_lr_scales_as_one_over_width_multiplier(d):
    """HIDDEN gets base_lr/m (m = d / 128); everything else base_lr. That is the whole of muP's
    LR rule, and it must hold AT EVERY WIDTH -- which is exactly what a frozen
    group list could not express, since the groups change with d."""
    m = build_fm(dict(SMALL, d=d))
    groups = m.param_groups(1e-3, weight_decay=0.05)
    mult = d / 128
    lrs = sorted({g["lr"] for g in groups})
    assert lrs == sorted({1e-3, 1e-3 / mult}) if mult != 1 else lrs == [1e-3]


def test_mup_leaves_the_init_at_the_default():
    """muP's hidden init is variance ~ 1/fan_in, which PyTorch's default already is; one more
    1/m on top made it 1/(fan_in m), 6x too small in variance at d768. So muP changes the LRs
    and the readout multiplier, never a drawn weight."""
    torch.manual_seed(0)
    a = build_fm(dict(SMALL, d=256))
    assert a.m == 2
    w = a.enc[0].mlp[0].weight
    assert float(w.var()) == pytest.approx(1 / (3 * w.shape[1]), rel=0.05)


def test_weight_decay_is_decoupled_from_the_mup_lr_scaling():
    """AdamW applies decay as lr*wd*p, so a hidden lr of base/m would shrink
    effective decay by 1/m across width -- a width-scaling confound. The hidden
    group's wd is multiplied by m so lr*wd is width-invariant."""
    m = build_fm(dict(SMALL, d=256))
    for g in m.param_groups(1e-3, weight_decay=0.05):
        if g["weight_decay"] != 0.0:                    # skip the nodecay group
            assert g["lr"] * g["weight_decay"] == pytest.approx(1e-3 * 0.05), \
                "effective decay (lr*wd) is not width-invariant"


def test_one_dimensional_parameters_never_get_weight_decay():
    """Biases, LayerNorm gains and 1-D tokens must not be decayed (nanoGPT/timm
    standard). A new 1-D parameter landing in the decay bucket is silent."""
    m = build_fm(dict(SMALL))
    for g in m.param_groups(1e-3, weight_decay=0.05):
        if g["weight_decay"] == 0.0:
            assert all(p.dim() < 2 for p in g["params"])
        else:
            assert all(p.dim() >= 2 for p in g["params"])


def test_every_trainable_parameter_lands_in_exactly_one_group():
    """A parameter in no group is never optimised; in two, it is updated twice."""
    m = build_fm(dict(SMALL))
    seen = [p for g in m.param_groups(1e-3, weight_decay=0.05) for p in g["params"]]
    ids = [id(p) for p in seen]
    trainable = [p for p in m.parameters() if p.requires_grad]
    assert len(ids) == len(set(ids)), "a parameter appears in two groups"
    assert set(ids) == {id(p) for p in trainable}, "a trainable parameter is unoptimised"


# --------------------------------------------------------- full-step wiring

def test_a_step_updates_exactly_the_parameters_that_got_gradient():
    """forward -> loss -> backward -> AdamW.step over the model's OWN param_groups.

    Every parameter carrying gradient moves, and nothing else does.
    """

    model = binned(build_fm(dict(SMALL)))
    B = make_batch(n_slot=SMALL["n_slot"], n_plane=SMALL["n_plane"])
    opt = torch.optim.AdamW(model.param_groups(1e-2, weight_decay=0.0))
    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    out = model(B)
    out["loss"].backward()
    got_grad = {n for n, p in model.named_parameters()
                if p.grad is not None and p.grad.abs().sum() > 0}
    assert got_grad, "no parameter received gradient"
    opt.step()

    moved = {n for n, p in model.named_parameters()
             if not torch.equal(p.detach(), before[n])}
    assert moved == got_grad, (
        f"moved-but-no-grad: {sorted(moved - got_grad)}; "
        f"grad-but-unmoved: {sorted(got_grad - moved)}")


# ---- muP under a schedule (helix.model.schedule) -----------------------------------------

# muP's per-group LR must survive the scheduler.
#
# `FMModel.param_groups` encodes muP as a per-group `lr`: hidden weights get
# `base_lr / m`. That encoding has exactly one fragile point — a scheduler that
# assigns a single LR to every group discards it, and the failure is invisible.
# The loss still falls, just to a worse place, and only a run at another width
# would reveal it.
#
# The WSD schedules are `LambdaLR`s, which scale each group's own `lr`; driving
# a real LambdaLR over muP's groups covers the behaviour that matters without
# pimm installed. `helix.model.schedule.param_group_ratios` reads the ratios back.

ARCH = dict(n_slot=16, slot_band=[0] * 16, n_band=4, n_plane=6, d=256, blocks=2, dec_blocks=1, n_bins=16)
LR, WD = 3e-4, 0.05


def _opt():
    torch.manual_seed(0)
    m = build_fm(dict(ARCH))
    return m, torch.optim.AdamW(m.param_groups(LR, weight_decay=WD), lr=LR,
                                betas=(0.9, 0.95))


def test_ratios_capture_the_width_multiplier():
    _, opt = _opt()
    ratios = param_group_ratios(opt.param_groups, LR)
    m_width = ARCH["d"] // 128
    assert any(abs(r - 1.0 / m_width) < 1e-12 for r in ratios), (
        f"no group scaled by 1/m = {1/m_width}; muP is not active")
    assert any(abs(r - 1.0) < 1e-12 for r in ratios), "no unscaled group"


def test_lambda_schedule_preserves_ratios():
    """The end-to-end property: drive a LambdaLR (what WSDStableLR and
    WSDCooldownLR are) through warmup and decay and the muP ratios must hold
    at every step."""
    import math
    _, opt = _opt()
    ratios = param_group_ratios(opt.param_groups, LR)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 5) * max(1e-3, 1.0 - math.sqrt(s / 25)))
    for _ in range(25):
        opt.step(); sched.step()
        lrs = [g["lr"] for g in opt.param_groups]
        for lr_i, r in zip(lrs, ratios):
            assert lr_i == pytest.approx(lrs[0] * r / ratios[0], rel=1e-9)


def test_ratios_reject_a_group_without_an_lr():
    """Guard the assumption: a group with no 'lr' has no defined ratio, and
    silently treating it as 1.0 would mis-scale it forever."""
    with pytest.raises(ValueError, match="no 'lr'"):
        param_group_ratios([{"params": []}], LR)
    with pytest.raises(ValueError, match="non-zero"):
        param_group_ratios([{"params": [], "lr": 1e-4}], 0)


def test_trainer_wires_the_helpers():
    """FMTrainer is unimportable without pimm, so check by source that its
    optimizer override is the one described — and that it does not silently
    no-op."""
    import pathlib
    # `trainer` specifically, not the whole integration: since the split, the
    # file that defines FMTrainer is the file this reads.
    src = (pathlib.Path(__file__).parent.parent
           / "helix" / "integrations" / "pimm" / "trainer.py")
    text = src.read_text()
    assert "class FMTrainer(Trainer)" in text
    assert "def build_optimizer" in text and "model.param_groups(" in text
    assert "unwrap_model(self.model)" in text, (
        "build_model wraps for DDP, so param_groups must come from the unwrapped "
        "model")
    assert "param_dicts" in text, (
        "FMTrainer must reject cfg.param_dicts rather than silently ignoring it")


# ---- the linear-amplitude input channel (lin_amp_scale) -----------------------------------

# 0 is the model without the channel (same parameters, same output); S > 0 widens the embedding
# by n_slot columns that read sinh(inp) / S, start at zero, and leave every other parameter drawn
# as at 0; pad_input_columns loads a checkpoint without the columns (old copied, new zeroed).

N = SMALL["n_slot"]


def _pair(scale, seed=0):
    torch.manual_seed(seed)
    a = build_fm(dict(SMALL)).eval()
    torch.manual_seed(seed)
    return a, build_fm(dict(SMALL, lin_amp_scale=scale)).eval()


def test_zero_scale_is_the_model_without_the_channel():
    a, b = _pair(0.0)
    assert b.embed.in_features == 2 * N
    pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
    assert pa.keys() == pb.keys() and all(torch.equal(pa[k], pb[k]) for k in pa)
    B = make_batch(n_slot=N)
    with torch.no_grad():
        assert torch.equal(a.encode(B), b.encode(B))                # bit-identical


def test_a_positive_scale_adds_zero_columns_that_read_the_linear_amplitude():
    a, b = _pair(30.0)
    assert b.embed.in_features == 3 * N
    assert torch.equal(b.embed.weight[:, :2 * N], a.embed.weight) and torch.equal(b.embed.bias, a.embed.bias)
    assert (b.embed.weight[:, 2 * N:] == 0).all()
    pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
    assert all(torch.equal(pa[k], pb[k]) for k in pa if k != "embed.weight")   # drawn as at 0
    B = make_batch(n_slot=N)
    seen = []
    h = b.embed.register_forward_hook(lambda m, i, o: seen.append(i[0]))
    with torch.no_grad():
        torch.testing.assert_close(b.encode(B), a.encode(B), atol=1e-5, rtol=0)   # starts as the old model
    h.remove()
    torch.testing.assert_close(seen[0][:, 2 * N:], torch.sinh(B["inp"]) / 30.0)
    with torch.no_grad():
        b.embed.weight[:, 2 * N:] = 0.1
        assert (b.encode(B) - a.encode(B)).abs().max() > 1e-3     # the channel reaches the encoder


def test_pad_input_columns_copies_the_old_columns_and_zeros_the_new():
    torch.manual_seed(1)
    old = build_fm(dict(SMALL)).eval()
    torch.manual_seed(2)
    new = build_fm(dict(SMALL, lin_amp_scale=30.0)).eval()
    sd = old.state_dict()
    padded = pad_input_columns(new, sd)
    w = padded["embed.weight"]
    assert w.shape == new.embed.weight.shape
    assert torch.equal(w[:, :2 * N], sd["embed.weight"]) and (w[:, 2 * N:] == 0).all()
    assert all(padded[k] is sd[k] for k in sd if k != "embed.weight")             # nothing else touched
    new.load_state_dict(padded, strict=True)
    B = make_batch(n_slot=N)
    with torch.no_grad():
        torch.testing.assert_close(new.encode(B), old.encode(B), atol=1e-5, rtol=0)
    assert pad_input_columns(old, new.state_dict())["embed.weight"].shape[1] == 3 * N   # never shrinks


def test_pad_input_columns_pads_only_the_embedding():
    """Any other widened matrix is a real architecture mismatch: left unpadded, so a strict load
    refuses it instead of loading zeros."""
    torch.manual_seed(1)
    old = build_fm(dict(SMALL)).eval()
    new = build_fm(dict(SMALL, lin_amp_scale=30.0)).eval()
    sd = dict(old.state_dict())
    k = next(k for k, v in sd.items() if v.dim() == 2 and k != "embed.weight")
    sd[k] = sd[k][:, :-1].clone()                       # as if a checkpoint had a narrower layer
    assert pad_input_columns(new, sd)[k].shape == sd[k].shape


def test_the_masking_policy_is_checked_at_build():
    """A policy draw_mask cannot draw from is refused when the model is built, not on the first
    step."""
    for bad in (dict(ratio_lo=0.9, ratio_hi=0.5), dict(ratio_hi=1.5), dict(ratio_lo=-0.1),
                dict(p_view=0.6, p_slab=0.5), dict(p_slab=-0.1), dict(max_scale=-1), dict(max_scale=1.5)):
        with pytest.raises(ValueError):
            build_fm(dict(SMALL, **bad))
    assert build_fm(dict(SMALL, ratio_lo=0.75, ratio_hi=0.75)).ratio_lo == 0.75     # a fixed share
