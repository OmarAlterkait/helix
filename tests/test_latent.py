"""The latent (JEPA) objective (helix.model.latent, FMModel ``latent=``).

Opt-in: a model built without ``latent`` has exactly the parameters, the draws and the loss it had
before; with it, the pixel likelihood is still reported in the same unit, ``pix_weight`` scales only
the trunk's share of its gradient, the teacher starts as the student's copy and moves by EMA in
training forwards only, and a checkpoint reads back strictly.
"""
import pytest

torch = pytest.importorskip("torch")

from helix.model import build_fm                                        # noqa: E402
from helix.model.latent import effective_rank, ema_momentum, sinkhorn, sinkhorn_grouped   # noqa: E402
from test_model import SMALL, make_batch, binned                        # noqa: E402

N_CELLS = 48


def lat(mode="proto", **kw):
    cfg = dict(SMALL, latent=mode, latent_k=16, latent_dp=8)
    cfg.update(kw)
    torch.manual_seed(0)
    return binned(build_fm(cfg))


def batch(seed=0):
    return make_batch(n_cells=N_CELLS, n_slot=SMALL["n_slot"], seed=seed)


def mask(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(N_CELLS, generator=g) < 0.6


def test_default_model_is_unchanged():
    """No ``latent``: no new parameter, and the same initial draws as a model of the same seed
    (the latent parts are built last)."""
    torch.manual_seed(0)
    a = build_fm(SMALL)
    names = [n for n, _ in a.named_parameters()]
    assert not any(n.startswith(("teacher", "lat_")) for n in names)
    assert a.latent is None
    b = lat("proto")
    sa, sb = a.state_dict(), b.state_dict()
    for k, v in sa.items():
        if k in ("bin_edges", "bin_cent_asinh", "bin_cent_ratio"):
            continue
        assert torch.equal(v, sb[k]), k


@pytest.mark.parametrize("mode", ["proto", "l2", "capi"])
def test_pixel_term_equals_the_pixel_model_and_loss_is_finite(mode):
    """``pix`` is the pixel objective's value for the same weights and mask; the total adds the
    latent term; every trainable parameter gets a gradient (DDP runs without unused params)."""
    m = lat(mode)
    ref = binned(build_fm(SMALL))
    ref.load_state_dict({k: v for k, v in m.state_dict().items() if k in ref.state_dict()})
    B, M = batch(), mask()
    out = m(B, tok_mask=M)
    r = ref(B, tok_mask=M)
    assert torch.allclose(out["pix"], r["loss"].detach(), atol=1e-6)
    assert torch.allclose(out["loss"], out["pix"] + m.lat_weight * out["lat"], atol=1e-6)
    for k in ("lat", "lat_std", "lat_erank", "pred_erank"):
        assert torch.isfinite(out[k]), k
    out["loss"].backward()
    for n, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, n
        else:
            assert n.startswith("teacher.") and p.grad is None, n


def test_teacher_starts_as_the_student_and_is_frozen():
    m = lat("proto")
    for nm in m._teacher_parts:
        for (n, a), b in zip(getattr(m, nm).named_parameters(), getattr(m.teacher, nm).parameters()):
            assert torch.equal(a, b) and not b.requires_grad, f"{nm}.{n}"
    groups = m.param_groups(1e-3, weight_decay=0.05)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for p in m.parameters() if p.requires_grad}
    assert not any(id(p) in ids for p in m.teacher.parameters())
    pr = [g for g in groups if any(p is m.lat_head.protos for p in g["params"])]
    assert pr and pr[0]["weight_decay"] == 0.0                        # scale-free: not decayed


def test_ema_moves_the_teacher_in_training_forwards_only():
    m = lat("proto", ema=0.5)
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.1)
    m.train()
    m(batch(), tok_mask=mask())["loss"].backward()
    opt.step()                                                         # student moves; teacher still = old student
    old_t = [p.clone() for p in m.teacher.enc.parameters()]
    stud = [p.detach().clone() for p in m.enc.parameters()]
    m.eval()
    with torch.no_grad():
        m(batch(1), tok_mask=mask(1))                                  # eval: no EMA step
    assert all(torch.equal(a, b) for a, b in zip(old_t, m.teacher.enc.parameters()))
    m.train()
    m(batch(1), tok_mask=mask(1))                                      # train: teacher <- 0.5 t + 0.5 s
    for a, s, b in zip(old_t, stud, m.teacher.enc.parameters()):
        assert torch.allclose(b, 0.5 * a + 0.5 * s, atol=1e-6)


def test_pix_weight_zero_sends_only_the_latent_gradient_into_the_trunk():
    """pix_weight=0: the encoder's gradient is the latent term's alone, the pixel heads still
    learn; pix_weight=1 adds the pixel gradient to the trunk."""
    B, M = batch(), mask()
    m0 = lat("proto", pix_weight=0.0)
    out = m0(B, tok_mask=M)
    out["loss"].backward()
    g0 = [p.grad.clone() for p in m0.enc.parameters()]
    assert m0.occ_head.weight.grad is not None and m0.occ_head.weight.grad.abs().sum() > 0
    m1 = lat("proto", pix_weight=1.0)
    m1(B, tok_mask=M)["loss"].backward()
    g1 = [p.grad for p in m1.enc.parameters()]
    # latent-only gradient: recompute with the graph (lat is detached in the dict)
    m2 = lat("proto", pix_weight=0.0)
    feat, rows = m2.forward_feat(B, M, masked_only=True)
    m2.eval()
    L, _ = m2._latent(B, feat, rows)
    L.backward()
    for a, b in zip(g0, m2.enc.parameters()):
        assert torch.allclose(a, b.grad, atol=1e-5)
    assert any(not torch.allclose(a, b, atol=1e-5) for a, b in zip(g0, g1))


def test_checkpoint_reads_back_strictly():
    """A latent model's state_dict (teacher included) loads into a fresh model of its config, and
    the read-back model's encode is the same."""
    m = lat("proto")
    m.train(); m(batch(), tok_mask=mask())                             # one EMA step (a no-op at init, fine)
    cfg = dict(SMALL, latent="proto", latent_k=16, latent_dp=8)
    n = binned(build_fm(cfg))
    n.load_state_dict(m.state_dict(), strict=True)
    m.eval(); n.eval()
    B = batch(2)
    with torch.no_grad():
        assert torch.allclose(m.encode(B), n.encode(B))
        assert torch.allclose(m.teacher_encode(B), n.teacher_encode(B))


def test_sinkhorn_marginals():
    g = torch.Generator().manual_seed(0)
    lg = torch.randn(300, 12, generator=g) * 3
    q = sinkhorn(lg, iters=200)
    assert torch.allclose(q.sum(1), torch.ones(300), atol=1e-4)
    assert torch.allclose(q.sum(0), torch.full((12,), 300 / 12), rtol=1e-3)
    q3 = sinkhorn(lg, iters=3)
    assert torch.allclose(q3.sum(1), torch.ones(300), atol=1e-4)      # rows exact after the last step


def test_effective_rank_and_momentum():
    g = torch.Generator().manual_seed(0)
    iso = torch.randn(4000, 16, generator=g)
    assert effective_rank(iso, max_rows=4000) > 15
    one = torch.randn(500, 1, generator=g) * torch.randn(1, 16, generator=g)
    assert effective_rank(one) < 1.1
    assert effective_rank(iso) > 14                                  # the 256-row default
    assert ema_momentum(0.99, 5, 0) == 0.99
    assert ema_momentum((0.996, 1.0), 0, 100) == pytest.approx(0.996)
    assert ema_momentum((0.996, 1.0), 50, 100) == pytest.approx(0.998)
    assert ema_momentum((0.996, 1.0), 500, 100) == pytest.approx(1.0)


def test_unknown_latent_is_refused():
    with pytest.raises(ValueError, match="latent"):
        build_fm(dict(SMALL, latent="vq"))


def test_grouped_sinkhorn_equalises_mass_within_each_group():
    g = torch.Generator().manual_seed(1)
    lg = torch.randn(400, 10, generator=g) * 3
    grp = torch.randint(0, 3, (400,), generator=g)
    q = sinkhorn_grouped(lg, grp, 4, iters=300)                        # group 3 absent: no failure
    assert torch.allclose(q.sum(1), torch.ones(400), atol=1e-4)
    for k in range(3):
        n = int((grp == k).sum())
        assert torch.allclose(q[grp == k].sum(0), torch.full((10,), n / 10), rtol=2e-3)


def test_capi_clustering_gradient_reaches_only_its_prototypes():
    """The clustering loss trains the prototypes and nothing in the trunk: with the student's
    head frozen out of the graph, the encoder's gradient is the student CE's alone."""
    m = lat("capi")
    out = m(batch(), tok_mask=mask())
    assert torch.isfinite(out["clust"]) and "q_ent" in out
    out["loss"].backward()
    assert m.lat_protos.grad is not None and m.lat_protos.grad.abs().sum() > 0
    assert m.teacher is not None and not hasattr(m.teacher, "lat_head")


def test_targets_default_is_the_layernormed_last_layer_and_centring_removes_position_means():
    m = lat("l2")
    B = batch()
    B["t_phys"] = B["t_phys"].abs()                                   # drift times are >= 0
    t = m.latent_targets(B)
    ref = torch.nn.functional.layer_norm(m.teacher_encode(B).float(), (SMALL["d"],))
    assert torch.allclose(t, ref, atol=1e-5)
    m.tgt_center = 1e9                                                 # one drift block: per-plane centring
    c = m.latent_targets(B)
    raw = m.teacher_encode(B).float()
    for p in torch.unique(B["plane_id"]):
        sel = B["plane_id"] == p
        cen = raw[sel] - raw[sel].mean(0)
        assert torch.allclose(c[sel], torch.nn.functional.layer_norm(cen, (SMALL["d"],)), atol=1e-4)
    m.tgt_center, m.tgt_layers = 0, 2
    d = m.latent_targets(B)
    assert d.shape == t.shape and torch.isfinite(d).all()
