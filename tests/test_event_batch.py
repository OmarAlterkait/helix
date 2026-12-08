"""Several events in one step (``ev_offset``): each event gets exactly what it gets alone.

The reference is the model run on each event by itself; CPU, fp32, so the trunk's reorders leave
the arithmetic unchanged and equality is to rounding (the per-event loss sums in another order)."""
import pytest

torch = pytest.importorskip("torch")

from helix.model import build_fm                               # noqa: E402

SMALL = dict(n_slot=8, slot_band=[0] * 8, n_band=4, n_plane=6, d=64, blocks=4, dec_blocks=2, n_bins=16,
             gp=16, gd=32)
SIZES = (300, 157, 64, 33)


def event(n, seed):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.rand(*s, generator=g)
    return dict(plane_id=torch.randint(0, 6, (n,), generator=g),
                t_phys=torch.randn(n, generator=g) * 500, wire_pos=r(n) * 1900,
                wirefeat=r(n, 1), inp=torch.randn(n, 8, generator=g),
                occ=(r(n, 8) < 0.3).float(), valid=(r(n, 8) < 0.9),
                tgt=torch.randn(n, 8, generator=g))


def batch(evs):
    B = {k: torch.cat([e[k] for e in evs]) for k in evs[0]}
    B["ev_offset"] = torch.cumsum(torch.tensor([e["plane_id"].shape[0] for e in evs]), 0)
    return B


def model(**kw):
    torch.manual_seed(0)
    m = build_fm({**SMALL, **kw})
    m.set_bins(torch.linspace(-6, 6, SMALL["n_bins"] + 1).repeat(SMALL["n_band"], 1))
    return m.eval()


def masks(evs, ratio, seed):
    return [torch.rand(e["plane_id"].shape[0], generator=torch.Generator().manual_seed(seed + i)) < ratio
            for i, e in enumerate(evs)]


@pytest.mark.parametrize("ratio", [0.05, 0.75, 0.97])
@pytest.mark.parametrize("kw", [{}, dict(blocks=6), dict(gdec=16)])
def test_each_event_of_a_batch_decodes_as_it_does_alone(ratio, kw):
    m = model(**kw)
    evs = [event(n, s) for s, n in enumerate(SIZES)]
    ms = masks(evs, ratio, 10)
    with torch.no_grad():
        alone = [m.forward_feat(e, mk) for e, mk in zip(evs, ms)]
        together = m.forward_feat(batch(evs), torch.cat(ms))
    torch.testing.assert_close(together, torch.cat(alone), rtol=1e-5, atol=1e-5)


def test_each_event_encodes_as_it_does_alone():
    m = model()
    evs = [event(n, s) for s, n in enumerate(SIZES)]
    with torch.no_grad():
        torch.testing.assert_close(m.encode(batch(evs)), torch.cat([m.encode(e) for e in evs]),
                                   rtol=1e-5, atol=1e-5)


def test_the_batch_loss_is_the_mean_of_the_events_losses():
    m = model()
    evs = [event(n, s) for s, n in enumerate(SIZES)]
    ms = masks(evs, 0.75, 20)
    with torch.no_grad():
        alone = [m(dict(e), tok_mask=mk) for e, mk in zip(evs, ms)]
        together = m(batch(evs), tok_mask=torch.cat(ms))
    for k in ("loss", "occ", "val"):
        torch.testing.assert_close(together[k], torch.stack([a[k] for a in alone]).mean(),
                                   rtol=1e-5, atol=1e-6)


def test_one_event_with_an_offset_is_the_event_without_one():
    m = model()
    e = event(300, 3)
    mk = masks([e], 0.75, 30)[0]
    with torch.no_grad():
        torch.testing.assert_close(m.forward_feat(batch([e]), mk), m.forward_feat(e, mk))


def test_a_batch_mask_is_drawn_per_event():
    m = model()
    m.mask_ratio = 0.5
    evs = [event(n, s) for s, n in enumerate(SIZES)]
    B = batch(evs)
    mk = m.make_mask_batch(B, gen=torch.Generator().manual_seed(0))
    assert mk.shape == B["plane_id"].shape and mk.dtype == torch.bool
    ends = B["ev_offset"].tolist()
    for a, b in zip([0] + ends[:-1], ends):
        assert 0 < int(mk[a:b].sum()) < b - a          # every event masked on its own share


def test_the_training_forward_backpropagates_through_a_batch():
    m = model().train()
    out = m(batch([event(n, s) for s, n in enumerate(SIZES)]))
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and m.enc[0].qkv.weight.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_on_the_gpu_each_event_decodes_as_it_does_alone():
    """The flash varlen path (bf16 autocast) and the Triton normrope: the same groups, so the
    batch matches the events alone to bf16 rounding."""
    m = model(gp=4096, gd=8192).cuda()
    evs = [{k: v.cuda() for k, v in event(n, s).items()} for s, n in enumerate((5000, 3000, 9000))]
    ms = [x.cuda() for x in masks(evs, 0.75, 40)]
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        alone = torch.cat([m.forward_feat(e, mk) for e, mk in zip(evs, ms)]).float()
        together = m.forward_feat(batch(evs), torch.cat(ms)).float()
    assert (together - alone).abs().max() < 0.05 * alone.abs().max()
