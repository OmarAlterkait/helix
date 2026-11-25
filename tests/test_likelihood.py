"""The pretraining objective is a likelihood: helix.model.loss, the empty patches of
helix.model.tokenize.empty_patches, and the model's step that puts them together.

What is pinned is what makes it one, not its value at some weights:

* NORMALISED: over every outcome of a slot grid (each slot empty or in one of K bins), exp(-nats)
  sums to 1. Two separately averaged terms fail this -- the test says so, so it cannot pass vacuously;
* COMPLETE: tokens and empty patches partition the detector's patch grid, and a sample of the empty
  ones, weighted, sums in expectation to all of them;
* CALIBRATED: fitted by the objective, occupancy comes out at its true rate -- and does not if the
  sampled empty patches are not weighted back up;
* BLIND: what is hidden is drawn without looking at what is there, and an empty patch changes nothing
  the encoder sees."""
import itertools
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import torch.nn.functional as F                                    # noqa: E402

from helix.model import build_fm                                   # noqa: E402
from helix.model.loss import cat_head_sparse, empty_nats, losses_cat  # noqa: E402
from helix.model.tokenize import (CoeffTokenize, assemble, cell_key, empty_patches, patch_config,  # noqa: E402
                                  unpack_cell_key)

NS, K, D = 3, 2, 8


class Head:
    """The two heads of an FM, random, on ``D`` features."""
    n_slot, n_bins, readout_mult = NS, K, 0.5

    def __init__(self, seed=0):
        torch.manual_seed(seed)
        self.occ_head = torch.nn.Linear(D, NS).double()
        self.val_head = torch.nn.Linear(D, NS * K).double()
        self.bin_edges = torch.tensor([[-1e18, 0.0, 1e18]]).double()


def _outcomes():
    """Every outcome of NS slots: per slot -1 (empty) or a bin."""
    return list(itertools.product(range(-1, K), repeat=NS))


def _batch(outcomes):
    o = torch.tensor(outcomes)
    n = len(outcomes)
    return dict(occ=(o >= 0).double(), tgt=torch.where(o == 1, 1.0, -1.0).double(),
                valid=torch.ones(n, NS, dtype=torch.bool), band_id=torch.zeros(n, dtype=torch.long))


def _nats(h, feat, outcome):
    B = _batch([outcome])
    rows = torch.zeros(1, dtype=torch.long)
    occ, val, _ = cat_head_sparse(h, feat[None], B, rows)
    return occ + val


def test_the_probabilities_of_every_outcome_sum_to_one():
    h, feat = Head(), torch.randn(D, generator=torch.Generator().manual_seed(1)).double()
    total = sum(math.exp(-float(_nats(h, feat, o).detach())) for o in _outcomes())
    assert total == pytest.approx(1.0, abs=1e-6)                 # the bin term is fp32


def test_separately_averaged_terms_are_not_a_likelihood():
    """The objective this replaced: each term over its own count. Its 'probabilities' do not sum to 1."""
    h, feat = Head(), torch.randn(D, generator=torch.Generator().manual_seed(1)).double()

    def old(outcome):
        B = _batch([outcome])
        occ, val, n = cat_head_sparse(h, feat[None], B, torch.zeros(1, dtype=torch.long))
        return float((occ / NS + val / n.clamp(min=1)).detach())
    assert abs(sum(math.exp(-old(o)) for o in _outcomes()) - 1) > 0.5


def test_an_empty_patch_costs_the_probability_that_every_slot_is_empty():
    h, feat = Head(), torch.randn(2, D, generator=torch.Generator().manual_seed(2)).double()
    valid = torch.ones(2, NS, dtype=torch.bool)
    want = sum(_nats(h, f, (-1,) * NS) for f in feat)
    assert float(empty_nats(h, feat, valid, 1.0)) == pytest.approx(float(want), abs=1e-9)
    valid[0, 1] = False                                                      # an invalid slot costs nothing
    p = torch.sigmoid(h.occ_head(feat) * h.readout_mult)
    assert float(empty_nats(h, feat, valid, 3.0)) == pytest.approx(
        3 * float(-(torch.log1p(-p) * valid).sum()), abs=1e-9)


def test_sparse_is_dense_and_the_sums_add_over_events():
    """The value head's sparse path forms the dense sums, and the nats of two sets of rows add: no
    per-event denominator is hidden in them."""
    h = Head()
    out = _outcomes()
    B = _batch(out)
    feat = torch.randn(len(out), D, generator=torch.Generator().manual_seed(3)).double()
    rows = torch.arange(len(out))
    got = cat_head_sparse(h, feat, B, rows)
    occ = h.occ_head(feat) * h.readout_mult
    val = (h.val_head(feat) * h.readout_mult).view(-1, NS, K)
    ref = losses_cat(occ, val, B, torch.ones(len(out), dtype=torch.bool), h.bin_edges)
    for a, b in zip(got, ref):
        assert float(a) == pytest.approx(float(b), rel=1e-6)
    parts = [cat_head_sparse(h, feat[s], B, rows[s]) for s in (slice(0, 7), slice(7, None))]
    for j in range(3):
        assert float(sum(p[j] for p in parts)) == pytest.approx(float(got[j]), rel=1e-6)


# ------------------------------------------------------------------------------------ empty patches
CFG = patch_config(dict(pw=16, pt=8))
GEO = dict(gids=np.arange(3), n_wires=np.array([40, 33, 16]), band_lengths=np.array([17, 17, 34, 68, 136]))


def _tok(seed=0, n=120):
    rng = np.random.default_rng(seed)
    b, g = rng.integers(0, 4, n), rng.integers(0, 3, n)
    w = (rng.random(n) * GEO["n_wires"][g]).astype(int)
    t = (rng.random(n) * GEO["band_lengths"][b]).astype(int)
    u = np.unique(np.stack([b, g, w, t], 1), axis=0)
    ns = np.ones((3, 5))
    return assemble(u[:, 0], u[:, 1], u[:, 2], u[:, 3], np.ones(len(u)), norm_sigma=ns, cfg=CFG, **GEO)


def _empties(tok, n, seed=0, **kw):
    return empty_patches(tok, n, np.random.default_rng(seed), cfg=CFG, **{**GEO, **kw})


def test_tokens_and_empty_patches_partition_the_grid():
    tok = _tok()
    e = _empties(tok, 10**9)
    assert e["e_weight"] == 1.0
    n_grid = sum(-(-int(nw) // 16) * -(-int(GEO["band_lengths"][b]) // 8) for nw in GEO["n_wires"] for b in range(4))
    tkeys = np.asarray(tok["cell_key"])
    pos = lambda g, b, w, t: list(zip(g.tolist(), b.tolist(), w.tolist(), np.round(t, 3).tolist()))   # noqa: E731
    tk = set(pos(tok["cell_gid"], tok["cell_band"], tok["cell_wire"], tok["cell_t"]))
    em = set(pos(e["e_plane"], e["e_band"], e["e_wire"], e["e_t"]))
    assert len(tk) == len(tkeys) and len(em) == len(e["e_band"])
    assert not (tk & em) and len(tk) + len(em) == n_grid


def test_an_empty_patch_has_the_fields_its_token_would():
    """The patch as a token (one coefficient put in it) and as an empty one: same position, same
    valid slots. A query carries nothing that says which it is."""
    tok = _tok()
    e = _empties(tok, 10**9)
    for i in np.random.default_rng(0).choice(len(e["e_band"]), 25, replace=False):
        g, b, w = int(e["e_plane"][i]), int(e["e_band"][i]), int(e["e_wire"][i])
        tb = int(round(((e["e_t"][i] + CFG.toff[g % 3]) / (1 << CFG.lev[b]) - CFG.delta[b] - 4) / 8))
        one = assemble(np.array([b]), np.array([g]), np.array([w]), np.array([tb * 8]), np.ones(1),
                       norm_sigma=np.ones((3, 5)), cfg=CFG, **GEO)
        assert (one["cell_gid"][0], one["cell_band"][0], one["cell_wire"][0]) == (g, b, w)
        assert one["cell_t"][0] == pytest.approx(e["e_t"][i], abs=1e-3)
        np.testing.assert_array_equal(one["valid"][0], e["e_valid"][i])


def test_a_weighted_sample_sums_in_expectation_to_every_empty_patch():
    tok = _tok()
    full = _empties(tok, 10**9)
    f = lambda e: (np.sin(e["e_t"]) + e["e_wire"] * e["e_valid"].sum(1)).astype(np.float64)   # noqa: E731
    want = f(full).sum()
    got = np.array([float(e["e_weight"][0]) * f(e).sum() for e in (_empties(tok, 20, seed=s) for s in range(3000))])
    assert abs(got.mean() - want) < 4 * got.std() / len(got) ** 0.5


def test_excluded_wires_are_not_predicted_empty():
    wv = np.ones((3, 40), bool)
    wv[0, :16] = False                                             # plane 0's first patch column, whole
    wv[1, 3] = False
    e = _empties(_tok(), 10**9, wire_valid=wv)
    assert not ((e["e_plane"] == 0) & (e["e_wire"] == 0)).any()
    k = np.nonzero((e["e_plane"] == 1) & (e["e_wire"] == 0))[0]
    assert len(k) and not e["e_valid"][k].reshape(-1, 16, 8)[:, 3].any()


def test_the_objective_recovers_the_true_occupancy():
    """A world of patches occupied at 5%, 30% of slots filled inside: the one occupancy logit that
    minimises the summed nats of the occupied patches and a WEIGHTED sample of the empty ones is the
    true slot rate. Unweighted it is several times too high (the sampling's rate, not the world's)."""
    rng = np.random.default_rng(0)
    n, ns = 20000, 16
    occ = (rng.random((n, 1)) < 0.05) & (rng.random((n, ns)) < 0.3)
    some, rate = occ.any(1), occ.mean()
    empt = np.nonzero(~some)[0]
    samp = rng.choice(empt, 1500, replace=False)
    w = len(empt) / len(samp)
    for weight, ok in ((w, True), (1.0, False)):
        a, b = occ[some].sum(), (~occ[some]).sum() + weight * len(samp) * ns
        p = a / (a + b)                                             # argmin of a softplus(-l) + b softplus(l)
        assert (abs(p / rate - 1) < 0.02) == ok
        if not ok:
            assert p / rate > 3


# ------------------------------------------------------------------------------------ the step
SMALL = dict(n_slot=128, n_band=4, n_plane=3, d=64, blocks=2, dec_blocks=1, heads=4, n_bins=8)


def _fm(**kw):
    torch.manual_seed(0)
    m = build_fm(dict(SMALL, **kw)).eval()
    return m.set_bins(torch.linspace(-4, 4, 9).repeat(4, 1))


def _event(n_empty, seed=0):
    rng = np.random.default_rng(seed)
    n = 400
    b, g = rng.integers(0, 4, n), rng.integers(0, 3, n)
    w = (rng.random(n) * GEO["n_wires"][g]).astype(int)
    t = (rng.random(n) * GEO["band_lengths"][b]).astype(int)
    u = np.unique(np.stack([b, g, w, t], 1), axis=0)
    s = dict(name="ev", coeff=dict(band=u[:, 0], plane_gid=u[:, 1], wire=u[:, 2], tau=u[:, 3],
                                   value=rng.normal(size=len(u)) * 4, _meta=dict(norm_sigma=np.ones((3, 5)), **GEO)))
    out = CoeffTokenize(part="coeff", cfg=CFG, seed=0, n_empty=n_empty)(s)["coeff"]
    B = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items() if isinstance(v, np.ndarray)}
    B["n_cells"] = B["plane_id"].shape[0]
    return B


def test_without_empty_patches_the_batch_is_unchanged():
    a, b = _event(0), _event(50)
    for k in a:
        assert k in b and (k == "n_cells" or torch.equal(a[k], b[k])), k
    assert {k for k in b if k not in a} == {"e_band", "e_plane", "e_t", "e_wire", "e_wirefeat", "e_valid", "e_weight"}


def test_the_step_is_the_masked_patches_nats_per_occupied_slot():
    """The loss is the sum, over the hidden patches, of the slots' nats: recomputed slot by slot from
    the features the step decodes."""
    m, B = _fm(), _event(10**9)                                     # every empty patch: no sampling
    with torch.no_grad():
        torch.manual_seed(3)
        mt, me = m._step_mask(B)
        got = m(B, tok_mask=(mt, me))
        feat, rows, ef = m.forward_feat(B, mt, masked_only=True, empty=me)
        f, valid = torch.cat([feat, ef]), torch.cat([B["valid"][rows], B["e_valid"][me]])
        occ_t = torch.cat([B["occ"][rows], torch.zeros(len(ef), 128)]).bool()
        tgt = torch.cat([B["tgt"][rows], torch.zeros(len(ef), 128)])
        band = torch.cat([B["band_id"][rows], B["e_band"][me]])
        lg = (m.occ_head(f) * m.readout_mult)
        lq = (m.val_head(f) * m.readout_mult).view(-1, 128, 8).log_softmax(-1)
        k = (tgt[..., None] >= m.bin_edges[band][:, None, 1:-1]).sum(-1)
        lp = torch.where(occ_t, F.logsigmoid(lg) + lq.gather(-1, k[..., None])[..., 0], F.logsigmoid(-lg))
        want = -(lp * valid).sum() / (occ_t & valid).sum()
    assert float(B["e_weight"][0]) == 1.0
    assert float(got["loss"]) == pytest.approx(float(want), rel=1e-5)
    assert float(got["loss"]) == pytest.approx(float(got["occ"] + got["val"] + got["empty"]), rel=1e-6)


def test_hiding_is_blind_to_occupancy():
    """One draw masks tokens and empty patches alike: the same fraction at random, and whole planes
    of both in plane mode."""
    B = _event(10**9)
    m = _fm(mask_ratio=0.75)
    torch.manual_seed(0)
    r = np.array([[float(x.float().mean()) for x in m._step_mask(B)] for _ in range(200)])
    assert np.allclose(r.mean(0), 0.75, atol=0.02)
    m = _fm(mask_mode="plane")
    mt, me = m._step_mask(B)
    hid = set(B["plane_id"][mt].tolist())
    assert hid == set(B["e_plane"][me].tolist()) and not (hid & set(B["e_plane"][~me].tolist()))


def test_empty_patches_do_not_reach_the_encoder():
    m, a, b = _fm(), _event(0), _event(300)
    assert torch.equal(m.encode(a), m.encode(b))
    mask = torch.rand(a["n_cells"], generator=torch.Generator().manual_seed(0)) < 0.5
    with torch.no_grad():
        f0, _ = m.forward_feat(a, mask, masked_only=True)
        f1, _, _ = m.forward_feat(b, mask, masked_only=True, empty=torch.zeros(len(b["e_band"]), dtype=torch.bool))
    torch.testing.assert_close(f0, f1)


def test_querying_empty_patches_changes_no_token_prediction():
    """Queries do not attend each other, and the decoder's key groups are the tokens': a token's
    prediction is the same with none, some or all of the empty patches queried beside it."""
    m, B = _fm(gd=16), _event(10**9)                               # small groups: many of them
    mask = torch.rand(B["n_cells"], generator=torch.Generator().manual_seed(0)) < 0.75
    with torch.no_grad():
        f0, _ = m.forward_feat(B, mask, masked_only=True)
        for frac in (0.1, 1.0):
            e = torch.rand(len(B["e_band"]), generator=torch.Generator().manual_seed(1)) < frac
            f1, _, ef = m.forward_feat(B, mask, masked_only=True, empty=e)
            assert len(ef) == int(e.sum()) > 0
            torch.testing.assert_close(f0, f1, atol=1e-5, rtol=1e-5)


def test_the_gradient_of_a_sampled_step_reaches_occupancy_only_through_the_empty_patches():
    m, B = _fm().train(), _event(100)
    out = m(B)
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and float(out["empty"]) > 0 and m.mask_tok.grad.abs().sum() > 0
    m.zero_grad()
    mt, me = m._step_mask(B)
    _, _, ef = m.forward_feat(B, mt, masked_only=True, empty=me)
    empty_nats(m, ef, B["e_valid"][me], B["e_weight"][0]).backward()
    assert m.occ_head.weight.grad.abs().sum() > 0 and m.val_head.weight.grad is None


def test_mask_ratio_range_is_drawn_per_step():
    B = _event(0)
    m = _fm(mask_ratio=(0.5, 0.99))
    torch.manual_seed(0)
    r = np.array([float(m.make_mask(B).float().mean()) for _ in range(400)])
    assert r.min() < 0.56 and r.max() > 0.95 and abs(r.mean() - 0.745) < 0.02
    g = lambda: torch.Generator().manual_seed(7)                    # noqa: E731
    assert torch.equal(m.make_mask(B, gen=g()), m.make_mask(B, gen=g()))
    out = m(B, tok_mask=torch.arange(B["n_cells"]) > 0)             # one visible token: the 99% end
    assert torch.isfinite(out["loss"])
