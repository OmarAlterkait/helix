"""helix.model.mask and the existence term: one masking transform, existence queries at empty
positions, and their estimator.

A step hides a union of boxes -- single-view boxes, drift-time slabs across a volume's views, or
one whole view per volume -- placed over the whole detector without looking at the tokens, and the
objective scores the hidden region's existence map beside its content. Pinned here: placement is
data-independent and empty boxes are hidden like full ones; each family's boxes are the regions
it says; the ratio of each volume's tokens is hidden; an empty position is placed by the
tokenizer's own formula; the sampled existence term is an unbiased estimate of the full sum; and
given the same hidden tokens the content loss is the parent commit's to the bit.
"""
import itertools

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from helix.model import build_fm                                           # noqa: E402
from helix.model.fm import FMModel                                         # noqa: E402
from helix.model.mask import VIEWS_PER_VOLUME, Mask, draw_mask, hide       # noqa: E402
from helix.model.tokenize import PatchConfig, assemble, to_fm, unpack_cell_key  # noqa: E402

CFG = PatchConfig()                                       # the canonical 8 wires x 32 ticks
FLAT = PatchConfig(toff=(0.0, 0.0, 0.0))                  # every view on the same tick blocks
GIDS = np.arange(6)                                       # 2 volumes x (U, V, Y)
N_WIRES = np.array([64, 64, 41, 64, 64, 41])              # Y shorter, and not a multiple of pw
BL = np.array([64, 64, 128, 256])                         # ~1024 ticks: 34 tick blocks
MODEL = dict(n_slot=CFG.n_slot, slot_band=list(CFG.slot_band), n_band=4, n_plane=6, d=64, blocks=2,
             dec_blocks=1, n_bins=16, gp=256, gd=512)


def _event(seed=0, window=(0.1, 0.5), n=3000, cfg=CFG, views=GIDS):
    """A tokenized event (the batch the FM reads) whose charge lies in a fraction ``window`` of the
    drift range, on the views ``views``: the rest of it is empty."""
    rng = np.random.default_rng(seed)
    band = rng.integers(0, 4, n)
    gi = rng.choice(np.asarray(views), n)
    wire = (rng.random(n) * N_WIRES[gi]).astype(np.int64)
    tau = (BL[band] * (window[0] + (window[1] - window[0]) * rng.random(n))).astype(np.int64)
    key = (gi << 44) | (band << 40) | (wire << 20) | tau
    _, keep = np.unique(key, return_index=True)
    band, gi, wire, tau = band[keep], gi[keep], wire[keep], tau[keep]
    val = rng.normal(0, 30, len(band)).astype(np.float32)
    tok = assemble(band, GIDS[gi], wire, tau, val, gids=GIDS, n_wires=N_WIRES, band_lengths=BL,
                   norm_sigma=np.ones((len(GIDS), 4), np.float32), cfg=cfg)
    B = {k: torch.as_tensor(v) for k, v in to_fm(tok).items() if isinstance(v, np.ndarray)}
    B["n_cells"] = B["plane_id"].shape[0]
    return B


def _model(seed=0, **kw):
    torch.manual_seed(seed)
    m = build_fm(dict(MODEL, **kw))
    return m.set_bins(torch.linspace(-4, 4, m.n_bins + 1).repeat(4, 1))


def _gen(seed):
    return torch.Generator().manual_seed(seed)


def _token_index(B):
    """Each token's (grid row, wire block, tick block)."""
    _, wb, tb = unpack_cell_key(B["cell_key"])
    return torch.searchsorted(B["grid_gid"], B["plane_id"]), wb, tb


def _hidden(B, m):
    """(G, W, T) bool: every position ``m`` hides (an exact mask: hidden tokens + empty queries)."""
    G, T = B["grid_t"].shape
    h = torch.zeros(G, B["grid_wire"].shape[0], T, dtype=torch.bool)
    row, wb, tb = _token_index(B)
    h[row[m.tokens], wb[m.tokens], tb[m.tokens]] = True
    h[m.empty] = True
    return h


def _vol(B):
    return torch.div(B["grid_gid"], VIEWS_PER_VOLUME, rounding_mode="floor")


# ---- placement ---------------------------------------------------------------------------------

@pytest.mark.parametrize("family", ["box", "slab"])
def test_placement_does_not_look_at_the_charge(family):
    """Two events on the same detector, charge early in one and late in the other: under the same
    draw each volume's boxes are hidden in the SAME random order, so one event's hidden region
    contains the other's. Where the charge is changes only how far down the order the ratio is
    reached."""
    early, late = _event(0, (0.05, 0.45)), _event(1, (0.55, 0.95))
    vol = _vol(early)
    differ = 0
    for seed in range(20):
        for sc in (0, 1):
            a = _hidden(early, hide(early, family, 0.6, sc, _gen(seed), exact=True))
            b = _hidden(late, hide(late, family, 0.6, sc, _gen(seed), exact=True))
            for v in (0, 1):
                av, bv = a[vol == v], b[vol == v]
                assert av.any() and bv.any()
                assert bool((av <= bv).all()) or bool((bv <= av).all()), (seed, sc, v)
                differ += not torch.equal(av, bv)
    assert differ > 10                       # the stopping point does depend on the charge


@pytest.mark.parametrize("family", ["box", "slab"])
def test_empty_boxes_are_hidden_like_full_ones(family):
    """Boxes cover the whole detector: the empty half of an event is hidden about as often as the
    charged half (a region drawn among the tokens never hides it)."""
    B = _event(0, (0.0, 0.5))
    T = B["grid_t"].shape[1]
    first = second = 0
    for seed in range(200):
        h = _hidden(B, hide(B, family, 0.6, 0, _gen(seed), exact=True))
        first += int(h[:, :, :T // 2 - 2].sum())
        second += int(h[:, :, T // 2 + 2:].sum())
    assert 0.6 < second / first < 1.4


def test_a_view_step_hides_one_whole_view_of_each_volume():
    """Every wire block (up to the view's own wire count) and every time of exactly one view per
    volume; the ratio does not enter. The draw is the earlier plane mask's: per volume, the first
    view of a random permutation."""
    B = _event(0)
    nwb, vol = B["grid_nwb"], _vol(B)
    seen = set()
    for seed in range(30):
        m = hide(B, "view", gen=_gen(seed), exact=True)
        h = _hidden(B, m)
        planes = [g for g in range(len(GIDS)) if h[g].any()]
        assert sorted(int(vol[g]) for g in planes) == [0, 1]
        for g in planes:
            assert bool(h[g, :int(nwb[g])].all()) and not h[g, int(nwb[g]):].any()
        row, _, _ = _token_index(B)
        assert torch.equal(m.tokens, torch.isin(row, torch.tensor(planes)))
        g = _gen(seed)
        old = [int(torch.nonzero(vol == v)[:, 0][torch.randperm(3, generator=g)[0]]) for v in (0, 1)]
        assert planes == old
        seen.add(tuple(planes))
    assert len(seen) > 4


def test_a_slab_hides_the_same_drift_times_in_every_view_of_its_volume():
    """With every view on the same tick blocks, a slab step hides the same tick blocks in each of a
    volume's views, every wire block of each up to its own wire count; volumes draw independently."""
    B = _event(0, (0.1, 0.6), cfg=FLAT)
    nwb, vol = B["grid_nwb"], _vol(B)
    same = 0
    for seed in range(10):
        h = _hidden(B, hide(B, "slab", 0.7, seed % 3, _gen(seed), exact=True))
        tbs = [h[g, 0] for g in range(len(GIDS))]
        for g in range(len(GIDS)):
            assert bool((h[g, :int(nwb[g])] == tbs[g][None]).all()) and not h[g, int(nwb[g]):].any()
        for v in (0, 1):
            assert torch.equal(tbs[3 * v], tbs[3 * v + 1]) and torch.equal(tbs[3 * v], tbs[3 * v + 2]) and tbs[3 * v].any()
        same += torch.equal(tbs[0], tbs[3])
    assert same < 10


@pytest.mark.parametrize("scale", [0, 1, 2])
def test_a_box_is_one_views_wire_by_time_window(scale):
    """A box step's hidden region is a union of whole boxes of one view: on some grid of
    2 * 2**s wire blocks (16 wires x 2**s) by 4 * 2**s tick blocks (128 ticks x 2**s), every box of
    a view is hidden whole or not at all."""
    B = _event(0, (0.0, 1.0), cfg=FLAT)
    kw, kt = 2 << scale, 4 << scale
    for seed in range(5):
        h = _hidden(B, hide(B, "box", 0.6, scale, _gen(seed), exact=True))
        nwb = B["grid_nwb"]
        ok = False
        for ow, ot in itertools.product(range(kw), range(kt)):
            good = True
            for g in range(len(GIDS)):
                hg = h[g, :int(nwb[g])]
                bw = (torch.arange(hg.shape[0]) + ow) // kw
                bt = (torch.arange(hg.shape[1]) + ot) // kt
                key = bw[:, None] * 1000 + bt[None, :]
                for k in key.unique():
                    sel = hg[key == k]
                    if sel.any() and not sel.all():
                        good = False
                        break
                if not good:
                    break
            if good:
                ok = True
                break
        assert ok, (scale, seed)


@pytest.mark.parametrize("family,scale", [("box", 0), ("box", 2), ("slab", 0), ("slab", 2)])
def test_each_volume_hides_the_ratio_of_its_tokens(family, scale):
    """Each volume hides ``ratio`` of its tokens, to within half of the largest box's tokens --
    short of all of them: where that would hide the volume whole, the box completing it stays
    visible, and the share hidden is everything but that box."""
    B = _event(3, (0.0, 1.0), n=6000, cfg=FLAT)
    row, wb, tb = _token_index(B)
    tv = _vol(B)[row]
    G, T = B["grid_t"].shape
    W = B["grid_wire"].shape[0]
    occ = torch.zeros(G, W, T)
    occ[row, wb, tb] = 1
    kw, kt = (2 << scale, 4 << scale)
    for v in (0, 1):
        ov = occ[_vol(B) == v]
        if family == "slab":
            per_t = ov.sum((0, 1))
            biggest = max(float(per_t[i:i + kt].sum()) for i in range(T))
        else:
            biggest = max(float(ov[g, i:i + kw, j:j + kt].sum()) for g in range(3) for i in range(W) for j in range(T))
        for seed in range(6):
            for r in (0.5, 0.75, 0.95):
                m = hide(B, family, r, scale, _gen(seed), exact=True)
                n = int((tv == v).sum())
                h = int(m.tokens[tv == v].sum())
                assert h < n and h <= r * n + biggest / 2 + 1e-9
                assert h >= r * n - biggest / 2 - 1e-9 or h >= n - biggest


@pytest.mark.parametrize("family", ["box", "slab"])
def test_a_volume_never_loses_all_its_tokens(family):
    """Charge in a narrow drift window, so one large box holds most of a volume: at a high ratio
    the midpoint rule would hide it whole. The box that would complete the volume is not hidden."""
    B = _event(2, (0.40, 0.46))
    row, _, _ = _token_index(B)
    tv = _vol(B)[row]
    most = 0.0
    for seed in range(40):
        for sc in (0, 1, 2, 3):
            for r in (0.75, 0.95, 1.0):
                m = hide(B, family, r, sc, _gen(seed))
                for v in (0, 1):
                    assert bool((~m.tokens[tv == v]).any()), (seed, sc, r, v)
                    most = max(most, float(m.tokens[tv == v].float().mean()))
    assert most > 0.9                      # it does hide nearly all of a volume


def test_a_view_step_leaves_each_volume_a_token():
    """Volume 0's tokens all lie on its first view: a view step never hides that view. Volume 1,
    whose tokens span its views, draws as before (the first view of its random order)."""
    B = _event(0, views=[0, 3, 4, 5])
    row, _, _ = _token_index(B)
    tv = _vol(B)[row]
    vol = _vol(B)
    hid1 = set()
    for seed in range(30):
        m = hide(B, "view", gen=_gen(seed), exact=True)
        assert bool((~m.tokens[tv == 0]).any()) and bool((~m.tokens[tv == 1]).any())
        h = _hidden(B, m)
        planes = [g for g in range(len(GIDS)) if h[g].any()]
        g = _gen(seed)
        perms = [torch.nonzero(vol == v)[:, 0][torch.randperm(3, generator=g)] for v in (0, 1)]
        assert planes[0] == next(int(p) for p in perms[0] if int(p) != 0)
        assert planes[1] == int(perms[1][0])
        hid1.add(planes[1])
    assert len(hid1) == 3


def test_a_step_with_nothing_visible_has_no_objective_and_reaches_every_parameter():
    """Not drawn by :func:`hide` (a volume keeps a token), but a bool mask can hide everything: the
    loss is 0 and every parameter gets a gradient (zero), as DDP's reduction requires."""
    m = _model(existence=True).train()
    B = _event(0)
    for tokens in (torch.ones(B["n_cells"], dtype=torch.bool), torch.zeros(B["n_cells"], dtype=torch.bool)):
        m.zero_grad(set_to_none=True)
        out = m(B, Mask(tokens))
        out["loss"].backward()
        assert float(out["loss"]) == 0.0
        assert all(p.grad is not None and not p.grad.any() for p in m.parameters())


def test_the_policy_draws_its_families_at_their_rates(monkeypatch):
    """``p_view`` view steps, ``p_slab`` slab steps, box steps otherwise; scales from 0..max_scale,
    shares from [ratio_lo, ratio_hi]; a seeded draw repeats."""
    import helix.model.mask as M
    B = _event(0)
    calls = []
    real = M.hide
    monkeypatch.setattr(M, "hide", lambda B, family, ratio=0.75, scale=0, gen=None: calls.append((family, ratio, scale)))
    g = _gen(0)
    for _ in range(1000):
        draw_mask(B, p_view=0.2, p_slab=0.3, max_scale=2, ratio_lo=0.5, ratio_hi=0.95, gen=g)
    fam = [c[0] for c in calls]
    assert abs(fam.count("view") - 200) < 50 and abs(fam.count("slab") - 300) < 60 and fam.count("box") > 420
    rs = [c[1] for c in calls if c[0] != "view"]
    assert 0.5 <= min(rs) < 0.55 and 0.9 < max(rs) <= 0.95
    assert {c[2] for c in calls if c[0] != "view"} == {0, 1, 2}
    monkeypatch.setattr(M, "hide", real)
    a = draw_mask(B, p_view=0.2, p_slab=0.3, max_scale=2, ratio_lo=0.5, ratio_hi=0.95, gen=_gen(5))
    b = draw_mask(B, p_view=0.2, p_slab=0.3, max_scale=2, ratio_lo=0.5, ratio_hi=0.95, gen=_gen(5))
    assert torch.equal(a.tokens, b.tokens) and all(torch.equal(x, y) for x, y in zip(a.empty, b.empty))


@pytest.mark.parametrize("family", ["box", "slab", "view"])
def test_a_step_queries_about_as_many_empty_positions_as_it_hides_tokens(family):
    """The empty hidden positions are sampled at ``min(1, hidden tokens / hidden empty)``, each
    weighted 1 / rate: about as many existence queries at empty positions as at tokens. ``exact``
    queries all of them at weight 1."""
    B = _event(0, (0.1, 0.4), n=400)
    full = hide(B, family, 0.7, 0, _gen(1), exact=True)
    samp = hide(B, family, 0.7, 0, _gen(1))
    nt, ne = int(full.tokens.sum()), full.empty[0].numel()
    assert torch.equal(full.tokens, samp.tokens) and full.w_empty == 1.0
    assert ne > nt                                           # mostly empty detector
    assert samp.w_empty == pytest.approx(ne / nt)
    assert abs(samp.empty[0].numel() - nt) < 5 * nt ** 0.5


# ---- existence queries -------------------------------------------------------------------------

def test_an_empty_positions_query_is_placed_by_the_tokenizers_formula():
    """Read through the grid tables at the positions that DO hold tokens, the existence queries'
    coordinates are those tokens' own, bit for bit: time, wire, wire feature and plane."""
    B = _event(0, (0.0, 1.0))
    row, wb, tb = _token_index(B)
    assert (wb < B["grid_nwb"][row]).all() and (tb < B["grid_t"].shape[1]).all()
    q = FMModel.empty_queries(B, (row, wb, tb))
    for k in ("t_phys", "wire_pos", "wirefeat", "plane_id"):
        assert torch.equal(q[k], B[k]), k


def test_existence_queries_do_not_change_the_hidden_tokens_features():
    """The decoder's queries attend the visible tokens only, never each other: adding the empty
    positions' queries leaves every hidden token's feature where it was."""
    B = _event(0)
    m = _model(existence=True).eval()
    sm = hide(B, "slab", 0.7, 1, _gen(0), exact=True)
    with torch.no_grad():
        a, ra = m.forward_feat(B, sm.tokens, masked_only=True)
        b, rb = m.forward_feat(B, sm.tokens, masked_only=True, empty=m.empty_queries(B, sm.empty))
    assert torch.equal(ra, rb) and b.shape[0] == a.shape[0] + sm.empty[0].numel()
    torch.testing.assert_close(b[:a.shape[0]], a, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("family", ["box", "slab", "view"])
def test_the_sampled_existence_term_is_unbiased(family):
    """Under the same draw a sampled mask hides the same region as the exact one and queries a
    subset of its empty positions, each weighted 1 / rate: over draws, the sampled term's mean is
    the exact term's."""
    B = _event(0)
    m = _model(existence=True).eval()
    ratio = []
    with torch.no_grad():
        for seed in range(150):
            full, samp = hide(B, family, 0.6, 0, _gen(seed), exact=True), hide(B, family, 0.6, 0, _gen(seed))
            assert torch.equal(full.tokens, samp.tokens)
            f = {tuple(x) for x in torch.stack(full.empty, 1).tolist()}
            assert {tuple(x) for x in torch.stack(samp.empty, 1).tolist()} <= f
            ex = lambda sm: float(m(B, mask=sm)["exist"])
            ratio.append(ex(samp) / ex(full))
    ratio = np.asarray(ratio)
    se = ratio.std() / np.sqrt(len(ratio))
    assert abs(ratio.mean() - 1) < max(4 * se, 1e-3) and abs(ratio.mean() - 1) < 0.04


def test_the_loss_is_existence_plus_content_per_occupied_hidden_slot():
    """``loss = exist + occ + val`` in one unit (per occupied hidden slot), ``exist`` being the BCE
    of the existence head over the hidden tokens (target 1) and empty positions (0)."""
    import torch.nn.functional as F
    B = _event(0)
    m = _model(existence=True).eval()
    sm = hide(B, "box", 0.7, 0, _gen(2), exact=True)
    with torch.no_grad():
        out = m(B, mask=sm)
        feat, rows = m.forward_feat(B, sm.tokens, masked_only=True, empty=m.empty_queries(B, sm.empty))
        lg = m.exist_head(feat)[:, 0] * m.readout_mult
        y = torch.cat([torch.ones(rows.numel()), torch.zeros(sm.empty[0].numel())])
        ex = F.binary_cross_entropy_with_logits(lg, y, reduction="sum")
        n = (B["occ"][rows].bool() & B["valid"][rows]).sum()
    assert float(out["exist"]) == pytest.approx(float(ex / n), rel=1e-5)
    assert float(out["loss"]) == pytest.approx(float(out["exist"] + out["occ"] + out["val"]), rel=1e-5)


def test_the_existence_head_is_an_architecture_choice():
    """``existence=True`` adds the head last, so every other parameter is the model without it; its
    weight is a muP readout and every step trains it. A model without it, or a mask drawn among
    the tokens (a bool tensor), scores the content only."""
    B = _event(0)
    m = _model(existence=True)
    plain = _model()
    assert not hasattr(plain, "exist_head") and m._mup_categories()["exist_head.weight"] == "output"
    sd = m.state_dict()
    assert all(torch.equal(v, sd[k]) for k, v in plain.state_dict().items())
    assert set(sd) - set(plain.state_dict()) == {"exist_head.weight", "exist_head.bias"}
    m(B, mask=m.make_mask(B, gen=_gen(0)))["loss"].backward()
    assert m.exist_head.weight.grad.abs().sum() > 0
    sm = hide(B, "box", 0.7, 0, _gen(0))
    assert "exist" not in plain(B, mask=sm) and "exist" not in m(B, mask=sm.tokens)


# ---- content: the same hidden tokens give the parent commit's loss -----------------------------

#: ``occ + val`` of ``model(batch, mask)`` for test_model's SMALL model (``torch.manual_seed(0)``) on
#: ``_fm_batch.make_batch(n_cells=400)`` under the masks ``torch.rand(400, generator=seed s) <
#: 0.3 + 0.08 s``, computed by the parent commit's code (consolidate d106524), where the mask was the
#: ``tok_mask`` bool tensor.
PARENT_LOSS = [6.469512939453125, 6.781442642211914, 6.361292362213135, 6.694714069366455,
               6.81312370300293, 6.712913513183594, 6.642094612121582, 6.560349941253662]


def test_given_the_same_hidden_tokens_the_content_loss_is_the_parent_commits():
    from _fm_batch import make_batch
    from test_model import SMALL, binned
    B = make_batch(n_cells=400, n_slot=SMALL["n_slot"])
    for existence in (False, True):
        torch.manual_seed(0)
        model = binned(build_fm(dict(SMALL, existence=existence)))
        got = []
        for s in range(8):
            mk = torch.rand(400, generator=torch.Generator().manual_seed(s)) < 0.3 + 0.08 * s
            out = model(B, mask=Mask(mk))
            got.append(float(out["occ"] + out["val"]))
        assert got == pytest.approx(PARENT_LOSS, rel=1e-6, abs=0)   # bit for bit at 4 threads; any thread count
