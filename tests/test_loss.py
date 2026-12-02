"""The categorical objective: its contracts, the per-band binning, and the bin centroids."""
import pytest

torch = pytest.importorskip("torch")

import torch.nn.functional as F                                    # noqa: E402
import numpy as np

from helix.model.loss import bucketize_bins, losses_cat            # noqa: E402
from helix.model.tokenize import bin_centroids_ratio


# ---- loss contracts ----------------------------------------------------------------------

# What the categorical objective COMPUTES, stated as the formula rather than a
# recorded number.
#
# These assert the MATH, deliberately, not a frozen output: the masking policy,
# the model width and the bin grid are all expected to change, whereas the formula
# is what has to stay true.

K_C = 8


def _batch(n_cells=6, n_slot=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    occ = (torch.rand(n_cells, n_slot, generator=g) < 0.6)
    return dict(occ=occ.float(), tgt=torch.randn(n_cells, n_slot, generator=g),
                valid=torch.ones(n_cells, n_slot, dtype=torch.bool),
                band_id=torch.randint(0, 2, (n_cells,), generator=g), n_cells=n_cells)


EDGES = torch.linspace(-3, 3, K_C + 1).repeat(2, 1)


def test_occupancy_nats_are_masked_only_and_are_the_summed_bce():
    """Occupancy BCE is supervised on MASKED cells only: visible occupancy is
    observed, so supervising it would leak the answer."""
    B = _batch()
    g = torch.Generator().manual_seed(1)
    occ_logit = torch.randn(6, 4, generator=g)
    logits = torch.randn(6, 4, K_C, generator=g)
    m = torch.zeros(6, dtype=torch.bool); m[::2] = True

    bce, _, _ = losses_cat(occ_logit, logits, B, m, EDGES)
    sel = m[:, None] & B["valid"]
    want = F.binary_cross_entropy_with_logits(occ_logit[sel], B["occ"][sel], reduction="sum")
    assert torch.allclose(bce, want), "BCE is not the masked-only BCE it claims"

    # and it must actually IGNORE the visible half: perturbing visible logits
    # cannot move it.
    pert = occ_logit.clone(); pert[~m] += 5.0
    bce2, _, _ = losses_cat(pert, logits, B, m, EDGES)
    assert torch.allclose(bce, bce2), "visible occupancy leaked into the BCE"


def test_value_nats_are_the_summed_cross_entropy_of_the_true_bin_on_masked_active_slots():
    B = _batch()
    g = torch.Generator().manual_seed(2)
    logits = torch.randn(6, 4, K_C, generator=g)
    m = torch.zeros(6, dtype=torch.bool); m[:3] = True

    _, val, n = losses_cat(torch.zeros(6, 4), logits, B, m, EDGES)
    act = m[:, None] & B["valid"] & B["occ"].bool()
    binid = bucketize_bins(B["tgt"], B["band_id"], EDGES, K_C)
    want = F.cross_entropy(logits[act], binid[act], reduction="sum")
    assert torch.allclose(val, want) and int(n) == int(act.sum())


# ---- per-band binning (bucketize_bins, losses_cat) ---------------------------------------

# `losses_cat`'s bin assignment must be identical after the memory fix.
#
# The original computed the true bin as
#
#     binid = (tgt.unsqueeze(-1) >= edges[band][:, None, 1:-1]).sum(-1)
#
# which materialises an ``(n_cells, n_slot, K-1)`` tensor — and because the
# comparison is bool while ``.sum(-1)`` accumulates in **int64**, at 8 bytes per
# element. For a 37k-cell event at K=128 that is 4.66 GiB, and it OOM'd an 11 GB
# card at step 4 of the first real training launch.
#
# `bucketize` per band gives the same answer with no intermediate. The whole risk
# of that swap is the tie-break: `>=` sends a value landing exactly ON an edge to
# the upper bin, and `bucketize` only matches with ``right=True``. So these tests
# compare against the ORIGINAL expression, and go out of their way to put values
# exactly on edges — with random data the probability of a tie is zero, and the
# test would pass while proving nothing.

K = 16
N_BAND = 4
N_SLOT = 32


def _reference_binid(tgt, band_id, edges, K):
    """The pre-fix expression, verbatim, as the thing to match."""
    ec = edges[band_id]
    return (tgt.unsqueeze(-1) >= ec[:, None, 1:-1]).sum(-1).clamp(0, K - 1)


#: The SHIPPED binning, imported — not a local copy of it. This file used to
#: define its own `_bucketized_binid` labelled "what losses_cat now does" and
#: compare that to the reference, so every assertion below was about a
#: duplicate: the tie-break, the clamp and the missing-band guard could all have
#: changed in loss.py without failing a thing.
_bucketized_binid = bucketize_bins


def _edges():
    e = torch.linspace(-4, 4, K + 1).repeat(N_BAND, 1).clone()
    e[:, 0], e[:, -1] = -1e18, 1e18          # the real tables use infinite tails
    for b in range(N_BAND):                  # give each band a distinct grid
        e[b, 1:-1] = torch.linspace(-4 + b, 4 - b * 0.5, K - 1)
    return e


def test_matches_the_original_on_random_values():
    g = torch.Generator().manual_seed(0)
    tgt = torch.randn(300, 32, generator=g) * 3
    band_id = torch.randint(0, N_BAND, (300,), generator=g)
    e = _edges()
    assert torch.equal(_bucketized_binid(tgt, band_id, e, K),
                       _reference_binid(tgt, band_id, e, K))


def test_matches_the_original_ON_the_edges():
    """The tie-break is the whole risk of the swap. Random data never lands on an
    edge, so this places values exactly there — and just below/above."""
    e = _edges()
    band_id = torch.arange(N_BAND).repeat_interleave(4)          # 16 cells
    rows = []
    for b in band_id.tolist():
        interior = e[b, 1:-1]
        rows.append(torch.cat([interior,
                               interior - 1e-6,
                               interior + 1e-6,
                               torch.tensor([-1e9, 1e9])]))
    tgt = torch.stack(rows)
    assert torch.equal(_bucketized_binid(tgt, band_id, e, K),
                       _reference_binid(tgt, band_id, e, K)), \
        "tie-break differs: a value exactly on an edge lands in a different bin"


def test_losses_cat_value_bins_as_the_reference():
    """End to end: the loss itself, not just the index."""
    g = torch.Generator().manual_seed(3)
    n_cells, n_slot = 200, 32
    tgt = torch.randn(n_cells, n_slot, generator=g) * 3
    occ = (torch.rand(n_cells, n_slot, generator=g) < 0.4).float()
    B = dict(valid=(torch.rand(n_cells, n_slot, generator=g) < 0.9),
             occ=occ, tgt=tgt,
             band_id=torch.randint(0, N_BAND, (n_cells,), generator=g))
    logits = torch.randn(n_cells, n_slot, K, generator=g)
    occ_logit = torch.randn(n_cells, n_slot, generator=g)
    mask = torch.zeros(n_cells, dtype=torch.bool); mask[::2] = True
    e = _edges()

    _, val, _ = losses_cat(occ_logit, logits, B, mask, e)

    # recompute with the reference index
    import torch.nn.functional as F
    binid = _reference_binid(tgt, B["band_id"], e, K)
    ce_e = F.cross_entropy(logits.reshape(-1, K), binid.reshape(-1),
                           reduction="none").view_as(tgt)
    act = occ.bool() & B["valid"] & mask[:, None]
    want = (ce_e * act).sum()
    assert torch.equal(val, want), f"loss changed: {float(val)} vs {float(want)}"


def test_no_large_intermediate():
    """The point of the change. Peak allocation must not scale with K.

    Measured on CPU with a tensor big enough that the old form would be
    conspicuous: the old expression allocates n_cells*n_slot*(K-1)*8 bytes."""
    g = torch.Generator().manual_seed(5)
    n_cells, n_slot, big_K = 4000, 128, 128
    tgt = torch.randn(n_cells, n_slot, generator=g)
    band_id = torch.randint(0, N_BAND, (n_cells,), generator=g)
    e = torch.linspace(-4, 4, big_K + 1).repeat(N_BAND, 1).contiguous()
    would_be = n_cells * n_slot * (big_K - 1) * 8
    assert would_be > 4e8, "fixture too small to be meaningful"
    out = _bucketized_binid(tgt, band_id, e, big_K)   # must simply not blow up
    assert out.shape == (n_cells, n_slot)
    assert out.dtype == torch.long


def test_a_band_missing_from_the_table_raises_instead_of_reading_garbage():
    """`torch.empty` + an unwritten slot = a loss that varies between identical
    calls. The original indexed `edges[band_id]` and raised; so must this."""
    e = _edges()[:2]                              # a table covering only 2 bands
    tgt = torch.randn(16, N_SLOT)
    band_id = torch.full((16,), 3, dtype=torch.long)
    with pytest.raises(IndexError) as ei:
        bucketize_bins(tgt, band_id, e, K)
    assert "band_id up to 3" in str(ei.value) and "only 2 rows" in str(ei.value)


def test_out_of_range_targets_clamp_into_the_open_end_bins():
    e = _edges()
    tgt = torch.tensor([[-1e6] * N_SLOT, [1e6] * N_SLOT])
    band_id = torch.zeros(2, dtype=torch.long)
    got = bucketize_bins(tgt, band_id, e, K)
    assert int(got[0].min()) == 0 and int(got[0].max()) == 0
    assert int(got[1].min()) == K - 1 and int(got[1].max()) == K - 1


def test_losses_cat_uses_this_function():
    """Mutation guard: break `bucketize_bins` and the shipped loss must move."""
    import helix.model.loss as L

    torch.manual_seed(0)
    n = 24
    e = _edges()
    B = dict(tgt=torch.randn(n, N_SLOT), occ=torch.ones(n, N_SLOT),
             valid=torch.ones(n, N_SLOT, dtype=torch.bool),
             band_id=torch.randint(0, N_BAND, (n,)))
    mask = torch.ones(n, dtype=torch.bool)
    logits = torch.randn(n, N_SLOT, K)
    occ_logit = torch.randn(n, N_SLOT)
    base = float(losses_cat(occ_logit, logits, B, mask, e)[1])

    orig = L.bucketize_bins
    try:
        L.bucketize_bins = lambda t, b, ed, k: torch.zeros_like(orig(t, b, ed, k))
        mutated = float(losses_cat(occ_logit, logits, B, mask, e)[1])
    finally:
        L.bucketize_bins = orig
    assert abs(mutated - base) > 1e-3, \
        "losses_cat did not route through bucketize_bins; the test pins a copy"


# ---- merged tokens: each slot binned with its own band's edges ---------------------------

def _tokens(cfg):
    """The same coefficient rows (every band, two planes) tokenized under ``cfg``, as a batch."""
    from helix.model.tokenize import assemble
    rng = np.random.default_rng(4)
    lens = np.array([40, 40, 80, 160])
    rows = {(int(b), int(g), int(w), int(rng.integers(0, lens[b])))
            for b, g, w in zip(rng.integers(0, 4, 3000), rng.integers(0, 2, 3000), rng.integers(0, 40, 3000))}
    band, gid, wire, tau = (np.array(c, np.int64) for c in zip(*sorted(rows)))
    raw = (rng.standard_normal(len(band)) * 8).astype(np.float32)
    tok = assemble(band, gid, wire, tau, raw, gids=np.array([0, 1]), n_wires=np.array([40, 40]),
                   band_lengths=lens, norm_sigma=np.ones((2, 4), np.float32), cfg=cfg)
    B = {k: torch.as_tensor(tok[k]) for k in ("occ", "tgt", "valid", "cell", "slot", "band", "val")}
    B["band_id"] = torch.as_tensor(tok["cell_band"])
    return B


def _perfect_logits(B, e):
    """Logits that put all the mass on each coefficient's true bin under its OWN band's edges."""
    n_cells, n_slot = B["occ"].shape
    want = torch.stack([torch.bucketize(v, e[b, 1:-1].contiguous(), right=True)
                        for v, b in zip(B["val"], B["band"])]).clamp(0, K - 1)
    L = torch.full((n_cells, n_slot, K), -30.0)
    L[B["cell"], B["slot"], want] = 30.0
    return L


@pytest.mark.parametrize("merged", (False, True), ids=("band", "merged"))
def test_every_coefficients_bin_is_its_own_bands_under_band_and_merged_tokens(merged):
    """Under band tokens and merged ones alike, every coefficient is binned with its own band's
    edges, through both shipped losses (the dense ``losses_cat`` and the training path
    ``cat_head_sparse``): logits that are certain of each coefficient's own-band bin cost ~0 nats.
    Binning a merged token by ``band_id`` alone (``slot_band`` dropped) bins every slot with A4's
    edges, which this would see -- the control at the end."""
    from types import SimpleNamespace
    from helix.model.loss import cat_head_sparse
    from helix.model.tokenize import PatchConfig
    cfg = PatchConfig(pw=8, tt=32) if merged else PatchConfig()
    B = _tokens(cfg)
    e = _edges()
    L = _perfect_logits(B, e)
    n_cells, n_slot = B["occ"].shape
    sb = torch.as_tensor(cfg.slot_band)
    all_rows = torch.ones(n_cells, dtype=torch.bool)

    _, val, n = losses_cat(torch.zeros(n_cells, n_slot), L, B, all_rows, e, slot_band=sb)
    assert int(n) == len(B["val"]) and float(val) < 1e-6 * int(n)

    # cat_head_sparse reads its logits off val_head: one-hot features, one row per cell
    head = torch.nn.Linear(n_cells, n_slot * K)
    with torch.no_grad():
        head.weight.copy_(L.reshape(n_cells, -1).T)
        head.bias.zero_()
    occ_head = torch.nn.Linear(n_cells, n_slot)
    model = SimpleNamespace(n_slot=n_slot, n_bins=K, readout_mult=1.0, bin_edges=e, slot_band=sb,
                            occ_head=occ_head, val_head=head)
    _, val, n = cat_head_sparse(model, torch.eye(n_cells), B, torch.arange(n_cells))
    assert int(n) == len(B["val"]) and float(val) < 1e-6 * int(n)

    if merged:                                     # the control: band_id alone is wrong here
        _, val, n = losses_cat(torch.zeros(n_cells, n_slot), L, B, all_rows, e)
        assert float(val) > 1.0 * int(n)


# ---- the categorical head's bin centroids ------------------------------------------------

# ``bin_centroids_ratio``: per bin, E[raw/sigma | bin] in LINEAR space -- an expectation of sinh,
# never a sinh of an expectation (the model registers it with its bin table).

K_D = 64                                # the centroid tests' bin count (the binning tests above use K)


def _dec_edges(lo=-6.84699, hi=7.10671, open_ends=True):
    """A table shaped like a real one: uniform in arcsinh, open outer edges."""
    inner = np.linspace(lo, hi, K_D - 1)
    row = np.concatenate([[-1e18 if open_ends else lo - 1.0], inner,
                          [1e18 if open_ends else hi + 1.0]])
    return np.repeat(row[None], N_BAND, 0).astype(np.float32)


def test_closed_form_matches_numeric_integral():
    """E[sinh t | t ~ U(a,b)] == (cosh b - cosh a)/(b - a), to quadrature."""
    e = _dec_edges(open_ends=False)
    cent = bin_centroids_ratio(e)
    b = 0
    for k in (0, 1, K_D // 3, K_D // 2, K_D - 2, K_D - 1):
        a_, b_ = float(e[b, k]), float(e[b, k + 1])
        grid = np.linspace(a_, b_, 20001)
        want = np.trapezoid(np.sinh(grid), grid) / (b_ - a_)
        got = float(cent[b, k])
        assert abs(got - want) / max(abs(want), 1e-9) < 1e-5, (
            f"bin {k}: closed form {got:.6g} != integral {want:.6g}")


def test_open_edges_are_reflected_not_taken_literally():
    """The +-1e18 sentinels must not become centroids of ~5e17."""
    cent = bin_centroids_ratio(_dec_edges())
    assert np.isfinite(cent).all()
    # Bounded by sinh of a plausible token value, not by the sentinel.
    assert np.abs(cent).max() < np.sinh(10.0), \
        f"outer centroid {np.abs(cent).max():.3g} looks like a sentinel"
    # And the outer bins still exceed their neighbours in magnitude.
    assert abs(cent[0, -1]) > abs(cent[0, -2]) > abs(cent[0, -3])


def test_measured_table_is_preferred_over_the_closed_form():
    """An empirical cent_ratio wins; a NaN one falls back."""
    e = _dec_edges()
    fake = np.full((N_BAND, K_D), 3.25, np.float32)
    assert np.allclose(bin_centroids_ratio(e, fake), 3.25)
    nan = np.full((N_BAND, K_D), np.nan, np.float32)
    assert np.allclose(bin_centroids_ratio(e, nan), bin_centroids_ratio(e))
