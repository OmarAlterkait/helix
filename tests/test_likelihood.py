"""The pretraining objective is a likelihood: helix.model.loss and the model's step.

What is pinned is what makes it one, not its value at some weights:

* NORMALISED: over every outcome of a token's slot grid (each slot empty or in one of K bins),
  exp(-nats) sums to 1. Two separately averaged terms fail this -- the test says so, so it cannot
  pass vacuously;
* ADDITIVE: the nats of two sets of rows add, and the step is the hidden tokens' summed nats per
  occupied hidden slot, recomputed slot by slot."""
import itertools
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import torch.nn.functional as F                                    # noqa: E402

from helix.model import build_fm                                   # noqa: E402
from helix.model.loss import cat_head_sparse, losses_cat            # noqa: E402
from helix.model.tokenize import CoeffTokenize, patch_config        # noqa: E402

NS, K, D = 3, 2, 8


class Head:
    """The two heads of an FM, random, on ``D`` features."""
    n_slot, n_bins, readout_mult = NS, K, 0.5

    def __init__(self, seed=0):
        torch.manual_seed(seed)
        self.occ_head = torch.nn.Linear(D, NS).double()
        self.val_head = torch.nn.Linear(D, NS * K).double()
        self.bin_edges = torch.tensor([[-1e18, 0.0, 1e18]]).double()
        self.slot_band = torch.zeros(NS, dtype=torch.long)       # band tokens (FMModel.slot_band)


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


# ------------------------------------------------------------------------------------ the step
CFG = patch_config(dict(pw=8, tt=32))
GEO = dict(gids=np.arange(3), n_wires=np.array([40, 33, 16]), band_lengths=np.array([17, 17, 34, 68, 136]))
SMALL = dict(n_slot=CFG.n_slot, slot_band=CFG.slot_band, n_band=4, n_plane=3, d=64, blocks=2, dec_blocks=1,
             heads=4, n_bins=8)


def _fm(**kw):
    torch.manual_seed(0)
    m = build_fm(dict(SMALL, **kw)).eval()
    return m.set_bins(torch.linspace(-4, 4, 9).repeat(4, 1))


def _event(seed=0):
    rng = np.random.default_rng(seed)
    n = 400
    b, g = rng.integers(0, 4, n), rng.integers(0, 3, n)
    w = (rng.random(n) * GEO["n_wires"][g]).astype(int)
    t = (rng.random(n) * GEO["band_lengths"][b]).astype(int)
    u = np.unique(np.stack([b, g, w, t], 1), axis=0)
    s = dict(name="ev", coeff=dict(band=u[:, 0], plane_gid=u[:, 1], wire=u[:, 2], tau=u[:, 3],
                                   value=rng.normal(size=len(u)) * 4, _meta=dict(norm_sigma=np.ones((3, 5)), **GEO)))
    out = CoeffTokenize(part="coeff", cfg=CFG, seed=0)(s)["coeff"]
    B = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items() if isinstance(v, np.ndarray)}
    B["n_cells"] = B["plane_id"].shape[0]
    return B


def test_the_step_is_the_hidden_tokens_nats_per_occupied_slot():
    """The loss is the sum, over the hidden tokens, of the slots' nats: recomputed slot by slot from
    the features the step decodes."""
    m, B = _fm(), _event()
    with torch.no_grad():
        mask = m.make_mask(B, gen=torch.Generator().manual_seed(3))
        got = m(B, tok_mask=mask)
        f, rows = m.forward_feat(B, mask, masked_only=True)
        valid, occ_t, tgt = B["valid"][rows], B["occ"][rows].bool(), B["tgt"][rows]
        band = B["band_id"][rows][:, None] + m.slot_band[None, :]           # each slot's own band
        lg = m.occ_head(f) * m.readout_mult
        lq = (m.val_head(f) * m.readout_mult).view(-1, 128, 8).log_softmax(-1)
        k = (tgt[..., None] >= m.bin_edges[band][..., 1:-1]).sum(-1)
        lp = torch.where(occ_t, F.logsigmoid(lg) + lq.gather(-1, k[..., None])[..., 0], F.logsigmoid(-lg))
        want = -(lp * valid).sum() / (occ_t & valid).sum()
    assert float(got["loss"]) == pytest.approx(float(want), rel=1e-5)
    assert float(got["loss"]) == pytest.approx(float(got["occ"] + got["val"]), rel=1e-6)
