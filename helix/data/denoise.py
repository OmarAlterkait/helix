"""The denoiser's labels: query cells of one event and their truth, as a transform.

``DenoiseBlocks`` runs on a ``("coeff", "cells")`` sample after ``CoeffTokenize`` and before
``CoeffCollect``: from the event's tokens (part ``coeff``) and its cells truth
(:mod:`helix.data.cells`) it draws the query cells FROM THE INPUT ALONE and adds, beside the
tokens, what :class:`helix.model.denoise.DenoiseModel` consumes::

    q_key      (n,) int64      the cells (sorted keys on the truth's grid)
    q_y        (n,) float32    ``log1p(q / Q0)``, the cell's full charge
    q_present  (n,) float32    1 where the charge is above ``support_min_q``
    q_block    (n,) bool       drawn from the input (True), or one of the extra charged cells
    q_grid     (2,) int64      the truth's grid;  q_bl  the band lengths

The model joins the cells to the tokens on its own device. The cells are the truth's own (its
``grid``, carried by the cells record), and the blocks are in wires and ticks, so they are the same
blocks at any grid. ``seed=None`` draws afresh at every access (training); an int fixes each
event's draw by its name (validation).

numpy only (no pimm-data): ``helix.integrations.pimm`` registers it by name, as it does
``CoeffTokenize``.
"""
from __future__ import annotations

import numpy as np

from helix.data.cells import Q0, Grid, grid_of, unkey


class DenoiseBlocks:
    """The denoiser's labels on cells drawn from the INPUT alone: every covered cell of
    ``n_blocks`` random blocks (``block`` = wires, ticks) of the event's token footprints.

    The truth never decides which cells are asked, so each row is a draw from p(truth | input) and
    the presence head is calibrated on natural cells by construction. (Drawing charged cells, cells
    near charge and charge-free windows -- the sampler this replaced -- trains presence at that
    mix's rate, ~2.1 in log-odds above the natural one at 1 x 4: the haze.)
    Blocks are uniform over those any token's footprint touches, so cells are too; each block's
    cells share their token neighbourhoods, which the head's grouped path exploits.

    Adds the keys of the module docstring.

    ``n_charged`` > 0 adds that many of the event's charged cells, drawn uniformly, for the CHARGE
    term alone (``q_block`` False: the model keeps them out of the presence term). Which charged
    cells are asked does not depend on their charge, so charge given presence stays unbiased; a
    block's charged cells are a few tracks, these are the whole event's."""

    scope = "sample"

    def __init__(self, part="coeff", *, n_blocks=2000, block=(16, 128), n_charged=0, support_min_q=25.0, seed=None):
        self.part, self.n_blocks, self.block = part, int(n_blocks), (int(block[0]), int(block[1]))
        self.n_charged = int(n_charged)
        # A cell counts as 'charged' (the presence label, cat's bin 0) above this charge (e-): the
        # cells-3 truth's own 25 e- cut (d1m), the evaluation's PRESENCE_Q. The charge target is
        # the cell's full charge.
        self.support_min_q, self.seed = float(support_min_q), seed

    def __call__(self, data):
        from helix.model.tokenize import _name_hash
        tok = data[self.part]
        meta = tok.get("_meta") or {}
        if "cfg" not in meta or "cell_key" not in tok:
            raise KeyError(f"DenoiseBlocks: part {self.part!r} is not tokenized -- it runs after CoeffTokenize")
        if "cells" not in data:
            raise KeyError("DenoiseBlocks: no 'cells' in the sample -- the dataset needs modalities=('coeff', 'cells')")
        cells, grid = data["cells"], grid_of(data["cells"])
        rng = np.random.default_rng(None if self.seed is None else [int(self.seed), _name_hash(str(data.get("name", "")))])
        bl = np.asarray(meta["band_lengths"], np.int64)
        ck = np.asarray(tok["cell_key"], np.int64)
        keys = self.cells(ck, bl, meta["cfg"], grid, rng)
        tkeys = np.asarray(cells["key"], np.int64)
        block = np.ones(len(keys), bool)
        if self.n_charged > 0:
            from helix.model.cells_join import covering_tokens
            sig = tkeys[np.asarray(cells["q"]) > self.support_min_q]
            sig = rng.choice(sig, min(self.n_charged, len(sig)), replace=False)
            sig = np.setdiff1d(sig, keys)
            sig = sig[(covering_tokens(sig, ck, bl, meta["cfg"], grid) >= 0).any(1)]
            block = np.concatenate([block, np.zeros(len(sig), bool)])
            keys = np.concatenate([keys, sig])
            o = np.argsort(keys)
            keys, block = keys[o], block[o]
        q = np.zeros(len(keys))
        if len(tkeys) and len(keys):
            pos = np.clip(np.searchsorted(tkeys, keys), 0, len(tkeys) - 1)
            hit = tkeys[pos] == keys
            q[hit] = np.asarray(cells["q"], np.float64)[pos[hit]]
        y = np.log1p(q / Q0).astype(np.float32)
        tok.update(q_key=keys, q_y=y, q_present=(y > np.log1p(self.support_min_q / Q0)).astype(np.float32),
                   q_block=block, q_grid=np.array(grid, np.int64), q_bl=bl)
        return data

    def cells(self, cell_key, bl, cfg, grid, rng):
        """The covered cells (sorted keys) of the drawn blocks: exactly the event's natural covered
        cells (:func:`helix.eval.denoise.footprint_cells`) that lie in them."""
        from helix.eval.denoise import footprint_cells
        from helix.model.tokenize import tick_of_tau, unpack_cell_key
        nw, nt = grid.cells(*self.block)
        g, b, wb, tb = unpack_cell_key(cell_key)
        lo = tick_of_tau(tb * cfg.pt - 0.5, g, b, cfg)
        # footprint_cells' own span (it starts one cell early and ends up to two cells late), so a
        # block reached only by a span's margin is still one its tokens can be found by
        f0 = np.floor(lo / grid.ft).astype(np.int64) - 1
        n = np.ceil(cfg.pt * (1 << np.asarray(cfg.lev))[b] / grid.ft).astype(np.int64) + 3
        OFF = 4096 // nt + 1                                              # tick cells may be < 0
        b0, b1 = f0 // nt + OFF, (f0 + n - 1) // nt + OFF
        bw = (wb * cfg.pw // grid.fw) // nw
        bw1 = ((wb * cfg.pw + cfg.pw - 1) // grid.fw) // nw
        if (bw != bw1).any():
            raise ValueError(f"DenoiseBlocks: a {self.block[0]}-wire block is not a whole number of {cfg.pw}-wire tokens")
        pack = lambda G, W, T: (G << 40) | (W << 20) | T                 # noqa: E731
        k = int((b1 - b0).max()) + 1 if len(b0) else 0
        T = b0[:, None] + np.arange(k)
        tok_blocks = np.where(T <= b1[:, None], pack(g[:, None], bw[:, None], T), -1)
        cand = np.unique(tok_blocks)
        cand = cand[cand >= 0]
        if not len(cand):
            return np.zeros(0, np.int64)
        pick = np.sort(rng.choice(cand, min(self.n_blocks, len(cand)), replace=False))
        keys = footprint_cells(cell_key, bl, cfg, grid, tokens=cell_key[np.isin(tok_blocks, pick).any(1)])
        G, W, C = unkey(keys)
        return keys[np.isin(pack(G, W // nw, C // nt + OFF), pick)]


def near_windows(keys, q, rng, grid, n=60, margin=None, pad=None):
    """Charge-free windows NEAR activity, as pixel origins ``[(g, w0, t0)]``.

    No charge cell within ``margin`` (wires, ticks; default :data:`helix.eval.events.MARGIN`) of
    the window, but at least one within ``pad`` (default :data:`helix.eval.events.PAD`, 16 wires /
    128 ticks) -- exactly the surroundings the floor's own noise windows must keep EMPTY.
    ``keys``/``q``: the event's cells (on ``grid``) and charge. Up to ``n`` windows, shared
    equally over the planes that carry charge.
    """
    from helix.eval.events import MARGIN, PAD, WT, WW
    grid = Grid(*grid)
    keys = np.asarray(keys, np.int64)[np.asarray(q) > 0]
    if not len(keys):
        return []
    G, CW, CT = unkey(keys)
    ww, wt = grid.cells(WW, WT)
    mw, mt = grid.cells(*(MARGIN if margin is None else margin))
    pw, pt = grid.cells(*(PAD if pad is None else pad))
    planes = np.unique(G)
    per = -(-n // len(planes))
    out = []
    for g in planes.tolist():
        m = G == g
        o = max(pw, pt) + max(mw, mt) + 1                         # grid offset: origins may sit left of 0
        occ = np.zeros((int(CW[m].max()) + ww + 2 * o + 1, int(CT[m].max()) + wt + 2 * o + 1), np.int32)
        occ[CW[m] + o, CT[m] + o] = 1
        S = np.pad(occ.cumsum(0).cumsum(1), ((1, 0), (1, 0)))

        def box(i0, i1, j0, j1):                                  # charge cells in [i0,i1) x [j0,j1), grid coords
            i0, i1 = np.clip(i0, 0, occ.shape[0]), np.clip(i1, 0, occ.shape[0])
            j0, j1 = np.clip(j0, 0, occ.shape[1]), np.clip(j1, 0, occ.shape[1])
            return S[i1, j1] - S[i0, j1] - S[i1, j0] + S[i0, j0]

        I, J = np.meshgrid(np.arange(o, occ.shape[0] - ww), np.arange(o, occ.shape[1] - wt), indexing="ij")
        I, J = I.ravel(), J.ravel()
        empty = box(I - mw, I + ww + mw, J - mt, J + wt + mt) == 0
        near = box(I - pw, I + ww + pw, J - pt, J + wt + pt) > 0
        cand = np.nonzero(empty & near)[0]
        for c in rng.permutation(cand)[:per].tolist():
            out.append((int(g), int(I[c] - o) * grid.fw, int(J[c] - o) * grid.ft))
    return out[:n] if len(out) > n else out
