"""The denoiser's labels: query cells of one event and their truth, as a transform.

``DenoiseRows`` runs on a ``("coeff", "cells")`` sample after ``CoeffTokenize`` and before
``CoeffCollect``: from the event's tokens (part ``coeff``) and its cells truth
(:mod:`helix.data.cells`) it draws the query cells and adds, beside the tokens, what
:class:`helix.model.denoise.DenoiseModel` consumes::

    q_idx      (n, n_bands) int64       per band, the token covering the cell, -1 if none
    q_aux      (n, 13 n_bands) float32  the cell's offsets inside those tokens
                                        (:func:`helix.model.cells_join.cell_inputs`)
    q_nbr      (n, n_bands, 9) int64    the 3 x 3 token neighbourhood per band
                                        (:func:`helix.model.cells_join.cell_neighbors`)
    q_y        (n,) float32             ``log1p(q / Q0)``, the cell's full charge
    q_present  (n,) float32             1 where the charge is above ``support_min_q``

Query cells follow the evaluation's row recipe, plus what the floor's windows score:

* every charged cell (``q > support_min_q``), up to ``sig_cap``;
* as many cells within +-16 wires / +-128 ticks of them (:data:`helix.eval.events.PAD`) under a
  kept coefficient, and as many random cells under kept coefficients (the noise-only cells a
  model must keep at zero);
* ``cov_per_sig`` per charged cell anywhere inside a kept coefficient's token -- the
  coefficient-free cells the floor's noise windows are mostly made of;
* every cell of ``win_per_event`` charge-free windows (the floor's noise windows);
* ``near_any_per_sig`` per charged cell within the same box of charge, coefficient or not, and every
  cell of ``win_near_per_event`` charge-free windows NEAR activity
  (:func:`near_windows`): the surroundings of activity, where a regression
  left to extrapolate predicts a haze.

The cells are the truth's own (its ``grid``, carried by the cells record), and every box above
is in wires and ticks, so it is the same box at any grid; at the 2 x 16 truth the draws are
those of the recipe below, number for number. Cells no token covers are not queried: the model predicts zero there by construction, as the
evaluation does. ``seed=None`` draws afresh at every access (training); an int fixes each event's
draw by its name (validation). The defaults are the M6d / M6dc recipe (DENOISE, at git tag
archive-2026-11), except ``support_min_q``: 25 e-, the cells-3 truth's own cut.

numpy only (no pimm-data): ``helix.integrations.pimm`` registers it by name, as it does
``CoeffTokenize``.
"""
from __future__ import annotations

import numpy as np

from helix.data.cells import Q0, Grid, fkey, grid_of, unkey
from helix.model.cells_join import cell_inputs, cell_neighbors, coeff_cells

#: The keys this transform adds to the token part.
KEYS = ("q_idx", "q_aux", "q_nbr", "q_y", "q_present")


def kept_coefficients(tok, cfg):
    """``(band, plane_gid, wire, tau)`` of the coefficients in the tokens (``CoeffTokenize``'s
    output: per kept row its token ``cell`` and ``slot``), in the tokenizer's row order."""
    cell, slot = np.asarray(tok["cell"], np.int64), np.asarray(tok["slot"], np.int64)
    wire = np.asarray(tok["cell_wb"], np.int64)[cell] * cfg.pw + slot // cfg.pt
    tau = np.asarray(tok["cell_tb"], np.int64)[cell] * cfg.pt + slot % cfg.pt
    return (np.asarray(tok["band"], np.int64), np.asarray(tok["plane_id"], np.int64)[cell], wire, tau)


class DenoiseRows:
    """Query cells and their labels for one event (see the module docstring)."""

    scope = "sample"

    def __init__(self, part="coeff", *, sig_cap=20000, cov_per_sig=2.0, win_per_event=48,
                 near_any_per_sig=1.0, win_near_per_event=24, support_min_q=25.0, seed=None):
        self.part = part
        self.sig_cap = int(sig_cap)
        self.cov_per_sig, self.win_per_event = float(cov_per_sig), int(win_per_event)
        self.near_any_per_sig, self.win_near_per_event = float(near_any_per_sig), int(win_near_per_event)
        # A cell counts as 'charged' -- for sampling (charged cells, cells near them, the
        # charge-free windows) and for the presence label -- only above this charge (e-).
        # The complete truth gives sub-electron diffusion tails to most cells near activity;
        # with 0 they all become 'charged' (DENOISE at tag archive-2026-11, "Complete-truth label"). The
        # cells-3 q carries the simulation's own 25 e- cut (d1m), so the default is that cut: the
        # presence label is the evaluation's (helix.eval.denoise.PRESENCE_Q) and cat's bin 0
        # (helix.model.denoise). The regression target is unchanged: the cell's full charge.
        self.support_min_q = float(support_min_q)
        self.seed = seed

    def __call__(self, data):
        from helix.model.tokenize import _name_hash
        tok = data[self.part]
        meta = tok.get("_meta") or {}
        if "cfg" not in meta or "cell_key" not in tok:
            raise KeyError(f"DenoiseRows: part {self.part!r} is not tokenized -- it runs after CoeffTokenize")
        if "cells" not in data:
            raise KeyError("DenoiseRows: no 'cells' in the sample -- the dataset needs modalities=('coeff', 'cells')")
        cfg, bl = meta["cfg"], np.asarray(meta["band_lengths"])
        grid = grid_of(data["cells"])
        rng = np.random.default_rng(None if self.seed is None else [int(self.seed), _name_hash(str(data.get("name", "")))])
        rows, q = self.rows(kept_coefficients(tok, cfg), data["cells"], cfg, rng)
        idx, aux = cell_inputs(rows, tok["cell_key"], bl, cfg, grid)
        ok = (idx >= 0).any(1)                                  # uncovered cells are not queried
        y = np.log1p(q[ok] / Q0).astype(np.float32)
        tok.update(q_idx=idx[ok], q_aux=aux[ok], q_nbr=cell_neighbors(rows[ok], tok["cell_key"], bl, cfg, grid),
                   q_y=y, q_present=(y > np.log1p(self.support_min_q / Q0)).astype(np.float32))
        return data

    def rows(self, coeffs, cells, cfg, rng):
        """``(keys, q)``: the query cells (sorted, unique, on the truth's grid) and their truth
        charge (e-)."""
        from helix.eval.events import PAD
        from helix.model.tokenize import tick_of_tau
        band, gid, wire, tau = coeffs
        grid = grid_of(cells)
        rw, rt = grid.cells(*PAD)                                # "near": +-PAD, in cells
        tkeys, tq = np.asarray(cells["key"], np.int64), np.asarray(cells["q"], np.float64)
        ck = coeff_cells(band, gid, wire, tau, cfg, grid)        # cells under a kept coefficient
        sup = tq > self.support_min_q
        sig = tkeys[sup]
        if len(sig) > self.sig_cap:
            sig = rng.choice(sig, self.sig_cap, replace=False)
        parts = [sig]
        if len(sig):                                            # as many cells near them, under a coefficient
            n = len(sig)
            g, w, t = unkey(rng.choice(sig, n, replace=True))
            near = fkey(g, np.maximum(w + rng.integers(-rw, rw + 1, n), 0), np.maximum(t + rng.integers(-rt, rt + 1, n), 0))
            parts.append(near[np.isin(near, ck)])
        if len(ck):                                             # as many random cells under a coefficient
            parts.append(rng.choice(ck, min(len(sig) + 1, len(ck)), replace=False))
        if self.cov_per_sig > 0 and len(band):
            # Cells anywhere inside a token's footprint, not only under a kept coefficient: a
            # noise token covers up to 16 wires x 128 ticks, most of it coefficient-free, and
            # the floor's noise windows score the MAX over such cells. Pick kept coefficients,
            # then a uniform point in their token.
            n = int(len(sig) * self.cov_per_sig) + 1
            j = rng.integers(0, len(band), n)
            b, g = band[j], gid[j]
            w = (wire[j] // cfg.pw) * cfg.pw + rng.integers(0, cfg.pw, n)
            ta = (tau[j] // cfg.pt) * cfg.pt + rng.integers(0, cfg.pt, n)
            tick = tick_of_tau(ta, g, b, cfg) + rng.random(n) * (1 << np.asarray(cfg.lev))[b]
            parts.append(fkey(g, np.maximum(w, 0) // grid.fw, np.floor(np.maximum(tick, 0) / grid.ft).astype(np.int64)))
        if self.win_per_event > 0 and len(ck):
            parts.append(self._noise_windows(ck, tkeys[sup], rng, grid))
        if len(sig) and self.near_any_per_sig > 0:
            n = int(len(sig) * self.near_any_per_sig)
            g, w, t = unkey(rng.choice(sig, n, replace=True))
            parts.append(fkey(g, np.maximum(w + rng.integers(-rw, rw + 1, n), 0), np.maximum(t + rng.integers(-rt, rt + 1, n), 0)))
        if self.win_near_per_event > 0:
            from helix.eval.events import window_cells
            for g, w0, t0 in near_windows(tkeys, np.where(sup, tq, 0.0), rng, grid, n=self.win_near_per_event):
                parts.append(window_cells(g, w0, t0, grid))
        keys = np.unique(np.concatenate(parts).astype(np.int64))
        q = np.zeros(len(keys))
        if len(tkeys):
            pos = np.clip(np.searchsorted(tkeys, keys), 0, len(tkeys) - 1)
            hit = tkeys[pos] == keys
            q[hit] = tq[pos[hit]]
        return keys, q

    def _noise_windows(self, ck, charged, rng, grid):
        """Every cell of up to ``win_per_event`` charge-free windows (WW x WT), each centred on a
        kept coefficient with no charged cell within the padding the evaluation's noise windows
        keep empty (:data:`helix.eval.events.PAD`). The floor scores the MAX over such a window."""
        from helix.eval.events import PAD, WT, WW
        tg, tw, tt = unkey(charged)
        by_plane = {int(g): (tw[tg == g], tt[tg == g]) for g in np.unique(tg)}
        pw_, pt_ = grid.cells(*PAD)
        nw, nt = grid.cells(WW, WT)
        out = []
        for x in rng.permutation(ck)[:20 * self.win_per_event]:
            g, fw, ft = (int(v[0]) for v in unkey(np.array([x])))
            w0, t0 = max(0, fw - nw // 2), max(0, ft - nt // 2)                    # in cells
            cw, ct = by_plane.get(g, (np.zeros(0, int), np.zeros(0, int)))
            if ((cw >= w0 - pw_) & (cw < w0 + nw + pw_) & (ct >= t0 - pt_) & (ct < t0 + nt + pt_)).any():
                continue
            ww, tt_ = np.meshgrid(np.arange(w0, w0 + nw), np.arange(t0, t0 + nt), indexing="ij")
            out.append(fkey(np.full(ww.size, g), ww.ravel(), tt_.ravel()))
            if len(out) >= self.win_per_event:
                break
        return np.concatenate(out) if out else np.zeros(0, np.int64)


class DenoiseBlocks:
    """The denoiser's labels on cells drawn from the INPUT alone: every covered cell of
    ``n_blocks`` random blocks (``block`` = wires, ticks) of the event's token footprints.

    The truth never decides which cells are asked, so each row is a draw from p(truth | input) and
    the presence head is calibrated on natural cells by construction. (:class:`DenoiseRows` draws
    charged cells, cells near charge and charge-free windows; a presence head trained on it says
    "charge" at that mix's rate, ~2.1 in log-odds above the natural one at 1 x 4: the haze.)
    Blocks are uniform over those any token's footprint touches, so cells are too; each block's
    cells share their token neighbourhoods, which the head's grouped path exploits.

    Adds ``q_key`` (n,) int64 the cells (sorted), ``q_y``, ``q_present`` as DenoiseRows, and what the
    model needs to join them to tokens on its device: ``q_grid`` (2,), ``q_bl`` (the band lengths).

    ``n_charged`` > 0 adds that many of the event's charged cells, drawn uniformly, for the CHARGE
    term alone (``q_block`` False: the model keeps them out of the presence term). Which charged
    cells are asked does not depend on their charge, so charge given presence stays unbiased; a
    block's charged cells are a few tracks, these are the whole event's."""

    scope = "sample"

    def __init__(self, part="coeff", *, n_blocks=2000, block=(16, 128), n_charged=0, support_min_q=25.0, seed=None):
        self.part, self.n_blocks, self.block = part, int(n_blocks), (int(block[0]), int(block[1]))
        self.n_charged = int(n_charged)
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
