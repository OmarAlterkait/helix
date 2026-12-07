"""The denoiser's labels: query cells of one event and their truth, as a transform.

``DenoiseBlocks`` runs on a ``("coeff", "cells")`` sample after ``CoeffTokenize`` and before
``CoeffCollect``: from the event's tokens (part ``coeff``) and its cells truth
(:mod:`helix.data.cells`) it draws the query cells FROM THE INPUT ALONE and adds, beside the
tokens, what :class:`helix.model.denoise.DenoiseModel` consumes::

    q_key      (n,) int64      the cells (sorted keys on the truth's grid)
    q_y        (n,) float32    ``log1p(q / Q0)``, the cell's full charge (the model's head decides
                               which charge is presence: its ``support_min_q``)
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

from helix.data.cells import Q0, grid_of, unkey


class DenoiseBlocks:
    """The denoiser's labels on cells drawn from the INPUT alone: every covered cell of
    ``n_blocks`` random blocks (``block`` = wires, ticks) of the event's token footprints.

    The truth never decides which cells are asked, so each row is a draw from p(truth | input) and
    the presence head is calibrated on natural cells by construction. (Drawing charged cells, cells
    near charge and charge-free windows -- the sampler this replaced -- trains presence at that
    mix's rate, ~2.1 in log-odds above the natural one at 1 x 4: the haze.)
    Blocks are uniform over those any token's footprint touches, so cells are too; each block's
    cells share their token neighbourhoods, which the head's grouped path exploits.

    Adds the keys of the module docstring."""

    scope = "sample"

    def __init__(self, part="coeff", *, n_blocks=2000, block=(16, 128), seed=None):
        self.part, self.n_blocks, self.block = part, int(n_blocks), (int(block[0]), int(block[1]))
        self.seed = seed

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
        q = np.zeros(len(keys))
        if len(tkeys) and len(keys):
            pos = np.clip(np.searchsorted(tkeys, keys), 0, len(tkeys) - 1)
            hit = tkeys[pos] == keys
            q[hit] = np.asarray(cells["q"], np.float64)[pos[hit]]
        y = np.log1p(q / Q0).astype(np.float32)
        tok.update(q_key=keys, q_y=y, q_grid=np.array(grid, np.int64), q_bl=bl)
        return data

    def cells(self, cell_key, bl, cfg, grid, rng):
        """The covered cells (sorted keys) of the drawn blocks: exactly the event's natural covered
        cells (:func:`helix.model.cells_join.footprint_cells`) that lie in them."""
        from helix.model.cells_join import footprint_cells
        from helix.model.tokenize import tick_of_tau, unpack_cell_key
        nw, nt = grid.cells(*self.block)
        g, b, wb, tb = unpack_cell_key(cell_key)
        # a token's span: n_tau[b] coefficients from tb * n_tau[b] - shift[b] (the tokenizer's
        # tiling), b band 0 -- its key's -- so tt ticks from its own first coefficient
        n_tau, shift = np.asarray(cfg.n_tau, np.int64)[b], np.asarray(cfg.shift, np.int64)[b]
        lo = tick_of_tau(tb * n_tau - shift - 0.5, g, b, cfg)
        # footprint_cells' own span (it starts one cell early and ends up to two cells late), so a
        # block reached only by a span's margin is still one its tokens can be found by
        f0 = np.floor(lo / grid.ft).astype(np.int64) - 1
        n = np.ceil((n_tau << np.asarray(cfg.lev, np.int64)[b]) / grid.ft).astype(np.int64) + 3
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
