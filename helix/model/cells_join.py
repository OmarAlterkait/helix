"""The join from a fine cell (:mod:`helix.data.cells`) to the tokens covering it.

The evaluation's frozen probes (:mod:`helix.eval`) and the trainable denoising head
(:mod:`helix.model.denoise`, labels from :mod:`helix.data.denoise`) read exactly these features, so
a frozen and a fine-tuned number differ only in what was trained. Next to the tokenizer whose cell
keys and patch geometry it inverts.

:func:`covering_tokens`, :func:`cell_inputs`, :func:`cell_neighbors` and :func:`cell_groups` take
numpy arrays or torch tensors (:mod:`helix.core.xp`) and answer in kind: numpy in the DataLoader
workers that build the training labels (:mod:`helix.data.denoise`), tensors on the event's device
at inference
(:func:`helix.eval.denoise.load_denoiser`). One implementation; the integer outputs agree exactly
between the two, ``aux`` to float32 rounding (tests/test_cells_join_xp.py).

Every function takes the cell ``grid`` (:class:`helix.data.cells.Grid`) the keys are on: it is
the truth's (``grid_of(cells_record)``), never a constant of this module.

Columns: a cell is joined to its covering token in each band (``n_bands`` columns). A token
holds every band, so its columns name the same token -- except near a token's edge, where the
bands' spans differ (a band's span is the ticks its taus round from, and the shift aligns the
bands to whole coefficients only) and D3's and D2's columns name the next token: at tt=32 for 8
of a token's 32 ticks on U and V, 12 on Y (the TOFF differs), i.e. 25% / 37.5% of 1 x 4 cells.
``one=True`` joins band 0's column alone: the token whose span -- band 0's, which its key,
``t_phys`` and :func:`footprint_cells` use -- holds the cell; the denoiser
reads that one column. The neighbourhood (:func:`cell_neighbors`) still reaches the token on
either side.
"""
from __future__ import annotations

import numpy as np

from helix.core.xp import namespace
from helix.data.cells import Grid, fkey, unkey
from helix.model.tokenize import cell_key as pack, pixel_cells, sigma_for_rows, tick_of_tau, unpack_cell_key


def _coeff_keys(band, plane_gid, wire, tau, cfg, grid):
    """``(k, key)``: which coefficients are in the tokenized bands, and their cells on ``grid``."""
    grid = Grid(*grid)
    band, plane_gid, wire, tau = (np.asarray(x) for x in (band, plane_gid, wire, tau))
    k = band < cfg.n_bands
    ct = tick_of_tau(tau[k], plane_gid[k], band[k], cfg)
    return k, fkey(plane_gid[k], wire[k] // grid.fw, np.floor(ct / grid.ft).astype(np.int64))


def coeff_cells(band, plane_gid, wire, tau, cfg, grid):
    """Cell keys on ``grid`` (sorted, unique) of an event's kept coefficients in the tokenized
    bands."""
    return np.unique(_coeff_keys(band, plane_gid, wire, tau, cfg, grid)[1])


def coeff_amplitude(c, cfg, grid):
    """``(keys, amp)``: :func:`coeff_cells` of a coeff part ``c`` (``band, plane_gid, wire, tau,
    value`` and its ``_meta``) and, per cell, the largest ``|value| / sigma`` of the kept
    coefficients in it -- the compressor's own detection statistic, in the units the tokenizer
    normalises by (:func:`helix.model.tokenize.sigma_for_rows`)."""
    k, key = _coeff_keys(c["band"], c["plane_gid"], c["wire"], c["tau"], cfg, grid)
    m = c["_meta"]
    band, g = np.asarray(c["band"])[k], np.asarray(c["plane_gid"])[k]
    a = np.abs(np.asarray(c["value"], np.float64).reshape(-1)[k]) \
        / np.maximum(sigma_for_rows(g, band, m["gids"], m["norm_sigma"]), 1e-6)
    keys, inv = np.unique(key, return_inverse=True)
    amp = np.zeros(len(keys))
    np.maximum.at(amp, inv.ravel(), a)
    return keys, amp


def _fourier(x, xp):
    ang = 2 * np.pi * x[..., None] * xp.asarray([1, 2, 3], xp.float32)
    return xp.concat([xp.sin(ang), xp.cos(ang)], -1).reshape(x.shape[0], -1)


def _place(keys, band_lengths, cfg, grid, one=False):
    """``(xp, keys, g, w, t, pc)``: a cell's plane, first wire and centre tick, and its covering
    patches' cell keys (n, n_bands) through the tokenizer's own :func:`pixel_cells` -- (n, 1),
    band 0's, with ``one`` (module docstring)."""
    xp = namespace(keys)
    grid = Grid(*grid)
    keys = xp.asarray(keys, xp.int64)
    g, fw, ft = unkey(keys)
    w, t = fw * grid.fw, ft * grid.ft + grid.ft // 2
    pc = pixel_cells(g, w, t, band_lengths, cfg)
    return xp, keys, g, w, t, (pc[:, :1] if one else pc)


def _rows(xp, cell_key):
    """``row(k)``: the row in ``cell_key`` (the tokens' keys, unique) of each key of ``k``, -1
    where it is absent."""
    ck = xp.asarray(cell_key, xp.int64)
    order = xp.argsort(ck)
    cks = ck[order]

    def row(k):
        if not xp.size(cks):
            return xp.full(tuple(k.shape), -1, xp.int64)
        pos = xp.clip(xp.searchsorted(cks, k), 0, xp.size(cks) - 1)
        return xp.where(cks[pos] == k, order[pos], -1)
    return row


def covering_tokens(keys, cell_key, band_lengths, cfg, grid, one=False):
    """Per cell (``keys``, on ``grid``), the row of the token covering it in each band, -1 where
    none: ``(n, n_bands)`` int64 (``one``: (n, 1), module docstring) -- :func:`cell_inputs`'
    ``idx`` alone. A cell is placed by its first wire and its centre tick, through the
    tokenizer's own :func:`pixel_cells`."""
    xp, _, _, _, _, pc = _place(keys, band_lengths, cfg, grid, one)
    return _rows(xp, cell_key)(pc)


def cell_inputs(keys, cell_key, band_lengths, cfg, grid, one=False):
    """Per cell: which token covers it in each band, and where inside it.

    ``keys``: cell keys (:func:`fkey`) on ``grid``; a cell is placed at its first wire and its
    centre tick. ``cell_key``: the tokenized event's per-token cell
    keys (``B["cell_key"]``). Returns ``idx`` (n, n_bands) int64 -- the covering token's row,
    -1 if none -- and ``aux`` (n, 13 * n_bands) float32: a presence bit per band, then the cell's
    continuous offset inside each band's token (wire, tau), Fourier-encoded. The frozen probes
    (:mod:`helix.eval`) and the trainable denoising head (:mod:`helix.model.denoise`) both read
    exactly this, so a frozen and a fine-tuned number differ only in what was trained. ``one``:
    band 0's column alone, ``idx`` (n, 1) and ``aux`` (n, 13) (module docstring).
    """
    pw = cfg.pw
    xp, keys, g, w, t, pc = _place(keys, band_lengths, cfg, grid, one)
    nb = pc.shape[1]
    idx = _rows(xp, cell_key)(pc)
    dec = [float(1 << int(v)) for v in cfg.lev]
    toff = xp.asarray(cfg.toff, xp.float64)[g % 3]
    tf = xp.astype(t, xp.float64) + toff
    wo = (xp.astype(w % pw, xp.float64) + 0.5) / pw
    offs = []
    for b in range(nb):
        tau = tf / dec[b] - cfg.delta[b]
        offs += [wo, ((tau + cfg.shift[b]) / cfg.n_tau[b]) % 1.0]
    aux = xp.concat([xp.astype(idx >= 0, xp.float32), _fourier(xp.astype(xp.stack(offs, 1), xp.float32), xp)], 1)
    return idx, aux


def cell_groups(keys, band_lengths, cfg, grid, one=False):
    """The cells (keys on ``grid``) grouped by the patch covering them in every band: ``(rep,
    group)`` int64 -- ``rep`` (G,) the index in ``keys`` of the first cell of each group, ``group``
    (n,) each cell's group. :func:`cell_neighbors` and :func:`covering_tokens` depend on a cell only
    through those patches, so ``cell_neighbors(keys[rep], ...)[group]`` is ``cell_neighbors(keys,
    ...)``, exactly; :class:`helix.model.denoise.CellDecoder` (``group``) computes a
    neighbourhood's keys and values once for all its cells instead of once per cell. Groups are
    numbered in the sorted order of their patches, the same on numpy and torch. ``one``: by band
    0's patch alone, the neighbourhood ``cell_neighbors(..., one=True)`` reads.
    """
    xp, _, _, _, _, pc = _place(keys, band_lengths, cfg, grid, one)
    n = pc.shape[0]
    group = xp.full(n, 0, xp.int64)
    for b in range(pc.shape[1]):                     # each band refines the grouping; ids stay < n
        u, inv = xp.unique_inverse(pc[:, b])
        _, group = xp.unique_inverse(group * xp.size(u) + inv.reshape(-1))
    group = group.reshape(-1)
    order = xp.argsort(group)
    s = group[order]
    first = xp.concat([xp.full(min(n, 1), 1, xp.int64), xp.astype(s[1:] != s[:-1], xp.int64)]) > 0
    return order[first], group


def cell_neighbors(keys, cell_key, band_lengths, cfg, grid, radius=1, one=False):
    """Per cell (keys on ``grid``) and band: the tokens of the (2r+1) x (2r+1) patches around the one covering
    it, -> (n, n_bands, (2r+1)**2) int64, -1 where no token (``one``: (n, 1, (2r+1)**2), band 0's).

    Found by shifting the covering PATCH's block coordinates, so a cell with no token of its own
    in a band still sees the tokens beside it. Slot ``(2r+1)**2 // 2`` is the covering token, the
    same index :func:`cell_inputs` returns. Order: wire offset major, tick offset minor, each from
    -r to r. A patch's first coefficient in its band is ``tb * n_tau[b] - shift[b]``, the
    tokenizer's tiling (:func:`helix.model.tokenize.cell_key`); a token's key names band 0, so
    band 0's.
    """
    xp, _, _, _, _, pc = _place(keys, band_lengths, cfg, grid, one)
    pg, pb, wb, tb = unpack_cell_key(pc.reshape(-1))
    n_tau, shift = (xp.asarray(v, xp.int64)[pb] for v in (cfg.n_tau, cfg.shift))
    row = _rows(xp, cell_key)
    cols = []
    for dw in range(-radius, radius + 1):
        for dt in range(-radius, radius + 1):
            w2, t2 = wb + dw, tb + dt
            ok = (w2 >= 0) & (t2 >= 0)
            # a block before the plane's first (w2 or t2 = -1) has no token: packed at 0, then dropped
            k2 = pack(pg, pb, xp.clip(w2, 0, None) * cfg.pw, xp.clip(t2, 0, None) * n_tau - shift, cfg)
            cols.append(xp.where(ok, row(k2), -1))
    return xp.stack(cols, 1).reshape(pc.shape[0], pc.shape[1], len(cols))


def footprint_cells(cell_key, band_lengths, cfg, grid, tokens=None):
    """Every fine cell (on ``grid``) of a token's footprint in its band -- the token's wires, and
    the ticks its taus round from, within one cell -- for which
    :func:`covering_tokens` (``cell_inputs``' own lookup) finds a token;
    sorted, unique. ``cell_key``: the tokens' keys, numpy or a tensor (answered in kind,
    :mod:`helix.core.xp`). A cell beyond every footprint (before or past the readout, which
    ``tau_of_tick``'s clipping would attach to an edge token) is not a natural cell. ``tokens``: the
    footprints of these tokens (keys) only; a cell is still covered by any token of ``cell_key``."""
    xp = namespace(cell_key)
    g, b, wb, tb = unpack_cell_key(cell_key if tokens is None else tokens)
    if not xp.size(g):
        return xp.full(0, 0, xp.int64)
    grid = Grid(*grid)
    FW, FT = grid.fw, grid.ft
    nwc = -(-cfg.pw // FW)
    cand = []
    # A token's key names band 0: its span is band 0's, which the others' match to the
    # few ticks of the shift's rounding, well inside the +-1 cell margin.
    for band in xp.numpy(xp.unique(b)).tolist():
        s = b == band
        gg = g[s]
        n = cfg.n_tau[band]
        lo = tick_of_tau(xp.astype(tb[s] * n - cfg.shift[band], xp.float64) - 0.5, gg,
                         xp.full(tuple(gg.shape), band, xp.int64), cfg)
        nt = int(np.ceil(n * (1 << int(cfg.lev[band])) / FT)) + 3      # the span, +-1 cell
        ft0 = xp.astype(xp.floor(lo / FT), xp.int64) - 1
        fw0 = wb[s] * cfg.pw // FW
        cand.append(fkey(gg[:, None, None], fw0[:, None, None] + xp.arange(nwc)[None, :, None],
                         ft0[:, None, None] + xp.arange(nt)[None, None, :]).reshape(-1))
    cand = xp.unique(xp.concat(cand))
    step = 4_000_000                                  # bounds covering_tokens' temporaries
    keep = xp.concat([(covering_tokens(cand[i:i + step], cell_key, band_lengths, cfg, grid) >= 0).any(1)
                      for i in range(0, xp.size(cand), step)])
    return cand[keep]
