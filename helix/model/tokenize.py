"""The FM tokenizer: coefficient rows -> patch tokens. Pure numpy, no learnable parameters.

* normalisation (:func:`normalize_values`): the corpus stores RAW coefficients plus a
  per-``(plane, band)`` table ``norm_sigma``; the model consumes ``arcsinh(value / sigma)``, so
  the corpus stays basis-faithful while the normalisation stays a tokenizer concern;
* the patch geometry (:class:`PatchConfig`): a token holds every band of ``pw`` wires x ``tt``
  ticks, keyed by (plane, wire block, tick block) (:func:`cell_key`), with its RoPE time;
* :func:`assemble` (rows -> tokens) and :class:`CoeffTokenize`, the same as a duck-typed
  DataLoader transform (``helix.integrations.pimm`` registers its name into pimm).

**The indexing trap.** ``norm_sigma`` rows are ordered by POSITION in ``gids`` -- the sorted
plane set actually present -- not by gid value. They coincide only when gids are contiguous
``0..G-1``. A detector with a dead or absent plane (gids ``[0,1,2,4,5]``) makes
``norm_sigma[gid]`` silently select the wrong plane's sigma, or run off the end. Always resolve
through :func:`gid_rows`.
"""
from __future__ import annotations

import numpy as np

from helix.core.xp import namespace

__all__ = ["gid_rows", "sigma_for_rows", "normalize_values"]


def gid_rows(plane_gid, gids):
    """Map each row's gid VALUE to its ROW INDEX in ``norm_sigma`` / ``gids``.

    Raises if a row carries a gid absent from ``gids`` — silently dropping or
    wrapping such a row would mis-normalise it.
    """
    gids = np.asarray(gids, np.int64)
    order = np.argsort(gids)
    pos = np.searchsorted(gids[order], np.asarray(plane_gid, np.int64))
    pos = np.clip(pos, 0, gids.size - 1)
    row = order[pos]
    if not np.array_equal(gids[row], np.asarray(plane_gid, np.int64)):
        missing = np.setdiff1d(np.unique(plane_gid), gids)
        raise ValueError(
            f"plane_gid contains gids absent from the shard's gids: {missing.tolist()}")
    return row.astype(np.int32)


def sigma_for_rows(plane_gid, band, gids, norm_sigma):
    """Per-row sigma: ``norm_sigma[row_of(gid), band]`` (never ``norm_sigma[gid]``)."""
    ns = np.asarray(norm_sigma, np.float32)
    if ns.ndim != 2:
        raise ValueError(f"norm_sigma must be (n_gid, n_bands), got {ns.shape}")
    if ns.shape[0] != len(gids):
        raise ValueError(
            f"norm_sigma has {ns.shape[0]} rows but {len(gids)} gids — the table "
            "is row-indexed by position in gids")
    b = np.asarray(band, np.int64)
    if b.size and int(b.max()) >= ns.shape[1]:
        raise ValueError(f"band {int(b.max())} >= n_bands {ns.shape[1]}")
    return ns[gid_rows(plane_gid, gids), b]


def normalize_values(value, plane_gid, band, gids, norm_sigma, *, eps=1e-6):
    """``arcsinh(value / sigma)`` with the per-(plane, band) sigma."""
    sig = np.maximum(sigma_for_rows(plane_gid, band, gids, norm_sigma), eps)
    return np.arcsinh(np.asarray(value, np.float32) / sig).astype(np.float32)


# ---- the patch tokenizer ----------------------------------------------------

from dataclasses import dataclass


@dataclass(frozen=True)
class PatchConfig:
    """Patch geometry + time-coordinate constants of the FM tokenizer.

    A token holds every band's coefficients (A4, D4, D3, D2; D1 is dropped) over ``pw`` wires x
    ``tt`` ticks: ``n_tau[b] = tt >> lev[b]`` per band and wire (tt=32: 2 A4 + 2 D4 + 4 D3 + 8 D2 =
    16), slots wire-major and band-major within a wire (pw=8: 128 slots). A band's coefficient
    ``tau`` sits at tick ``(tau + delta[b]) * 2**lev[b]``, so A4 and D4 at the same ``tau`` are 48
    ticks apart; each band is shifted by a whole number of coefficients (``shift``) so that a
    token's bands cover the same ticks (to the 4 ticks the shift's rounding leaves between them).
    A token's tick span, key and ``t_phys`` are band 0's.
    """
    pw: int = 8
    tt: int = 32                                      # ticks per token
    n_bands: int = 4                                  # A4,D4,D3,D2 (D1 dropped)
    lev: tuple = (4, 4, 3, 2)                         # DWT level per band
    delta: tuple = (-2.38, 0.62, 0.75, 0.50)          # per-band tick offset
    toff: tuple = (-17.4, 2.6, 5.5)                   # U,V,Y: each plane's response-time offset (ticks)

    def __post_init__(self):
        if any(self.tt % (1 << int(v)) for v in self.lev[:self.n_bands]):
            raise ValueError(f"tt={self.tt} is not a whole number of coefficients in every band "
                             f"(levels {self.lev[:self.n_bands]})")
        if min(self.shift) < 0:
            raise ValueError(f"tt={self.tt} is shorter than the bands' offsets (shift {self.shift}): "
                             f"a band's first coefficients would fall before tick block 0")

    @property
    def n_tau(self) -> tuple:
        """Coefficients of each band per wire of a token."""
        return tuple(self.tt >> int(v) for v in self.lev[:self.n_bands])

    @property
    def shift(self) -> tuple:
        """Per band, added to ``tau`` before tiling: the whole coefficients that align the bands'
        tick offsets (``delta``), plus one token so it is never negative."""
        return tuple(n + int(np.floor(d + 0.5)) for n, d in zip(self.n_tau, self.delta))

    @property
    def slot_off(self) -> tuple:
        """Per band, its first slot within a wire's run of slots."""
        return tuple(int(v) for v in np.cumsum((0,) + self.n_tau[:-1]))

    @property
    def wire_slots(self) -> int:
        """Slots per wire of a token."""
        return sum(self.n_tau)

    @property
    def n_slot(self) -> int:
        return self.pw * self.wire_slots

    @property
    def slot_band(self) -> tuple:
        """Per slot, its band: the bin edges its value is binned with."""
        return tuple(b for b, n in enumerate(self.n_tau) for _ in range(n)) * self.pw


def patch_config(cfg) -> PatchConfig:
    """A :class:`PatchConfig` from a config dict (a run's recorded one included; lists become
    tuples, JSON has none). The patch shape (``pw``, ``tt``) must be written: a missing cfg or
    one without them is refused, never read as the default geometry."""
    if isinstance(cfg, PatchConfig):
        return cfg
    missing = [k for k in ("pw", "tt") if k not in dict(_require_cfg(cfg))]
    if missing:
        raise ValueError(f"tokenizer cfg {dict(cfg)} lacks {missing}: write the patch shape the model trains with")
    return PatchConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in dict(cfg).items()})


def _require_cfg(cfg):
    """No silent `PatchConfig()` fallback anywhere in this module: the patch
    geometry must be the one the model was trained with, so the caller says
    which."""
    if cfg is None:
        raise ValueError(
            "cfg is REQUIRED: pass the PatchConfig the model was trained with "
            "(a default geometry would silently mis-tokenize a pw/tt variant).")
    return cfg


# --------------------------------------------------------------------------
# cell identity
# --------------------------------------------------------------------------
# Bit layout of a cell key. A cell is one (plane, wire-block, tick-block) patch, and
# the key packs those three into one int64 so np.unique can find the distinct cells
# in a single pass.
#
#   bits 40+    plane_gid
#   bits 36-39  zero
#   bits 18-35  wire block  (18 bits)
#   bits 0-17   tick block  (18 bits)
_CELL_WB_SHIFT, _CELL_GID_SHIFT = 18, 40
_CELL_BLOCK_MASK = 0x3FFFF
#: plane_gid occupies bits 40..62 — bit 63 is the sign, so it must stay clear.
_CELL_GID_MASK = (1 << 23) - 1


def cell_key(plane_gid, band, wire, tau, cfg=None):
    """Pack coordinates into the cell id the tokenizer groups by.

    Public because anything that wants to attach per-cell information to a
    tokenized event — a probe target, a truth label, an attention mask — has to
    agree with :func:`assemble` on which coefficients share a cell, and the only
    way to agree is to run the same packing.

    ``wire``/``tau`` are RAW coordinates of a coefficient in ``band``; the patch
    division happens here (``tau`` is tiled by its band's ``shift`` and ``n_tau``),
    so a caller never has to know the geometry. Returns int64, directly comparable
    against the keys :func:`assemble` builds. A token holds every band, so the key
    does not name one.
    """
    cfg = _require_cfg(cfg)
    xp = namespace(plane_gid, band, wire, tau)
    plane_gid = xp.asarray(plane_gid, xp.int64)
    band = xp.asarray(band, xp.int64)
    # Check BOTH ends of every field. Guarding only .max() left the two cheapest
    # routes to the aliasing this raises about wide open: a single negative tau
    # is all-ones in two's complement, so `| tb` sets every bit and the key
    # becomes exactly -1 — collapsing rows from different planes, bands and
    # wires into ONE cell, while max(tb)=0 sails past an upper-bound-only check.
    # plane_gid was unbounded entirely: gid 2**24 wraps to gid 0. The band is
    # checked first: it indexes the per-band geometry below.
    _check_field("band", band, cfg.n_bands - 1, xp)
    wb = xp.asarray(wire, xp.int64) // cfg.pw
    tb = (xp.asarray(tau, xp.int64) + xp.asarray(cfg.shift, xp.int64)[band]) \
        // xp.asarray(cfg.n_tau, xp.int64)[band]
    for name, a, hi in (("wire block", wb, _CELL_BLOCK_MASK),
                        ("tick block", tb, _CELL_BLOCK_MASK),
                        ("plane_gid", plane_gid, _CELL_GID_MASK)):
        _check_field(name, a, hi, xp)
    return (plane_gid << _CELL_GID_SHIFT) | (wb << _CELL_WB_SHIFT) | tb


def _check_field(name, a, hi, xp):
    if not xp.size(a):
        return
    lo_v, hi_v = int(a.min()), int(a.max())
    if lo_v < 0 or hi_v > hi:
        raise ValueError(
            f"{name} out of range [0, {hi}]: got [{lo_v}, {hi_v}]. The key "
            f"would silently alias distinct cells (a negative value sets "
            f"every bit; an over-range one wraps).")


def unpack_cell_key(key):
    """Inverse of :func:`cell_key`: ``(plane_gid, wire_block, tick_block)``."""
    xp = namespace(key)
    key = xp.asarray(key, xp.int64)
    return (key >> _CELL_GID_SHIFT,
            (key >> _CELL_WB_SHIFT) & _CELL_BLOCK_MASK,
            key & _CELL_BLOCK_MASK)


def tick_of_tau(tau, plane_gid, band, cfg=None):
    """Physical drift time (raw ticks) of the coefficient at ``(band, tau)``.

    The forward half of the tokenizer's time convention:
    ``(tau + delta[band]) * 2**lev[band] - toff[plane_gid % 3]``.
    :func:`tau_of_tick` inverts it.
    """
    cfg = _require_cfg(cfg)
    xp = namespace(tau, plane_gid, band)
    band = xp.asarray(band, xp.int64)
    dec = xp.asarray([float(1 << int(v)) for v in cfg.lev], xp.float32)
    delta = xp.asarray(cfg.delta, xp.float32)
    toff = xp.asarray(cfg.toff, xp.float32)
    return xp.astype((xp.asarray(tau, xp.float32) + delta[band]) * dec[band]
                     - toff[xp.asarray(plane_gid, xp.int64) % 3], xp.float32)


def tau_of_tick(tick, plane_gid, band, band_lengths, cfg=None):
    """Inverse of :func:`tick_of_tau`: which ``tau`` in ``band`` covers ``tick``.

    Rounds (not floors) and clips into ``[0, band_lengths[band])``, matching the
    tokenizer's own convention.

    ``band_lengths`` is REQUIRED and comes from the shard's ``/config`` — it is a
    property of the CORPUS (it moves with ``n_ticks_raw`` and ``dwt_level``),
    while ``cfg`` is a property of the CHECKPOINT. A hard-coded copy that drifts
    from the corpus makes a probe gather the WRONG cell's features, which does
    not crash — it returns a number near the geometry null that looks like a
    result.
    """
    cfg = _require_cfg(cfg)
    xp = namespace(tick, plane_gid, band)
    band = xp.asarray(band, xp.int64)
    dec = xp.asarray([float(1 << int(v)) for v in cfg.lev], xp.float64)
    delta = xp.asarray(cfg.delta, xp.float64)
    toff = xp.asarray(cfg.toff, xp.float64)
    lens = xp.asarray(band_lengths, xp.int64)
    t_sig = xp.asarray(tick, xp.float64) + toff[xp.asarray(plane_gid, xp.int64) % 3]
    tau = xp.astype(xp.round(t_sig / dec[band] - delta[band]), xp.int64)
    return xp.clip(tau, 0, lens[band] - 1)


def pixel_cells(plane_gid, wire, tick, band_lengths, cfg=None):
    """The ``n_bands`` cell keys covering a raw pixel ``(plane_gid, wire, tick)``.

    Public for the same reason :func:`cell_key` is: anything attaching per-cell
    information to a tokenized event — a probe target above all — must agree with
    :func:`assemble` on which cell a pixel lands in, and the only way to agree is
    to run the same arithmetic. Returns ``(len(pixels), n_bands)`` int64. numpy or torch
    (:mod:`helix.core.xp`), as given -- as are :func:`cell_key`, :func:`unpack_cell_key`,
    :func:`tick_of_tau` and :func:`tau_of_tick`.
    """
    cfg = _require_cfg(cfg)
    xp = namespace(plane_gid, wire, tick)
    plane_gid = xp.asarray(plane_gid, xp.int64).reshape(-1)
    wire = xp.asarray(wire, xp.int64).reshape(-1)
    cols = []
    for b in range(cfg.n_bands):
        band = xp.full(plane_gid.shape, b, xp.int64)
        tau = tau_of_tick(tick, plane_gid, band, band_lengths, cfg)
        cols.append(cell_key(plane_gid, band, wire, tau, cfg))
    return xp.stack(cols, 1)


def assemble(band, plane_gid, wire, tau, value, *, gids, n_wires, band_lengths,
             norm_sigma, cfg=None, wire_valid=None):
    """Coefficient rows -> 2-D patch tokens holding every band (stateless, pure numpy).

    Values are normalised to ``arcsinh(raw / norm_sigma)`` per (plane, band).

    ``wire_valid`` (G, >= max n_wires) bool, rows in ``gids`` order: False marks an
    excluded channel (dead, noisy, not instrumented; real detectors). Its slots are
    not valid (no target), like slots past ``n_wires``: the detector recorded nothing
    there to predict. ``None`` = every wire valid (simulation).

    Returns numpy arrays; converting to tensors is the caller's job (the pimm
    transform), keeping this importable without torch.
    """
    cfg = _require_cfg(cfg)
    band = np.asarray(band, np.int64); plane_gid = np.asarray(plane_gid, np.int64)
    wire = np.asarray(wire, np.int64); tau = np.asarray(tau, np.int64)
    value = np.asarray(value, np.float32)
    bl = np.asarray(band_lengths, np.int64)
    pw, S, nslot = cfg.pw, cfg.wire_slots, cfg.n_slot
    n_tau, shift, off = (np.asarray(v, np.int64) for v in (cfg.n_tau, cfg.shift, cfg.slot_off))

    keep = band < cfg.n_bands                        # D1 (and beyond) dropped
    band, plane_gid, wire, tau = band[keep], plane_gid[keep], wire[keep], tau[keep]
    value = value[keep]

    sig_row = np.maximum(sigma_for_rows(plane_gid, band, gids, norm_sigma), 1e-6)
    ratio = (np.asarray(value, np.float32) / sig_row).astype(np.float32)
    val = np.arcsinh(ratio).astype(np.float32)          # == normalize_values(...)

    key = cell_key(plane_gid, band, wire, tau, cfg)
    uniq, cell = np.unique(key, return_inverse=True)
    n_cells = len(uniq)
    slot = (wire % pw) * S + off[band] + (tau + shift[band]) % n_tau[band]
    cell_gid, cell_wb, cell_tb = (a.astype(np.int64) for a in unpack_cell_key(uniq))

    occ = np.zeros((n_cells, nslot), bool)
    inp = np.zeros((n_cells, nslot), np.float32)
    tgt = np.zeros((n_cells, nslot), np.float32)
    occ[cell, slot] = True
    # (cell, slot) is a bijection with (plane_gid, band, wire, tau), so two rows
    # landing in one slot means the event carries DUPLICATE coordinates. The
    # scatter below is last-write-wins, so that coefficient would vanish with no
    # error and `inp[cell, slot] == val` would quietly stop holding — the exact
    # invariant the FM's loss gathers on. occ.sum() detects it exactly, for the
    # cost of one bool reduction over a grid we just allocated.
    n_written = int(occ.sum())
    if n_written != cell.shape[0]:
        raise ValueError(
            f"duplicate coefficient coordinates: {cell.shape[0] - n_written} of "
            f"{cell.shape[0]} rows share a (plane_gid, band, wire, tau) with another "
            f"row, so they would be silently overwritten in the token grid.")
    inp[cell, slot] = val
    # The target IS the (normalised) input: real detector data has no noise-free
    # counterpart, so masked prediction infers the hidden coefficients from context
    # (Noise2Self).
    tgt[cell, slot] = val

    # valid slots: wire-in-block < plane n_wires, the slot's coefficient inside its band.
    # n_wires is resolved through gid_rows, NOT n_wires[gid] — they coincide only
    # for contiguous gids.
    nw = np.asarray(n_wires, np.int64)[gid_rows(cell_gid, gids)]
    wi = np.arange(pw)[None, :]
    sb = np.asarray(cfg.slot_band[:S], np.int64)                  # (S,): each slot's band
    tau_s = cell_tb[:, None] * n_tau[sb] + (np.arange(S) - off[sb]) - shift[sb]
    wok = (cell_wb[:, None] * pw + wi) < nw[:, None]
    if wire_valid is not None:
        wv = np.asarray(wire_valid, bool)
        w_abs = np.minimum(cell_wb[:, None] * pw + wi, wv.shape[1] - 1)
        wok &= wv[gid_rows(cell_gid, gids)[:, None], w_abs]
    tok = (tau_s >= 0) & (tau_s < bl[sb][None, :])
    valid = (wok[:, :, None] & tok[:, None, :]).reshape(n_cells, nslot)

    cell_t, cell_wire = token_coords(cell_gid, cell_wb, cell_tb, cfg)
    grid = token_grid(gids, n_wires, band_lengths, cfg)

    return dict(
        band=band, val=val, cell=cell.astype(np.int64),
        slot=slot.astype(np.int64), n_cells=n_cells,
        occ=occ.astype(np.float32), inp=inp, tgt=tgt, valid=valid,
        cell_gid=cell_gid,
        # The sorted unique cell keys, in CELL-INDEX order — so `cell_key(...)`
        # for a pixel can be searchsorted into this to find its feature row.
        # Returned rather than recomputed by callers: `np.unique` already
        # produced it here, and a second derivation is a second chance to drift.
        cell_key=uniq.astype(np.int64),
        cell_t=cell_t, cell_wire=cell_wire, **grid,
    )


def token_coords(plane_gid, wire_block, tick_block, cfg):
    """``(t_phys, wire_pos)`` float32 of the token at ``(plane_gid, wire block, tick block)``: THE
    position formula, whether the position holds a token (:func:`assemble`) or not
    (:func:`token_grid`, the FM's existence queries), so the two are placed identically.

    Time: the centre of the token's tick range -- its band 0's -- TOFF-corrected so the planes
    share a zero. It depends only on WHICH token it is, never on its contents (``t_phys`` is a
    masked token's position). Wire: the token's first wire."""
    cfg = _require_cfg(cfg)
    gid = np.asarray(plane_gid, np.int64)
    wb, tb = np.asarray(wire_block, np.int64), np.asarray(tick_block, np.int64)
    band = np.zeros(tb.shape, np.int64)                        # a token's range is its band 0's
    dec = (1 << np.asarray(cfg.lev, np.int64)).astype(np.float32)
    toff = np.asarray(cfg.toff, np.float32)
    nt = np.asarray(cfg.n_tau, np.int64).astype(np.float32)[band]
    center_tau = tb.astype(np.float32) * nt + nt / 2.0 - np.asarray(cfg.shift, np.int64).astype(np.float32)[band]
    t = ((center_tau + np.asarray(cfg.delta, np.float32)[band]) * dec[band] - toff[gid % 3]).astype(np.float32)
    return t, (wb * cfg.pw).astype(np.float32)


def token_grid(gids, n_wires, band_lengths, cfg):
    """Every position a token can occupy, as tables (:func:`token_coords`):

    * ``grid_gid`` (G,): the planes, in ``gids`` order;
    * ``grid_nwb`` (G,): each plane's wire blocks, ``ceil(n_wires / pw)`` of its real wire count;
    * ``grid_t`` (G, T): ``t_phys`` of each plane's tick blocks ``0..T-1``, the blocks any band's
      coefficients reach (the canonical tokenizer's A4 reaches block 0);
    * ``grid_wire`` (W,): ``wire_pos`` of wire blocks ``0..W-1``, ``W = max(grid_nwb)``.

    A token at ``(plane row g, wire block w, tick block t)`` sits at ``(grid_t[g, t],
    grid_wire[w])`` -- bit for bit its own ``t_phys`` and ``wire_pos``."""
    cfg = _require_cfg(cfg)
    gids = np.asarray(gids, np.int64)
    nwb = (np.asarray(n_wires, np.int64).reshape(-1) + cfg.pw - 1) // cfg.pw   # rows in gids order
    if nwb.shape != gids.shape:
        raise ValueError(f"n_wires {nwb.shape} must have one row per gid {gids.shape}")
    bl, n_tau, shift = (np.asarray(v, np.int64) for v in (band_lengths, cfg.n_tau, cfg.shift))
    T = int(max((bl[b] - 1 + shift[b]) // n_tau[b] for b in range(cfg.n_bands))) + 1
    W = int(nwb.max())
    gt = np.broadcast_to(gids[:, None], (len(gids), T))
    t, _ = token_coords(gt, np.zeros_like(gt), np.broadcast_to(np.arange(T), gt.shape), cfg)
    _, w = token_coords(np.zeros(W, np.int64), np.arange(W), np.zeros(W, np.int64), cfg)
    return dict(grid_gid=gids.copy(), grid_nwb=nwb, grid_t=t, grid_wire=w)


def bin_centroids_ratio(edges, cent_ratio=None):
    """Per-band ``E[raw/sigma | bin]`` for the categorical head, shape (n_band, K).

    Prefers the MEASURED table (``cent_ratio`` from ``helix.data.bins``, which
    is what the reference ships and reads back with). Falls back to the exact
    closed form for a uniform density inside each bin::

        E[sinh t | t in (a, b)] = (cosh b - cosh a) / (b - a)

    which agrees with the measured table to ~0.3%. The two OPEN
    outer edges (written as the +-1e18 sentinel) are closed by reflecting the
    neighbouring width; that under-reads the outermost bin by ~20-25% against the
    measured table, which is unavoidable without the table and is why the table
    is preferred.
    """
    if cent_ratio is not None:
        c = np.asarray(cent_ratio, np.float64)
        if np.isfinite(c).all():
            return c.astype(np.float32)   # measured beats derived; no closure needed
    e = _close_open_edges(edges)
    lo, hi = e[:, :-1], e[:, 1:]
    w = np.maximum(hi - lo, 1e-12)
    return ((np.cosh(hi) - np.cosh(lo)) / w).astype(np.float32)


def bin_centroids_asinh(edges):
    """Per-band bin midpoints in TOKEN space, shape (n_band, K).

    The estimator for ``var_expl``, which compares a posterior mean against the
    target in the space the target lives in — so no ``sinh`` is involved and the
    midpoint is the right summary. Contrast ``bin_centroids_ratio``, which is an
    expectation OF ``sinh`` and is the only correct thing for charge.
    """
    e = _close_open_edges(edges)
    return (0.5 * (e[:, :-1] + e[:, 1:])).astype(np.float32)


def _close_open_edges(edges):
    """Replace the +-1e18 open-bin sentinels with a reflected neighbouring width.

    ``helix.data.bins`` writes the outer edges as +-1e18 so a tail can never
    fall off the grid. Any centroid formula has to invent a finite edge for those
    two bins; reflecting the adjacent width is the convention, and it is why a
    DERIVED outer centroid runs ~24% below a measured one, which costs 2.7-3.0%
    of a band's sum|centroid| (measured on the R1 corpus).

    Needs three finite interior edges to reflect from. With fewer (K < 3) there
    is nothing to reflect, so it raises — reachable, because the derivation runs
    whenever a measured table is absent.
    """
    e = np.array(edges, dtype=np.float64, copy=True)
    BIG = 1e6                       # token space is arcsinh(); it stays single-digit
    if e.shape[1] < 4:
        raise ValueError(
            f"need at least 3 bins to close an open edge, got K={e.shape[1]-1}; "
            f"a table this small cannot have its outer centroids derived")
    for b in range(e.shape[0]):
        if abs(e[b, 0]) >= BIG:
            e[b, 0] = e[b, 1] - (e[b, 2] - e[b, 1])
        if abs(e[b, -1]) >= BIG:
            e[b, -1] = e[b, -2] + (e[b, -2] - e[b, -3])
    if np.abs(e).max() >= BIG:
        raise ValueError(f"edges still hold a sentinel: max|e| = {np.abs(e).max():.3e}")
    return e


# ---- model-side key contract ----------------------------------------------

#: ``wire_pos`` normaliser of the FM's wire feature. The value is the max wire
#: count over the production wire planes, so it is derivable from a shard
#: (``_meta['n_wires'].max()``) — but a model trained against 1969 must keep
#: seeing 1969, or every FiLM wire feature shifts.
NW_MAX = 1969.0

#: ``assemble`` output name -> the name the FM gathers from its batch.
FM_RENAME = {"cell_gid": "plane_id", "cell_t": "t_phys", "cell_wire": "wire_pos"}


def to_fm(tok: dict, *, nw_max: float = NW_MAX) -> dict:
    """Tokenizer output -> the key names the FM consumes.

    ``assemble`` speaks in cells (``cell_*``); the model gathers
    ``plane_id``/``t_phys``/``wire_pos`` plus a ``wirefeat`` derived
    here.

    Pass ``nw_max=meta['n_wires'].max()`` to derive the normaliser from the
    corpus instead of the trained-model constant.
    """
    out = {FM_RENAME.get(k, k): v for k, v in tok.items() if k != "_meta"}
    out["wirefeat"] = wire_feature(out["wire_pos"], nw_max)
    if "grid_wire" in out:                    # the existence queries' wire feature, the same way
        out["grid_wirefeat"] = wire_feature(out["grid_wire"], nw_max)
    return out


def wire_feature(wire_pos, nw_max=NW_MAX):
    """The FiLM wire feature (N, 1) of positions ``wire_pos``: ``wire_pos / nw_max``."""
    wp = np.asarray(wire_pos, np.float32)
    return (wp / np.float32(nw_max))[:, None].astype(np.float32)


# ---- transform wrapper (helix owns the whole tokenizer) --------------------


def _name_hash(name: str) -> int:
    """Stable 32-bit digest of an event name.

    Not ``hash(name)``: Python salts *string* hashing per process
    (PYTHONHASHSEED), so a seed derived from it would change on every fresh
    interpreter — a resumed run, a re-run, and each DDP rank would draw different
    augmentations for the same event. blake2b is stable across processes,
    machines, and versions.
    """
    import hashlib
    return int.from_bytes(
        hashlib.blake2b(name.encode(), digest_size=4).digest(), "big")


class CoeffTokenize:
    """Coeff rows -> patch tokens, as a pimm-data-compatible transform.

    Lives in helix, not pimm: helix owns the tokenizer's semantics (patch
    geometry, band selection, RoPE time coords, normalisation), so the class and
    its config belong with the logic — a change to the token layout should touch
    ONE repo. This needs no pimm-data import, because the transform protocol is
    duck-typed: any ``fn(data_dict) -> data_dict`` with a ``scope`` works.

    Registration is the consumer's business — pimm (or a recipe) does::

        from pimm_data.transform import TRANSFORMS
        from helix.model.tokenize import CoeffTokenize
        TRANSFORMS.register_module(module=CoeffTokenize)

    so ``dict(type='CoeffTokenize', ...)`` resolves in a config, while helix
    itself stays dependency-free.

    Runs per event in a DataLoader worker (``scope='sample'``), i.e. in the HEAD
    of the transform list before the terminal ``Collect``. That spends CPU, which
    is idle during training, rather than GPU, which is not — and the shard
    metadata it needs travels with the sample.
    """

    scope = "sample"

    def __init__(self, part="coeff", cfg=None):
        self.part = part
        self.cfg = patch_config(cfg)

    def _meta(self, sub):
        """Shard metadata: the sample's ``_meta`` (surfaced by the dataset from the shard
        ``/config``)."""
        meta = dict(sub.get("_meta") or {})
        missing = [k for k in ("gids", "n_wires", "band_lengths", "norm_sigma")
                   if meta.get(k) is None]
        if missing:
            raise KeyError(
                f"CoeffTokenize needs {missing} in sample['{self.part}']['_meta'] (the dataset "
                "surfaces them from the shard's /config)")
        return meta

    def __call__(self, data):
        sub = data[self.part]
        m = self._meta(sub)
        tok = assemble(
            sub["band"], sub["plane_gid"], sub["wire"], sub["tau"],
            np.asarray(sub["value"]).reshape(-1),
            gids=m["gids"], n_wires=m["n_wires"], band_lengths=m["band_lengths"],
            norm_sigma=m["norm_sigma"], cfg=self.cfg, wire_valid=m.get("wire_valid"))
        n_cells = tok.pop("n_cells")
        # Emit the names the model gathers, not assemble()'s cell_* vocabulary.
        # It must run HERE, before the terminal Collect — Collect selects by
        # exact key name and (in its multi-part `parts=` form) prefixes to
        # `<part>_<key>`, so it can neither rename nor be renamed after. The
        # recipe must therefore use the single-part `Collect(part=...)` form,
        # which leaves these keys unprefixed and matching the model.
        out = to_fm(tok)
        # n_cells stays OUT of the batch on purpose: post-collate it is exactly
        # `B["plane_id"].shape[0]` (the cell row-space length), and a python int
        # would not survive collate as a per-event value anyway. The geometry and
        # the band lengths ride along for a later per-event transform that maps
        # cells to tokens (helix.data.denoise.DenoiseBlocks); `_meta` never reaches a batch.
        out["_meta"] = dict(n_cells=n_cells, n_slot=self.cfg.n_slot, cfg=self.cfg,
                            band_lengths=np.asarray(m["band_lengths"]))
        data[self.part] = out
        return data
