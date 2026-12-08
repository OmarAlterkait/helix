"""The coherent-noise gate: the shared waveform of each electronics group, removed in coefficient space.

Coherent noise follows the readout electronics: every channel of a group (an SBND front-end board's
segment on one plane; a block of 64 contiguous wires in the simulation's noise model) carries the same
waveform. The groups come from the readout (:meth:`helix.tpc.readout.ReadoutMap.labels`: one integer
per row, -1 = row excluded, e.g. a dead channel). The DWT is linear, so the cleaned image's bands are
the bands minus the gated shared waveform: no image round trip.

Per band and group g (groups with fewer than ``min_group`` rows use the band's pooled values):

  1. shared waveform M (per position): the mean over the group's rows, leaving out coefficients more
     than ``ksig`` MAD from the group median and rows flagged as signal;
  2. noise levels (pass 1): own noise s_g = MAD of X - M over the group (x sqrt(n/(n-1))); shared
     noise c_g = MAD of M over the group's positions (each pass); r_g = sqrt(c_g^2 - s_g^2/n) / s_g;
  3. threshold: K_g = ``ksig`` if r_g < floor / ksig, else ``khi``. Refusing at K c leaves up to
     K r s of shared noise behind, and the keep stores what exceeds ``floor`` s: below the switch the
     leftover stays under the keep's floor, above it a strict K would leave visible stripes;
  4. bursts: where the local shared level (MAD of M over a window of ``burst_window`` x the band
     length) exceeds ``burst_factor`` x c_g, c is the local level. Positions where the pass-1 clip
     left out more than ``burst_occ`` of the group's rows do not count towards the local level: a
     burst is the same on every row, dense signal is not (without this, dense showers raise the
     local level and are subtracted as if they were bursts);
  5. refuse (keep M, it looks like signal) where |M| >= K c; subtract M elsewhere;
  6. between passes, coefficients above ``ksig`` MAD of the cleaned band are flagged as signal and
     left out of the next M. A position refused in the previous pass stays refused unless at least
     ``guard`` of the group's rows there are unflagged (M then comes from signal-free rows).

Medians are np.median's (the AVERAGE of the two middles, :func:`helix.core.robust.masked_median`).
Float32 reductions depend on summation order and a group's decision covers all its rows, so one GPU
generation builds a corpus.

Bookkeeping, done once per channel map (:class:`ChannelGroups`): rows sorted by label into a padded
(n_groups, g_max) index table and its validity mask; per band one gather to (n_groups, g_max, L) and
one scatter back. Excluded rows are returned unchanged. Torch, on the bands' device.

CROSS-PLANE GROUPS (:func:`coherent_gate_planes`, SBND option ``coherent.cross_plane``): a group may
take rows from several planes (an SBND top front-end board reads 32 U, 32 V and 64 Y wires and
carries one common mode on all of them). The planes' bands are stacked per band and gated as one
band on labels shared across planes. Optional per-plane, per-band ``loadings`` a_p: the planes see
the board's common mode with different gains, so plane p's rows are divided by a_p before the gate
(M is then the common mode in units of a plane with loading 1) and the cleaned rows multiplied back
(the subtracted waveform on plane p is a_p M). Equal loadings are the plain stacked gate.
"""
from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from helix.core.robust import mad, masked_mad, masked_median

_EPS = 1e-6
_MAD = 0.6745

#: The gate's settings (``floor`` is the keep's grow floor: the chain passes ``threshold.floor``).
DEFAULTS = dict(ksig=3.0, floor=2.0, khi=5.0, npass=2, guard=0.75, burst_window=1 / 16, burst_factor=2.5,
               burst_occ=0.05, min_group=8)


class ChannelGroups:
    """Row bookkeeping for integer group labels (-1 = excluded), built once.

    Plain numpy; :meth:`torch` returns the same tables as tensors on a device (cached),
    so a table built from the channel map is reused across events and backends."""

    def __init__(self, labels):
        labels = np.asarray(labels).astype(np.int64)
        self.n_rows = len(labels)
        valid_rows = np.where(labels >= 0)[0]
        order = valid_rows[np.argsort(labels[valid_rows], kind="stable")]
        self.labels_unique, counts = np.unique(labels[order], return_counts=True)
        self.n_groups = len(counts)
        self.size = counts
        self.g_max = int(counts.max()) if len(counts) else 0
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        slot = np.arange(len(order)) - np.repeat(starts, counts)
        gid = np.repeat(np.arange(self.n_groups), counts)
        self.index = np.full((self.n_groups, self.g_max), -1, np.int64)
        self.index[gid, slot] = order
        self.valid = self.index >= 0
        self.rows = order                                    # valid rows in group-major order
        self._dev = {}

    def torch(self, device):
        """dict(index, valid, size, rows, flat_valid, dest) as tensors on ``device``."""
        key = str(device)
        if key not in self._dev:
            t = lambda a: torch.as_tensor(a, device=device)  # noqa: E731
            self._dev[key] = dict(index=t(np.where(self.valid, self.index, 0)), valid=t(self.valid),
                                  size=t(self.size), rows=t(self.rows),
                                  flat_valid=t(np.flatnonzero(self.valid)), dest=t(self.index[self.valid]))
        return self._dev[key]


def _groups(labels_or_groups):
    return labels_or_groups if isinstance(labels_or_groups, ChannelGroups) else ChannelGroups(labels_or_groups)


def _as_tensor(b):
    if not isinstance(b, torch.Tensor):
        b = torch.as_tensor(np.asarray(b, np.float32))
    if b.dtype not in (torch.float32, torch.float64):
        b = b.float()
    return b


def _masked_mad(x, v):
    """Per group (dim 0): MAD sigma of all valid entries of x (G, g_max, L)."""
    G = x.shape[0]
    return masked_mad(x.reshape(G, -1), v.reshape(G, -1), 1, _EPS)


def _shared_waveform(X, V, ksig, sm):
    """M (G, L): mean over each group's rows within ksig MAD of the group median, signal rows left out."""
    med = torch.nan_to_num(masked_median(X, V.expand_as(X), dim=1))
    resid = X - med[:, None, :]
    sg = _masked_mad(resid, V.expand_as(X))
    use = (resid.abs() <= ksig * sg[:, None, None]) & ~sm & V
    nuse = use.sum(1)
    return torch.where(nuse > 0, (X * use).sum(1) / torch.clamp_min(nuse, 1), med), nuse


def _detect_signal(cleaned, V, ksig):
    csg = _masked_mad(cleaned.abs(), V.expand_as(cleaned))
    return (cleaned.abs() > ksig * csg[:, None, None]) & V


def _local_mad(M, frac):
    """MAD of M (G, L) over a sliding window of ``frac`` x L positions (odd, >= 9), reflect-padded."""
    L = M.shape[1]
    w = max(9, int(frac * L)) | 1
    w = min(w, L if L % 2 else L - 1)
    p = w // 2
    u = F.pad(M.abs()[:, None], (p, p), mode="reflect")[:, 0].unfold(1, w, 1)
    return (u.median(-1).values / _MAD).clamp_min(_EPS)


def gate_band(b, groups, *, ksig=3.0, floor=2.0, khi=5.0, npass=2, guard=0.75, burst_window=1 / 16,
              burst_factor=2.5, burst_occ=0.05, min_group=8, return_parts=False):
    """Gate one band ``(W, L)`` on channel groups. See the module docstring. ``guard`` None: a
    position is re-decided every pass; ``burst_window`` None: no burst rule; ``burst_occ`` None: every
    position counts towards the local level."""
    groups = _groups(groups)
    b = _as_tensor(b)
    out = b.clone()
    if groups.n_groups == 0:
        return (out, None) if return_parts else out
    T = groups.torch(b.device)
    V = T["valid"][:, :, None]
    n = T["size"].to(b.dtype)
    X = torch.where(V, b[T["index"]], b.new_zeros(()))                     # (G, g_max, L)
    Vx = V.expand_as(X)
    big = n >= min_group
    anybig = bool(big.any())
    zero = b.new_zeros(())
    sm = torch.zeros(X.shape, dtype=torch.bool, device=b.device)
    ref_prev = None
    for p in range(npass):
        M, nuse = _shared_waveform(X, V, ksig, sm)
        if p == 0:
            occ = 1.0 - nuse.to(b.dtype) / n[:, None]                       # rows left out of M in pass 1
        c_band = mad((M[big] if anybig else M).reshape(-1), 0, _EPS)
        c = torch.where(big, mad(M, 1, _EPS), c_band)                       # (G,)
        if p == 0:
            s = _masked_mad(X - M[:, None, :], Vx) * torch.sqrt(n / (n - 1).clamp_min(1))
            r = torch.sqrt((c ** 2 - s ** 2 / n).clamp_min(0)) / s.clamp_min(_EPS)
            if anybig:
                r_band = torch.sqrt((mad(M[big].reshape(-1), 0) ** 2 - (s[big] ** 2 / n[big]).mean()).clamp_min(0)) \
                    / s[big].median().clamp_min(_EPS)
                r = torch.where(big, r, r_band)
            K = torch.where(r >= floor / ksig, torch.full_like(r, khi), torch.full_like(r, ksig))[:, None]
        cc = c[:, None].expand_as(M)
        if burst_window:
            Mb = M if burst_occ is None else torch.where(occ > burst_occ, zero, M)
            cl = torch.where(big[:, None], _local_mad(Mb, burst_window), cc)
            cc = torch.where(cl > burst_factor * cc, cl, cc)
        refuse = M.abs() >= K * cc
        if guard is not None and ref_prev is not None:
            free = (Vx & ~sm).sum(1).to(b.dtype) / n[:, None].clamp_min(1)
            refuse = refuse | (ref_prev & (free < guard))
        ref_prev = refuse
        cleaned = X - torch.where(refuse, zero, M)[:, None, :]
        if p + 1 < npass:
            sm = _detect_signal(cleaned, V, ksig)
    out[T["dest"]] = cleaned.reshape(-1, cleaned.shape[-1])[T["flat_valid"]]
    if return_parts:
        return out, dict(M=M, refuse=refuse, c=cc, r=r, K=K[:, 0], X=X)
    return out


def coherent_gate(bands: Sequence, labels_or_groups, **kw) -> list:
    """Gate a plane's DWT bands ``[cA, cD_L, ..., cD_1]`` on channel groups (keywords: :data:`DEFAULTS`).
    ``labels_or_groups``: per-row integer labels (-1 = excluded) or a prebuilt :class:`ChannelGroups`
    (reuse it across events: it depends only on the channel map). A non-finite band fails OPEN
    (returned unchanged), so a bad event never propagates corrupted coefficients."""
    groups = _groups(labels_or_groups)
    bands = [_as_tensor(b) for b in bands]
    finite = torch.stack([torch.isfinite(b).all() for b in bands]).tolist()        # one host sync
    out = []
    for i, b in enumerate(bands):
        if not finite[i]:
            warnings.warn(f"coherent_gate: non-finite band {i}; failing open (no removal)")
            out.append(b)
            continue
        out.append(gate_band(b, groups, **kw))
    return out


def _loading(a, band):
    if a is None:
        return 1.0
    a = np.atleast_1d(np.asarray(a, np.float64))
    return float(a[band] if len(a) > 1 else a[0])


def coherent_gate_planes(bands_by_plane: Sequence[Sequence], labels_by_plane: Sequence, loadings=None, **kw) -> list:
    """Gate several planes' DWT bands on groups shared across planes (module docstring, CROSS-PLANE).
    ``bands_by_plane``: one band list per plane (same band lengths); ``labels_by_plane``: one label
    array per plane, a group label meaning the same group on every plane (-1 = excluded);
    ``loadings``: None or one entry per plane (None, a scalar or one value per band). Returns one band
    list per plane. Fails open per band as :func:`coherent_gate`."""
    n_pl = len(bands_by_plane)
    loadings = [None] * n_pl if loadings is None else list(loadings)
    if len(loadings) != n_pl or len(labels_by_plane) != n_pl:
        raise ValueError("one labels array and one loading per plane")
    nb = len(bands_by_plane[0])
    if any(len(bl) != nb for bl in bands_by_plane):
        raise ValueError("every plane needs the same number of bands")
    groups = _groups(np.concatenate([np.asarray(l) for l in labels_by_plane]))
    n_rows = [int(_as_tensor(bl[0]).shape[0]) for bl in bands_by_plane]
    cuts = np.concatenate([[0], np.cumsum(n_rows)])
    out = [[None] * nb for _ in range(n_pl)]
    for i in range(nb):
        planes = [_as_tensor(bl[i]) for bl in bands_by_plane]
        if len({int(b.shape[1]) for b in planes}) != 1:
            raise ValueError(f"band {i}: lengths differ between planes")
        a = [_loading(loadings[p], i) for p in range(n_pl)]
        if any(not np.isfinite(x) or x <= 0 for x in a):
            raise ValueError(f"band {i}: loadings must be positive, got {a}")
        stacked = torch.cat([b / x if x != 1.0 else b for b, x in zip(planes, a)])
        if not bool(torch.isfinite(stacked).all()):
            warnings.warn(f"coherent_gate_planes: non-finite band {i}; failing open (no removal)")
            g = stacked
        else:
            g = gate_band(stacked, groups, **kw)
        for p in range(n_pl):
            gp = g[cuts[p]:cuts[p + 1]]
            out[p][i] = gp * a[p] if a[p] != 1.0 else gp
    return out
