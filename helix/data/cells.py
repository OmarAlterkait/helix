"""The fine cell grid and the simulation truth on it: one ``{name}_cells_<k>.h5`` per coefficient
shard (the join from a cell to the tokens covering it is :mod:`helix.model.cells_join`).

The label every downstream task scores against -- the denoiser's target, the detection floor,
the along-wire probe and the particle labels -- built once from the simulation's ``hits`` (with
``step_deposit`` and edep-sim's steps, for deposited energy and 3D position, and pysupera's label
file, for each track's class; the files: :mod:`helix.tpc.io`), separately from the corpus build:
labels change more often than the corpus. Same events, same order as ``{name}_coeff_<k>.h5``; joined to it by identity
(``/ident``) as the dataset modality ``cells`` (``CoeffTPCDataset(modalities=("coeff",
"cells"))``). Pretraining never opens it (tests/test_boundary.py).

Grid: a cell is ``fw`` wires x ``ft`` raw ticks (:class:`Grid`), a property of the FILE: written
in its ``/config`` (``grid_fw``, ``grid_ft``) by the builder, read back with every record
(``rec["grid"]``, :func:`read_event`) and taken from there by every consumer -- nothing holds a
grid of its own. The d1m truth everything has been scored on is 2 x 16 (finer than any patch
under test, so models with different tokenizers are scored on the same cells); a finer truth
(1 x 4, 1 x 1) sums EXACTLY to it (:func:`aggregate`), so 2 x 16 numbers stay derivable from
it. Every quantity the evaluation uses is decided per cell (every window and padding box is
given in wires and ticks and aligned to the grid) except two sub-cell ones, stored at their own
granularity: each particle's charge centroid per (plane, track), and each cell's dominant hits
group's 3D centroid (the along-wire probe's label).

Layout (four tables, each a per-event CSR with its own ``event_offset``)::

    /config       attrs: format ("helix-cells-4"), n_events, grid_fw, grid_ft, key,
                         label_json, provenance_json
    /cells        key int64 (fkey), q float32,                one row per cell, sorted by key
                  dom_frac float32, dom_y float32,            the cell's largest hits group:
                  dom_z float32                               its share of the cell's charge
                                                              and its deposits' charge-weighted
                                                              (y, z), mm
    /cell_track   cell int32, track int32, q float32          the cells' charge split by track
                                                              (rows of /cells, /tracks)
    /plane_track  plane_gid int32, track int32,               per (plane, track): its PIXEL
                  wire float64, tick float64                  charge-weighted centroid
    /tracks       volume int16, track_id int32,               one row per (volume, Geant4 track,
                  fragment int32, energy f32,                 pysupera fragment) the event's groups
                  motif int8, pid int8                        carry; energy = edep-sim de summed,
                                                              MeV; the fragment's classes
                                                              (MOTIF_NAMES, PID_NAMES; -1 none)
    /ident        run, source_file, event                     copied from the coeff shard

A per-track label is a column of ``/tracks``; a cell takes its dominant track's
(:func:`cell_class`). The JAXTPC group is the unit of truth: every group is one Geant4 track, and
pysupera gives each group its fragment. A track's groups can lie in different fragments (~1% of
tracks), so a ``/tracks`` row is a (track, fragment) pair and its classes are exactly pysupera's
for its groups, by pimm-data's walk (``pimm_data._resolve.add_vocabulary``): motif = le for a
low-energy fragment, else the semantic type of the fragment's instance; pid = the instance's
sign-blind PDG class, le for a low-energy instance or fragment.

``Q0`` is the charge scale every per-cell charge target and prediction is expressed in,
``log1p(q / Q0)``; this is its one definition.

numpy + h5py only (no pimm-data): ``helix.data.dataset.CellsReader`` serves it to the
dataset, everything else reads :func:`read_event` directly.
"""
from __future__ import annotations

import json
import os
from typing import NamedTuple

import h5py
import numpy as np

from helix.core.xp import namespace

FORMAT = "helix-cells-4"

_TOFF = 4096                         # fine-tick offset inside the packed key

#: The charge scale of every per-cell charge target and prediction: ``y = log1p(q / Q0)``.
#: The median positive cell charge (e-) over the probe-split training events of the first
#: denoising truth; a constant, so a prediction means the same number whatever the events.
Q0 = 2043.2578108909702

#: Plane order within a volume; ``plane_gid = volume * 3 + PLANES.index(p)``.
PLANES = ("U", "V", "Y")

#: (h5 group, column, record name, dtype). The record names are those of :func:`cell_truth`,
#: plus the track table's.
SCHEMA = (
    ("cells", "key", "key", np.int64),
    ("cells", "q", "q", np.float32),
    ("cells", "dom_frac", "dom_frac", np.float32),
    ("cells", "dom_y", "dom_y", np.float32),
    ("cells", "dom_z", "dom_z", np.float32),
    ("cell_track", "cell", "ct_cell", np.int32),
    ("cell_track", "track", "ct_track", np.int32),
    ("cell_track", "q", "ct_q", np.float32),
    ("plane_track", "plane_gid", "pt_gid", np.int32),
    ("plane_track", "track", "pt_track", np.int32),
    ("plane_track", "wire", "pt_wire", np.float64),
    ("plane_track", "tick", "pt_tick", np.float64),
    ("tracks", "volume", "trk_volume", np.int16),
    ("tracks", "track_id", "trk_id", np.int32),
    ("tracks", "fragment", "trk_fragment", np.int32),
    ("tracks", "energy", "trk_energy", np.float32),
    ("tracks", "motif", "trk_motif", np.int8),
    ("tracks", "pid", "trk_pid", np.int8),
)
GROUPS = tuple(dict.fromkeys(g for g, *_ in SCHEMA))

LABEL = dict(
    source="hits (JAXTPC format 3)",
    charge="hits charge * scale_factor, summed over every sample of every group in the cell (e-)",
    track="per volume, one row per (edep-sim track_id of the group's steps, label fragment_id of the group)",
    energy="edep-sim step de summed over the steps of the row's groups (step_deposit group_runs, step_index), MeV",
    centroid="per (plane, track): charge-weighted pixel wire and tick",
    dominant="per cell: the hits group carrying most of its charge; dom_frac its share, (dom_y, dom_z) "
             "its steps' step_deposit-charge-weighted edep-sim position (mm)",
    motif="per row: le if the fragment's frag_sem_type is le, else the instance's (frag_inst_id) "
          "inst_sem_type, as MOTIF_NAMES; -1 no fragment",
    pid="per row: the instance's (frag_inst_id) sign-blind pdg as PID_NAMES, le if the instance's "
        "inst_sem_type or the fragment's frag_sem_type is le; -1 no fragment or another PDG",
)

#: The label classes, pimm-data's PILArNet vocabulary (pimm_data/_resolve.py, docs/LABELS.md):
#: pysupera SemanticType (1 shower, 2 track, 3 delta, 4 michel, 5 le_scatter) -> motif; a
#: particle's sign-blind PDG -> pid, a low-energy instance -> le.
MOTIF_NAMES = ("shower", "track", "michel", "delta", "le")
PID_NAMES = ("photon", "electron", "muon", "pion", "proton", "le")
_MOTIF_OF_SEM = np.array([-1, 0, 1, 3, 2, 4, -1], np.int64)
_PID_OF_PDG = {22: 0, 11: 1, 13: 2, 211: 3, 2212: 4}
_SEM_LE = 5
_STR = h5py.string_dtype(encoding="utf-8")


# ------------------------------------------------------------------------------------------- grid
class Grid(NamedTuple):
    """A cell grid: ``fw`` wires x ``ft`` raw ticks per cell. Cell ``(fw_i, ft_i)`` holds wires
    ``[fw_i * fw, (fw_i + 1) * fw)`` and ticks ``[ft_i * ft, (ft_i + 1) * ft)``."""
    fw: int
    ft: int

    def cells(self, wires, ticks):
        """A box of ``wires`` x ``ticks`` in cells of this grid; refused unless it is a whole
        number of cells (a box that is not would mean something different on this grid)."""
        if wires % self.fw or ticks % self.ft:
            raise ValueError(f"{wires} wires x {ticks} ticks is not a whole number of {self.fw} x {self.ft} cells")
        return wires // self.fw, ticks // self.ft

    def __str__(self):
        return f"{self.fw}x{self.ft}"


def parse_grid(text):
    """``"1x4"`` -> ``Grid(1, 4)``."""
    try:
        fw, ft = (int(x) for x in str(text).lower().split("x"))
    except ValueError:
        raise ValueError(f"grid {text!r}: expected WIRESxTICKS, e.g. 2x16") from None
    if fw < 1 or ft < 1:
        raise ValueError(f"grid {text!r}: both sides must be >= 1")
    return Grid(fw, ft)


def grid_of(rec):
    """The grid a record's keys are on (``rec["grid"]``, put there by whatever read or built it)."""
    g = rec.get("grid") if hasattr(rec, "get") else None
    if g is None:
        raise KeyError("cells record carries no 'grid': read it with helix.data.cells.read_event, or "
                       "build it with cell_truth / aggregate, which record the grid with the keys")
    return Grid(*(int(x) for x in g))


def read_grid(cfg, where=""):
    """The grid a cells file's ``/config`` records. Every cells file has carried ``grid_fw`` /
    ``grid_ft`` since the format's first version; one without them is refused, not assumed."""
    if "grid_fw" not in cfg.attrs or "grid_ft" not in cfg.attrs:
        raise ValueError(f"{where or 'cells shard'}: /config records no grid (grid_fw, grid_ft)")
    return parse_grid(f"{int(cfg.attrs['grid_fw'])}x{int(cfg.attrs['grid_ft'])}")


def fkey(g, fw, ft):
    """Pack (plane_gid, cell wire, cell tick) -- cell coordinates on the record's grid -- into
    one int64. Coordinates must be >= 0 (wire) / > -4096 (tick): a negative wire sets the plane
    bits. numpy or torch (:mod:`helix.core.xp`), as given."""
    xp = namespace(g, fw, ft)
    return (xp.asarray(g, xp.int64) << 40) | (xp.asarray(fw, xp.int64) << 20) \
        | (xp.asarray(ft, xp.int64) + _TOFF)


def unkey(k):
    xp = namespace(k)
    k = xp.asarray(k, xp.int64)
    return k >> 40, (k >> 20) & 0xFFFFF, (k & 0xFFFFF) - _TOFF


# ------------------------------------------------------------------------------------------ truth
def decode_hits_plane(grp):
    """One ``hits`` plane group -> flat per-sample ``(wire, tick, q, group)``; ``group`` 0-based,
    volume-local (the stored ``group_ids`` are 1-based).

    CSR-style: each block owns ``group_sizes[i]`` consecutive samples, stored as offsets from its
    centre; ``charge`` is in units of its attr ``scale_factor`` (electrons).
    """
    sz = grp["group_sizes"][:].astype(np.int64)
    ch = grp["charge"]
    q = ch[:].astype(np.float64) * float(ch.attrs["scale_factor"]) if len(ch) else np.zeros(0)
    if sz.sum() != q.shape[0]:
        raise ValueError(f"{grp.name}: sum(group_sizes)={sz.sum()} but {q.shape[0]} charge samples")
    rep = np.repeat(np.arange(len(sz)), sz)          # sample -> its block's row
    return dict(wire=grp["group_center_wire"][:].astype(np.int64)[rep] + grp["offset_wire"][:].astype(np.int64),
                tick=grp["group_center_time"][:].astype(np.int64)[rep] + grp["offset_time"][:].astype(np.int64),
                q=q, group=grp["group_ids"][:].astype(np.int64)[rep] - 1)


def group_centroids(pos, q, group, n_groups):
    """``(n_groups, 3)`` charge-weighted step position per group (``group``: each step's), NaN for a group with no
    deposit; a group whose deposits carry no charge falls back to their unweighted mean."""
    pos, q = np.asarray(pos, np.float64), np.asarray(q, np.float64)
    d2g = np.asarray(group, np.int64)
    if d2g.shape[0] != pos.shape[0]:
        raise ValueError(f"deposit count mismatch: {d2g.shape[0]} group ids, {pos.shape[0]} positions")
    w = np.bincount(d2g, weights=q, minlength=n_groups)
    n = np.bincount(d2g, minlength=n_groups).astype(np.float64)
    out = np.full((n_groups, 3), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        for a in range(3):
            sw = np.bincount(d2g, weights=q * pos[:, a], minlength=n_groups)
            sp = np.bincount(d2g, weights=pos[:, a], minlength=n_groups)
            out[:, a] = np.where(w > 1e-12, sw / np.maximum(w, 1e-12), np.where(n > 0, sp / np.maximum(n, 1), np.nan))
    return out


def cell_truth(g, w, t, q, trk, grp, grp_yz, grid):
    """Per-pixel-sample truth -> the cell record on ``grid`` (:data:`SCHEMA` names, without the
    track table, plus ``grid``).

    ``g`` (plane_gid), ``w``, ``t``, ``q``, ``trk`` (any integer particle id >= 0) and ``grp``
    (any integer hits group id, unique within the event) per sample; ``grp_yz``: per sample, its
    group's (y, z) centroid (mm). Returns

      key, q                     every cell a sample falls in (sorted) and its charge,
                                 summed in sample order (float64)
      dom_frac, dom_y, dom_z     the cell's largest group: its share of the cell's charge and
                                 its (y, z)
      ct_cell, ct_track, ct_q    the cells' charge split by particle: row of ``key``, ``trk``
                                 value, charge; sorted by (cell, track)
      pt_gid, pt_track,          per (plane, particle), sorted: its charge-weighted PIXEL
      pt_wire, pt_tick           centroid (wire, tick)
    """
    grid = Grid(*grid)
    G, W, T = (np.asarray(x, np.int64) for x in (g, w, t))
    Q, TRK, GRP = np.asarray(q, np.float64), np.asarray(trk, np.int64), np.asarray(grp, np.int64)
    YZ = np.asarray(grp_yz, np.float64).reshape(-1, 2)
    # samples off the plane (charge diffused below wire 0, or before tick 0) are not cells: fkey
    # would pack a negative key that reads as plane -1 (read_event's valid_cells drops the ones the
    # first d1m build wrote). Dropped, not clipped: clipping would pile their charge onto the edge.
    on = (W >= 0) & (T >= 0)
    if not on.all():
        G, W, T, Q, TRK, GRP, YZ = G[on], W[on], T[on], Q[on], TRK[on], GRP[on], YZ[on]
    key, inv = np.unique(fkey(G, W // grid.fw, T // grid.ft), return_inverse=True)
    inv = inv.astype(np.int64).ravel()
    qc = np.bincount(inv, weights=Q, minlength=len(key))
    tu, tinv = np.unique(TRK, return_inverse=True)
    nt = max(len(tu), 1)
    cu, cinv = np.unique(inv * nt + tinv.ravel(), return_inverse=True)
    pu, pinv = np.unique(G * nt + tinv.ravel(), return_inverse=True)
    pq = np.bincount(pinv.ravel(), weights=Q)
    # the dominant group per cell: charge per (cell, group); the largest is written last
    gu, ginv = np.unique(GRP, return_inverse=True)
    ng = max(len(gu), 1)
    cg, cginv = np.unique(inv * ng + ginv.ravel(), return_inverse=True)
    cginv = cginv.ravel()
    cgq = np.bincount(cginv, weights=Q)
    cell_of = cg // ng
    order = np.lexsort((cgq, cell_of))
    top = np.zeros(len(key), np.int64)
    top[cell_of[order]] = order
    first = np.zeros(len(cg), np.int64)
    first[cginv[::-1]] = np.arange(len(Q))[::-1]                     # one sample of each (cell, group)
    dyz = YZ[first[top]] if len(key) else np.zeros((0, 2))
    return dict(grid=grid, key=key, q=qc,
                dom_frac=cgq[top] / np.maximum(qc, 1e-12) if len(key) else np.zeros(0),
                dom_y=dyz[:, 0], dom_z=dyz[:, 1],
                ct_cell=cu // nt, ct_track=tu[cu % nt], ct_q=np.bincount(cinv.ravel(), weights=Q),
                pt_gid=pu // nt, pt_track=tu[pu % nt],
                pt_wire=np.bincount(pinv.ravel(), weights=Q * W) / np.maximum(pq, 1e-12),
                pt_tick=np.bincount(pinv.ravel(), weights=Q * T) / np.maximum(pq, 1e-12))


def fragment_classes(particles, fragment):
    """Per fragment row (``-1``: none) of a label entry's ``particles``: its ``(motif, pid)``,
    pimm-data's vocabulary (``pimm_data._resolve.add_vocabulary``): motif = le for a low-energy
    fragment, else the semantic type of the fragment's instance; pid = the instance's sign-blind
    PDG class, le for a low-energy instance; a point of a low-energy fragment is le in both. -1
    where there is no fragment, no instance, or another PDG."""
    fsem = particles["frag_sem_type"][:].astype(np.int64)
    finst = particles["frag_inst_id"][:].astype(np.int64)
    isem = particles["inst_sem_type"][:].astype(np.int64)
    apdg = np.abs(particles["pdg"][:].astype(np.int64))
    f = np.asarray(fragment, np.int64)
    if len(fsem) and f.max(initial=-1) >= len(fsem):
        raise ValueError(f"fragment row {int(f.max())} outside the {len(fsem)} particle rows")

    def take(col, rows):                                       # col[rows], -1 where rows is -1
        return np.where(rows >= 0, col[np.maximum(rows, 0)], -1) if len(col) else np.full(len(rows), -1)

    le = take(fsem, f) == _SEM_LE
    i = take(finst, f)
    s_ = take(isem, i)
    motif = np.where((s_ >= 0) & (s_ < len(_MOTIF_OF_SEM)), _MOTIF_OF_SEM[np.clip(s_, 0, len(_MOTIF_OF_SEM) - 1)], -1)
    motif[le] = MOTIF_NAMES.index("le")
    pid = np.full(len(f), -1, np.int64)
    ap = take(apdg, i)
    for code, cls in _PID_OF_PDG.items():
        pid[ap == code] = cls
    pid[((i >= 0) & (s_ == _SEM_LE)) | le] = PID_NAMES.index("le")
    return motif, pid


def cell_class(rec, col):
    """Per cell of a record: the class (``col``: ``"trk_motif"`` / ``"trk_pid"``) of the track
    carrying most of its charge; -1 if that track has none."""
    c, t, q = (np.asarray(rec[k]) for k in ("ct_cell", "ct_track", "ct_q"))
    out = np.full(len(rec["key"]), -1, np.int64)
    o = np.lexsort((q, c))                                     # per cell, the largest share last
    out[c[o]] = np.asarray(rec[col], np.int64)[t[o]]
    return out


def require_format(cfg, where=""):
    """Refuse a file that is not :data:`FORMAT` or records no grid; its :class:`Grid`."""
    got = cfg.attrs.get("format")
    got = got.decode() if isinstance(got, bytes) else got
    if got != FORMAT:
        raise ValueError(f"{where or 'cells shard'}: format {got!r}, not {FORMAT!r}; rebuild it (scripts/build_truth.py)")
    return read_grid(cfg, where)


def aggregate(rec, grid):
    """``rec`` summed onto the coarser ``grid``, which its own grid must nest in (each side a
    multiple). The rule per field:

      key, q          a cell's charge is the sum of its sub-cells' (float64). Exact: equal to a
                      build at ``grid`` up to the float32 rounding of the stored sub-cell
                      charges (within one float32 ulp of the coarse charge)
      ct_cell, ct_track, ct_q
                      the charge split by track, summed per (cell, track): exact likewise. So is
                      every per-cell class (:func:`cell_class`: the motif / pid of the track
                      carrying most of the cell's charge), which reads these
      pt_*, trk_*     unchanged: per (plane, track) PIXEL centroids and per-track rows do not
                      depend on the grid
      dom_frac, dom_y, dom_z
                      NOT derivable exactly: a sub-cell keeps only its own largest hits group, as
                      its charge share and (y, z). Groups are told apart by that (y, z) (each
                      group's deposit centroid); each group's charge in the cell is summed over
                      the sub-cells it dominates, and the largest wins: its (y, z), and that
                      charge over the cell's as ``dom_frac`` -- a lower bound on the true share
                      (a group's charge in sub-cells it does not dominate is not stored), exact
                      where the cell's largest group dominates every sub-cell it touches

    Columns ``rec`` does not carry are left out (training reads ``key`` and ``q`` alone). Keys
    must be valid cells (:func:`valid_cells`)."""
    src, grid = grid_of(rec), Grid(*grid)
    if grid.fw % src.fw or grid.ft % src.ft:
        raise ValueError(f"grid {grid} is not a multiple of the record's {src}: a cell would split")
    per_cell = ("key", "q", "dom_frac", "dom_y", "dom_z", "ct_cell", "ct_track", "ct_q")
    out = {k: v for k, v in rec.items() if k not in per_cell}             # grid-free columns as they are
    out["grid"] = grid
    key = np.asarray(rec["key"], np.int64)
    if (key < 0).any():
        raise ValueError("record holds invalid cell keys; drop them first (valid_cells)")
    g, w, t = unkey(key)
    nk, inv = np.unique(fkey(g, w // (grid.fw // src.fw), t // (grid.ft // src.ft)), return_inverse=True)
    inv = inv.astype(np.int64).ravel()
    out["key"] = nk
    if "q" in rec:
        q = np.asarray(rec["q"], np.float64)
        out["q"] = np.bincount(inv, weights=q, minlength=len(nk))
        if all(c in rec for c in ("dom_frac", "dom_y", "dom_z")) and len(key):
            dq = np.asarray(rec["dom_frac"], np.float64) * q
            dy, dz = np.asarray(rec["dom_y"]), np.asarray(rec["dom_z"])
            # (cell, group) by the group's centroid bits (a NaN centroid is one group too)
            yb = dy.astype(np.float32).view(np.int32).astype(np.int64) & 0xFFFFFFFF
            zb = dz.astype(np.float32).view(np.int32).astype(np.int64) & 0xFFFFFFFF
            _, first, ginv = np.unique(np.stack([inv, yb, zb], 1), axis=0, return_index=True, return_inverse=True)
            ginv = ginv.ravel()
            gq = np.bincount(ginv, weights=dq)                 # per (cell, group): its dominated charge
            gcell = inv[first]
            o = np.lexsort((gq, gcell))                        # per cell, the largest group last
            top = np.zeros(len(nk), np.int64)
            top[gcell[o]] = o
            out["dom_frac"] = gq[top] / np.maximum(out["q"], 1e-12) if len(nk) else np.zeros(0)
            out["dom_y"], out["dom_z"] = dy[first[top]], dz[first[top]]
        elif all(c in rec for c in ("dom_frac", "dom_y", "dom_z")):
            out.update(dom_frac=np.zeros(0), dom_y=np.zeros(0, np.float32), dom_z=np.zeros(0, np.float32))
    if all(c in rec for c in ("ct_cell", "ct_track", "ct_q")):
        cc, tr = inv[np.asarray(rec["ct_cell"], np.int64)], np.asarray(rec["ct_track"], np.int64)
        nt = int(tr.max()) + 1 if len(tr) else 1
        u, cinv = np.unique(cc * nt + tr, return_inverse=True)
        out["ct_cell"], out["ct_track"] = u // nt, u % nt
        out["ct_q"] = np.bincount(cinv.ravel(), weights=np.asarray(rec["ct_q"], np.float64), minlength=len(u))
    return out


def cells_path(coeff_shard, out_dir=None):
    """``{name}_coeff_<k>.h5`` -> ``{name}_cells_<k>.h5`` (beside it, or in ``out_dir``)."""
    d, b = os.path.split(str(coeff_shard))
    stem, k = b[:-3].rsplit("_coeff_", 1)
    if not k.isdigit():
        raise ValueError(f"{coeff_shard}: not a {{name}}_coeff_<k>.h5 shard")
    return os.path.join(out_dir or d, f"{stem}_cells_{k}.h5")


# ------------------------------------------------------------------------------------------ build
def volume_groups(dep_v, label_v, steps):
    """One volume's groups: per group its Geant4 track, fragment, (y, z) centroid and energy.

    ``dep_v``: the ``step_deposit`` volume (``step_index`` diff-coded edep-sim rows, ``group_runs``,
    ``charge``); ``label_v``: the label volume (``fragment_id`` per group); ``steps``: the event's
    edep-sim step arrays (``track_id``, ``de``, ``positions``). Every group is one track (checked).
    """
    runs = dep_v["group_runs"][:].astype(np.int64)
    ng = len(runs)
    frag = label_v["fragment_id"][:].astype(np.int64)
    if len(frag) != ng:
        raise ValueError(f"{dep_v.name}: {ng} groups, the label {len(frag)}")
    if not ng:
        return dict(n=0, track=np.zeros(0, np.int64), fragment=frag, yz=np.zeros((0, 2)), de=np.zeros(0))
    rows = np.cumsum(dep_v["step_index"][:].astype(np.int64))
    if int(runs.sum()) != len(rows):
        raise ValueError(f"{dep_v.name}: group_runs cover {int(runs.sum())} rows, the volume has {len(rows)}")
    grp = np.repeat(np.arange(ng), runs)
    tid = steps["track_id"][rows]
    start = np.concatenate([[0], np.cumsum(runs)[:-1]])
    if (tid != tid[start][grp]).any():
        raise ValueError(f"{dep_v.name}: a group spans more than one Geant4 track")
    yz = group_centroids(steps["positions"][rows], dep_v["charge"][:], grp, ng)[:, 1:]
    return dict(n=ng, track=tid[start], fragment=frag, yz=yz,
                de=np.bincount(grp, weights=steps["de"][rows], minlength=ng))


def event_record(hits_ev, dep_ev, label_ev, steps, grid):
    """One simulation event -> a record on ``grid`` (:data:`SCHEMA` names, plus ``grid``).

    ``hits_ev``, ``dep_ev``, ``label_ev``: the event's ``hits``, ``step_deposit`` and label entry
    groups; ``steps``: its edep-sim step arrays (:func:`read_steps`). Samples are concatenated
    volume by volume (sorted by name), plane by plane, in stored order, so each cell's charge is
    summed in that order.
    """
    G, W, T, Q, TRK, GRP, YZ, vol, tid, frag, energy = [], [], [], [], [], [], [], [], [], [], []
    base, gbase = 0, 0
    for vk in sorted(x for x in hits_ev if x.startswith("volume_")):
        vi = int(vk.split("_")[1])
        g = volume_groups(dep_ev[vk], label_ev[vk], steps)
        planes = [(pi, decode_hits_plane(hits_ev[vk][pl])) for pi, pl in enumerate(PLANES) if pl in hits_ev[vk]]
        for _, s in planes:
            if len(s["group"]) and (s["group"].min() < 0 or s["group"].max() >= g["n"]):
                raise ValueError(f"{vk}: hits name group {int(s['group'].max()) + 1} of {g['n']}")
        # a row per (track, fragment); groups map to rows
        pairs, row = np.unique(np.stack([g["track"], g["fragment"]], 1), axis=0, return_inverse=True) \
            if g["n"] else (np.zeros((0, 2), np.int64), np.zeros(0, np.int64))
        row = row.ravel()
        vol.append(np.full(len(pairs), vi)); tid.append(pairs[:, 0]); frag.append(pairs[:, 1])
        energy.append(np.bincount(row, weights=g["de"], minlength=len(pairs)))
        for pi, s in planes:
            G.append(np.full(len(s["q"]), vi * 3 + pi)); W.append(s["wire"]); T.append(s["tick"])
            Q.append(s["q"]); TRK.append(base + row[s["group"]])
            GRP.append(gbase + s["group"]); YZ.append(g["yz"][s["group"]])
        base += len(pairs)
        gbase += g["n"]
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0, np.int64)
    rec = cell_truth(cat(G), cat(W), cat(T), cat(Q), cat(TRK), cat(GRP),
                     np.concatenate(YZ) if YZ else np.zeros((0, 2)), grid)
    motif, pid = fragment_classes(label_ev["particles"], cat(frag))
    rec.update(trk_volume=cat(vol), trk_id=cat(tid), trk_fragment=cat(frag), trk_energy=cat(energy),
               trk_motif=motif, trk_pid=pid)
    return as_stored(rec)


def read_steps(f, job_event, event_id):
    """An edep-sim step file's entry ``job_event`` (checked to be campaign event ``event_id``):
    ``track_id``, ``de``, ``positions`` (mm)."""
    e = f[f"entry_{int(job_event):06d}"]
    if int(e.attrs["event_id"]) != int(event_id):
        raise ValueError(f"{f.filename}: entry {int(job_event)} is event {int(e.attrs['event_id'])}, not {int(event_id)}")
    return dict(track_id=e["track_id"][:].astype(np.int64), de=e["de"][:].astype(np.float64),
                positions=e["positions"][:].astype(np.float64))


def as_stored(rec):
    """``rec`` (with every :data:`SCHEMA` column) in the stored dtypes, as :func:`read_event`
    returns it."""
    out = {name: np.asarray(rec[name]).astype(dt) for _, _, name, dt in SCHEMA}
    out["grid"] = grid_of(rec)
    return out


def write_shard(path, ident, records, *, grid, label, provenance):
    """Write ``records`` (one per event of ``ident``, each on ``grid``) to ``path``, whole or not
    at all."""
    grid = Grid(*grid)
    if len(records) != len(ident["event"]):
        raise ValueError(f"{len(records)} records for {len(ident['event'])} events")
    if any(grid_of(r) != grid for r in records):
        raise ValueError(f"records on another grid than {grid}")
    part = str(path) + ".part"
    with h5py.File(part, "w") as f:
        cfg = f.create_group("config")
        cfg.attrs.update(format=FORMAT, n_events=len(records), grid_fw=grid.fw, grid_ft=grid.ft,
                         key="fkey(plane_gid, wire // grid_fw, tick // grid_ft) = g << 40 | fw << 20 | (ft + 4096)",
                         label_json=json.dumps(label, sort_keys=True),
                         provenance_json=json.dumps(provenance, sort_keys=True))
        for grp in GROUPS:
            cols = [(col, name, dt) for g, col, name, dt in SCHEMA if g == grp]
            n = [len(r[cols[0][1]]) for r in records]
            for r in records:
                if any(len(r[name]) != len(r[cols[0][1]]) for _, name, _ in cols):
                    raise ValueError(f"/{grp}: columns of unequal length")
            h = f.create_group(grp)
            h.create_dataset("event_offset", data=np.concatenate([[0], np.cumsum(n)]).astype(np.int64))
            for col, name, dt in cols:
                data = np.concatenate([np.asarray(r[name], dt) for r in records]) if records else np.zeros(0, dt)
                h.create_dataset(col, data=data, compression="gzip", compression_opts=4, shuffle=True)
        idg = f.create_group("ident")
        idg.create_dataset("run", data=np.array(ident["run"], dtype=_STR))
        idg.create_dataset("source_file", data=np.array(ident["source_file"], dtype=_STR))
        idg.create_dataset("event", data=np.asarray(ident["event"], np.int64))
    os.replace(part, path)


def _text(col):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in col]


def read_ident(f):
    """``/ident`` of an open coeff or cells file as ``{run, source_file, event}`` lists/arrays."""
    return dict(run=_text(f["ident"]["run"][:]), source_file=_text(f["ident"]["source_file"][:]),
                event=f["ident"]["event"][:].astype(np.int64))


def build_shard(coeff_shard, source_root, out_dir=None, *, grid):
    """Write the cells shard of ``coeff_shard`` on ``grid``; ``(path, message)``. An existing one
    on that grid is kept (one on another grid is refused: it is a different truth).

    Events come from the coeff shard's ``/ident`` (any number of source files): ``source_file`` of
    run (campaign group) ``run`` under the campaign's ``data/`` directory ``source_root``
    (:func:`helix.tpc.io.sensor_path`), whose task's ``hits``, ``step_deposit`` and label files
    and its jobs' edep-sim step files (:func:`helix.tpc.io.task_files`, ``step_file``) hold
    campaign event ``event``.
    """
    import hdf5plugin  # noqa: F401  (the production files use a plugin filter)
    from helix.core.coeff_event import code_version
    from helix.tpc import io

    grid = Grid(*grid)
    out = cells_path(coeff_shard, out_dir)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(out):
        with h5py.File(out, "r") as f:
            have = require_format(f["config"], out)
        if have != grid:
            raise ValueError(f"{out} exists on grid {have}, not {grid}: write a {grid} truth elsewhere (out_dir)")
        return out, "exists"
    with h5py.File(coeff_shard, "r") as f:
        ident = read_ident(f)
    records, threshold, sim, files, step_files = [], set(), {}, {}, {}
    try:
        for run, sf, ev in zip(ident["run"], ident["source_file"], ident["event"].tolist()):
            if (run, sf) not in files:
                sensor = io.sensor_path(source_root, run, sf)
                paths = io.task_files(sensor)
                handles = [h5py.File(paths[k], "r") for k in ("hits", "step_deposit", "label")]
                files[(run, sf)] = handles
                for x in handles[:2]:
                    io.require_format(x)
                ids = io.event_ids(handles[0])
                if not all(np.array_equal(ids, io.event_ids(x)) for x in handles[1:]):
                    raise ValueError(f"{paths['hits']} and its step_deposit / label files hold different events")
                files[(run, sf)] = handles + [{int(e): i for i, e in enumerate(ids)}, sensor]
                c = handles[0]["config"].attrs
                sim[f"{run}/{sf}"] = {k: (c[k].item() if hasattr(c[k], "item") else str(c[k]))
                                      for k in ("production_version", "git_commit", "git_dirty") if k in c}
            fh, fd, fl, pos, sensor = files[(run, sf)]
            if ev not in pos:
                raise KeyError(f"{run}/{sf}: no event {ev}")
            hits_ev = io.entry(fh, pos[ev], ev)
            job = int(hits_ev.attrs["job_id"])
            if job not in step_files:
                step_files[job] = h5py.File(io.step_file(sensor, job), "r")
            threshold.add(float(hits_ev.attrs["threshold"]))
            records.append(event_record(hits_ev, io.entry(fd, pos[ev], ev), io.entry(fl, pos[ev], ev),
                                        read_steps(step_files[job], hits_ev.attrs["job_event"], ev), grid))
    finally:
        for handles in files.values():
            for x in handles[:3]:
                x.close()
        for x in step_files.values():
            x.close()
    if len(threshold) > 1:
        raise ValueError(f"{coeff_shard}: hits written with different sample thresholds {sorted(threshold)}")
    label = dict(LABEL, hits_threshold=threshold.pop() if threshold else None)
    write_shard(out, ident, records, grid=grid, label=label,
                provenance=dict(code=code_version(), coeff_shard=os.path.basename(str(coeff_shard)), sim=sim))
    n = sum(len(r["key"]) for r in records)
    return out, f"{len(records)} events, {n:,} cells ({grid})"


def derive_shard(src, out, grid):
    """Write the cells file ``src`` summed onto the coarser ``grid`` (:func:`aggregate`) to
    ``out``; ``(path, message)``. Same events, order and identity; the label is ``src``'s, the
    provenance names it. An existing ``out`` on that grid is kept."""
    from helix.core.coeff_event import code_version
    grid = Grid(*grid)
    if os.path.exists(out):
        with h5py.File(out, "r") as f:
            have = require_format(f["config"], out)
        if have != grid:
            raise ValueError(f"{out} exists on grid {have}, not {grid}")
        return out, "exists"
    with h5py.File(src, "r") as f:
        have = require_format(f["config"], str(src))
        ident = read_ident(f)
        label = json.loads(_text([f["config"].attrs["label_json"]])[0])
        prov = json.loads(_text([f["config"].attrs["provenance_json"]])[0])
        records = [as_stored(aggregate(read_event(f, i), grid)) for i in range(len(ident["event"]))]
    label["grid"] = f"summed from the {have} truth (helix.data.cells.aggregate)"
    write_shard(out, ident, records, grid=grid, label=label,
                provenance=dict(code=code_version(), derived_from=dict(file=os.path.basename(str(src)),
                                                                        grid=str(have), provenance=prov)))
    return out, f"{len(records)} events, {sum(len(r['key']) for r in records):,} cells ({have} -> {grid})"


# ------------------------------------------------------------------------------------------- read
def read_event(f, pos, columns=None):
    """Event at write position ``pos`` of an open cells file -> a record (:data:`SCHEMA` names;
    ``columns`` of them, plus ``key``, when given: training reads ``key`` and ``q`` only) and its
    ``grid`` (the file's), without cells whose key is not a real cell (:func:`valid_cells`)."""
    want = None if columns is None else set(columns) | {"key"}
    out = {"grid": read_grid(f["config"], f.filename)}
    for grp in GROUPS:
        cols = [(col, name) for g, col, name, _ in SCHEMA if g == grp and (want is None or name in want)]
        if cols:
            off = f[grp]["event_offset"]
            a, b = int(off[pos]), int(off[pos + 1])
            for col, name in cols:
                out[name] = f[grp][col][a:b]
    return valid_cells(out)


def valid_cells(rec, gids=None, n_wires=None, n_ticks=None):
    """``rec`` without cells that are not on a plane. Always: keys that pack a negative value -- a
    fine wire below 0 or a tick below -4096 -- which unkey reads as plane -1 and every key consumer
    refuses (:func:`helix.model.tokenize.cell_key`). With the event's planes (``gids`` and their
    ``n_wires``, the raw tick span ``n_ticks``, all from the paired coeff shard): also cells on no
    plane of the event, beyond its last wire, or outside [0, n_ticks) -- in wires and ticks, on
    the record's own grid (``rec["grid"]``). d1m's first truth build wrote
    such cells in ONE event of 200,000 (sim_wire_cells_0664 event 112): 368 with negative keys, and
    16,333 on plane 3 at fine wires up to 16,374 against 984, 12.8% of that event's charge; the
    negative ones stopped every denoiser run that drew the event. ``ct_cell`` rows of dropped cells
    go; the rest are renumbered. Columns ``rec`` does not carry are left out."""
    key = np.asarray(rec["key"])
    ok = key >= 0
    if gids is not None:
        g, w, t = unkey(np.where(ok, key, 0))
        gids, nw = np.asarray(gids, np.int64), np.asarray(n_wires, np.int64)
        pos = np.searchsorted(gids, g) if np.all(np.diff(gids) > 0) else np.array([np.flatnonzero(gids == x)[0] if (gids == x).any() else len(gids) for x in g], np.int64)
        on = pos < len(gids)
        lim = np.where(on, nw[np.minimum(pos, len(gids) - 1)], 0)
        on &= gids[np.minimum(pos, len(gids) - 1)] == g
        grid = grid_of(rec)
        ok &= on & (w * grid.fw < lim) & (t >= 0)
        if n_ticks is not None:
            ok &= t * grid.ft < int(n_ticks)
    if ok.all():
        return rec
    out = dict(rec)
    for name in ("key", "q", "dom_frac", "dom_y", "dom_z"):
        if name in rec:
            out[name] = np.asarray(rec[name])[ok]
    if "ct_cell" in rec:
        new = np.cumsum(ok) - 1                                 # old cell row -> new row
        ct = np.asarray(rec["ct_cell"], np.int64)
        keep = ok[ct]
        out["ct_cell"] = new[ct[keep]].astype(np.asarray(rec["ct_cell"]).dtype)
        for name in ("ct_track", "ct_q"):
            if name in rec:
                out[name] = np.asarray(rec[name])[keep]
    return out
