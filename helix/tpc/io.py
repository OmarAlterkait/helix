"""Readers for a JAXTPC wire production campaign (format 3), e.g. ``doraemon_2026_f3_10k``.

The campaign's ``data/`` directory (``HELIX_SIM_ROOT``) holds one directory per stage::

    jaxtpc_wire/<group>/<task>/{sensor,hits,step_deposit}/sim_wire_{kind}_<task>.h5
    supera_wire/<group>/supera_wire_<jobs>/supera_wire_<jobs>.h5      pysupera's labels
    edepsim/<group>/edepsim_j<job>-<job>_step.h5                       edep-sim's steps, per job

        group  ``j00X000``, the tasks of 1000 consecutive generator jobs
        task   ``jaxtpc_wire_<jobs>``, jobs = ``jAAAAAA-BBBBBB`` (``merge`` consecutive jobs)

Every wire-stage file::

    /config         attrs: format_version (3), production_version (the campaign), git_commit,
                    num_time_steps, readout_type, detector_config_yaml, ... ; tables num_wires,
                    pedestals (n_volumes, 3)
    /dprod/events   event_id, job_id, job_event (n_entries,): entry i's identity, in entry order
    entry_NNNNNN/   one event; attrs event_id (unique in the campaign), job_id, job_event, ...

A sensor entry holds per ``volume_V/<P>`` (P = U, V, Y) the digitized readout as delta-encoded
sparse COO: ``delta_wire``, ``delta_time`` (int16), ``values`` (uint16 raw ADC = pedestal +
signal) with attrs ``wire_start``, ``time_start``, ``pedestal``, ``n_pixels``. A volume with
nothing deposited is written as plane groups with no datasets and no attrs: zero hits. The
label file has ``/dprod/events`` and the same entries, no ``/config``; an edep-sim step file
holds its job's events, ``entry_<job_event>``.

The truth chain (:mod:`helix.data.cells`): a hits sample's group (``group_ids``, 1-based) ->
``step_deposit`` group (run ``g-1`` of ``group_runs``) -> its edep-sim step rows
(``step_index``, diff-coded) and pysupera's fragment (label ``volume_V/fragment_id[g-1]``).

Plane labels are ``volume_{V}_{P}``; the plane id is ``V * 3 + {U: 0, V: 1, Y: 2}``. Everything
here reads the files themselves: no external configuration. The production files are compressed
with an HDF5 plugin filter (blosc), so ``hdf5plugin`` must be importable to read values. Other
formats are not read.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

try:                       # registers HDF5 compression filters (production files)
    import hdf5plugin      # noqa: F401
except ImportError:        # synthetic/uncompressed files still work without it
    pass

from helix.tpc.readout import canonical_plane_gid

FORMAT_VERSION = 3
PLANES = ("U", "V", "Y")
STAGE = "jaxtpc_wire"
KINDS = ("sensor", "hits", "step_deposit")


def entry_key(pos: int) -> str:
    """The group of entry ``pos`` (its position in the file)."""
    return f"entry_{int(pos):06d}"


def require_format(f: h5py.File):
    """Refuse a file that is not a format-3 wire production file of a campaign."""
    cfg = f.get("config")
    version = None if cfg is None else cfg.attrs.get("format_version")
    if version is None or int(version) != FORMAT_VERSION:
        raise ValueError(f"{f.filename}: not a JAXTPC format-{FORMAT_VERSION} production file "
                         f"(format_version {version})")
    if str(cfg.attrs.get("readout_type", "wire")) != "wire":
        raise ValueError(f"{f.filename}: helix.tpc reads wire readout only; pixel files are the "
                         "point-cloud path -- load them via pimm-data.")
    if "dprod" not in f:
        raise ValueError(f"{f.filename}: no /dprod/events, so no campaign event identity")


def event_ids(f: h5py.File) -> np.ndarray:
    """The campaign event id of every entry, in entry order (``/dprod/events/event_id``)."""
    return f["dprod"]["events"]["event_id"][:].astype(np.int64)


def entry(f: h5py.File, pos: int, event_id: int) -> h5py.Group:
    """Entry ``pos``, checked to be campaign event ``event_id``."""
    g = f[entry_key(pos)]
    if int(g.attrs["event_id"]) != int(event_id):
        raise ValueError(f"{f.filename}: {entry_key(pos)} is event {int(g.attrs['event_id'])}, "
                         f"/dprod/events says {int(event_id)}")
    return g


def task_files(sensor_file) -> dict:
    """``{sensor, hits, step_deposit, label}``: the files of the task a sensor file belongs to
    (``label``: pysupera's, under the campaign's ``supera_wire`` stage)."""
    p = Path(sensor_file)
    task = p.parent.parent
    out = {k: str(task / k / p.name.replace("_sensor_", f"_{k}_")) for k in KINDS}
    jobs = task.name.split("_", 2)[2]                            # jaxtpc_wire_<jobs>
    data, group = task.parents[2], task.parent.name
    out["label"] = str(data / "supera_wire" / group / f"supera_wire_{jobs}" / f"supera_wire_{jobs}.h5")
    return out


def step_file(sensor_file, job_id: int) -> str:
    """The edep-sim step file of generator job ``job_id``, in the campaign of ``sensor_file``."""
    task = Path(sensor_file).parent.parent
    return str(task.parents[2] / "edepsim" / task.parent.name / f"edepsim_j{int(job_id):06d}-{int(job_id):06d}_step.h5")


def sensor_path(root, group, source_file) -> str:
    """The sensor file ``source_file`` (a file name) of group ``group`` under the campaign's
    ``data/`` directory ``root``."""
    task = Path(source_file).stem.split("_sensor_", 1)[1]
    return str(Path(root) / STAGE / group / task / "sensor" / source_file)


@dataclass(frozen=True, eq=False)
class SensorLayout:
    """A sensor file's readout layout: what the reader and the TPC chain need.

    ``plane_labels``   ``volume_{V}_{P}``, volume-major, U V Y;
    ``num_time_steps`` ticks per plane;
    ``pedestals``      ``{plane type: ADC}`` (U / V / Y);
    ``num_wires``      (n_volumes, 3) ``/config/num_wires``: the chain's layout readout
                       (:func:`helix.tpc.chain.sim_config`);
    ``campaign``       ``/config`` production_version.
    """
    plane_labels: tuple
    num_time_steps: int
    pedestals: dict
    num_wires: np.ndarray
    campaign: str = ""

    def pedestal(self, plane_label) -> int:
        return int(self.pedestals[plane_label.rsplit("_", 1)[1]])

    def n_wires(self, plane_label) -> int:
        v, p = _split_label(plane_label)
        return int(self.num_wires[v, PLANES.index(p)])

    def plane_gid(self, plane_label) -> int:
        """Canonical plane id ``volume * 3 + {U: 0, V: 1, Y: 2}`` (pimm-data's;
        :func:`helix.tpc.readout.canonical_plane_gid`)."""
        v, p = _split_label(plane_label)
        return canonical_plane_gid(v, PLANES.index(p))


def _split_label(plane_label):
    """``'volume_1_V'`` -> (1, 'V')."""
    vol, plane = plane_label.rsplit("_", 1)
    return int(vol.split("_")[1]), plane


def sensor_layout(path) -> SensorLayout:
    """The :class:`SensorLayout` of a sensor file, from its ``/config``."""
    with h5py.File(path, "r") as f:
        require_format(f)
        cfg = f["config"]
        nw = np.asarray(cfg["num_wires"][:], np.int32)
        ped = np.asarray(cfg["pedestals"][:], np.int64)
        if nw.ndim != 2 or nw.shape[1] != len(PLANES) or ped.shape != nw.shape:
            raise ValueError(f"{path}: num_wires {nw.shape} / pedestals {ped.shape} are not (n_volumes, 3)")
        if (ped != ped[:1]).any():
            raise ValueError(f"{path}: pedestals differ between volumes: {ped.tolist()}")
        return SensorLayout(
            plane_labels=tuple(f"volume_{v}_{p}" for v in range(nw.shape[0]) for p in PLANES),
            num_time_steps=int(cfg.attrs["num_time_steps"]),
            pedestals={p: int(ped[0, i]) for i, p in enumerate(PLANES)},
            num_wires=nw, campaign=str(cfg.attrs.get("production_version", "")))


def read_event_coo(evt: h5py.Group, layout: SensorLayout) -> dict:
    """One sensor entry -> ``{label: (wire, time, value)}`` for every plane of the layout, as sparse
    COO: int32 wire and tick, float32 pedestal-subtracted ADC. An empty plane is zero hits."""
    out = {}
    for label in layout.plane_labels:
        v, p = _split_label(label)
        g = evt[f"volume_{v}"][p]
        if "values" not in g:                       # nothing deposited in this volume
            z = np.zeros(0, np.int32)
            out[label] = (z, z.copy(), np.zeros(0, np.float32))
            continue
        wire = np.cumsum(g["delta_wire"][:], dtype=np.int32) + np.int32(g.attrs["wire_start"])
        time = np.cumsum(g["delta_time"][:], dtype=np.int32) + np.int32(g.attrs["time_start"])
        value = g["values"][:].astype(np.float32) - np.float32(g.attrs["pedestal"])
        out[label] = (wire, time, value)
    return out


def read_event(path, pos: int, layout: SensorLayout | None = None) -> dict:
    """Entry ``pos`` of a sensor file -> ``{label: (n_wires, n_ticks) float32}`` dense
    pedestal-subtracted images (:func:`read_event_coo`, scattered)."""
    layout = layout or sensor_layout(path)
    with h5py.File(path, "r") as f:
        coo = read_event_coo(f[entry_key(pos)], layout)
    planes = {}
    for label, (w, t, v) in coo.items():
        img = np.zeros((layout.n_wires(label), layout.num_time_steps), np.float32)
        img[w, t] = v
        planes[label] = img
    return planes
