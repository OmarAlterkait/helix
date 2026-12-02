"""What the suite shares: the external paths it validates against, and synthetic inputs.

Sections:

* paths -- the data roots, through :mod:`helix.paths` (a collection-time skip names what
  is missing);
* a synthetic JAXTPC campaign task (``write_task``);
* coefficient shards from per-event dicts, through the codec (``write_coeff_shard``);
* plane images through :func:`helix.build.build` (``PlanesSource``, ``build_corpus``).

Each section keeps its own explanation below. Imported as ``_fixtures`` (tests/ has no
``__init__.py``; see conftest.py for why not ``tests._fixtures``). torch-free: conftest
imports it. The numpy noise reference, which needs ``helix.tpc.noise``, is
``tests/_noise_reference.py``.
"""
import os
import json
from pathlib import Path

import h5py
import numpy as np

from helix import paths as _hpaths
from helix.core import coeff_io
from helix.core.coeff_event import BasisDescriptor, CoeffEvent
from helix.build import build


# ---- paths -------------------------------------------------------------------------------

# External paths the suite validates against, in one place and overridable.
#
# Hardcoded absolute paths spread over test files are quiet in two ways: a test
# can keep validating against an unversioned external tree without anyone
# noticing, and on a machine without the path it skips, and a skip for "the data is
# not here" looks exactly like a skip for "this machine has no GPU". Nothing
# distinguishes a suite that checked nothing from one that checked everything.
#
# pimm-data solved this with ``*_DATA_ROOT`` env vars plus a collection-time skip;
# this mirrors it. Defaults preserve today's behaviour exactly, so nothing changes
# unless an env var is set.
#
#     HELIX_PIMM_ROOT       the pimm checkout the config/step contracts import
#     HELIX_CORPUS          a built coeff corpus
#     HELIX_SIM_ROOT        the JAXTPC wire campaign's data directory (<campaign>/data)
#

def _opt(name):
    """A root's value, or "" when this site does not configure it.

    ALWAYS via helix.paths, never a second default. Every entry here used to
    carry its own copy of an S3DF literal, and one of them had already drifted
    (see CORPUS below). "" rather than None so the `os.path.isdir(...)` guards
    that gate every real-data test keep working unchanged -- isdir("") is False.

    `resolve`, not `root`: root() RAISES on an unconfigured root, and this module
    is imported at COLLECTION time. A raise here would turn "this machine has no
    corpus" into an error that hides the entire suite, which is the opposite of
    what these guards are for.
    """
    value, _src = _hpaths.resolve(name)
    return str(value) if value is not None else ""


#: pimm checkout providing the trainer/registry the contract tests import.
PIMM_ROOT = _opt("HELIX_PIMM_ROOT")

#: A built coefficient corpus (noisy + clean shard families).
#
#: Resolved by :mod:`helix.paths`, not redeclared here. This used to carry its
#: OWN default -- and a different one: the pre-tau `coeff_tpc` vintage, while
#: helix.paths said `coeff_tpc_r1`. One env var, two values, and two KINDS of
#: value (a run dir here, a corpus root there). Both corpora are real, both read
#: cleanly, and they differ in the coherent-removal gate (r1 records tau=0.05),
#: so the wrong one is a plausible wrong answer rather than a crash.
CORPUS = _opt("HELIX_CORPUS")

#: The JAXTPC wire campaign the corpus is built from. Each test picks its own task beneath
#: it, so this is a ROOT, not one file.
SIM_ROOT = _opt("HELIX_SIM_ROOT")

#: The task the real-data tests read: it holds an event with an empty volume (entry 202).
SIM_GROUP, SIM_TASK = "j000000", "jaxtpc_wire_j000085-000089"


def sim_file(kind="sensor", group=SIM_GROUP, task=SIM_TASK):
    """One task's ``kind`` (sensor / hits / step_deposit / label) file beneath :data:`SIM_ROOT`."""
    from helix.tpc import io
    sensor = os.path.join(SIM_ROOT, io.STAGE, group, task, "sensor", f"sim_wire_sensor_{task}.h5")
    return io.task_files(sensor)[kind]


def describe():
    """``{name: (path, exists)}`` — so a skip can say WHICH input was missing."""
    return {n: (p, os.path.exists(p)) for n, p in (
        ("PIMM_ROOT", PIMM_ROOT), ("CORPUS", CORPUS),
        ("SIM_ROOT", SIM_ROOT))}


# ---- a synthetic JAXTPC campaign task ----------------------------------------------------

# A synthetic JAXTPC wire campaign task in the layout and format of ``doraemon_2026_f3_10k``
# (format 3, helix/tpc/io.py), small enough for a test. Under the campaign's data directory:
#
#     jaxtpc_wire/<group>/<task>/{sensor,hits,step_deposit}/sim_wire_{kind}_<task>.h5
#     supera_wire/<group>/supera_wire_<jobs>/supera_wire_<jobs>.h5     pysupera's labels
#     edepsim/<group>/edepsim_j<job>-<job>_step.h5                      edep-sim's steps, per job
#
# The wire-stage files have ``/config`` (format_version 3, production_version, git_commit), and
# every file ``/dprod/events`` and ``entry_NNNNNN`` groups carrying the campaign identity
# (event_id, job_id, job_event); a step file's entries are its job's events. The sensor holds per
# volume and plane a sparse digitized readout (delta-encoded COO, raw ADC = pedestal + signal).
# Per volume, tracks of one to three JAXTPC groups each: a group's steps are consecutive edep-sim
# rows (``step_deposit``: ``step_index`` diff-coded, ``group_runs``, ``charge``), with steps in no
# volume between them; ``hits`` per plane one block per group, scattered over the plane, some
# tracks on top of one another so cells hold charge from several tracks, and one group's samples
# may land on the same pixel more than once. The label gives each group a fragment: a track's own,
# none (-1) for every 7th track, and one group of every 6th multi-group track another fragment
# (a track split between fragments); instances, semantic types and PDGs drawn.
#
# An (entry, volume) listed in ``empty`` has nothing deposited, written as the simulator writes
# it: sensor plane groups with no datasets and no attrs; hits planes, step_deposit and label
# volume with zero-length datasets.
#

CAMPAIGN = "test_campaign"
N_TICKS = 64
PLANES = ("U", "V", "Y")
N_WIRES = {"U": 40, "V": 40, "Y": 30}
PEDESTAL = {"U": 1843, "V": 1843, "Y": 410}
EVENTS_PER_JOB = 200
SCALE = 0.625                          # hits charge unit (e-)

#: pdg codes the fixture's particles draw from: the five PID classes (one sign-flipped) and one
#: outside them (a kaon -> pid -1)
PDGS = (22, 11, 13, -13, 211, 2212, 321)


def task_name(first_job, n_jobs=5):
    return f"jaxtpc_wire_j{first_job:06d}-{first_job + n_jobs - 1:06d}"


def _config(f, n_volumes, kind):
    cfg = f.create_group("config")
    cfg.attrs.update(format_version=3, production_version=CAMPAIGN, git_commit="abc", git_dirty=False,
                     readout_type="wire", n_volumes=n_volumes, role=kind)
    cfg["num_wires"] = np.array([[N_WIRES[p] for p in PLANES]] * n_volumes, np.int32)
    cfg["pedestals"] = np.array([[PEDESTAL[p] for p in PLANES]] * n_volumes, np.int32)
    if kind == "sensor":
        cfg.attrs["num_time_steps"] = N_TICKS


def _ident(f, ids):
    ev = f.create_group("dprod").create_group("events")
    ev["event_id"], ev["job_id"], ev["job_event"] = ids, ids // EVENTS_PER_JOB, ids % EVENTS_PER_JOB


def _hits_plane(pg, rng, centres):
    """One hits plane group from ``[(group (0-based), cw, ct)]``."""
    cw, ct, gid, sz, ow, ot, q = [], [], [], [], [], [], []
    for g, w, t in centres:
        n = int(rng.integers(3, 40))
        cw.append(w); ct.append(t); gid.append(g + 1); sz.append(n)
        ow.append(rng.integers(-3, 4, n)); ot.append(rng.integers(-12, 13, n)); q.append(rng.integers(16, 4000, n))
    cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)  # noqa: E731
    pg["group_center_wire"], pg["group_center_time"] = np.array(cw, np.int16), np.array(ct, np.int16)
    pg["group_ids"], pg["group_sizes"] = np.array(gid, np.int32), np.array(sz, np.uint16)
    pg["offset_wire"], pg["offset_time"] = cat(ow, np.int8), cat(ot, np.int8)
    pg["charge"] = cat(q, np.int32)
    pg["charge"].attrs.update(scale_factor=SCALE, units="electron")
    pg.attrs["n_entries"] = int(sum(sz))


def _sensor_plane(rng, g, p):
    """A sparse plane: sorted unique (wire, tick), signal >= 3 ADC; returns its dense truth."""
    flat = np.sort(rng.choice(N_WIRES[p] * N_TICKS, size=25, replace=False))
    wire, time = np.divmod(flat, N_TICKS)
    signal = rng.integers(3, 300, size=flat.size)
    g["delta_wire"] = np.diff(wire, prepend=wire[0]).astype(np.int16)
    g["delta_time"] = np.diff(time, prepend=time[0]).astype(np.int16)
    g["values"] = (signal + PEDESTAL[p]).astype(np.uint16)
    g.attrs.update(wire_start=int(wire[0]), time_start=int(time[0]), pedestal=PEDESTAL[p], n_pixels=flat.size)
    dense = np.zeros((N_WIRES[p], N_TICKS), np.float32)
    dense[wire, time] = signal
    return dense


def write_task(root, group="j000000", first_job=0, n_events=3, seed=0, n_volumes=2, n_tracks=30, empty=()):
    """One task of jobs ``first_job ..`` holding campaign events ``first_job * 200 ..``, under the
    campaign data directory ``root``.

    Returns ``dict(sensor=, hits=, step_deposit=, label=, steps={job: path},
    truth={(entry, label): dense pedestal-subtracted image})``.
    """
    rng = np.random.default_rng(seed)
    task = task_name(first_job)
    jobs = task.split("_", 2)[2]
    paths = {k: os.path.join(root, "jaxtpc_wire", group, task, k, f"sim_wire_{k}_{task}.h5")
             for k in ("sensor", "hits", "step_deposit")}
    paths["label"] = os.path.join(root, "supera_wire", group, f"supera_wire_{jobs}", f"supera_wire_{jobs}.h5")
    for p in paths.values():
        os.makedirs(os.path.dirname(p), exist_ok=True)
    os.makedirs(os.path.join(root, "edepsim", group), exist_ok=True)
    first = first_job * EVENTS_PER_JOB
    ids = np.arange(first, first + n_events, dtype=np.int64)
    truth, steps, sfiles = {}, {}, {}
    fe, fh, fd, fl = (h5py.File(paths[k], "w") for k in ("sensor", "hits", "step_deposit", "label"))
    try:
        for kind, f in (("sensor", fe), ("hits", fh), ("step_deposit", fd)):
            _config(f, n_volumes, kind)
        for f in (fe, fh, fd, fl):
            _ident(f, ids)
        fl.attrs.update(layout="label", readout_type="wire")
        for pos, eid in enumerate(ids.tolist()):
            job, jev = eid // EVENTS_PER_JOB, eid % EVENTS_PER_JOB
            ee, eh, ed, el = (f.create_group(f"entry_{pos:06d}") for f in (fe, fh, fd, fl))
            for g in (ee, eh, ed, el):
                g.attrs.update(event_id=eid, job_id=job, job_event=jev)
            for g in (ee, eh, ed):
                g.attrs.update(source_index=(eid - first) // EVENTS_PER_JOB, source_event_idx=jev, n_volumes=n_volumes)
            eh.attrs["threshold"] = 10.0
            st_tid, st_de, st_pos = [], [], []                       # the event's edep-sim steps
            n_frag, g_frag_all = 0, []

            def no_volume_steps(k):
                st_tid.extend(rng.integers(0, 10_000, k).tolist()); st_de.extend(rng.uniform(0, 0.05, k).tolist())
                st_pos.extend(rng.uniform(-3000, 3000, (k, 3)).tolist())

            for v in range(n_volumes):
                se, hv = ee.create_group(f"volume_{v}"), eh.create_group(f"volume_{v}")
                dv, lv = ed.create_group(f"volume_{v}"), el.create_group(f"volume_{v}")
                if (pos, v) in empty:
                    for p in PLANES:
                        se.create_group(p)
                        truth[(pos, f"volume_{v}_{p}")] = np.zeros((N_WIRES[p], N_TICKS), np.float32)
                        _hits_plane(hv.create_group(p), rng, [])
                    for k, dt in (("step_index", np.uint32), ("group_runs", np.uint16), ("charge", np.float32),
                                  ("photons", np.float32), ("in_window", np.uint8)):
                        dv[k] = np.zeros(0, dt)
                    dv.attrs["n_steps"] = 0
                    lv["fragment_id"], lv["is_le"] = np.zeros(0, np.int32), np.zeros(0, bool)
                    continue
                for p in PLANES:
                    truth[(pos, f"volume_{v}_{p}")] = _sensor_plane(rng, se.create_group(p), p)
                rows, runs, g_frag, centres = [], [], [], {p: [] for p in PLANES}
                n_groups = 0
                for trk in range(n_tracks):
                    tid = int(rng.integers(0, 10_000))
                    frag = -1 if trk % 7 == 0 else n_frag
                    n_frag += frag >= 0
                    if trk % 5 == 4 and centres["U"]:                 # on top of the previous track
                        base = {p: centres[p][-1][1:] for p in PLANES}
                    else:
                        base = {p: (int(rng.integers(40, 900)), int(rng.integers(200, 3000))) for p in PLANES}
                    k_groups = int(rng.integers(1, 4))
                    for j in range(k_groups):
                        if rng.random() < 0.3:
                            no_volume_steps(int(rng.integers(1, 3)))
                        k = int(rng.integers(1, 7))
                        rows += list(range(len(st_tid), len(st_tid) + k)); runs.append(k)
                        st_tid.extend([tid] * k); st_de.extend(rng.uniform(0, 0.05, k).tolist())
                        st_pos.extend(rng.uniform(-2000, 2000, (k, 3)).tolist())
                        split = trk % 6 == 5 and j == k_groups - 1 and k_groups > 1 and frag >= 0
                        g_frag.append(n_frag if split else frag)
                        n_frag += split
                        for p in PLANES:
                            centres[p].append((n_groups, base[p][0] + int(rng.integers(-2, 3)),
                                               base[p][1] + int(rng.integers(-8, 9))))
                        n_groups += 1
                rows = np.array(rows, np.int64)
                dv["step_index"] = np.diff(rows, prepend=0).astype(np.uint32)
                dv["group_runs"] = np.array(runs, np.uint16)
                dv["charge"] = rng.uniform(0, 5000, len(rows)).astype(np.float32)
                dv["photons"] = rng.uniform(0, 5000, len(rows)).astype(np.float32)
                dv["in_window"] = np.full(len(rows), 7, np.uint8)
                dv.attrs["n_steps"] = len(rows)
                lv["fragment_id"] = np.array(g_frag, np.int32)
                lv["is_le"] = np.zeros(len(g_frag), bool)
                g_frag_all += g_frag
                for p in PLANES:
                    _hits_plane(hv.create_group(p), rng, centres[p])
            no_volume_steps(2)
            n = n_frag
            part = el.create_group("particles")
            part["id"] = np.arange(n, dtype=np.int32)
            part["frag_sem_type"] = rng.integers(1, 6, n).astype(np.int8)
            inst = np.arange(n, dtype=np.int32)
            inst[1::4] = inst[0:-1:4][:len(inst[1::4])]              # some fragments share an instance
            part["frag_inst_id"] = inst
            part["inst_sem_type"] = np.where(inst == np.arange(n), rng.integers(1, 6, n), -1).astype(np.int8)
            part["pdg"] = rng.choice(PDGS, n).astype(np.int32)
            if job not in steps:
                steps[job] = os.path.join(root, "edepsim", group, f"edepsim_j{job:06d}-{job:06d}_step.h5")
                sfiles[job] = h5py.File(steps[job], "w")
                _ident(sfiles[job], np.arange(job * EVENTS_PER_JOB, (job + 1) * EVENTS_PER_JOB, dtype=np.int64))
            es = sfiles[job].create_group(f"entry_{jev:06d}")
            es.attrs.update(event_id=eid, job_id=job, job_event=jev)
            es["track_id"] = np.array(st_tid, np.int32)
            es["de"] = np.array(st_de, np.float32)
            es["positions"] = np.array(st_pos, np.float32).reshape(-1, 3)
    finally:
        for f in (fe, fh, fd, fl, *sfiles.values()):
            f.close()
    return dict(paths, steps=steps, truth=truth)


def write_geometry(path, n_volumes=2):
    """A plane registry (helix/tpc/readout.py) of the fixture's planes."""
    import json
    planes = {f"volume_{v}_{p}": dict(n_wires=N_WIRES[p], pedestal=PEDESTAL[p], wire_lengths_m=2.0)
              for v in range(n_volumes) for p in PLANES}
    with open(path, "w") as fh:
        json.dump(dict(detector="test", num_time_steps=N_TICKS, sampling_rate_hz=2e6, planes=planes), fh)
    return str(path)


# ---- coefficient shards for reader tests -------------------------------------------------

def write_coeff_shard(path, events, *, band_lengths, gids, n_wires, basis_attrs, norm_sigma=None,
                      dataset_name="", file_index=0, noise=None, provenance=None):
    """A coefficient shard from per-event dicts (``band, plane_gid, wire, tau, value,
    sigma_threshold, run, source_file, event``), written by :func:`helix.core.coeff_io.write_coeff_shard`.
    ``basis_attrs`` are the ``/config`` basis attrs (wavelet, dwt_level, dwt_mode, n_ticks_raw, pad,
    sigma_norm, removal_json, threshold_json)."""
    a = basis_attrs
    basis = BasisDescriptor(wavelet=str(a["wavelet"]), level=int(a["dwt_level"]), mode=str(a["dwt_mode"]),
                            n_ticks_raw=int(a["n_ticks_raw"]), pad=int(a["pad"]),
                            band_lengths=tuple(int(x) for x in band_lengths),
                            removal=json.loads(a.get("removal_json", "{}")),
                            threshold=json.loads(a.get("threshold_json", "{}")), sigma_norm=float(a["sigma_norm"]))
    ces = [CoeffEvent(band=np.asarray(e["band"], np.uint8), plane_gid=np.asarray(e["plane_gid"], np.int32),
                      wire=np.asarray(e["wire"], np.int32), tau=np.asarray(e["tau"], np.int32),
                      value=np.asarray(e["value"], np.float32), gids=np.asarray(gids, np.int32),
                      n_wires=np.asarray(n_wires, np.int32),
                      sigma_threshold=np.asarray(e["sigma_threshold"], np.float32), basis=basis,
                      run=e.get("run", ""), source_file=e.get("source_file", ""), event=int(e.get("event", -1)))
           for e in events]
    coeff_io.write_coeff_shard(path, ces, dataset_name=dataset_name, file_index=file_index,
                               norm_sigma=norm_sigma, noise=noise, provenance=provenance)


# ---- plane images through helix.build ----------------------------------------------------

class PlanesSource:
    """A source with no reader, so a test controls the input exactly. ``events``: ints, or
    (source_file, event[, noise_seed]); ``plane_fn(event) -> {gid: (wires, ticks)}`` noisy images."""

    systems = ()

    def __init__(self, events, plane_fn, *, run="", noise=None, provenance=None):
        self.events_, self.plane_fn, self.run = list(events), plane_fn, run
        self.attrs = dict(noise=noise, provenance=provenance)

    def __len__(self):
        return len(self.events_)

    def bind(self, chain):
        pass

    def shard_attrs(self):
        return dict(self.attrs)

    def events(self, indices, workers):
        for k in indices:
            e = self.events_[k]
            src, ev, seed = (e[0], e[1], e[2] if len(e) > 2 else -1) if isinstance(e, (tuple, list)) else ("", e, -1)
            ident = dict(run=self.run, source_file=src, event=int(ev))
            if seed >= 0:
                ident["noise_seed"] = int(seed)
            yield dict(ident=ident, planes=self.plane_fn(ev))


def build_corpus(events, plane_fn, chain, out_dir, *, dataset_name="cx", run="", norm_sigma=None,
                 noise=None, provenance=None):
    """Build one shard ``out_dir/<dataset_name>_coeff_0000.h5``; returns its events read back
    and its norm_sigma."""
    src = PlanesSource(events, plane_fn, run=run, noise=noise, provenance=provenance)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    build(src, str(Path(out_dir) / dataset_name), indices=list(range(len(src))), chain=chain,
          events_per_shard=len(src), norm_sigma=norm_sigma)
    p = Path(out_dir) / f"{dataset_name}_coeff_0000.h5"
    with h5py.File(p, "r") as f:
        norm = f["config"]["norm_sigma"][:]
    return coeff_io.read_coeff_shard(p), norm
