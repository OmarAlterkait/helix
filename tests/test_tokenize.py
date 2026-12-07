"""helix.model.tokenize: rows to tokens, and the cell key and event-name hash it packs
(regressions that once produced a wrong number without failing)."""
import os
import hashlib
import re
from pathlib import Path

import numpy as np
import pytest

from helix.model.tokenize import (assemble, PatchConfig, sigma_for_rows, tick_of_tau,
                                  unpack_cell_key)


# ---- rows to tokens ----------------------------------------------------------------------

# The patch tokenizer: geometry, normalisation, the transform and its keys. The geometry is stated
# independently of ``assemble`` below (test_every_coefficient_lands_in_exactly_one_token_slot).

LENS_T = np.array([271, 271, 542, 1084])


def _unique(band, gid, wire, tau, *rest):
    """Drop rows sharing a ``(gid, band, wire, tau)``.

    A real CoeffEvent cannot contain duplicate coordinates — it is built by
    compacting the nonzeros of a dense band, which emits each position once — so
    a fixture that collides is unfaithful, not a bug to tolerate. ``assemble``
    rejects duplicates (they would be silently overwritten in the token grid).
    """
    key = (gid.astype(np.int64) << 44) | (band.astype(np.int64) << 40) \
        | (wire.astype(np.int64) << 20) | tau.astype(np.int64)
    _, keep = np.unique(key, return_index=True)
    keep = np.sort(keep)
    return (band[keep], gid[keep], wire[keep], tau[keep]) + tuple(r[keep] for r in rest)


def _rows(seed=0, n=4000, gids=(0, 1, 2, 3, 4, 5), nw=1969):
    """Random coefficient rows + the per-(gid,band) sigma table."""
    rng = np.random.default_rng(seed)
    band = rng.integers(0, 4, n)
    gid = rng.choice(np.asarray(gids), n)
    wire = rng.integers(0, nw, n)
    tau = np.array([rng.integers(0, LENS_T[b]) for b in band])
    raw = (rng.standard_normal(n) * 6.0).astype(np.float32)
    sigma = (rng.uniform(0.8, 4.0, (len(gids), 4))).astype(np.float32)
    band, gid, wire, tau, raw = _unique(band, gid, wire, tau, raw)
    return band, gid, wire, tau, raw, sigma


def test_the_patch_shape_is_written_never_defaulted():
    """A run's tokenizer cfg names its patch shape; a missing cfg or one without ``pw`` / ``tt``
    is refused, not read as the default geometry."""
    from helix.model.tokenize import CoeffTokenize, patch_config
    for bad in (None, dict(), dict(pw=8)):
        with pytest.raises(ValueError):
            patch_config(bad)
        with pytest.raises(ValueError):
            CoeffTokenize(cfg=bad)
    assert PatchConfig() == patch_config(dict(pw=8, tt=32)) and PatchConfig().n_slot == 128
    with pytest.raises(ValueError, match="whole number"):
        PatchConfig(tt=24)
    with pytest.raises(ValueError, match="shorter than the bands' offsets"):
        PatchConfig(tt=16)                          # A4's shift would be -1


def test_duplicate_coordinates_are_rejected_not_silently_overwritten():
    """Two rows at the same (gid, band, wire, tau) land in one (cell, slot). The
    scatter is last-write-wins, so one coefficient would vanish silently and
    ``inp[cell, slot] == val`` — the invariant the FM's loss gathers on — would
    stop holding for that row with no error anywhere."""
    gids = np.array([0])
    band = np.array([0, 0, 1]); gid = np.array([0, 0, 0])
    wire = np.array([3, 3, 7]); tau = np.array([5, 5, 9])       # rows 0 and 1 collide
    with pytest.raises(ValueError, match="duplicate coefficient coordinates"):
        assemble(band, gid, wire, tau, np.array([1., 2., 3.], np.float32),
                 gids=gids, n_wires=np.array([64]), band_lengths=LENS_T,
                 norm_sigma=np.ones((1, 4), np.float32), cfg=PatchConfig())
    # and the de-duplicated version tokenizes cleanly, with the gather holding
    out = assemble(band[1:], gid[1:], wire[1:], tau[1:],
                   np.array([2., 3.], np.float32), gids=gids,
                   n_wires=np.array([64]), band_lengths=LENS_T,
                   norm_sigma=np.ones((1, 4), np.float32), cfg=PatchConfig())
    np.testing.assert_allclose(out["inp"][out["cell"], out["slot"]], out["val"])


def test_time_coordinate_ignores_the_cell_contents():
    """`t_phys` is the masked tokens' RoPE position, computed before masking:
    it must depend only on WHICH cell, never on the amplitudes in it."""
    gids = np.array([0, 1])
    band, gid, wire, tau, raw, sigma = _rows(seed=17, gids=(0, 1), nw=256)
    kw = dict(gids=gids, n_wires=np.full(2, 256), band_lengths=LENS_T,
              norm_sigma=sigma, cfg=PatchConfig())
    a = assemble(band, gid, wire, tau, raw, **kw)
    d = assemble(band, gid, wire, tau, raw * np.linspace(0.1, 4.0, raw.size).astype(np.float32), **kw)
    np.testing.assert_array_equal(a["cell_t"], d["cell_t"])


def test_drops_d1_like_the_fm():
    """The FM tokenized 4 bands; the corpus keeps 5. Band 4 must be dropped."""
    gids = np.array([0, 1])
    n = 500
    rng = np.random.default_rng(3)
    band = rng.integers(0, 5, n)                    # includes D1
    gid = rng.choice(gids, n)
    wire = rng.integers(0, 100, n)
    bl = np.array([271, 271, 542, 1084, 2168])
    tau = np.array([rng.integers(0, bl[b]) for b in band])
    out = assemble(band, gid, wire, tau, rng.standard_normal(n).astype(np.float32),
                   gids=gids, n_wires=np.full(2, 100), band_lengths=bl,
                   norm_sigma=np.ones((2, 5), np.float32), cfg=PatchConfig())
    assert out["band"].max() < 4
    assert out["band"].size == int((band < 4).sum())


def test_shapes_and_slot_bounds():
    gids = np.array([0, 1, 2])
    band, gid, wire, tau, raw, sigma = _rows(seed=5, gids=(0, 1, 2))
    out = assemble(band, gid, wire, tau, raw, gids=gids,
                   n_wires=np.full(3, 1969), band_lengths=LENS_T, norm_sigma=sigma, cfg=PatchConfig())
    cfg = PatchConfig()
    assert out["inp"].shape == (out["n_cells"], cfg.n_slot)
    assert out["occ"].shape == out["inp"].shape == out["tgt"].shape
    assert out["valid"].shape == out["inp"].shape
    assert 0 <= out["slot"].min() and out["slot"].max() < cfg.n_slot
    assert out["cell"].max() < out["n_cells"]
    # every occupied slot must also be a valid slot
    assert bool((out["valid"] | ~out["occ"].astype(bool)).all())


def test_non_contiguous_gids_use_row_lookup():
    """n_wires is looked up by gid ROW, not gid value: with a dead plane they differ."""
    gids = np.array([0, 1, 2, 4, 5])              # plane 3 absent
    nw = np.array([100, 200, 300, 400, 500], np.int64)
    n = 400
    rng = np.random.default_rng(11)
    gid = rng.choice(gids, n)
    band = rng.integers(0, 4, n)
    wire = np.array([rng.integers(0, nw[np.searchsorted(gids, g)]) for g in gid])
    tau = np.array([rng.integers(0, LENS_T[b]) for b in band])
    out = assemble(band, gid, wire, tau, rng.standard_normal(n).astype(np.float32),
                   gids=gids, n_wires=nw, band_lengths=LENS_T,
                   norm_sigma=np.ones((5, 4), np.float32), cfg=PatchConfig())
    # every occupied slot lies inside its plane's true wire count
    for c in range(out["n_cells"]):
        g = int(out["cell_gid"][c])
        limit = int(nw[np.searchsorted(gids, g)])
        wb = int(out["cell_wire"][c])
        occ_w = np.where(out["occ"][c].reshape(PatchConfig().pw, PatchConfig().wire_slots).any(1))[0]
        assert all(wb + int(w) < limit for w in occ_w), f"cell {c} gid {g} exceeds n_wires"


def test_transform_is_pimm_data_compatible_without_importing_it():
    """helix owns the whole tokenizer: the transform protocol is duck-typed
    (callable(data)->data with a `scope`), so no pimm-data import is needed and
    registration is the consumer's one-liner."""
    # the real property: importing helix must not pull pimm-data in (a source
    # grep would false-positive on the registration example in the docstring)
    import subprocess, sys as _s
    r = subprocess.run(
        [_s.executable, "-c",
         "import sys, helix.model.tokenize; "
         "print('pimm_data' in sys.modules or 'torch' in sys.modules)"],
        capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(__file__)))
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "False", "helix.model.tokenize pulled in pimm-data or torch"
    from helix.model.tokenize import CoeffTokenize
    assert CoeffTokenize.scope == "sample"

    gids = np.array([0, 1])
    bl = np.array([271, 271, 542, 1084])
    rng = np.random.default_rng(2)
    n = 800
    band = rng.integers(0, 4, n); gid = rng.choice(gids, n)
    wire = rng.integers(0, 64, n)
    tau = np.array([rng.integers(0, bl[b]) for b in band])
    band, gid, wire, tau = _unique(band, gid, wire, tau)
    n = band.size
    meta = dict(gids=gids, n_wires=np.array([64, 64]), band_lengths=bl,
                norm_sigma=np.ones((2, 4), np.float32))
    sample = {
        "name": "evt0",
        "coeff": dict(band=band, plane_gid=gid, wire=wire, tau=tau,
                      value=rng.standard_normal((n, 1)).astype(np.float32), _meta=meta),
    }
    out = CoeffTokenize(cfg=dict(pw=8, tt=32))(dict(sample))
    cfg = PatchConfig()
    assert out["coeff"]["inp"].shape[1] == cfg.n_slot
    assert out["coeff"]["_meta"]["n_slot"] == cfg.n_slot
    occ = out["coeff"]["occ"].astype(bool)
    np.testing.assert_array_equal(out["coeff"]["tgt"][occ], out["coeff"]["inp"][occ])


def test_transform_reports_missing_metadata_clearly():
    from helix.model.tokenize import CoeffTokenize
    sample = {"coeff": dict(band=np.array([0]), plane_gid=np.array([0]),
                            wire=np.array([0]), tau=np.array([0]),
                            value=np.zeros((1, 1), np.float32))}
    with pytest.raises(KeyError, match="gids"):
        CoeffTokenize(cfg=dict(pw=8, tt=32))(sample)


def test_to_fm_supplies_every_key_the_model_gathers():
    """The model gathers plane_id, t_phys, wire_pos, wirefeat, inp, occ,
    valid, tgt; assemble speaks cell_* and emits no wirefeat."""
    from helix.model.tokenize import to_fm, NW_MAX

    gids = np.array([0, 1])
    band, gid, wire, tau, raw, sigma = _rows(seed=21, gids=(0, 1), nw=512)
    tok = assemble(band, gid, wire, tau, raw, gids=gids, n_wires=np.full(2, 512),
                   band_lengths=LENS_T, norm_sigma=sigma, cfg=PatchConfig())
    B = to_fm(tok)

    needed = {"plane_id", "t_phys", "wire_pos", "wirefeat",
              "inp", "occ", "valid", "tgt"}
    assert needed <= set(B), f"missing {sorted(needed - set(B))}"
    # renames carry the values through unchanged
    np.testing.assert_array_equal(B["plane_id"], tok["cell_gid"])
    np.testing.assert_array_equal(B["t_phys"], tok["cell_t"])
    np.testing.assert_array_equal(B["wire_pos"], tok["cell_wire"])
    # wirefeat is COMPUTED, not renamed: (wire_pos / NW_MAX)[:, None]
    assert B["wirefeat"].shape == (tok["n_cells"], 1)
    np.testing.assert_allclose(B["wirefeat"][:, 0], tok["cell_wire"] / NW_MAX, rtol=1e-6)
    # the old cell_* names are gone, so a stale consumer fails loudly
    assert not ({"cell_gid", "cell_t", "cell_wire"} & set(B))
    # and the normaliser is overridable from the corpus
    B2 = to_fm(tok, nw_max=512.0)
    np.testing.assert_allclose(B2["wirefeat"][:, 0], tok["cell_wire"] / 512.0, rtol=1e-6)


# ---- every coefficient in exactly one (token, slot) ------------------------------------------

GIDS = np.array([0, 1, 2, 4, 5], np.int32)          # deliberately NON-contiguous
# Deliberately NOT multiples of pw / tt: partial blocks at the edges are what make `valid`
# non-trivial. With round dimensions every slot is valid and the validity check proves nothing.
N_WIRES = np.array([70, 65, 50, 63, 45], np.int32)
BAND_LENGTHS = np.array([20, 18, 33, 70, 130], np.int64)
CFG = PatchConfig()   # what every helix config trains
GEOMETRIES = (CFG, PatchConfig(pw=4, tt=64))


def _inv_rows(seed=0, n=400):
    """Random rows with UNIQUE (band, gid, wire, tau) — assemble rejects dups."""
    rng = np.random.default_rng(seed)
    seen, out = set(), []
    while len(out) < n:
        b = int(rng.integers(0, CFG.n_bands))
        gi = int(rng.integers(0, len(GIDS)))
        w = int(rng.integers(0, N_WIRES[gi]))
        t = int(rng.integers(0, BAND_LENGTHS[b]))
        k = (b, int(GIDS[gi]), w, t)
        if k in seen:
            continue
        seen.add(k)
        out.append(k)
    a = np.array(out, np.int64)
    val = rng.normal(0, 30, size=len(a)).astype(np.float32)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3], val


def _norm_sigma():
    return np.linspace(1.0, 4.0, len(GIDS) * 5, dtype=np.float32).reshape(len(GIDS), 5)


@pytest.mark.parametrize("cfg", GEOMETRIES, ids=("8x32", "4x64"))
def test_every_coefficient_lands_in_exactly_one_token_slot(cfg):
    """Each coefficient's (cell, slot) is distinct (assemble's duplicate check), valid, holds its
    value, and gives back its (gid, band, wire, tau) through the geometry stated here from the
    cell key and the slot. A token's coefficients of every band lie within its tick range (to the shift's rounding): without the per-band shift A4 and D4
    at the same tau sit 48 ticks apart, and the token would mix places."""
    band, gid, wire, tau, val = _inv_rows(n=2000)
    tok = assemble(band, gid, wire, tau, val, gids=GIDS, n_wires=N_WIRES,
                   band_lengths=BAND_LENGTHS, norm_sigma=_norm_sigma(), cfg=cfg)
    cell, slot = tok["cell"], tok["slot"]
    assert tok["occ"].shape == (tok["n_cells"], cfg.n_slot) and slot.max() < cfg.n_slot
    assert int(tok["occ"].sum()) == len(band)                         # one slot each, no two shared
    assert tok["valid"][cell, slot].all()
    np.testing.assert_array_equal(tok["inp"][cell, slot], tok["val"])

    g, wb, tb = (np.asarray(a) for a in unpack_cell_key(tok["cell_key"][cell]))
    S = cfg.wire_slots
    b = np.asarray(cfg.slot_band)[slot]
    i = slot % S - np.asarray(cfg.slot_off)[b]
    n_tau = np.asarray(cfg.n_tau)[b]
    assert ((i >= 0) & (i < n_tau)).all()
    np.testing.assert_array_equal(g, gid)
    np.testing.assert_array_equal(b, band)
    np.testing.assert_array_equal(wb * cfg.pw + slot // S, wire)
    np.testing.assert_array_equal(tb * n_tau + i - np.asarray(cfg.shift)[b], tau)

    # every coefficient lies in its token's tick range: half the band-0 span around cell_t, plus
    # the 4 ticks between the bands' rounded shifts (A4/D4 -6.1, D3/D2 -2 ticks)
    tick = tick_of_tau(tau, gid, band, cfg)
    half = cfg.n_tau[0] * (1 << cfg.lev[0]) / 2
    assert (np.abs(tick - tok["cell_t"][cell]) <= half + 4.1 + 1e-3).all()


def test_pixel_cells_agrees_with_assemble():
    """A raw pixel must land in the cell `assemble` put its coefficients in.

    This is the probe's join. If it drifts, the probe gathers the WRONG cell's
    features — which does not crash: it returns a number near the geometry null
    that reads as a scientific result.
    """
    import numpy as np
    from helix.model.tokenize import (PatchConfig, cell_key, pixel_cells,
                                      tick_of_tau, tau_of_tick)

    rng = np.random.default_rng(5)
    band_lengths = np.array([271, 271, 542, 1084], np.int64)
    n = 4000
    cfg = PatchConfig()
    gid = rng.integers(0, 6, n)
    band = rng.integers(0, cfg.n_bands, n)
    wire = rng.integers(0, 1969, n)
    tau = np.array([rng.integers(0, band_lengths[b]) for b in band])

    tick = tick_of_tau(tau, gid, band, cfg)
    np.testing.assert_array_equal(tau_of_tick(tick, gid, band, band_lengths, cfg), tau)

    cells = pixel_cells(gid, wire, tick, band_lengths, cfg)
    assert cells.shape == (n, cfg.n_bands)
    np.testing.assert_array_equal(cells[np.arange(n), band],
                                  cell_key(gid, band, wire, tau, cfg))


def test_tau_of_tick_clips_into_the_band():
    """Out-of-range ticks must land inside the band, not produce a bogus cell."""
    import numpy as np
    from helix.model.tokenize import tau_of_tick

    bl = np.array([271, 271, 542, 1084], np.int64)
    for b, hi in enumerate(bl):
        tau = tau_of_tick(np.array([-1e6, 1e6]), np.zeros(2, np.int64),
                          np.full(2, b), bl, cfg=CFG)
        assert tau.min() >= 0 and tau.max() <= hi - 1


# ---- the event-name hash and the cell key ------------------------------------------------

REPO = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------
# Event-name seeding: hash() is salted per process
# --------------------------------------------------------------------------

def test_name_hash_is_stable_across_processes():
    """The tokenizer's per-event seed must be a function of the event.

    It was ``hash(name) & 0xFFFFFFFF``. Python salts string hashing per
    interpreter, so a resumed run, a re-run and each DDP rank drew different
    masks for the same event while the code read as though the seed were
    deterministic. Pinned against an independent digest so a future rewrite
    cannot quietly reintroduce process-dependence.
    """
    from helix.model.tokenize import _name_hash

    for name in ("", "event_0", "run_0027575715/event_41", "événement"):
        want = int.from_bytes(
            hashlib.blake2b(name.encode(), digest_size=4).digest(), "big")
        assert _name_hash(name) == want
        assert 0 <= _name_hash(name) < 2 ** 32

    # Distinct events must not collide onto one seed.
    names = [f"event_{i}" for i in range(2000)]
    assert len({_name_hash(n) for n in names}) == len(names)


def test_no_builtin_hash_used_for_seeding():
    """Catch the pattern, not just this one call site.

    Parsed rather than grepped: a text scan also matches the docstring that
    quotes the old expression, which is documentation worth keeping.
    """
    import ast

    src = (REPO / "helix" / "model" / "tokenize.py").read_text()
    calls = [n for n in ast.walk(ast.parse(src))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id == "hash"]
    assert not calls, (
        f"builtin hash() called at line(s) {[n.lineno for n in calls]} — it is "
        f"salted per process; use _name_hash() for anything feeding an RNG seed")


# --------------------------------------------------------------------------
# Version: stamped into every shard, and checked across shards by pimm-data
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# cell_key is public so probes can agree with the tokenizer on cell identity
# --------------------------------------------------------------------------

def test_cell_key_round_trips():
    from helix.model.tokenize import PatchConfig, cell_key, unpack_cell_key

    cfg = PatchConfig()
    rng = np.random.default_rng(3)
    gid = rng.integers(0, 6, 5000)
    band = rng.integers(0, cfg.n_bands, 5000)
    wire = rng.integers(0, 4000, 5000)
    tau = rng.integers(0, 6000, 5000)

    k = cell_key(gid, band, wire, tau, cfg)
    g2, wb2, tb2 = unpack_cell_key(k)
    np.testing.assert_array_equal(g2, gid)
    np.testing.assert_array_equal(wb2, wire // cfg.pw)
    np.testing.assert_array_equal(tb2, (tau + np.asarray(cfg.shift)[band]) // np.asarray(cfg.n_tau)[band])


def test_cell_key_agrees_with_assemble():
    """The reason it is public: a probe must land on the tokenizer's cells.

    If these two ever disagree, per-cell labels silently attach to the wrong
    cells — every array still has the right length, so nothing raises.
    """
    from helix.model.tokenize import PatchConfig, assemble, cell_key

    cfg = PatchConfig()
    rng = np.random.default_rng(11)
    n = 4000
    gids = np.array([0, 1, 2], np.int64)
    gid = rng.choice(gids, n)
    band = rng.integers(0, cfg.n_bands, n)
    wire = rng.integers(0, 300, n)
    tau = rng.integers(0, 400, n)
    # assemble requires unique (gid, band, wire, tau)
    coords = np.unique(np.stack([gid, band, wire, tau], 1), axis=0)
    gid, band, wire, tau = (coords[:, i].astype(np.int64) for i in range(4))

    tok = assemble(band, gid, wire, tau,
                   rng.normal(size=len(gid)).astype(np.float32),
                   gids=gids, n_wires=np.full(len(gids), 320, np.int64),
                   band_lengths=np.full(cfg.n_bands, 512, np.int64),
                   norm_sigma=np.full((len(gids), cfg.n_bands), 2.6, np.float32),
                   cfg=cfg)

    # every row's key must resolve to the cell assemble put that row in
    keys = cell_key(gid, band, wire, tau, cfg)
    uniq = np.unique(keys)
    assert tok["n_cells"] == len(uniq)
    np.testing.assert_array_equal(
        np.searchsorted(uniq, keys), tok["cell"])




@pytest.mark.parametrize("cfg", GEOMETRIES, ids=("8x32", "4x64"))
def test_the_grid_places_every_position_by_the_tokens_own_formula(cfg):
    """``token_grid`` tabulates every position a token can occupy -- each plane's wire blocks up to
    its own wire count, every tick block a band reaches -- through ``token_coords``, the formula
    ``assemble`` places its tokens with: at a position that holds a token the tables give its
    ``t_phys`` and ``wire_pos`` bit for bit, and the wire feature as ``to_fm`` derives it."""
    from helix.model.tokenize import token_coords, to_fm
    band, gid, wire, tau, val = _inv_rows(n=2000)
    tok = assemble(band, gid, wire, tau, val, gids=GIDS, n_wires=N_WIRES,
                   band_lengths=BAND_LENGTHS, norm_sigma=_norm_sigma(), cfg=cfg)
    B = to_fm(tok)
    g, wb, tb = (np.asarray(a) for a in unpack_cell_key(tok["cell_key"]))
    row = np.searchsorted(B["grid_gid"], g)
    np.testing.assert_array_equal(B["grid_gid"], GIDS)
    np.testing.assert_array_equal(B["grid_nwb"], -(-N_WIRES // cfg.pw))
    T = max((BAND_LENGTHS[b] - 1 + cfg.shift[b]) // cfg.n_tau[b] for b in range(cfg.n_bands)) + 1
    assert B["grid_t"].shape == (len(GIDS), T) and B["grid_wire"].shape == (B["grid_nwb"].max(),)
    assert (wb < B["grid_nwb"][row]).all() and (tb < T).all()
    assert B["grid_t"][row, tb].tobytes() == B["t_phys"].tobytes()
    assert B["grid_wire"][wb].tobytes() == B["wire_pos"].tobytes()
    assert B["grid_wirefeat"][wb].tobytes() == B["wirefeat"].tobytes()
    t, w = token_coords(g, wb, tb, cfg)
    assert t.tobytes() == B["t_phys"].tobytes() and w.tobytes() == B["wire_pos"].tobytes()
