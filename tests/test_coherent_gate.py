"""The coherent gate (helix.tpc.coherent_gate) on channel groups.

- removal: shared noise removed, bright signal kept, at low and high shared/own ratio;
- the switch: K = ksig where r < floor/ksig, khi above, per group;
- bursts: a short loud stretch of shared noise is subtracted, not refused;
- the guard: a track at constant time across a whole group stays refused in pass 2;
- bookkeeping: permuted rows, excluded rows, small groups, non-finite bands.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from helix.tpc import coherent_gate as cg  # noqa: E402
from helix.tpc.coherent_gate import ChannelGroups  # noqa: E402

GS = 64


def _band(W=512, L=512, ratio=0.5, seed=0, gs=GS):
    """Own noise 1, shared noise ``ratio`` per group of ``gs`` rows. Returns (band, shared part)."""
    rng = np.random.default_rng(seed)
    own = rng.normal(0, 1, (W, L))
    shared = np.repeat(rng.normal(0, ratio, (-(-W // gs), L)), gs, axis=0)[:W]
    return (own + shared).astype(np.float32), shared


def _gate(b, gs=GS, **kw):
    return cg.gate_band(torch.as_tensor(b), ChannelGroups(np.arange(len(b)) // gs), **kw)


@pytest.mark.parametrize("ratio", [0.3, 0.5, 1.0, 2.0])
def test_shared_noise_removed(ratio):
    b, shared = _band(ratio=ratio, seed=1)
    out = _gate(b).numpy()
    left = out - (b - shared)                 # shared noise left + the estimate's own-noise error (1/sqrt(GS))
    assert np.sqrt((left ** 2).mean()) < 1.2 * np.sqrt(1 / GS + (0.2 * ratio) ** 2)


def test_bright_signal_kept():
    b, shared = _band(ratio=1.0, seed=2)
    b[100:104, 200:210] += 40.0                                  # a few rows: not shared
    b[64:128, 300] += 30.0                                       # a whole group at one time (isochronous)
    out = _gate(b).numpy()
    clean = b - shared
    assert np.abs(out[100:104, 200:210] - clean[100:104, 200:210]).mean() < 1.0
    assert out[64:128, 300].mean() > 25.0


def test_switch_per_group():
    """Groups whose shared noise exceeds floor/ksig of their own noise refuse at khi, the rest at ksig."""
    rng = np.random.default_rng(3)
    W, L = 8 * GS, 1024
    lv = np.array([0.2, 0.2, 0.2, 0.2, 1.5, 1.5, 1.5, 1.5])
    b = rng.normal(0, 1, (W, L)) + np.repeat(rng.normal(0, 1, (8, L)) * lv[:, None], GS, axis=0)
    _, P = _gate(b.astype(np.float32), return_parts=True)
    np.testing.assert_array_equal(P["K"].numpy(), np.where(lv > 2 / 3, 5.0, 3.0))


def test_burst_subtracted_not_refused():
    b, shared = _band(ratio=0.5, seed=4, L=2048)
    burst = np.zeros_like(b)
    burst[:GS, 1000:1300] = np.random.default_rng(5).normal(0, 6.0, 300)[None, :]   # > half the local window
    out_b = _gate(b + burst).numpy()
    out_n = _gate(b + burst, burst_window=None).numpy()
    clean = b - shared
    left_b = np.abs(out_b[:GS, 1000:1300] - clean[:GS, 1000:1300]).mean()
    left_n = np.abs(out_n[:GS, 1000:1300] - clean[:GS, 1000:1300]).mean()
    assert left_b < 0.5 * left_n


def test_guard_keeps_isochronous_refused():
    """A faint track filling a whole group at one time: pass 1 refuses it; pass 2 flags every row, so
    the guard keeps the refusal (no signal-free rows to re-estimate M from)."""
    b, shared = _band(ratio=0.3, seed=6)
    b[:GS, 250:253] += 6.0
    g = _gate(b).numpy()[:GS, 250:253].mean()
    assert g > 4.0


def test_permuted_rows_equal_contiguous():
    b, _ = _band(W=256, L=300, seed=7)
    perm = np.random.default_rng(8).permutation(256)
    labels = np.empty(256, int)
    labels[perm] = np.arange(256) // GS
    bp = np.empty_like(b)
    bp[perm] = b
    got = cg.gate_band(torch.as_tensor(bp), ChannelGroups(labels)).numpy()
    ref = _gate(b).numpy()
    np.testing.assert_allclose(got[perm], ref, rtol=0, atol=1e-4)


def test_excluded_rows_unchanged_and_small_groups_pooled():
    b, _ = _band(W=200, L=256, seed=9)
    labels = np.arange(200) // GS
    labels[[5, 70]] = -1
    labels[192:] = 99                                            # 4 rows after the next line
    labels[196:] = 100                                           # 4 rows: both below min_group
    out, P = cg.gate_band(torch.as_tensor(b), ChannelGroups(labels), return_parts=True)
    np.testing.assert_array_equal(out.numpy()[[5, 70]], b[[5, 70]])
    assert np.isfinite(P["r"].numpy()).all()


def test_nonfinite_fails_open():
    b, _ = _band(W=128, L=64, seed=10)
    bands = [b.copy(), b.copy()]
    bands[1][0, 0] = np.nan
    with pytest.warns(UserWarning, match="non-finite"):
        out = cg.coherent_gate(bands, np.arange(128) // GS)
    np.testing.assert_array_equal(out[1].numpy(), bands[1])
    assert not np.array_equal(out[0].numpy(), bands[0])



# ---- cross-plane groups (coherent_gate_planes; SBND option coherent.cross_plane) ---------------

def _planes_shared(gains=(0.6, 1.0, 1.0), L=512, seed=11):
    """Three planes of 64 rows, group g = rows [32 g, 32 g + 32) on every plane; one common mode per
    group, seen with gain gains[p] on plane p."""
    rng = np.random.default_rng(seed)
    cm = rng.normal(0, 1.0, (2, L))
    lab = np.arange(64) // 32
    bands, shared = [], []
    for g in gains:
        sh = g * cm[lab]
        shared.append(sh); bands.append((rng.normal(0, 1, (64, L)) + sh).astype(np.float32))
    return bands, shared, [lab] * 3


def test_planes_equal_loadings_is_the_stacked_gate():
    bands, _, labs = _planes_shared()
    got = cg.coherent_gate_planes([[b] for b in bands], labs)
    ref = cg.gate_band(torch.as_tensor(np.concatenate(bands)), ChannelGroups(np.concatenate(labs)))
    np.testing.assert_array_equal(torch.cat([g[0] for g in got]).numpy(), ref.numpy())
    same = cg.coherent_gate_planes([[b] for b in bands], labs, loadings=[1.0, [1.0], None])
    np.testing.assert_array_equal(torch.cat([g[0] for g in same]).numpy(), ref.numpy())


def test_planes_loadings_remove_unequal_coupling():
    """With the true per-plane gains as loadings the weakly coupled plane is not over-subtracted."""
    bands, shared, labs = _planes_shared(gains=(0.4, 1.0, 1.0), seed=12)
    eq = cg.coherent_gate_planes([[b] for b in bands], labs)
    ld = cg.coherent_gate_planes([[b] for b in bands], labs, loadings=[0.4, 1.0, 1.0])
    left = lambda out, p: float(((out[p][0].numpy() - (bands[p] - shared[p])) ** 2).mean())  # noqa: E731
    assert left(ld, 0) < 0.5 * left(eq, 0)
    assert left(ld, 1) <= 1.1 * left(eq, 1)


def test_planes_excluded_rows_and_bad_input():
    bands, _, labs = _planes_shared()
    labs = [l.copy() for l in labs]
    labs[2][[3, 40]] = -1
    out = cg.coherent_gate_planes([[b] for b in bands], labs, loadings=[0.5, 1.0, 2.0])
    np.testing.assert_allclose(out[2][0].numpy()[[3, 40]], bands[2][[3, 40]], rtol=1e-6)
    with pytest.raises(ValueError):
        cg.coherent_gate_planes([[b] for b in bands], labs, loadings=[0.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        cg.coherent_gate_planes([[bands[0]], [bands[1][:, :256]], [bands[2]]], labs)
