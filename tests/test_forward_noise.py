"""The LArTPC forward noise model the build uses (helix.tpc.noise, torch): ENC, coherent grouping,
digitisation, seeding; its ENC against JAXTPC's where a JAXTPC checkout is declared.
"""
import numpy as np
import pytest

from helix.tpc.noise import DEFAULT_ENC


def test_torch_digitize_matches_the_numpy_formula():
    """helix.tpc.noise.digitize (torch) == round -> clip -> unpedestal.

    Came from pimm-data's test_dense_collapse when digitize moved here with
    the forward model. It asserts the FORMULA rather than importing an
    oracle across the boundary.
    """
    torch = pytest.importorskip("torch")
    from helix.tpc import noise

    g = {0: torch.randn(2, 4, 8) * 30}
    ped = {0: 400}
    out = noise.digitize(g, ped, n_bits=12)[0].numpy()
    want = np.clip(np.rint(g[0].numpy() + 400), 0, (1 << 12) - 1) - 400
    np.testing.assert_allclose(out, want)


import os  # noqa: E402
import sys  # noqa: E402

torch = pytest.importorskip("torch")
from helix.tpc import noise as helix_noise  # noqa: E402
from helix.tpc.noise import DEFAULT_SAMPLING_RATE_HZ  # noqa: E402


def _import_jaxtpc():
    """Import JAXTPC's `tools.{coherent_noise,noise}` WITHOUT leaving a trace.

    This used to insert JAXTPC's root at sys.path[0] and evict every cached
    `tools.*` module, then return. Both effects were permanent for the rest of
    the session, so `tools` stopped meaning helix's own `tools/` package and
    three tests in test_model.py (then test_model_fm.py) failed with
    `ModuleNotFoundError: No module named 'tools.convert_fm_ckpt'` -- but only
    when the whole suite ran, and only in file order. In isolation they passed.
    (helix's own `tools/` is gone now, retired with that converter, so this
    particular symptom cannot recur -- but the mechanism is unchanged.)

    The namespace collision it guards against is real (pimm also ships a `tools`),
    so the eviction stays; it is the FAILURE TO RESTORE that was the bug. The
    returned module objects stay valid after being removed from sys.modules.
    """
    # HELIX_JAXTPC_ROOT, the name helix.paths declares and every other consumer
    # uses (helix.build.SimSource, tests/test_verify.py). This
    # read a bare JAXTPC_ROOT with an S3DF literal beside it, so setting the
    # DOCUMENTED variable had no effect on this test and the literal was the only
    # thing that ever matched.
    from helix.paths import resolve as _resolve
    _jx, _ = _resolve('HELIX_JAXTPC_ROOT')
    for root in (str(_jx) if _jx else None,):
        if not (root and os.path.isdir(os.path.join(root, 'tools'))):
            continue
        saved_path = list(sys.path)
        saved_mods = {k: v for k, v in sys.modules.items()
                      if k == 'tools' or k.startswith('tools.')}
        sys.path.insert(0, root)
        for m in list(saved_mods):
            del sys.modules[m]
        try:
            import tools.coherent_noise as cn
            import tools.noise as nz
            if not (getattr(cn, '__file__', '') or '').startswith(root):
                return None          # got a foreign `tools`
            return cn, nz, root
        except Exception:
            return None
        finally:
            for m in [k for k in list(sys.modules)
                      if k == 'tools' or k.startswith('tools.')]:
                del sys.modules[m]
            sys.modules.update(saved_mods)
            sys.path[:] = saved_path
    return None


def test_reconcile_enc_params_with_npz():
    """helix.tpc.noise.DEFAULT_ENC must equal JAXTPC's noise_spectrum.npz."""
    jx = _import_jaxtpc()
    if jx is None:
        pytest.skip("JAXTPC repo not importable")
    _, nz, root = jx
    npz = os.path.join(root, 'config', 'noise_spectrum.npz')
    if not os.path.exists(npz):
        pytest.skip("noise_spectrum.npz not found")
    x, y, z, _, _ = nz.load_noise_params(npz)
    assert np.allclose(DEFAULT_ENC, (x, y, z)), \
        f"helix DEFAULT_ENC {DEFAULT_ENC} != JAXTPC npz ({x}, {y}, {z})"


def test_coherent_torch_default_statistical():
    """Default (on-device torch) coherent: within-group identical; the median group's RMS = coh_ratio x
    the median intrinsic RMS; log group level sd ~ coh_group_sigma; spectrum = the series spectrum."""
    W, T, gid, gs = 64 * 400, 2048, 0, 64
    L = np.full(W, 4.0, np.float32)
    geom = {gid: {'n_wires': W, 'n_ticks': T, 'wire_lengths': L}}
    grids = {gid: torch.zeros(1, W, T)}
    helix_noise.add_intrinsic_noise(grids, geom, seeds=[3], coherent=True, incoherent=False)
    x = grids[gid][0].numpy()
    g0 = x[:gs]
    assert np.abs(g0 - g0[0]).max() < 1e-5
    reps = x[::gs].astype(np.float64)
    target = helix_noise.DEFAULT_COH_RATIO * helix_noise.intrinsic_rms(L)
    assert abs(np.median(reps.std(axis=1)) / target - 1) < 0.1        # the median group sits at the ratio
    assert abs(np.log(reps.std(axis=1)).std() - helix_noise.DEFAULT_COH_GROUP_SIGMA) < 0.06
    p = (np.abs(np.fft.rfft(reps, axis=1)) ** 2).mean(0)
    s = helix_noise._series_spectrum_shape(T, helix_noise.DEFAULT_SERIES_SPECTRUM, 2e6) ** 2
    k = s > 0.05 * s.max()
    assert np.corrcoef(p[k], s[k])[0, 1] > 0.95


def test_coherent_requires_wire_lengths():
    geom = {0: {'n_wires': 8, 'n_ticks': 64}}
    with pytest.raises(ValueError):
        helix_noise.add_intrinsic_noise({0: torch.zeros(1, 8, 64)}, geom, seeds=[0], coherent=True,
                                        incoherent=False)


def test_incoherent_rms_matches_enc_statistical():
    W, T, gid = 64, 8192, 0
    L = np.linspace(0.42, 4.63, W).astype(np.float32)
    geom = {gid: {'n_wires': W, 'n_ticks': T, 'wire_lengths': L}}
    grids = {gid: torch.zeros(1, W, T)}
    x, y, z = 0.90, 0.79, 0.22
    helix_noise.add_intrinsic_noise(grids, geom, seeds=[7], coherent=False,
                                  incoherent=True, enc=(x, y, z))
    rms = grids[gid][0].std(dim=1, unbiased=False).numpy()
    expected = np.sqrt(x**2 + (y + z * L) ** 2)
    assert abs((rms / expected).mean() - 1.0) < 0.02       # mean tight
    assert float(np.abs(rms / expected - 1.0).max()) < 0.15  # per-channel band


def test_add_intrinsic_noise_requires_wire_lengths():
    geom = {0: {'n_wires': 8, 'n_ticks': 64}}  # no wire_lengths
    grids = {0: torch.zeros(1, 8, 64)}
    with pytest.raises(ValueError):
        helix_noise.add_intrinsic_noise(grids, geom, seeds=[0], coherent=False,
                                      incoherent=True)


def test_noise_reproducible_by_seed():
    W, T, gid = 32, 1024, 0
    L = np.full(W, 2.33, np.float32)
    geom = {gid: {'n_wires': W, 'n_ticks': T, 'wire_lengths': L}}

    def run(seed):
        g = {gid: torch.zeros(1, W, T)}
        helix_noise.add_intrinsic_noise(g, geom, seeds=[seed], coherent=True,
                                      incoherent=True)
        return g[gid].clone()

    assert torch.equal(run(99), run(99))      # same seed -> identical
    assert not torch.equal(run(1), run(2))    # different seed -> different


@pytest.mark.parametrize("T", [4096, 4097])
def test_incoherent_rms_at_odd_and_even_T(T):
    W, gid = 48, 0
    L = np.linspace(0.42, 4.63, W).astype(np.float32)
    geom = {gid: {'n_wires': W, 'n_ticks': T, 'wire_lengths': L}}
    grids = {gid: torch.zeros(1, W, T)}
    x, y, z = 0.90, 0.79, 0.22
    helix_noise.add_intrinsic_noise(grids, geom, seeds=[3], coherent=False,
                                  incoherent=True, enc=(x, y, z))
    rms = grids[gid][0].std(dim=1, unbiased=False).numpy()
    expected = np.sqrt(x**2 + (y + z * L) ** 2)
    assert abs((rms / expected).mean() - 1.0) < 0.03


def test_within_batch_events_differ_by_seed():
    W, T, gid = 32, 512, 0
    geom = {gid: {'n_wires': W, 'n_ticks': T, 'wire_lengths': np.full(W, 2.33)}}
    g = {gid: torch.zeros(2, W, T)}
    helix_noise.add_intrinsic_noise(g, geom, seeds=[11, 22], coherent=True, incoherent=False)
    assert not torch.equal(g[gid][0], g[gid][1])          # distinct seeds -> distinct noise
    g2 = {gid: torch.zeros(2, W, T)}
    helix_noise.add_intrinsic_noise(g2, geom, seeds=[11, 11], coherent=True, incoherent=False)
    assert torch.equal(g2[gid][0], g2[gid][1])            # equal seeds -> equal noise


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_incoherent_rms_on_cuda():
    W, T, gid = 48, 4096, 0
    L = np.linspace(0.42, 4.63, W).astype(np.float32)
    geom = {gid: {'n_wires': W, 'n_ticks': T, 'wire_lengths': L}}
    g = {gid: torch.zeros(1, W, T, device='cuda')}
    x, y, z = 0.90, 0.79, 0.22
    helix_noise.add_intrinsic_noise(g, geom, seeds=[3], coherent=False, incoherent=True,
                                  enc=(x, y, z))
    rms = g[gid][0].std(dim=1, unbiased=False).cpu().numpy()
    expected = np.sqrt(x**2 + (y + z * L) ** 2)
    assert abs((rms / expected).mean() - 1.0) < 0.05  # statistical (cuFFT/RNG != numpy)

