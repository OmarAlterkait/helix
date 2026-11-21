"""helix.eval.classical: the classical 2D deconvolution reference."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pywt")

from helix.eval import classical as C  # noqa: E402


def _kernel(bipolar=False):
    """A compact synthetic response, ADC per electron: Gaussian in time (or its derivative), on 3 wires."""
    k = np.arange(-40, 21)
    g = np.exp(-0.5 * (k / 4.0) ** 2)
    if bipolar:
        g = -k * g / 4.0
    R = np.stack([0.2 * g, g, 0.2 * g], 1) * 3e-3
    return R, np.array([-1, 0, 1]), 40


def test_kernel_image_places_taps_cyclically():
    R, wo, tzb = _kernel()
    K = C.kernel_image(R, wo, tzb, 16, 128)
    assert K[0, 0] == pytest.approx(R[tzb, 1])
    assert K[15, 127] == pytest.approx(R[tzb - 1, 0])              # wire -1, tick -1 wrap
    assert K.sum() == pytest.approx(R.sum())


def test_wiener_recovers_point_charges():
    R, wo, tzb = _kernel()
    nw, nt = 40, 600
    H = np.zeros((nw, nt))
    H[10, 200], H[25, 350] = 5000.0, 2000.0
    NW, NT = C.fft_shape(nw, nt, pad_w=8, pad_t=128)
    Rf = C.kernel_rfft2(R, wo, tzb, NW, NT)
    M = C.forward(torch.as_tensor(H), Rf, pad_w=8)
    S = torch.ones_like(Rf.real)
    Q = C.apply(M, C.wiener_operator(Rf, S, 1e-9 * S), pad_w=8).numpy()
    assert Q[5:16, 150:250].sum() == pytest.approx(5000.0, rel=1e-3)
    assert Q[20:31, 300:400].sum() == pytest.approx(2000.0, rel=1e-3)
    # heavier regularisation shrinks toward zero, never above the truth
    Qs = C.apply(M, C.wiener_operator(Rf, S, 1e3 * S), pad_w=8).numpy()
    assert 0 < Qs[5:16, 150:250].sum() < 5000.0


def test_wirecell_filter_keeps_local_charge():
    """DC removal takes the charge's mean off the whole row: a window around the deposit keeps it."""
    for bip in (False, True):
        R, wo, tzb = _kernel(bipolar=bip)
        nw, nt = 40, 2048
        H = np.zeros((nw, nt))
        H[20, 1000] = 1e4
        NW, NT = C.fft_shape(nw, nt, pad_w=10, pad_t=128)
        Rf = C.kernel_rfft2(R, wo, tzb, NW, NT)
        if bip:          # a bipolar response has no DC: the floor stands in for it, so test at the deposit
            Rf[:, 0] = Rf[:, 1]
        Q = C.apply(C.forward(torch.as_tensor(H), Rf, 10), C.wirecell_operator(Rf, "U"), 10).numpy()
        # the zeroed DC spreads -q / NT over every tick of the padded row: 100 of NT ticks lose 100 / NT
        assert Q[:, 950:1050].sum() == pytest.approx(1e4 * (1 - 100 / NT), rel=0.01)
        assert np.argmax(Q.sum(0)) == 1000


def test_cell_sums_and_values():
    from helix.data.cells import fkey
    img = np.arange(5 * 10, dtype=np.float64).reshape(5, 10)
    S = C.cell_sums(img, 1, 4)
    assert S.shape == (5, 3)
    assert S[2, 0] == img[2, 0:4].sum() and S[4, 2] == img[4, 8:10].sum()
    keys = fkey(np.array([3, 3, 4]), np.array([2, 9, 0]), np.array([1, 0, 0]))
    v = C.cell_values({3: S}, keys)
    assert v.tolist() == [S[2, 1], 0.0, 0.0]


def test_coeff_images_inverts_the_stored_rows():
    from helix.core.wavelet import wavedec
    rng = np.random.default_rng(0)
    nt = 4321
    img = rng.normal(size=(7, nt)).astype(np.float32)
    x = torch.nn.functional.pad(torch.as_tensor(img), (0, (-nt) % 16))
    bands, _ = wavedec(x, "coif3", 4, "periodization")
    bands[-1] = torch.zeros_like(bands[-1])                           # the corpus drops D1
    rows = dict(band=[], plane_gid=[], wire=[], tau=[], value=[])
    for b, c in enumerate(bands):
        w, t = np.nonzero(c.numpy())
        rows["band"].append(np.full(len(w), b, np.uint8)); rows["plane_gid"].append(np.full(len(w), 5, np.int32))
        rows["wire"].append(w.astype(np.int32)); rows["tau"].append(t.astype(np.int32))
        rows["value"].append(c.numpy()[w, t])
    coeff = {k: np.concatenate(v) for k, v in rows.items()}
    coeff["value"] = coeff["value"][:, None]
    coeff["_meta"] = dict(gids=np.array([5]), n_wires=np.array([7]), band_lengths=[int(c.shape[1]) for c in bands])
    out = C.coeff_images(coeff, nt)
    ref = C.drop_finest(torch.as_tensor(img))
    assert set(out) == {5} and out[5].shape == (7, nt)
    np.testing.assert_allclose(out[5].numpy(), ref.numpy(), atol=1e-4)
    # D1 carries the top octave only: the rest of the waveform survives
    assert np.corrcoef(out[5].numpy().ravel(), img.ravel())[0, 1] > 0.6


def test_noise_rms_and_enc():
    from helix.tpc.noise import DEFAULT_ENC
    x, y, z = DEFAULT_ENC
    r = C.incoherent_rms_adc([0.0, 2.0])
    assert r[0] == pytest.approx(np.sqrt(x * x + y * y + 1 / 12))
    assert r[1] == pytest.approx(np.sqrt(x * x + (y + 2 * z) ** 2 + 1 / 12))
    assert C.incoherent_rms_adc([0.0], digitized=False)[0] == pytest.approx(np.hypot(x, y))
    R, _, _ = _kernel()
    assert C.enc_electrons(3e-3, R)[()] == pytest.approx(1.0)


def test_smooth_spectrum_preserves_a_constant():
    P = torch.full((12, 30), 2.5, dtype=torch.float64)
    np.testing.assert_allclose(C.smooth_spectrum(P, 5, 9).numpy(), 2.5)
    assert C.smooth_spectrum(P, 5, 9).shape == P.shape


def test_point_charge_info_white_and_coherent():
    R, _, _ = _kernel()
    Kw = R.T                                                         # (3 wires, 61 ticks)
    N, sig = 1024, 1.7
    Pi = np.full(N, sig ** 2)
    # white noise: the matched filter's variance is sigma^2 / sum K^2
    assert C.point_charge_info(Kw, Pi) == pytest.approx((Kw ** 2).sum() / sig ** 2, rel=1e-9)
    Pc = np.full(N, 2.5 ** 2)
    opt, unc = C.point_charge_info(Kw, Pi, Pc), C.point_charge_info(Kw, Pi, Pc, optimal=False)
    assert unc < opt < C.point_charge_info(Kw, Pi)                   # a known common mode costs little
    # a common mode is invisible to a response summing to zero over the group's wires
    Kz = np.stack([Kw[1], -Kw[1]])
    assert C.point_charge_info(Kz, Pi, Pc) == pytest.approx(C.point_charge_info(Kz, Pi), rel=1e-9)


def test_point_charge_info_matches_a_toy():
    rng = np.random.default_rng(1)
    R, _, _ = _kernel()
    Kw = R.T
    N, sig, q = 512, 1.0, 400.0
    I = C.point_charge_info(Kw, np.full(N, sig ** 2))
    K = np.zeros((3, N)); K[:, 100:100 + Kw.shape[1]] = Kw
    X = q * K[None] + rng.normal(0, sig, (4000, 3, N))
    qhat = (X * K[None]).sum((1, 2)) / (K ** 2).sum()                # white: the matched filter is K itself
    assert qhat.std() == pytest.approx(1 / np.sqrt(I), rel=0.05)


def test_group_median_subtract_removes_a_common_mode():
    rng = np.random.default_rng(2)
    nw, nt = 128, 300
    common = rng.normal(0, 2.5, (2, nt))
    X = rng.normal(0, 1.0, (nw, nt)) + np.repeat(common, 64, axis=0)
    X[10, 100:110] += 50.0                                           # a signal on one wire
    Y = C.group_median_subtract(torch.as_tensor(X), 64, protect=10.0).numpy()
    resid = Y - (X - np.repeat(common, 64, axis=0))
    assert np.abs(resid).std() < 0.3                                 # the common mode is gone (median noise ~ 1/sqrt(64))
    assert Y[10, 100:110].mean() == pytest.approx(50.0, abs=1.0)    # the signal survives
