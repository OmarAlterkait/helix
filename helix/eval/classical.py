"""A classical signal-processing reference for the denoiser: Wire-Cell-style 2D deconvolution of
the waveforms the corpus stores, scored on the same truth cells.

The input is what the denoiser sees: the stored coefficients of an event reconstructed to
waveforms (:func:`coeff_images`; the dropped finest band is zero, as stored). Per plane:

  M(k)    the 2D FFT (wire x tick) of the waveform, zero-padded (``pad_w`` wires each side,
          ticks to ``n_fft_t``) so the cyclic division does not fold the readout's ends together
  R(k)    the response, ADC per electron, in the exact-kernel layout (``R[k, j]`` the signal on
          wire ``w + wire_offsets[j]`` at tick ``t + k - tzb`` from one electron at (w, t);
          :func:`kernel_rfft2`)
  Q(k)    = F(k) M(k), the charge (electrons per wire per tick) under one of two filters:
          ``wiener``    F = R* S / (|R|^2 S + lam N): the linear least-squares (2D Wiener)
                        deconvolution for a signal power spectrum S and a noise power spectrum N
                        (both measured, :func:`power_spectrum`), ``lam`` a tuned scale
          ``wirecell``  F = H_t H_w / R: Wire-Cell's charge filter (Gaus_wide in time, the
                        per-plane Gaussian wire filter; cfg/pgrapher/experiment/uboone/
                        sp-filters.jsonnet), DC zero

A cell's classical score is its summed deconvolved charge (:func:`cell_sums`), signed: e-.

Noise. :func:`incoherent_rms_adc` is the noise model's per-wire RMS (:mod:`helix.tpc.noise`:
``sqrt(white^2 + (series_y + series_z L)^2)`` plus the ADC's rounding, ``1/12`` ADC^2), and
:func:`enc_electrons` divides it by the response's peak ADC per electron; :func:`point_charge_info`
is the matched filter's information on a point charge at a known location (``sigma_q = I^-1/2``).

torch on any device; numpy in, numpy or torch out as documented.
"""
from __future__ import annotations

import math

import numpy as np

#: Wire-Cell MicroBooNE filters (sp-filters.jsonnet; Response.cxx HfFilter: exp(-0.5 (f/sigma)^power)).
#: Gaus_wide: sigma 0.111408 MHz, power 2. Wire_ind / Wire_col: sigma 1.4/sqrt(pi) and 3/sqrt(pi) in
#: Wire-Cell's wire "frequency" (2 x cycles per wire).
GAUS_WIDE = (0.111408, 2.0)
WIRE_SIGMA = {"U": 1.4 / math.sqrt(math.pi), "V": 1.4 / math.sqrt(math.pi), "Y": 3.0 / math.sqrt(math.pi)}
VIEWS = ("U", "V", "Y")
DT_US = 0.5


def _torch():
    import torch
    return torch


def load_kernel(path):
    """``(R (n_t, n_w) float64, wire_offsets int64, tzb int)`` from an exact-kernel npz
    (``R_avg``, ``wire_offsets``, ``time_zero_bin``)."""
    with np.load(path) as d:
        return d["R_avg"].astype(np.float64), d["wire_offsets"].astype(np.int64), int(d["time_zero_bin"])


def kernel_peak(R):
    """The response's peak, ADC per electron: ``max |R|`` over wire offsets and ticks (for a
    collection plane the central wire's peak; for an induction plane its larger lobe)."""
    return float(np.abs(np.asarray(R)).max())


def kernel_image(R, wire_offsets, tzb, nw, nt):
    """The kernel on an (nw, nt) cyclic grid: ``K[wo mod nw, (k - tzb) mod nt] = R[k, j]``."""
    K = np.zeros((nw, nt), np.float64)
    k = np.arange(R.shape[0])
    for j, wo in enumerate(np.asarray(wire_offsets).tolist()):
        np.add.at(K[int(wo) % nw], (k - tzb) % nt, R[:, j])
    return K


def kernel_rfft2(R, wire_offsets, tzb, nw, nt, device="cpu"):
    """rfft2 of :func:`kernel_image` (complex128 tensor (nw, nt // 2 + 1))."""
    torch = _torch()
    return torch.fft.rfft2(torch.as_tensor(kernel_image(R, wire_offsets, tzb, nw, nt), device=device))


def fft_shape(n_wires, n_ticks, pad_w=20, pad_t=256):
    """The padded FFT grid: ``(n_wires + 2 pad_w, n_ticks + pad_t rounded up to a multiple of 64)``."""
    nt = n_ticks + pad_t
    return n_wires + 2 * pad_w, int(-(-nt // 64) * 64)


def _pad(M, NW, NT, pad_w):
    torch = _torch()
    X = torch.zeros((NW, NT), dtype=torch.float64, device=M.device)
    X[pad_w:pad_w + M.shape[0], :M.shape[1]] = M
    return X


def wirecell_filter(view, NW, NT, dt_us=DT_US, device="cpu"):
    """Wire-Cell's Gaus_wide x wire filter on the rfft2 grid (NW, NT // 2 + 1), DC (time) zero."""
    torch = _torch()
    ft = torch.fft.rfftfreq(NT, d=dt_us, device=device).double()                # MHz
    s, p = GAUS_WIDE
    Ht = torch.exp(-0.5 * (ft.abs() / s) ** p)
    Ht[0] = 0.0
    fw = 2 * torch.fft.fftfreq(NW, device=device).double().abs()
    Hw = torch.exp(-0.5 * (fw / WIRE_SIGMA[view]) ** 2)
    return Hw[:, None] * Ht[None, :]


def wirecell_operator(Rf, view, eps=1e-6):
    """F = H / R for :func:`wirecell_filter` (R floored at ``eps`` x max |R| in modulus, as the
    MicroBooNE example; Wire-Cell divides raw)."""
    torch = _torch()
    NW, NTr = Rf.shape
    NT = 2 * (NTr - 1)
    H = wirecell_filter(view, NW, NT, device=Rf.device)
    A = Rf.abs()
    floor = eps * A.max()
    Rs = torch.where(A > floor, Rf, floor * torch.exp(1j * torch.angle(Rf)))
    return H / Rs


def wiener_operator(Rf, S, N, lam=1.0):
    """F = R* S / (|R|^2 S + lam N): the 2D Wiener deconvolution (S, N power spectra on the
    rfft2 grid, any common scale)."""
    torch = _torch()
    S = torch.as_tensor(S, device=Rf.device).double()
    N = torch.as_tensor(N, device=Rf.device).double()
    den = (Rf.abs() ** 2) * S + lam * N
    return torch.where(den > 0, Rf.conj() * S / den.clamp_min(1e-300), torch.zeros_like(Rf))


def apply(M, F, pad_w=20):
    """``irfft2(F rfft2(pad(M)))`` cropped back to M's shape: M (nw, nt) tensor or array, F an
    operator on the padded grid (:func:`fft_shape`). float64 tensor."""
    torch = _torch()
    M = torch.as_tensor(np.asarray(M) if not isinstance(M, torch.Tensor) else M, device=F.device).double()
    NW, NTr = F.shape
    NT = 2 * (NTr - 1)
    Y = torch.fft.irfft2(torch.fft.rfft2(_pad(M, NW, NT, pad_w)) * F, s=(NW, NT))
    return Y[pad_w:pad_w + M.shape[0], :M.shape[1]]


def forward(H, Rf, pad_w=20):
    """Charge image (e-) -> waveform (ADC) through the response (zero-padded, cropped)."""
    return apply(H, Rf, pad_w)


def power_spectrum(X, NW, NT, pad_w=20):
    """|rfft2(pad(X))|^2 (float64 tensor (NW, NT // 2 + 1))."""
    torch = _torch()
    X = torch.as_tensor(X).double() if not isinstance(X, torch.Tensor) else X.double()
    return torch.fft.rfft2(_pad(X, NW, NT, pad_w)).abs() ** 2


def smooth_spectrum(P, kw=5, kt=9):
    """A box average of a power spectrum over (kw wire-frequency, kt tick-frequency) bins, the wire
    axis cyclic (it is a full fft axis), the tick axis edge-replicated (rfft half)."""
    torch = _torch()
    P = torch.as_tensor(P).double()
    X = torch.cat([P[-(kw // 2):], P, P[:kw // 2]], 0) if kw > 1 else P
    X = torch.nn.functional.pad(X[None, None], (kt // 2, kt // 2, 0, 0), mode="replicate")[0, 0] if kt > 1 else X
    return torch.nn.functional.avg_pool2d(X[None, None], (kw, kt), stride=1)[0, 0]


def cell_sums(img, fw=1, ft=4):
    """Sum an (nw, nt) image over fw x ft cells -> (ceil(nw / fw), ceil(nt / ft)) (tensor or array, as given)."""
    torch = _torch()
    is_t = isinstance(img, torch.Tensor)
    X = img if is_t else torch.as_tensor(np.asarray(img))
    nw, nt = X.shape
    X = torch.nn.functional.pad(X[None], (0, (-nt) % ft, 0, (-nw) % fw))[0]
    Y = X.reshape(X.shape[0] // fw, fw, X.shape[1] // ft, ft).sum((1, 3))
    return Y if is_t else Y.numpy()


def cell_values(maps, keys, fill=0.0):
    """Per cell key (:func:`helix.data.cells.fkey`), the value of ``maps[gid][cw, ct]`` (``fill``
    outside a map or for a gid without one). numpy float64."""
    from helix.data.cells import unkey
    g, w, t = unkey(np.asarray(keys, np.int64))
    out = np.full(len(g), fill, np.float64)
    for gid, X in maps.items():
        X = X.cpu().numpy() if hasattr(X, "cpu") else np.asarray(X)
        m = (g == gid) & (w >= 0) & (w < X.shape[0]) & (t >= 0) & (t < X.shape[1])
        out[m] = X[w[m], t[m]]
    return out


def coeff_images(coeff, n_ticks, device="cpu"):
    """The waveforms of one event's stored coefficients: ``{gid: (n_wires, n_ticks) float32
    tensor}``, ADC. ``coeff`` is a dataset sample's ``coeff`` part (``band``, ``plane_gid``,
    ``wire``, ``tau``, ``value``, ``_meta`` with ``gids``, ``n_wires``, ``band_lengths``) or a
    :class:`helix.core.coeff_event.CoeffEvent`; bands absent from the rows (the dropped finest)
    are zero. Inverse of the chain's periodization DWT (``coif3``, :func:`helix.core.wavelet.reconstruct`)."""
    torch = _torch()
    from helix.core.wavelet import reconstruct
    if isinstance(coeff, dict):
        meta = coeff["_meta"]
        gids, n_wires, bl = np.asarray(meta["gids"]), np.asarray(meta["n_wires"]), list(meta["band_lengths"])
        wav = meta.get("wavelet", "coif3")
        band, pg, wire, tau = (np.asarray(coeff[k]) for k in ("band", "plane_gid", "wire", "tau"))
        val = np.asarray(coeff["value"], np.float32).reshape(-1)
    else:
        gids, n_wires, bl, wav = coeff.gids, coeff.n_wires, list(coeff.basis.band_lengths), coeff.basis.wavelet
        band, pg, wire, tau, val = coeff.band, coeff.plane_gid, coeff.wire, coeff.tau, coeff.value
    out = {}
    for gi, gid in enumerate(np.asarray(gids).tolist()):
        nw = int(n_wires[gi])
        m = pg == gid
        bands = [torch.zeros((nw, int(L)), dtype=torch.float32, device=device) for L in bl]
        for b in range(len(bl)):
            s = m & (band == b)
            if s.any():
                bands[b][torch.as_tensor(wire[s].astype(np.int64), device=device),
                         torch.as_tensor(tau[s].astype(np.int64), device=device)] = \
                    torch.as_tensor(val[s], device=device)
        out[int(gid)] = reconstruct(bands, wav, n_ticks)
    return out


def drop_finest(img, n_drop=1, wavelet="coif3", level=4):
    """What the corpus keeps of a waveform's band content: the chain's DWT (time padded to a
    multiple of 2^level), the ``n_drop`` finest detail bands zeroed, inverted (tensor in, tensor out)."""
    torch = _torch()
    from helix.core.wavelet import reconstruct, wavedec
    x = img.float() if isinstance(img, torch.Tensor) else torch.as_tensor(np.asarray(img, np.float32))
    nt = x.shape[-1]
    x = torch.nn.functional.pad(x, (0, (-nt) % (1 << level)))
    b, _ = wavedec(x, wavelet, level, "periodization")
    for i in range(len(b) - n_drop, len(b)):
        b[i] = torch.zeros_like(b[i])
    return reconstruct(b, wavelet, nt)


def incoherent_rms_adc(wire_lengths_m, enc=None, digitized=True):
    """The noise model's per-wire incoherent RMS (ADC): ``sqrt(white^2 + (y + z L)^2)``
    (:data:`helix.tpc.noise.DEFAULT_ENC`, L in metres) -- the series part is renormalised to
    ``y + z L`` per channel whatever its spectrum's shape -- plus, when ``digitized``, the ADC's
    rounding, a uniform error of variance 1/12 ADC^2."""
    from helix.tpc.noise import DEFAULT_ENC
    x, y, z = DEFAULT_ENC if enc is None else enc
    L = np.asarray(wire_lengths_m, np.float64)
    v = x * x + (y + z * L) ** 2
    return np.sqrt(v + (1.0 / 12.0 if digitized else 0.0))


def group_median_subtract(img, group=64, protect=None):
    """Wire-Cell-style coherent-noise removal on a raw (wires, ticks) waveform, no wavelet step: per
    readout group of ``group`` consecutive wires, the per-tick median over the group's wires is
    subtracted from each of them. ``protect`` (ADC): samples with |x| above it are left out of the
    median (signal protection; None: plain median). Tensor in, float tensor out."""
    torch = _torch()
    X = img if isinstance(img, torch.Tensor) else torch.as_tensor(np.asarray(img))
    X = X.float()
    out = X.clone()
    for g0 in range(0, X.shape[0], group):
        blk = X[g0:g0 + group]
        if protect is None:
            med = blk.median(0).values
        else:
            m = torch.where(blk.abs() <= protect, blk, torch.full_like(blk, float("nan")))
            med = torch.nan_to_num(m.nanmedian(0).values, nan=0.0)
        out[g0:g0 + group] = blk - med[None, :]
    return out


def point_charge_info(Kw, Pi, Pc=None, optimal=True, n_group=64):
    """Fisher information (1 / e-^2) on the charge q of a point deposit at a KNOWN location: its
    response ``Kw`` (wires, ticks; ADC per electron) in stationary noise with per-sample power
    spectra on the full DFT grid of length N = len(Pi) (``E|N_k|^2 = N P_k``):

      I = sum_k [sum_w |K_w(k)|^2 - c_k |sum_w K_w(k)|^2] / (N Pi_k),

    ``Pi`` the per-wire independent (incoherent) part; ``Pc`` an optional part common to the
    ``n_group`` wires of a readout group holding the deposit, as an optimal estimator treats it
    (``c_k = Pc_k / (Pi_k + n_group Pc_k)``, Sherman-Morrison) or, ``optimal=False``, as if it were
    independent per wire (``Pi + Pc`` on the diagonal). The matched filter attains
    ``sigma_q = 1 / sqrt(I)``."""
    Pi = np.asarray(Pi, np.float64)
    N = len(Pi)
    F = np.fft.fft(np.asarray(Kw, np.float64), n=N, axis=1)
    S2 = (np.abs(F) ** 2).sum(0)
    if Pc is None:
        return float((S2 / (N * Pi)).sum())
    Pc = np.asarray(Pc, np.float64)
    if not optimal:
        return float((S2 / (N * (Pi + Pc))).sum())
    return float(((S2 - Pc / (Pi + n_group * Pc) * np.abs(F.sum(0)) ** 2) / (N * Pi)).sum())


def enc_electrons(rms_adc, R):
    """Equivalent noise charge per wire per tick (e-): the RMS (ADC) over the response's peak
    (:func:`kernel_peak`, ADC per electron)."""
    return np.asarray(rms_adc, np.float64) / kernel_peak(R)
