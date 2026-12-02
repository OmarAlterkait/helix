"""The forward noise model in numpy (incoherent bit-exact to JAXTPC ``tools/noise.py``; coherent:
helix's model, the series spectrum per group with a log-normal group level): the reference
:mod:`helix.tpc.noise` (torch, the one the package uses) is tested against, statistically (torch's
RNG is not numpy's)."""
import numpy as np

from helix.tpc.noise import (DEFAULT_COH_GROUP_SIGMA, DEFAULT_COH_RATIO, DEFAULT_ENC, DEFAULT_GROUP_SIZE,
                             DEFAULT_SAMPLING_RATE_HZ, DEFAULT_SERIES_SPECTRUM, _series_spectrum_shape,
                             intrinsic_rms)


def incoherent_noise(shape, wire_lengths_m, rng, *, enc=DEFAULT_ENC,
                     series_spectrum=DEFAULT_SERIES_SPECTRUM,
                     sampling_rate_hz=DEFAULT_SAMPLING_RATE_HZ):
    """Per-channel independent noise, shape ``(n_channels, n_ticks)`` [ADC].

    Mirrors JAXTPC ``tools.noise._noise_core``: a frequency-shaped series
    component renormalised to ``series_rms = y + z*L`` per channel, plus a flat
    white component with RMS ``x``. ``wire_lengths_m`` is a scalar (uniform) or
    a ``(n_channels,)`` array, in METERS.
    """
    n_ch, n_ticks = int(shape[0]), int(shape[1])
    white_x, series_y, series_z = enc

    L = np.asarray(wire_lengths_m, dtype=np.float64).reshape(-1)
    if L.shape[0] == 1:
        L = np.full(n_ch, L[0])
    if L.shape[0] != n_ch:
        raise ValueError(
            f"wire_lengths_m has {L.shape[0]} entries but image has {n_ch} "
            f"channels (pass a scalar for uniform length or one value/channel)")
    series_rms = (series_y + series_z * L).astype(np.float64)  # (n_ch,)

    n_freq = n_ticks // 2 + 1
    spec = _series_spectrum_shape(n_ticks, series_spectrum, sampling_rate_hz)

    real = rng.standard_normal((n_ch, n_freq))
    imag = rng.standard_normal((n_ch, n_freq))
    if spec is not None:
        real = real * spec[None, :]
        imag = imag * spec[None, :]
    cpx = real + 1j * imag
    cpx[:, 0] = cpx[:, 0].real           # DC must be real
    if n_ticks % 2 == 0:
        cpx[:, -1] = cpx[:, -1].real     # Nyquist must be real (even n)

    shaped = np.fft.irfft(cpx, n=n_ticks, axis=1)
    cur = np.maximum(np.std(shaped, axis=1, keepdims=True), 1e-10)
    shaped = shaped / cur * series_rms[:, None]

    white = rng.standard_normal((n_ch, n_ticks)) * white_x
    return (shaped + white).astype(np.float32)


def coherent_noise(n_channels, n_ticks, rng, *, rms_adc, group_size=DEFAULT_GROUP_SIZE,
                   group_sigma=DEFAULT_COH_GROUP_SIGMA, series_spectrum=DEFAULT_SERIES_SPECTRUM,
                   sampling_rate_hz=DEFAULT_SAMPLING_RATE_HZ):
    """Per-group shared waveform broadcast to channels, ``(n_channels, n_ticks)``: the series
    spectrum (DC 0), RMS over groups ``rms_adc``, each group scaled by exp(group_sigma N(0,1))."""
    n_groups = (n_channels + group_size - 1) // group_size
    spec = _series_spectrum_shape(n_ticks, series_spectrum, sampling_rate_hz)
    spec = np.ones(n_ticks // 2 + 1) if spec is None else spec.copy()
    spec[0] = 0.0
    real = rng.standard_normal((n_groups, len(spec))) * spec
    imag = rng.standard_normal((n_groups, len(spec))) * spec
    imag[:, 0] = 0.0
    if n_ticks % 2 == 0:
        imag[:, -1] = 0.0
    wav = np.fft.irfft(real + 1j * imag, n=n_ticks, axis=1)
    realized = float(np.sqrt(np.mean(wav ** 2)))
    if realized > 0:
        wav = wav * (rms_adc / realized)
    if group_sigma > 0:
        wav = wav * np.exp(group_sigma * rng.standard_normal((n_groups, 1)))
    return wav[np.arange(n_channels) // group_size].astype(np.float32)


def generate_noise(shape, *, rng, wire_lengths_m=None, incoherent=True,
                   coherent=False, enc=DEFAULT_ENC,
                   series_spectrum=DEFAULT_SERIES_SPECTRUM,
                   sampling_rate_hz=DEFAULT_SAMPLING_RATE_HZ,
                   group_size=DEFAULT_GROUP_SIZE, coh_ratio=DEFAULT_COH_RATIO,
                   coh_group_sigma=DEFAULT_COH_GROUP_SIGMA):
    """Return a dense ``(n_channels, n_ticks)`` noise array [ADC].

    Plain numpy (NOT jitted). Returns the **noise** — the caller adds it to the
    signal::

        noisy = image + generate_noise(image.shape, rng=rng, coherent=True)

    Returning the noise (rather than the noisy image) keeps generation decoupled
    from application: it is easy to inspect/reuse/save the realization and robust
    to the caller's dtype / in-place choices. The ``incoherent`` / ``coherent``
    tags select the additive components; ``rng`` is an explicit
    ``np.random.Generator`` (the caller owns reproducibility).

    JAXTPC production output already carries incoherent noise, so the typical
    load-time use is ``incoherent=False, coherent=True`` (add the component
    JAXTPC omits by default); generate the full model only for noise-free input.
    ``wire_lengths_m`` (scalar or per-channel, METERS) is required by both components
    (the coherent level is ``coh_ratio`` x the median intrinsic RMS).
    """
    if len(shape) != 2:
        raise ValueError(f"generate_noise expects a 2-D (n_channels, n_ticks) "
                         f"shape, got {tuple(shape)}")
    n_ch, n_ticks = int(shape[0]), int(shape[1])
    noise = np.zeros((n_ch, n_ticks), dtype=np.float32)
    if (incoherent or coherent) and wire_lengths_m is None:
        raise ValueError("noise requires wire_lengths_m (scalar or per-channel, in meters)")
    if incoherent:
        noise += incoherent_noise((n_ch, n_ticks), wire_lengths_m, rng, enc=enc,
                                  series_spectrum=series_spectrum,
                                  sampling_rate_hz=sampling_rate_hz)
    if coherent:
        noise += coherent_noise(n_ch, n_ticks, rng, rms_adc=coh_ratio * intrinsic_rms(wire_lengths_m, enc),
                                group_size=group_size, group_sigma=coh_group_sigma,
                                series_spectrum=series_spectrum, sampling_rate_hz=sampling_rate_hz)
    return noise


def digitize(signal, pedestal, *, n_bits=12, adc_max=None, gain=1.0):
    """Quantize a pedestal-subtracted ADC image to integer codes.

    The production digitization step (mirrors JAXTPC ``electronics._digitize_signal``
    and the doraemon ``make_noisy`` path): add the pedestal back, optionally
    scale by ``gain``, round to the nearest integer, clip to the valid code range
    ``[0, adc_max]``, then subtract the pedestal again so the result stays
    pedestal-subtracted::

        out = round(signal*gain + pedestal).clip(0, adc_max) - pedestal

    ``adc_max`` defaults to ``(1 << n_bits) - 1`` (12-bit → 4095). Apply *after*
    noise (``image + generate_noise(...)``), as the last forward step. Returns a
    ``float32`` array, integer-valued, in ``[-pedestal, adc_max - pedestal]``.
    """
    x = np.asarray(signal, dtype=np.float32)
    amax = float(adc_max) if adc_max is not None else float((1 << int(n_bits)) - 1)
    raw = np.round(x * gain + pedestal)
    return np.clip(raw, 0.0, amax).astype(np.float32) - pedestal
