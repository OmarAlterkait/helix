"""helix.optical — optical (PMT / X-ARAPUCA) waveforms, data and simulation alike.

One codec for every light system (helix.optical.codec): SBND PMT and X-ARAPUCA, and goop's
simulated PMTs (codec.GOOP, its response calibrated in tests), built by helix.build (source
helix.build.SBNDSource). A system is its measured single-photon response
(helix.optical.calibrate); the codec deconvolves the window with it and keeps the integer-Haar
differences where the light, or the departure from it, reaches threshold, coarse sums always.
Optical shards (helix.optical.shard): one modality per file next to the TPC coefficient shards.
The light path has no tokenizer or model.
"""
from helix.optical.codec import GOOP, SBND, OpticalChain, OpticalSpec

__all__ = ["OpticalChain", "OpticalSpec", "SBND", "GOOP"]
