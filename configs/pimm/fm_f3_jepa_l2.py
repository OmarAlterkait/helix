"""pimm config: the latent-objective pilot, I-JEPA / data2vec REFERENCE -- ``fm_f3_jepa_pix.py``
with ``latent="l2"``: the decoder's queries regress the EMA teacher's LayerNorm'd outputs at the
hidden tokens (mean squared error, a fixed-variance Gaussian NLL up to constants); no pixel gradient
in the trunk (``pix_weight=0``; the pixel heads still train as readouts).
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_jepa_pix.py"]

model = dict(latent="l2", pix_weight=0.0, lat_weight=1.0, ema=0.996)
save_path = str(_root("HELIX_EXP") / "jepa_l2_d256")

del _root
