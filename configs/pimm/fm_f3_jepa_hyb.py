"""pimm config: the latent-objective pilot, HYBRID -- ``fm_f3_jepa_proto.py`` with the pixel
likelihood's full gradient kept (``pix_weight=1``): today's loss plus the latent cross-entropy, both
in nats.
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_jepa_proto.py"]

model = dict(pix_weight=1.0)
save_path = str(_root("HELIX_EXP") / "jepa_hyb_d256")

del _root
