"""pimm config: the latent-objective pilot, PURE LATENT LIKELIHOOD -- ``fm_f3_jepa_pix.py`` with
``latent="proto"`` (helix.model.latent): an EMA teacher encodes the whole event, its hidden tokens'
outputs are coded over 1024 learned prototypes by Sinkhorn-Knopp, and the decoder's queries are
scored by the categorical cross-entropy of those codes. ``pix_weight=0``: the pixel heads still
train (on detached features) and report nats, but no pixel gradient reaches the encoder or decoder.
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_jepa_pix.py"]

model = dict(latent="proto", latent_k=1024, latent_dp=256, pix_weight=0.0, lat_weight=1.0,
             ema=0.996, tau_s=0.1, tau_t=0.05, sk_iters=3)
save_path = str(_root("HELIX_EXP") / "jepa_proto_d256")

del _root
