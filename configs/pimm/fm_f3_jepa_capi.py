"""pimm config: the latent-objective pilot, CAPI AS PUBLISHED (arXiv 2502.08769) -- ``fm_f3_jepa_pix.py`` with
``latent="capi"``: an EMA teacher encodes the whole event; its hidden tokens (LayerNorm'd, L2-normalised) are
clustered online by 4096 prototypes trained by their own cross-entropy, with Sinkhorn equalising the prototypes'
mass within each plane; a linear student head on the decoder's queries is scored by the cross-entropy of those
codes. ``pix_weight=0``: the pixel heads train as readouts on detached features.
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm_f3_jepa_pix.py"]

model = dict(latent="capi", latent_k=4096, pix_weight=0.0, lat_weight=1.0, ema=0.996,
             tau_s=0.12, tau_t=0.06, sk_iters=3)
save_path = str(_root("HELIX_EXP") / "jepa_capi_d256")

del _root
