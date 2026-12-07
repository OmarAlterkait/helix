"""pimm config: the hybrid latent A/B at d=768 -- ``fm_f3_w768_lr07`` (4 epochs constant LR 3.11e-3, then a 1-sqrt
5th epoch; batch 16 on 4 nodes) plus the content-code latent term of ``fm_f3_jepa_hyb_c``: an EMA teacher
(0.996) encodes the whole event; its last-layer hidden tokens, minus their per-(plane, 512-tick block) mean and
LayerNorm'd, are clustered online by 4096 prototypes with per-plane Sinkhorn (CAPI, arXiv 2502.08769), and a
linear student head on the decoder queries is scored by the cross-entropy of those codes. The pixel likelihood
stays at full weight (``pix_weight=1``, ``lat_weight=1``). Its control is fm_f3_w768_lr07; everything but the
objective is theirs.

    scripts/submit.sh fm_f3_w768_jepa_hyb_c --resources.nnodes 4
"""
_base_ = ["./fm_f3_w768_lr07.py"]

model = dict(latent="capi", latent_k=4096, pix_weight=1.0, lat_weight=1.0, ema=0.996,
             tau_s=0.12, tau_t=0.06, sk_iters=3, tgt_center=512)
