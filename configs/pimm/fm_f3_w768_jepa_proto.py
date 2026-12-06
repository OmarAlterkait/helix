"""pimm config: the latent-objective A/B at d=768 -- ``fm_f3_w768_lr07`` (4 epochs constant LR 3.11e-3, then a 1-sqrt
5th epoch; batch 16 on 4 nodes) with the prototype latent likelihood (helix.model.latent, ``latent="proto"``): an
EMA teacher (0.996 -> 1 over the run's 29,670 steps) encodes the whole event, 4096 prototypes, Sinkhorn codes;
the pixel heads train as readouts on detached features (``pix_weight=0``). Its control is fm_f3_w768_lr07 and the
seed repeat fm_f3_w768_lr07_s1 (the noise to beat); everything but the objective is theirs.

    scripts/submit.sh fm_f3_w768_jepa_proto --resources.nnodes 4
"""
_base_ = ["./fm_f3_w768_lr07.py"]

model = dict(latent="proto", latent_k=4096, latent_dp=256, pix_weight=0.0, lat_weight=1.0,
             ema=(0.996, 1.0), ema_steps=29670, tau_s=0.1, tau_t=0.05, sk_iters=3)
