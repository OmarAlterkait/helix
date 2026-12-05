"""pimm config: width x LR bracket at a fixed horizon (4 epochs constant LR, then the 5th epoch as a 1-sqrt
decay; all 94,944 events every epoch; batch 16 on 4 nodes). d=1536 at peak LR 1.1e-3 (1/4 of the muP-transferred 4.4e-3).
Paired with fm_f3_w1024_lr05 / _lr025: at d1024 the transferred LR stalls after epoch 2 and half of it does not,
so the bracket at each width says whether the optimum moves with width or with the horizon.

    scripts/submit.sh fm_f3_w1536_lr025 --resources.nnodes 4
"""
_base_ = ["./fm_f3_merged_ms.py"]

model = dict(d=1536, heads=24, act_ckpt=True)
optimizer = dict(lr=1.1e-3)
epoch = 5
scheduler = dict(type="WSDCooldownLR", warmup="auto", floor=1e-3, stable_frac=0.8)
save_every_minutes = 20
