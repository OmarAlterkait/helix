"""pimm config: the DATA axis of the scaling law at d=1536. One constant-LR run (3.11e-3, the 5-epoch optimum of the
width x LR bracket at d768-d1536) for 16 epochs over all 94,944 events, a kept iter_<N>.pth per epoch; 20% 1-sqrt
cooldown branches from epochs 4, 8 and 16 (fm_f3_w1536_long_cd_e*) score each horizon after its own cooldown. If a
late branch is worse than an earlier one, 3.11e-3 is too high at that horizon.

    scripts/submit.sh fm_f3_w1536_long --resources.nnodes 4
"""
_base_ = ["./fm_f3_merged_ms.py"]

model = dict(d=1536, heads=24, act_ckpt=True)
optimizer = dict(lr=3.11e-3)
epoch = 16
scheduler = dict(type="WSDStableLR", warmup="auto")
save_every_minutes = 20
