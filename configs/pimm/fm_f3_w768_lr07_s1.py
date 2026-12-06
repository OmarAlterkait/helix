"""pimm config: SEED REPEAT (seed=1) of fm_f3_w768_lr07, for the end-to-end noise of held-out and probes. width x LR bracket at a fixed horizon (4 epochs constant LR, then the 5th epoch as a 1-sqrt
decay; all 94,944 events every epoch; batch 16 on 4 nodes). d=768 at peak LR 3.11e-3 (0.71x the muP-transferred 4.4e-3),
on the sqrt(2) grid 1.1 / 1.56 / 2.2 / 3.11 / 4.4 e-3 that brackets each width's optimum (fm_f3_w*_lr*).

    scripts/submit.sh fm_f3_w768_lr07 --resources.nnodes 4
"""
_base_ = ["./fm_f3_merged_ms.py"]

model = dict(d=768, heads=12)
seed = 1
optimizer = dict(lr=3.11e-3)
epoch = 5
scheduler = dict(type="WSDCooldownLR", warmup="auto", floor=1e-3, stable_frac=0.8)
save_every_minutes = 20
