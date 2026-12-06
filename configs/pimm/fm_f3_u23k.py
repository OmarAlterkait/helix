"""pimm config: the UNIQUE-DATA axis at d768. fm_f3_w768_long's recipe (3.11e-3 constant, 16 GPUs) on only the first
23,736 training events, 64 passes (94,912 steps, as the full-data run's 94,944), a kept iter_<N>.pth per pass; 20%
cooldown branches (fm_f3_u23k_cd_e*) at the full-data run's epoch-2/4/8/16 step counts, on the same 23,736 events.

    scripts/submit.sh fm_f3_u23k --resources.nnodes 4
"""
_base_ = ["./fm_f3_merged_ms.py"]

data = dict(train=dict(max_len=23736))
optimizer = dict(lr=3.11e-3)
epoch = 64
scheduler = dict(type="WSDStableLR", warmup="auto")
save_every_minutes = 20
