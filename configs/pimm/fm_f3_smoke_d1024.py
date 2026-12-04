"""pimm config: a step-time / memory smoke of the arm-B recipe at width d=1024 (heads d/64), 1 node,
1,200 events (300 steps at 4 GPUs). No checkpoint is meant to be used.

    scripts/submit.sh fm_f3_smoke_d1024 --resources.nnodes 1
"""
_base_ = ["./fm_f3_merged_ms.py"]

model = dict(d=1024, heads=16)
data = dict(train=dict(max_len=1200))
epoch = 1
