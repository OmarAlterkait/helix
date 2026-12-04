"""pimm config: the width sweep -- arm B's recipe (fm_f3_merged_ms: 8 epochs over ~95k events at constant
LR, batch 16 on 4 nodes, a kept iter_<N>.pth per epoch) at width d=1024, heads d/64, depth 12. muP
(d_base 128) carries arm B's LR, init and warmup across width unchanged. 20% 1-sqrt cooldowns are
branched from epochs 2, 4 and 8 (fm_f3_w1024_cd_e*), as for d768 (fm_f3_w768_cd_e*).

    scripts/submit.sh fm_f3_w1024 --resources.nnodes 4 --chain.jobs 6
"""
_base_ = ["./fm_f3_merged_ms.py"]

model = dict(d=1024, heads=16)
save_every_minutes = 20
