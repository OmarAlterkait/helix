"""pimm config: the width sweep -- arm B's recipe (fm_f3_merged_ms: 8 epochs over ~95k events at constant
LR, batch 16 on 4 nodes, a kept iter_<N>.pth per epoch) at width d=1536, heads d/64, depth 12. muP
(d_base 128) carries arm B's LR, init and warmup across width unchanged. 20% 1-sqrt cooldowns are
branched from epochs 2, 4 and 8 (fm_f3_w1536_cd_e*), as for d768 (fm_f3_w768_cd_e*).

    scripts/submit.sh fm_f3_w1536 --resources.nnodes 4 --chain.jobs 6
"""
_base_ = ["./fm_f3_merged_ms.py"]

model = dict(d=1536, heads=24, act_ckpt=True)   # d1024 OOMed on rare large events on 40 GB A100s
save_every_minutes = 20
