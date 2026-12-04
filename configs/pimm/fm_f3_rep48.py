"""pimm config: the repetition test at fixed compute (d768, batch 16) -- arm B's recipe from scratch on
the first 47472 training events only, 8 passes at constant LR (23,736 steps at 16 GPUs, as arm B's
4 epochs over all 94,944), then 1 more pass(es) = 47,472 events of 1-sqrt decay in the same job
(WSDCooldownLR, stable_frac = 8/9). Same steps and cooldown events as fm_f3_rep95_cd.

    scripts/submit.sh fm_f3_rep48 --resources.nnodes 4
"""
_base_ = ["./fm_f3_merged_ms.py"]

data = dict(train=dict(max_len=47472))
epoch = 9
scheduler = dict(type="WSDCooldownLR", warmup="auto", floor=1e-3, stable_frac=0.888889)
save_every_minutes = 20
