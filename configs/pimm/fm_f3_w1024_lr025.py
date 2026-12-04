"""pimm config: the d1024 learning-rate check. fm_f3_w1024 (muP-transferred LR 4.4e-3) stalls after epoch 2
and its cooled epoch-4 point is worse than d768's (held-out 5.415 vs 5.329 nats, view 5.063 vs 4.611). This is
the same model at peak LR 1.1e-3: 4 epochs at constant LR, then the 5th epoch as a 1-sqrt decay in the same job (all events every epoch;
fm_f3_w1024_cd_e4 is 4 epochs + 0.8 of cooldown), batch 16 on 4 nodes.

    scripts/submit.sh fm_f3_w1024_lr025 --resources.nnodes 4
"""
_base_ = ["./fm_f3_w1024.py"]

optimizer = dict(lr=1.1e-3)
epoch = 5
scheduler = dict(type="WSDCooldownLR", warmup="auto", floor=1e-3, stable_frac=0.8)
