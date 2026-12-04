"""pimm config: the d1024 learning-rate check. fm_f3_w1024 (muP-transferred LR 4.4e-3) stalls after epoch 2
and its cooled epoch-4 point is worse than d768's (held-out 5.415 vs 5.329 nats, view 5.063 vs 4.611). This is
the same model at peak LR 1.1e-3: 4 epochs at constant LR, then a 20% 1-sqrt decay in the same job (4.8 epochs,
as fm_f3_w1024_cd_e4: 4 epochs + 0.8 cooldown), batch 16 on 4 nodes.

    scripts/submit.sh fm_f3_w1024_lr025 --resources.nnodes 4
"""
_base_ = ["./fm_f3_w1024.py"]

optimizer = dict(lr=1.1e-3)
data = dict(train=dict(max_len=75955))
epoch = 6
scheduler = dict(type="WSDCooldownLR", warmup="auto", floor=1e-3, stable_frac=0.8333)
