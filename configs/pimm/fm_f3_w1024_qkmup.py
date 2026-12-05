"""pimm config: CAUSALITY CHECK for the d1024 stall. fm_f3_w1024 (d1024, LR 4.4e-3) stalls from epoch 3 while
its shared, base-LR QK-norm gains run away in enc.11 / dec.0 / dec.1 (lr_diag/REPORT.md). Same run, same seed and
data order, 3 epochs, with the gains in their own group at base/m (model.qk_gain="mup"). Compare with fm_f3_w1024's
per-epoch train loss (6.573 / 6.200 / 6.124) and enc.11's sum(g_q*g_k)/8 (26.5 / 43.2 / 56.3): if the gains stay
bounded AND the loss keeps falling like d768's (6.568 / 6.177 / 6.033), the runaway is the cause.

    scripts/submit.sh fm_f3_w1024_qkmup --resources.nnodes 4
"""
_base_ = ["./fm_f3_w1024.py"]

model = dict(qk_gain="mup")
epoch = 3
scheduler = dict(type="WSDStableLR", warmup="auto")
