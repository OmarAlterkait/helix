"""pimm config: CODE CONTROL -- fm_f3_w1024 (d1024, heads 16, arm B's recipe) for its first 3 epochs on ARM B's
code (c32ccb7), same seed and data order, warmup fixed at fm_f3_w1024's resolved 1414 steps. If this does not
show fm_f3_w1024's stall from epoch 3 (paired step by step with its train.log), the code changes are the cause.

    scripts/submit.sh fm_f3_ctrl1024_old --resources.nnodes 4
"""
_base_ = ["./fm_f3_merged_ms.py"]

from helix.paths import root as _root  # noqa: E402

save_path = str(_root("HELIX_EXP") / "fm_f3_ctrl1024_old")   # never arm B's directory
del _root

model = dict(d=1024, heads=16)
epoch = 3
scheduler = dict(type="WSDStableLR", warmup=1414)

