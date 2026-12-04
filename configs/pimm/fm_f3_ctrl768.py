"""pimm config: CODE CONTROL -- arm B (fm_f3_merged_ms, d768) re-run from scratch on the current code for its first
3 epochs, same seed and data order, warmup fixed at arm B's resolved 1225 steps. Its per-step loss should track arm
B's train.log step for step if nothing between arm B's tree (c32ccb7) and the width runs' tree changed the dynamics.

    scripts/submit.sh fm_f3_ctrl768 --resources.nnodes 4
"""
_base_ = ["./fm_f3_merged_ms.py"]

epoch = 3
scheduler = dict(type="WSDStableLR", warmup=1225)
