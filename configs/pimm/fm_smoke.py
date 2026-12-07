"""pimm config: a few real FMTrainer steps of a small model -- the wiring check.

pimm's Trainer, hooks, optimizer, scheduler and checkpointing against helix's model and the
corpus: the base's model at d=256 (d/d_base = 2, so muP scales), two blocks, 32 training events.

    scripts/helix_run.sh python -m pimm.train --config-file configs/pimm/fm_smoke.py
"""
from helix.paths import root as _root                            # noqa: E402

_base_ = ["./fm.py"]

save_path = str(_root("HELIX_EXP") / "fm_smoke")
num_worker = 2
epoch = 1
model = dict(d=256, blocks=2, dec_blocks=1, heads=4, compile_blocks=False)
data = dict(train=dict(max_len=32))

del _root
