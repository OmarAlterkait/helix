"""pimm config: ``fm_f3_loc.py`` with merged-band tokens of 8 wires x 32 ticks
(``PatchConfig.tt``, 128 slots holding every band; the merged-token pilot's ``fm_merged.py``
tokenizer). The model's slot count and per-slot band follow from the tokenizer, and FMTrainer
refuses a model and tokenizer that disagree. Its cooldown is ``fm_f3_merged_loc_cooldown.py``.

    scripts/submit.sh fm_f3_merged_loc --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402
from helix.model.tokenize import PatchConfig as _PatchConfig     # noqa: E402

_base_ = ["./fm_f3_loc.py"]

TOKENIZER = dict(pw=8, tt=32)
transform = [dict(type="CoeffTokenize", part="coeff", cfg=TOKENIZER),
             dict(type="CoeffCollect", part="coeff")]
data = dict(train=dict(transform=transform))
model = dict(n_slot=_PatchConfig(**TOKENIZER).n_slot, slot_band=_PatchConfig(**TOKENIZER).slot_band)
save_path = str(_root("HELIX_EXP") / "fm_f3_merged_loc")

del _root, _PatchConfig
