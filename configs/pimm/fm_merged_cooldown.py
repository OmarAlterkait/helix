"""pimm config: the cooldown of the merged-token pilot (``fm_merged.py``) -- ``fm_cooldown.py``
from ``$HELIX_EXP/fm_merged``, with that run's tokenizer. Coeff-FM's ``init`` refuses a stable
run whose tokenizer is not this one.

    scripts/submit.sh fm_merged_cooldown --chain.jobs 1
"""
from helix.paths import root as _root                            # noqa: E402
from helix.model.tokenize import PatchConfig as _PatchConfig     # noqa: E402

_base_ = ["./fm_cooldown.py"]

TOKENIZER = dict(pw=8, tt=32)                                    # fm_merged.py's
transform = [dict(type="CoeffTokenize", part="coeff", cfg=TOKENIZER),
             dict(type="CoeffCollect", part="coeff")]
data = dict(train=dict(transform=transform))
model = dict(init=str(_root("HELIX_EXP") / "fm_merged"),
             n_slot=_PatchConfig(**TOKENIZER).n_slot, slot_band=_PatchConfig(**TOKENIZER).slot_band)
save_path = str(_root("HELIX_EXP") / "fm_merged_cooldown")

del _root, _PatchConfig
