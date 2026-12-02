"""pimm config: the merged-token pilot's control, stable phase -- ``fm.py`` with today's band
tokens at 8 wires instead of 16 (8 coefficients of one band, 64 slots): the wire half of
``fm_merged.py``'s change alone.

Everything else is ``fm.py``'s; the model's slot count follows from the tokenizer, and FMTrainer
refuses a model and tokenizer that disagree. Its cooldown is ``fm_pw8_cooldown.py``.

    scripts/submit.sh fm_pw8 --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402
from helix.model.tokenize import PatchConfig as _PatchConfig     # noqa: E402

_base_ = ["./fm.py"]

TOKENIZER = dict(pw=8, pt=8)
transform = [dict(type="CoeffTokenize", part="coeff", cfg=TOKENIZER),
             dict(type="CoeffCollect", part="coeff")]
data = dict(train=dict(transform=transform))
model = dict(n_slot=_PatchConfig(**TOKENIZER).n_slot, slot_band=_PatchConfig(**TOKENIZER).slot_band)
save_path = str(_root("HELIX_EXP") / "fm_pw8")

del _root, _PatchConfig
