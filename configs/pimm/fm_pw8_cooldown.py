"""pimm config: the cooldown of the 8-wire control (``fm_pw8.py``) -- ``fm_cooldown.py`` from
``$HELIX_EXP/fm_pw8``, with that run's tokenizer. Coeff-FM's ``init`` refuses a stable run whose
tokenizer is not this one.

    scripts/submit.sh fm_pw8_cooldown --chain.jobs 1
"""
from helix.paths import root as _root                            # noqa: E402
from helix.model.tokenize import PatchConfig as _PatchConfig     # noqa: E402

_base_ = ["./fm_cooldown.py"]

TOKENIZER = dict(pw=8, pt=8)                                     # fm_pw8.py's
transform = [dict(type="CoeffTokenize", part="coeff", cfg=TOKENIZER),
             dict(type="CoeffCollect", part="coeff")]
data = dict(train=dict(transform=transform))
model = dict(init=str(_root("HELIX_EXP") / "fm_pw8"),
             n_slot=_PatchConfig(**TOKENIZER).n_slot, slot_band=_PatchConfig(**TOKENIZER).slot_band)
save_path = str(_root("HELIX_EXP") / "fm_pw8_cooldown")

del _root, _PatchConfig
