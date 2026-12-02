"""pimm config: the merged-token pilot, stable phase -- ``fm.py`` with tokens of 8 wires x 32
ticks that hold every band (``PatchConfig.tt``; 2 A4 + 2 D4 + 4 D3 + 8 D2 coefficients per wire,
128 slots), against today's band tokens of 16 wires x 8 coefficients of one band.

Everything else is ``fm.py``'s. The tokenizer is stated once, here; the model's slot count and
per-slot band (``slot_band``, which bins each value with its own band's edges) are derived from
it, and FMTrainer refuses a model and tokenizer that disagree. Its cooldown is
``fm_merged_cooldown.py``.

    scripts/submit.sh fm_merged --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402
from helix.model.tokenize import PatchConfig as _PatchConfig     # noqa: E402

_base_ = ["./fm.py"]

TOKENIZER = dict(pw=8, tt=32)
transform = [dict(type="CoeffTokenize", part="coeff", cfg=TOKENIZER),
             dict(type="CoeffCollect", part="coeff")]
data = dict(train=dict(transform=transform))
model = dict(n_slot=_PatchConfig(**TOKENIZER).n_slot, slot_band=_PatchConfig(**TOKENIZER).slot_band)
save_path = str(_root("HELIX_EXP") / "fm_merged")

del _root, _PatchConfig
