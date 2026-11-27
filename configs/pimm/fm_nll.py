"""pimm config: the FM (``fm.py``) with empty patches queried beside the masked tokens, so that the
objective is the likelihood of every hidden patch, occupied or not (helix.model.tokenize.
empty_patches). A pilot arm: not the default."""
_base_ = ["./fm.py"]

data = dict(train=dict(transform=[dict(type="CoeffTokenize", part="coeff", cfg=dict(pw=16, pt=8), n_empty=8192),
                                  dict(type="CoeffCollect", part="coeff")]))
