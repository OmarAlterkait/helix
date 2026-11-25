"""pimm config: pilot arm of ``denoise_blocks.py`` -- plus 20,000 charged cells of the whole event for the charge term."""
_base_ = ["./denoise_blocks.py"]

model = dict(per_charged=True)
data = dict(train=dict(transform=[dict(type="CoeffTokenize", part="coeff", cfg="model"),
                                  dict(type="DenoiseBlocks", part="coeff", n_blocks=2000, n_charged=20000, support_min_q=25.0),
                                  dict(type="CoeffCollect", part="coeff")]))
