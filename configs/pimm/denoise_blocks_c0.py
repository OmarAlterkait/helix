"""pimm config: pilot arm of ``denoise_blocks.py`` -- the same cells, the loss counted per charged cell (cat_nll_per_charged): its scale alone."""
_base_ = ["./denoise_blocks.py"]

model = dict(per_charged=True)
data = dict(train=dict(transform=[dict(type="CoeffTokenize", part="coeff", cfg="model"),
                                  dict(type="DenoiseBlocks", part="coeff", n_blocks=2000, support_min_q=25.0),
                                  dict(type="CoeffCollect", part="coeff")]))
