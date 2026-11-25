"""pimm config: ``fm_nll_cooldown.py`` with ``fm_nll_range.py``'s mask ratio."""
_base_ = ["./fm_nll_cooldown.py"]

model = dict(mask_ratio=(0.5, 0.99))
