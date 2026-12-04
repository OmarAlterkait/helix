"""pimm config: ``fm_f3_ab_batch.py`` with the step's mask ratio and mode shared by every rank
(``model.shared_mask_draw``) -- the quality A/B of the profile's straggler fix, against
``fm_f3_ab_b16`` (same events, schedule and batch).

    scripts/submit.sh fm_f3_ab_shared --resources.nnodes 4
"""
_base_ = ["./fm_f3_ab_batch.py"]

model = dict(shared_mask_draw=True)
