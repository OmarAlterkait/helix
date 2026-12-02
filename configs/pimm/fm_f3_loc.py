"""pimm config: format-3 pretraining, arm A (location blocks), band tokens -- ``fm.py`` on the
format-3 corpus with its own value grid, 8 epochs, a kept checkpoint per epoch and a per-step
masking ratio.

The corpus is ``coeff_tpc_f3`` (JAXTPC format 3, ``doraemon_2026_f3_10k`` group j000000: 500
shards of 200 events, ``basis_digest`` b24257cf..., built from format3 cb59ba4) under
``HELIX_CORPUS_ROOT``, its runs from its own ``_calib/RUNS.txt``. The split is fm.py's
``HOLDOUT`` (identity hash, train / val / probe = 0.95 / 0.03 / 0.02), so ``helix.eval --probe``
reads held-out events.

The value grid is ``coeff_bins_f3_j000000_noisy`` (derived 2026-12-02 from 120 events of this
corpus with ``--like`` the d1m grid's parameters, K=128, ``--allow-foreign-basis``). It is NOT
the packaged reference (``helix/data/data/reference_bins.json`` stays d1m's, which fm.py and every
d1m run read); its digests::

    edges       sha256:b10cad3f1cfae7daa8e35645ae6a8fab7eae5ad2b540fd87308bbc8c792ca745
    cent_asinh  sha256:506bb3a8c2a9b9c1b289acf8cd1ddd6796af19c685af1718bd69857481b8b196
    cent_ratio  sha256:e6f73239f528945b75309af8d402949509539c5e0724dca9052e4d2f06c681ae

Masking: whole locations (``block_scales=0``), whole views on 10% of steps, and the hidden share
of a block step drawn per step from U[0.5, 0.95] (``mask_ratio`` as a pair, helix.model.fm
``make_mask``) so the model does not learn to expect one share. The range's ends cost little:
on the corpus's largest event (1,046,124 coefficients) a d768 step peaks at 15.1 / 13.4 / 12.2
GiB at 0.5 / 0.75 / 0.95 with band tokens, 21.3 / 20.3 / 20.2 GiB with merged tokens (A100-40GB,
2026-12-02); no f3 event exceeds fm.py's 1.2M cap. Arm B is ``fm_f3_ms.py``
(multi-scale blocks); the merged-token variants are ``fm_f3_merged_{loc,ms}.py``. Cooldowns:
``<name>_cooldown.py``, each from its own stable run.

Checkpoints: ``save_freq="epoch"`` (FMTrainer: one save per epoch's steps) with
``save_iter_checkpoints=True``, so ``model/iter_<N>.pth`` is kept at every epoch end and
``python -m helix.eval --probe <save_path>/model/iter_<N>.pth`` scores that epoch.

    scripts/submit.sh fm_f3_loc --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402
from helix.data.verify import corpus_runs as _corpus_runs       # noqa: E402

_base_ = ["./fm.py"]

CORPUS = str(_root("HELIX_CORPUS_ROOT") / "coeff_tpc_f3")
RUNS = _corpus_runs(CORPUS)
BINS = str(_root("HELIX_ARCHIVE") / "coeff_bins_f3_j000000_noisy.pt")

epoch = 8
data = dict(train=dict(data_root=CORPUS, split=RUNS))
model = dict(bins=BINS, mask_mode="block", block_scales=0, plane_frac=0.1, mask_ratio=(0.5, 0.95))
save_path = str(_root("HELIX_EXP") / "fm_f3_loc")

# fm.py's hooks with one change, the saver: one save per epoch, each kept as iter_<N>.pth
# (tests/test_pimm_config.py checks the rest is fm.py's list).
hooks = [
    dict(type="CheckpointLoader"),
    dict(type="HelixProvenance"),
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=1),
    dict(type="InformationWriter", log_frequency=200),
    dict(type="FiniteGuard", check_every=100, max_skips=20),
    dict(type="CheckpointSaverIteration", save_freq="epoch", save_iter_checkpoints=True),
    dict(type="StepWatchdog", timeout=300),
]

del _root, _corpus_runs
