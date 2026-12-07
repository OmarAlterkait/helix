"""pimm config: the supervised denoiser -- a pretrained FM run plus a per-cell head.

Noisy coefficient tokens -> pre-response charge per 1-wire x 4-tick cell and its presence, one
categorical head over no-charge + 256 charge bins (helix.model.denoise; labels:
helix.data.denoise.DenoiseBlocks on the ``cells`` truth):

* the encoder is the FM run ``model.fm`` (default ``$HELIX_EXP/fm_cooldown``, the cooled FM): its
  architecture, its tokenizer (``CoeffTokenize(cfg="model")``, filled by FMTrainer from that run)
  and, with ``model.pretrained=True``, its last weights; ``pretrained=False`` is the from-scratch
  baseline on the same architecture; ``model.freeze_encoder=True`` keeps the encoder fixed. With
  merged tokens the head joins a cell to ONE covering token and its 3 x 3 neighbourhood
  (:func:`helix.model.cells_join.n_columns`);
* ``model.lin_amp_scale`` 30 adds the linear amplitude sinh(inp) / S as input columns, zero at the
  start (it tightens bright charge at unchanged detection);
* presence = q > 25 e- (``_SUPPORT_MIN_Q``), shared by the labels and the model (bin 0);
* encoder LR 3e-3 (muP-scaled), head LR 1e-2 (``model.lr_head``), linear warmup ("auto") then a
  cosine to 2 %; 4 epochs (~23.7k steps at 16 GPUs);
* label cells drawn from the INPUT alone (``DenoiseBlocks``): every covered cell of 2,000 random
  16-wire x 128-tick blocks; the loss is the head's cross-entropy averaged over them, the plain
  likelihood, so presence is calibrated on natural cells;
* the data: ``$HELIX_SCRATCH/data_1x4_f3``, the corpus and its 1 x 4 truth as one run::

      data_1x4_f3/coeff -> $HELIX_CORPUS_ROOT/coeff_tpc_f3
      data_1x4_f3/cells/j000000/sim_wire_cells_<k>.h5    (summed exactly from the 1 x 1 truth
                                                          beside each shard, build_truth.py --from)

  its run list the corpus's own (``_calib/RUNS.txt``);
* ``checkpoint_decoder``: the head recomputes its attention blocks in the backward (the same
  numbers; a 1 x 4 event's ~150k query cells otherwise run a 40 GB A100 out of memory);
* the train split is the FM's identity-hash HOLDOUT; the run's weight is ``model/last``. No
  in-training evaluation: ``python -m helix.eval <this run> --out e.json`` scores it.

Label efficiency: ``data.train.n_events=N`` trains on a fixed, nested random subset of the train
split (``data.train.subset_seed``); raise ``epoch`` with it, since the length is in epochs.

    scripts/submit.sh denoise --resources.nnodes 4 [-- key=value ...]
"""
from helix.paths import root as _root                            # noqa: E402
from helix.data.verify import corpus_runs as _corpus_runs       # noqa: E402

_base_ = ["./fm.py"]

save_path = str(_root("HELIX_EXP") / "denoise")
epoch = 4

_SUPPORT_MIN_Q = 25.0                                            # e-: presence = q above this

model = dict(
    _delete_=True,
    type="Coeff-Denoise",
    fm=str(_root("HELIX_EXP") / "fm_cooldown"),
    pretrained=True,
    freeze_encoder=False,
    lr_head=1e-2,
    lin_amp_scale=30.0,
    support_min_q=_SUPPORT_MIN_Q,
    checkpoint_decoder=True,
    compile_blocks=True,
)
optimizer = dict(lr=3e-3)
lr_ref_world = None                     # the denoiser's optimizer is absolute (fm.py's follows the sde rule)
scheduler = dict(_delete_=True, type="WarmupCosineLR", warmup="auto", floor=0.02)

# ---------------------------------------------------------------------------- data
_tokenize = dict(type="CoeffTokenize", part="coeff", cfg="model")
_collect = dict(type="CoeffCollect", part="coeff")
data = dict(
    train=dict(data_root=str(_root("HELIX_SCRATCH") / "data_1x4_f3"),
               split=_corpus_runs(str(_root("HELIX_CORPUS").parent)),
               modalities=("coeff", "cells"), cells_columns=("key", "q"), n_events=None, subset_seed=0,
               transform=[_tokenize, dict(type="DenoiseBlocks", part="coeff", n_blocks=2000,
                                          support_min_q=_SUPPORT_MIN_Q), _collect]),
)

# ---------------------------------------------------------------------------- hooks
hooks = [                                   # the order is fm.py's, and why
    dict(type="CheckpointLoader"),
    dict(type="HelixProvenance"),
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=1),
    dict(type="InformationWriter", log_frequency=50),
    dict(type="GradientNormLogger", log_frequency=50),   # pre-clip norm: is clip_grad (fm.py's 1.0) binding?
    dict(type="FiniteGuard", check_every=100, max_skips=20),
    dict(type="CheckpointSaverIteration", save_freq="auto"),
    dict(type="StepWatchdog", timeout=300),     # a stuck rank dumps its stacks before NCCL's 600 s
]

del _root, _corpus_runs, _tokenize, _collect, _SUPPORT_MIN_Q
