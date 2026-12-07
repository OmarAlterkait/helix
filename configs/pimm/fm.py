"""pimm config: the coefficient FM, stable phase, over every run of the corpus.

A run is four choices, and only these differ between configs:

* the corpus: ``HELIX_CORPUS`` (a run dir; its parent is the corpus, ``_calib/RUNS.txt`` its runs) --
  ``coeff_tpc_f3`` (JAXTPC format 3, ``doraemon_2026_f3_10k``);
* the model: ``model`` below; ``fm_smoke.py`` shrinks it;
* the phase: stable (this file), then a cooldown branch from one of its checkpoints (``fm_cooldown.py``);
* the length: ``epoch``.

Nothing here is a step count. Warmup and checkpoint cadence are ``"auto"`` / ``"epoch"``: FMTrainer
derives them from the run's own step count (pimm's ``iters_per_epoch * epoch``, i.e. the split, the
corpus and the GPU count) through :mod:`helix.model.schedule`. Anything else is a ``key=value``
override after ``--``, e.g. ``scripts/submit.sh fm -- model.max_scale=0``.

    scripts/submit.sh fm --resources.nnodes 4 [pimm submit flags] [-- key=value ...]
"""

# helix is importable because scripts/submit.sh puts it on the PYTHONPATH the job inherits
# (configs/launch/_common.yaml; pimm's train.sh prepends its code snapshot and keeps the rest, on
# every link of a chain); by hand, scripts/helix_run.sh.
from helix.paths import root as _root                            # noqa: E402

# pimm's runtime defaults (amp dtype, cache and anomaly switches, eval batch sizes, ...): only
# what differs from them is written here.
_base_ = [str(_root("HELIX_PIMM_ROOT") / "configs" / "_base_" / "default_runtime.py")]

custom_imports = dict(imports=["helix.integrations.pimm"], allow_failed_imports=False)

# ---------------------------------------------------------------------------- corpus
from helix.data.verify import corpus_runs as _corpus_runs     # noqa: E402
from helix.data.bins import reference_table as _reference_table  # noqa: E402
from helix.model.tokenize import PatchConfig as _PatchConfig     # noqa: E402

CORPUS = str(_root("HELIX_CORPUS").parent)
RUNS = _corpus_runs(CORPUS)
BINS = str(_reference_table())          # helix/data/data/reference_bins.json names the grid

# ---------------------------------------------------------------------------- run
evaluate = False                        # scored afterwards (python -m helix.eval heldout / card), not in training
seed = 0
save_path = str(_root("HELIX_EXP") / "fm")

from helix.paths import scheduler as _scheduler                 # noqa: E402

# pimm's batch and workers are GLOBAL; one rank's values here. The FM takes one event per rank
# (no event separation; FMTrainer refuses anything else), so the batch IS the world size, and
# scripts/submit.sh appends batch_size / num_worker for the launch's nodes x GPUs. Nothing here
# reads the world size.
batch_size = 1
num_worker = int(_scheduler("train", "workers_per_gpu") or 4)

# 16 epochs of the ~95k training events at a constant LR; the cooldown is a separate branch run
# (fm_cooldown.py) from the checkpoint to be scored.
epoch = 16
clip_grad = 1.0
enable_amp = True
matmul_precision = "high"

# ---------------------------------------------------------------------------- model
# Merged tokens: every band's coefficients over 8 wires x 32 ticks in one 128-slot token
# (helix.model.tokenize.PatchConfig). The model's slot count and per-slot band follow from it, and
# FMTrainer refuses a model and a tokenizer that disagree.
TOKENIZER = dict(pw=8, tt=32)
model = dict(
    type="Coeff-FM",
    bins=BINS,
    n_slot=_PatchConfig(**TOKENIZER).n_slot,
    slot_band=_PatchConfig(**TOKENIZER).slot_band,
    n_band=4,                           # A4, D4, D3, D2 (D1 dropped)
    n_plane=6,
    # The architecture is FMModel's defaults (d1024, 12 + 4 blocks, groups of 4096 / 8192 tokens;
    # heads of dim 64, QK-norm and muP at base width 128 are fixed), the bin count the table's.
    # Attention groups are chunks of the WHOLE event: masking only removes tokens from them, so
    # which tokens may attend which is the same while pretraining and downstream.
    # Masking (helix.model.mask): one view of each volume on 10 % of steps, drift-time slabs across
    # every view of a volume on 30 %, single-view boxes otherwise; a box is a location (16 wires x
    # 128 ticks) x 2**s, a slab its time extent x 2**s, s drawn per step from 0..max_scale; the
    # hidden share drawn per step from U[ratio_lo, ratio_hi]. Boxes are placed over the whole
    # detector, empty ones included, and the objective scores the hidden region's existence map
    # beside its content. Every knob is a scalar, so each can be overridden after ``--``.
    p_view=0.1,
    p_slab=0.3,
    max_scale=3,
    ratio_lo=0.5,
    ratio_hi=0.95,
    existence=True,
    compile_blocks=True,
)
# The optimizer at ``lr_ref_world`` ranks; muP transfers the LR across width. At another rank count
# FMTrainer applies the sde rule (helix.model.schedule): peak LR x sqrt(kappa), beta2 ** kappa,
# weight decay x sqrt(kappa), warmup and save spacing in events (kappa = world / lr_ref_world), so
# the run is the same optimizer per event; at lr_ref_world ranks every value is the one written here.
optimizer = dict(type="AdamW", lr=3.11e-3, weight_decay=0.05, betas=(0.9, 0.95), fused=True)
lr_ref_world = 16
scheduler = dict(type="WSDStableLR", warmup="auto")

# ---------------------------------------------------------------------------- data
# The objective is the likelihood of the hidden region (summed nats per occupied hidden slot): which
# positions hold a token, their slots' occupancy and values.
transform = [
    dict(type="CoeffTokenize", part="coeff", cfg=TOKENIZER),
    dict(type="CoeffCollect", part="coeff"),
]
# The split hashes each event's identity, so it does not depend on the corpus's build,
# shard layout or run list.
HOLDOUT = dict(seed=0, fractions=dict(train=0.95, val=0.03, probe=0.02))
# The size cap is a guard against an outlier event, not a filter: no format-3 event exceeds it.
# Training data only: there is no in-training evaluation (evaluate=False), so pimm builds no
# val/test loader.
data = dict(
    train=dict(type="CoeffTPCDataset", data_root=CORPUS, split=RUNS, dataset_name="sim_wire",
               modalities=("coeff",), transform=transform, holdout=HOLDOUT, split_role="train",
               max_event_size=1_200_000),
)

# ---------------------------------------------------------------------------- hooks
# Order matters twice. HelixProvenance after CheckpointLoader, so a resumed link records the
# step it resumed at. StepWatchdog after the saver, so its timer is armed once a save has
# finished: a checkpoint to $CFS took 16-20 s, but a slow filesystem must not kill a run that
# would otherwise resume (a save stuck in a collective still hits NCCL's 600 s timeout).
# The saver keeps one iter_<N>.pth per epoch (save_freq="epoch"): the cooldown branches start from
# them, and ``python -m helix.eval card <run>/model/iter_<N>.pth`` scores any epoch.
hooks = [
    dict(type="CheckpointLoader"),
    dict(type="HelixProvenance"),       # provenance.json; refuses a resume on another corpus
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=1),
    dict(type="InformationWriter", log_frequency=200),
    dict(type="FiniteGuard", check_every=100, max_skips=20),
    dict(type="CheckpointSaverIteration", save_freq="epoch", save_iter_checkpoints=True),
    dict(type="StepWatchdog", timeout=300),     # a stuck rank dumps its stacks before NCCL's 600 s
]
train = dict(type="FMTrainer")
# A resume-state save (model/last) every this many minutes, besides the saver's (None: none), so a
# preempted job loses at most that much: FMTrainer adds a TimedCheckpointSaver after the saver.
save_every_minutes = 20

del _root, _corpus_runs, _reference_table, _scheduler, _PatchConfig
