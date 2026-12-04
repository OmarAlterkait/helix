"""pimm config: the coefficient FM, stable phase, over every run of the corpus.

A run is four choices, and only these differ between configs:

* the corpus: ``HELIX_CORPUS`` (a run dir; its parent is the corpus, ``_calib/RUNS.txt`` its runs);
* the model: ``model`` below; ``fm_smoke.py`` shrinks it;
* the phase: stable (this file), cooldown from a checkpoint (``fm_cooldown.py``);
* the length: ``epoch``.

Nothing here is a step count. Warmup and checkpoint cadence are ``"auto"``: FMTrainer
derives them from the run's own step count (pimm's ``iters_per_epoch * epoch``, i.e. the
split, the corpus and the GPU count) through :mod:`helix.model.schedule`. Anything else is a
``key=value`` override after ``--``, e.g. ``scripts/submit.sh fm -- model.plane_frac=0.25``.

    scripts/submit.sh fm --resources.nnodes 4 [pimm submit flags] [-- key=value ...]
"""

# helix is importable because scripts/submit.sh puts it on the PYTHONPATH the job inherits
# (configs/launch/_common.yaml; pimm's train.sh prepends its code snapshot and keeps the rest, on
# every link of a chain); by hand, scripts/helix_run.sh.
from helix.paths import root as _root                            # noqa: E402

custom_imports = dict(imports=["helix.integrations.pimm"], allow_failed_imports=False)

# ---------------------------------------------------------------------------- corpus
from helix.data.verify import corpus_runs as _corpus_runs     # noqa: E402
from helix.data.bins import reference_table as _reference_table  # noqa: E402

CORPUS = str(_root("HELIX_CORPUS").parent)
RUNS = _corpus_runs(CORPUS)
BINS = str(_reference_table())          # helix/data/data/reference_bins.json names the grid

# ---------------------------------------------------------------------------- run
weight = None
resume = False
evaluate = False                        # scored afterwards (helix.eval, a fine-tune), not by val loss
test_only = False
seed = 0
save_path = str(_root("HELIX_EXP") / "fm")

from helix.paths import scheduler as _scheduler                 # noqa: E402

# pimm's batch and workers are GLOBAL; one rank's values here. The FM takes one event per rank
# (no event separation; FMTrainer refuses anything else), so the batch IS the world size, and
# scripts/submit.sh appends batch_size / batch_size_val / batch_size_test / num_worker for the
# launch's nodes x GPUs. Nothing here reads the world size.
batch_size = 1
batch_size_val = 1
batch_size_test = 1
num_worker = int(_scheduler("train", "workers_per_gpu") or 4)

epoch = 3
eval_epoch = 1
clip_grad = 1.0
sync_bn = False
enable_amp = True
amp_dtype = "bfloat16"
empty_cache = False
empty_cache_per_epoch = False
find_unused_parameters = False
matmul_precision = "high"
prefetch_factor = None
detect_anomaly = False
mix_prob = 0
deterministic = False
param_dicts = None                      # FMTrainer takes muP's groups from the model
structured_logging = dict(enabled=False, trace_hooks=False, batch_stats_every=1,
                          max_file_size_mb=128, backup_count=3)

# ---------------------------------------------------------------------------- model
model = dict(
    type="Coeff-FM",
    bins=BINS,
    n_slot=128,                         # pw=16 * pt=8, fixed by the tokenizer
    n_band=4,                           # A4, D4, D3, D2 (D1 dropped)
    n_plane=6,
    d=768,
    blocks=12,
    dec_blocks=4,
    heads=12,                           # head dim 64 (fused_qk needs it)
    n_bins=128,                         # K=128 needs Ampere: logits ~2.4 GB at a full event
    mup=True,
    qk_norm=True,                       # without it the d768 stable phase went NaN
    d_base=128,
    rope_split=False,
    # Attention groups are chunks of the WHOLE event (helix.model.fm.FMModel): masking only removes
    # tokens from them, so which tokens may attend which is the same while pretraining and
    # downstream (every token visible). 4,096 / 8,192 event tokens hold ~1,024 / 2,048 visible ones
    # at the 75 % mask -- the groups the visible-count runs trained with. Visible-count groups shrank
    # ~4x in extent at full visibility; with the summed-nats objective that cost 1.9-2.8 nats per
    # occupied slot at 5 % masking (6.03-6.98 vs 4.13-4.23), and chunks of the event removed it
    # (docs/STATUS.md 11b).
    gp=4096,
    gd=8192,
    # Masking: 75 % of the tokens in whole locations (a view's 16 wires x 128 ticks, every band
    # together), whole views on 10 % of steps. Frozen along-wire probe (r2, full length, one run
    # each): locations 0.569, the same blocks per band 0.526, random tokens 0.525 (r1) -- hiding
    # one band leaves its signal visible in the others (docs/STATUS.md 11c).
    mask_mode="block",
    plane_frac=0.1,
    compile_blocks=True,
    fused_qk=True,
)
# The peak LR scales as sqrt(batch): 4.4e-3 at 16 events per step, the batch the recipe was
# measured at (2.2e-3 was the measured optimum at 4 events: SCIENCE sections 5, 9, at git tag
# archive-2026-11). muP transfers it across width only. ``optimizer.lr`` is the LR AT
# ``lr_ref_world`` ranks; FMTrainer applies lr * sqrt(world / lr_ref_world) at build.
optimizer = dict(type="AdamW", lr=4.4e-3, weight_decay=0.05, betas=(0.9, 0.95), fused=True)
lr_ref_world = 16
# "lr": only the peak LR follows the batch (above). "sde": beta2 (** kappa), the weight decay
# (x sqrt(kappa)), the warmup and the save spacing follow it too, kappa = world / lr_ref_world,
# from these values at lr_ref_world ranks (helix.model.schedule), so a run at another GPU count is
# the same optimizer per event; the one to compare batch sizes with.
batch_scaling = "lr"
scheduler = dict(type="WSDStableLR", warmup="auto")

# ---------------------------------------------------------------------------- data
# The objective is the likelihood of the hidden tokens' content. Querying empty patches as well
# (the joint likelihood of every hidden patch) calibrated existence (0.64 -> 0.08 nats per
# occupied slot) but cost every masking mode 0.09-0.26 nats per occupied slot of content, with no
# fine-tune change (2026-11-26/28, one seed per arm; docs/STATUS.md 11a), so it was removed.
transform = [
    dict(type="CoeffTokenize", part="coeff", cfg=dict(pw=16, pt=8)),
    dict(type="CoeffCollect", part="coeff"),
]
# The split hashes each event's identity, so it does not depend on the corpus's build,
# shard layout or run list.
HOLDOUT = dict(seed=0, fractions=dict(train=0.95, val=0.03, probe=0.02))
# The size cap is a guard against an outlier event, not a filter: d1m's largest event (1,066,152
# coefficients, 48k tokens) peaks at 13.9 GB in one d768 training step (4.7-6.7 GB with act_ckpt),
# within a 40 GB A100, where 600k -- from the padded-attention era -- dropped 18.9% of d1m's events,
# the busiest (2026-11-07). Training is A100-only (varlen attention needs sm80+), so no smaller GPU
# trains from this file. Training data only: there is no in-training evaluation (evaluate=False),
# so pimm builds no val/test loader.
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
hooks = [
    dict(type="CheckpointLoader"),
    dict(type="HelixProvenance"),       # provenance.json; refuses a resume on another corpus
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=1),
    dict(type="InformationWriter", log_frequency=200),
    dict(type="FiniteGuard", check_every=100, max_skips=20),
    dict(type="CheckpointSaverIteration", save_freq="auto"),   # model/last only, no iter_N.pth
    dict(type="StepWatchdog", timeout=300),     # a stuck rank dumps its stacks before NCCL's 600 s
]
train = dict(type="FMTrainer")
# A resume-state save (model/last) every this many minutes, besides the saver's (None: none), so a
# preempted job loses at most that much: FMTrainer adds a TimedCheckpointSaver after the saver.
save_every_minutes = None

del _root, _corpus_runs, _reference_table, _scheduler
