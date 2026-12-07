# Runbook

Procedures as commands, run from the helix checkout. Paths, container and scheduler come from
`helix/sites/<site>.yaml` (`docs/ARCHITECTURE.md` §11), so the commands are the same at S3DF
and NERSC; differences are marked **S3DF:** / **NERSC:**. Anything heavier than a quick check
goes to Slurm: `corpus.sh`, `submit.sh`, `sweep.py` and `card.sh` submit or are their own jobs.

Order for a new corpus: host env (§1), build (§2), verify (§3), truth (§4), bin grid (§5),
train (§6), evaluate (§7, §8).

## 1. Host environment and tests

The submitting host needs a Python with PyYAML and `sbatch`; jobs run in the container.

    scripts/make_host_env.sh           # once: $HELIX_SCRATCH/launcher-venv (helix base + pimm's launch deps, no torch)
    source scripts/helix_env.sh        # exports HELIX_*, HELIX_CONTAINER_*, HELIX_SLURM_<KIND>_*
    $HELIX_SCRATCH/launcher-venv/bin/python -m helix.paths   # site, every root and its source, container, scheduler

Any `HELIX_*` in the environment wins over the profile (e.g. `HELIX_CORPUS=<root>/<run>`).
Set `HELIX_SITE` in batch jobs. **NERSC:** the system `python3` is 3.6, so the venv is needed.

    scripts/helix_run.sh python -m pytest tests -q

Every skip prints its reason (`-rs`, pyproject). Two levels:

* **CI** (`.github/workflows/ci.yml`, job `tests-cpu`, every push): the suite on a plain runner,
  helix from the lockfile with CPU torch -- no pimm, pimm-data, GPU or data. What needs those
  skips there, listed.
* **The gate** (before a merge, after an image or pimm pin change): the whole suite in the
  container on a GPU node, with pimm and the data REQUIRED. `HELIX_REQUIRE_PIMM=1` makes an
  unimportable pimm, and `HELIX_REQUIRE_DATA=1` a configured corpus or campaign root that is not
  a directory, an error before any test runs. What may still skip is what the site does not have:
  a root its profile declares `null` (**NERSC:** `HELIX_JAXTPC_ROOT`: the JAXTPC tests) -- read the `-rs` list; anything else skipping is a broken gate.

**NERSC** has no usable CPU allocation; a shared GPU also runs the CUDA tests:

    sbatch -A m5238_g -C gpu -q shared --gpus=1 -c 32 -t 02:00:00 --output=$HELIX_EXP/tests-%j.out \
        --wrap="cd $HELIX_ROOT && HELIX_INTERACTIVE=0 HELIX_REQUIRE_PIMM=1 HELIX_REQUIRE_DATA=1 \
                scripts/helix_run.sh python -m pytest tests -q -p no:cacheprovider"

`HELIX_CORPUS=<run dir>` points the real-data tests at another corpus (they read its first
shards and their `cells` truth).

**S3DF**, on a CPU node (the CUDA tests skip, saying so):

    sbatch --account=mli:cider-ml --partition=milano -c 8 --mem=32G -t 02:00:00 \
        --wrap="cd $HELIX_ROOT && HELIX_REQUIRE_PIMM=1 HELIX_REQUIRE_DATA=1 \
                scripts/helix_run.sh python -m pytest -q -p no:cacheprovider tests"

A collection error means the environment is wrong. `HELIX_FORWARD_ENV="VAR ..."` forwards more
variables into the container (every `HELIX_*` is forwarded already). To test a pimm-data working
tree instead of the image's copy (the caller's PYTHONPATH follows the checkouts under every runtime):
`HELIX_INTERACTIVE=0 PYTHONPATH=<pimm-data>/src scripts/helix_run.sh python -m pytest -q`.

## 2. Build a corpus

    scripts/corpus.sh plan      SOURCE OUT RUN_DIR...   # OUT/_calib/CHUNKS.txt and RUNS.txt
    scripts/corpus.sh calibrate SOURCE OUT              # one job: norm_sigma per run; mean -> norm_sigma_global.npy
    scripts/corpus.sh build     SOURCE OUT              # job arrays over CHUNKS.txt
    scripts/corpus.sh all       SOURCE OUT RUN_DIR...   # the three; build waits on calibrate (afterok)

    scripts/corpus.sh all sim $HELIX_CORPUS_ROOT/coeff_tpc_new $HELIX_SIM_ROOT/jaxtpc_wire/j00*

`SOURCE` is `sim`, `sbnd`, `module:Class` or a build script ending in `helix.build.main(Source)`.
For `sim`, a `RUN_DIR` is a campaign group (`doraemon_2026_f3_10k`: one group, 100 tasks); a
task is one sensor file (1000 events, 5 shards of 200). Environment: `EVENTS_PER_TASK` (500), `EVENTS_PER_SHARD` (sim
200, must divide 1000; else 100), `CAL_EVENTS` (100 per run), `CONFIG` (chain overrides; the same
for calibrate and build), `BUILD_ARGS` (e.g. `--no-optical`), `CONC` (16), `ARRAY_MAX` (100),
`LOGS` (`OUT/_logs`). One task on a 2080 Ti: ~13 min, ~226 MB per shard.

- **Order:** every shard embeds the global `norm_sigma`, so `build` refuses to start without it
  unless a calibration job is pending in the same `all`.
- **Resume:** rerun `scripts/corpus.sh build SOURCE OUT`; tasks run with `--skip-complete`.
- **A clean, unchanging tree:** every shard records the helix commit and dirty flag, and the
  verifier refuses a dirty tree or mixed commits. Build from a frozen worktree.
- **One GPU type:** the profile pins `scheduler.corpus` (**S3DF:** turing, `mli:default`,
  preemptable with `--requeue`; **NERSC:** A100, `shared`). A corpus built on another GPU type is
  a different corpus (new digest). `coeff_tpc_f3` was built at NERSC with `corpus.sh`, from the
  format-3 campaign at `$HELIX_SIM_ROOT` (`$CFS/m5238/users/oalter/doraemon_2026_f3_10k/data`:
  wire stage, labels, edep-sim steps).
- **Growing a corpus:** `plan` and `calibrate` OVERWRITE `OUT/_calib/{CHUNKS,RUNS}.txt` and
  `norm_sigma_global.npy`. A new group must reuse j000000's table (another table is another
  corpus) and append to the plan, which `corpus.sh` does not do yet; do not rerun them on an
  existing `OUT`. At NERSC `coeff_tpc_f3` holds group j000000 only.

One shard by hand on a GPU node:

    T=$HELIX_SIM_ROOT/jaxtpc_wire/j000000/jaxtpc_wire_j000085-000089
    scripts/helix_run.sh python -m helix.build sim --input $T/sensor/sim_wire_sensor_${T##*/}.h5 \
        --output OUT/j000000/sim_wire --device cuda --count 200 --events-per-shard 200 --shard-start 85

All options: `helix/build.py`'s docstring.

## 3. Verify

    scripts/helix_run.sh python -m helix.data.verify OUT                    # every run, against _calib/CHUNKS.txt
    scripts/helix_run.sh python -m helix.data.verify OUT/RUN --dataset-name sim_wire [--expect N]
    scripts/helix_run.sh python -m helix.data.verify compare A.h5 B.h5 [A2.h5 B2.h5 ...]

Prints `corpus OK` or the problems (exit 1). Against the plan, a gap the plan never wrote is
fine and a planned shard absent is an error; a run directory alone reports every gap. The
whole-corpus check reads every shard's metadata, so submit it for a full corpus. Count events
as distinct identities, not by summing `n_events`.

## 4. Truth

The truth of record is **1 x 1** (one cell per pixel): `scripts/build_truth.py --corpus RUN_DIR`
writes `{name}_cells_<k>.h5` beside each coeff shard from the campaign's `hits` /
`step_deposit` / labels / edep-sim steps at `HELIX_SIM_ROOT`. Existing files are skipped, so a
rerun resumes. CPU work, one process per shard, at any site that has the campaign:

    for d in $HELIX_CORPUS_ROOT/coeff_tpc_new/j00*; do
      sbatch --account=<cpu account> --partition=<cpu partition> -c 16 --mem=128G -t 12:00:00 \
          --wrap="$HELIX_ROOT/scripts/helix_run.sh python scripts/build_truth.py --corpus $d"
    done

Or as a job array of shard blocks: `SBATCH_ARGS=... scripts/truth.sh submit 1x1 OUT`.

Any coarser grid is derived from it, exactly (`helix.data.cells.aggregate`), with no simulation:

    scripts/helix_run.sh python scripts/build_truth.py --from RUN_DIR --grid 1x4 --out <root>/cells/j000000
    ln -s RUN_DIR/.. <root>/coeff                  # CoeffTPCDataset(data_root=<root>, ...)

The denoiser reads `$HELIX_SCRATCH/data_1x4_f3`, laid out that way.

**NERSC:** `$SCRATCH` is purged on inactivity. Re-stage from the durable copy:
`rsync -a $CFS/m5238/users/oalter/coeff_tpc_f3/ $SCRATCH/coeff_tpc_f3/`.

## 5. Bin grid

The production grid is named in `helix/data/data/reference_bins.json` and read from
`$HELIX_ARCHIVE/<name>.pt`. A site with the corpus verifies its copy instead of carrying it:

    scripts/helix_run.sh python -m helix.data.bins \
        --verify $HELIX_ARCHIVE/coeff_bins_f3_j000000_noisy.pt --corpus $HELIX_CORPUS

(`VERIFIED` or `MISMATCH`.) Derive a grid, for a new corpus only, after the build:

    scripts/helix_run.sh python -m helix.data.bins --corpus $HELIX_CORPUS --out $HELIX_ARCHIVE/<name>.pt

A new reference (a new name in the JSON with `digests: null`) logs three digests to paste into
`"digests"` and commit. `--like bins.pt` reuses a grid's recorded parameters. Do not re-derive
a grid for a grown corpus: it changes every trained head.

## 6. Train

    scripts/submit.sh CONFIG [--recipe preempt|interactive|PATH] [--run.name NAME] [pimm submit flags] [-- key=value ...]

`CONFIG` is a name in `configs/pimm/` or a path. `submit.sh` runs `pimm submit` on the host with
the site's facts as flags; submitit chains the links (`--chain.jobs`, default 8) and each resumes
from `$HELIX_EXP/NAME/model/last`. The same `NAME` with another config, overrides or node count
is refused, except a larger `epoch=`, which continues the run. `--resources.nnodes N` gives 4 GPUs per node; `--dry-run` renders only. Recipes:
`preempt` (default, 24 h links) and `interactive` (4 h; **NERSC** only, two jobs per user), both
4 nodes (`--resources.nnodes N` for another count).
**NERSC:** `submit.sh` refuses a pimm checkout not at the pinned `pimm_rev` or dirty
(`HELIX_PIMM_UNPINNED=1` overrides). **NERSC:** QOS preempt with a 2 h floor; a preempted link is
requeued under the same job id. **S3DF:** QOS normal (not preempted); links end on walltime.

    scripts/submit.sh fm                                           # stable phase over HELIX_CORPUS's corpus, 4 nodes
    scripts/submit.sh fm_cooldown -- model.init=fm@last           # its 20 % cooldown branch
    scripts/submit.sh fm --run.name fm_bs0 -- model.block_scales=0
    scripts/submit.sh fm_smoke --recipe interactive --resources.nnodes 1 --chain.jobs 1
    scripts/submit.sh denoise -- model.fm=$HELIX_EXP/fm_cooldown

- **No step counts.** Warmup is `"auto"` and the FM keeps one `iter_<N>.pth` per epoch; change
  the length with `epoch=`, or in events with `events=N` (whole passes over a nested subset of
  the split: `epoch` and `data.train.n_events` follow). A label subset (`data.train.n_events=N`)
  needs more epochs.
- **Batch = GPUs.** `submit.sh` appends `batch_size=W ... num_worker=...` for W = nodes x
  GPUs; `FMTrainer` refuses anything else and applies the sde rule to the FM's optimizer away
  from 16 ranks (the denoiser's LR is absolute). By hand (`python -m pimm.train`) on several
  ranks, pass the batch.
- **A cooldown from epoch k** is `fm_cooldown` with `model.init=<run>@epoch<k>` (or `@last`), no
  default. Its architecture and optimizer are the init run's, its length `cooldown_frac` (0.2) of
  the events that run had seen there (`fm_cooldown.py`'s docstring). A longer stable phase is the
  same run name with a larger `epoch=`: the chain resumes from its `model/last`.
- **Warm starts** are `model.init=<run>@epoch<k>` (the cooldown) or `model.fm=<run or checkpoint>` (the
  denoiser), never pimm's `weight=`. `model.pretrained=False` is from scratch.
- **A hung rank** dumps its stacks and exits after 300 s without a step (`StepWatchdog`); the
  NCCL flight recorder dumps on the collective timeout. The chain stops at a failure: resubmit
  the same command, which resumes.
- **GPU type:** sm80+ (A100) only for training and evaluation; never turing.
- **Train from a frozen tree.** A chain imports helix from the tree it was submitted from, on
  every link, for days: submit from a detached worktree, never from a checkout you keep editing.
  They live in `$HELIX_SCRATCH/trees/`:

      T=$HELIX_SCRATCH/trees/run-$(git rev-parse --short HEAD)
      git worktree add --detach "$T" HEAD && "$T"/scripts/submit.sh fm

- **Retries are pimm's, and only for walltime and preemption.** A batch chain is one submitit
  job: on the timeout signal or a preemption (NERSC requeues, same job id) the next link resumes
  from `model/last`, up to `--chain.jobs`. An interactive chain is a scron driver
  (`$HELIX_EXP/NAME/submitit/watchdog/`: `driver.log`, and `env.sh`, the submitting environment
  it runs in) that takes the next 4 h slot when the last one ended having written a newer
  checkpoint; three exits without progress mark it FAILED. A crash is not retried.

**A study** is a file: `$HELIX_SCRATCH/launcher-venv/bin/python scripts/sweep.py <study>.yaml
[--dry-run] [--only A,B]` submits each arm (named in `arms:`, or a `grid:` of dotted keys, one
arm per point) through `submit.sh`, an optional second stage per arm (`then:`, e.g. the
cooldown, which takes no length from its arm), and evaluation jobs (`after_each`, `after_all`) on the site's `eval` job kind, held by
`afterok` (the format: `scripts/sweep.py`'s docstring). Study files live with the study, not in
the repo; the configs of a finished study are archived at a tag (`f3-grid-2026-12`).

## 7. Evaluate an FM checkpoint

Held-out nats (one GPU, a few minutes per checkpoint), any number of checkpoints on the same
events and masks:

    EVAL="-A $HELIX_SLURM_EVAL_ACCOUNT -q $HELIX_SLURM_EVAL_QOS --gpus=1 -c 32 --mem=56G -t 02:00:00"
    # S3DF: add -p ampere.  NERSC: add -C gpu.
    sbatch $EVAL --wrap="HELIX_INTERACTIVE=0 $HELIX_ROOT/scripts/helix_run.sh python -m helix.eval heldout \
        $HELIX_EXP/fm_cooldown $HELIX_EXP/fm/model/iter_<N>.pth --out $HELIX_EXP/fm_cooldown/heldout.json"

`RUN` is a run directory (its `model/last`) or one weight file. Read `results.<path>.<mask>`:
`total`, `occ`, `val`, and `reducible` over the noise floor (null on another corpus or event
count).

The probe card (d1024: ~15 min on 4 GPUs, ~25 min on 2 with `--baselines`; it submits itself as one job of the site's `eval` kind, log in
`<out>.work/card-<jobid>.out`, `CARD_TIME` its wall time):

    scripts/card.sh $HELIX_EXP/fm_cooldown $HELIX_EXP/fm_cooldown/card.json
    scripts/card.sh RUN out.json --baselines          # + the untrained and raw-input arms (once per architecture)
    scripts/helix_run.sh python -m helix.eval pairs A.work B.work --out a_vs_b.json

Each stage is resumable (a stage whose output exists is skipped); `<out>.work/` keeps the
predictions `pairs` reads. `card.json` holds the headline (motif / PID, linear and MLP, with
event-bootstrap intervals), `uprobe` and `headroom`.

## 8. Evaluate a denoiser

    sbatch $EVAL -t 04:00:00 --wrap="HELIX_INTERACTIVE=0 $HELIX_ROOT/scripts/helix_run.sh python -m helix.eval \
        $HELIX_EXP/denoise --out $HELIX_EXP/denoise/eval.json"

The events are the probe split of the run's corpus (`--max-events N` for a quick look). A run
trained at another site finds its corpus and FM run under this site's roots, or takes `--corpus`
/ `--fm`; a different `basis_digest` is refused (do not work around it). Output: `eval.json` and
`eval.windows.npz`. Read `metrics.denoise` for the clear and crowded@near LAUC per energy and
view, against `amplitude` on the same windows (definitions: `docs/ARCHITECTURE.md` §10).

Compare two denoisers on identical windows, paired, seed by seed:

    scripts/helix_run.sh python -m helix.eval compare \
        --a $HELIX_EXP/dn_X/eval.windows.npz $HELIX_EXP/dn_X_s1/eval.windows.npz \
        --b $HELIX_EXP/dn_Y/eval.windows.npz $HELIX_EXP/dn_Y_s1/eval.windows.npz --out X_vs_Y.json

Without `--b`, `--arm presence --arm-b amplitude` gives what the denoiser adds over the corpus
gate. Read `views`: a difference carried by one view is not a win.


## 9. Where things are

| what | root | NERSC | S3DF |
|---|---|---|---|
| corpora | `HELIX_CORPUS_ROOT` | `$SCRATCH` | `/sdf/data/neutrino/omara` |
| the training run dir | `HELIX_CORPUS` | `$SCRATCH/coeff_tpc_f3/j000000` | `.../coeff_tpc_d1m/j000000` (retired; not updated) |
| runs | `HELIX_EXP` | `$CFS/m5238/users/oalter/exp/helix` (S3DF runs: `.../exp_s3df`) | `/sdf/data/neutrino/omara/exp/helix` |
| bin tables | `HELIX_ARCHIVE` | `$CFS/m5238/users/oalter/archive` | `/sdf/data/neutrino/omara/archive` |
| campaign | `HELIX_SIM_ROOT` | `$CFS/m5238/users/oalter/doraemon_2026_f3_10k/data` | `.../doraemon_campaigns/doraemon_2026_f3_10k/data` |
| pimm | `HELIX_PIMM_ROOT` | `$HOME/nu/pimm-pin2` (pinned) | `/sdf/group/neutrino/omara/pimm-fm` |
| transient | `HELIX_SCRATCH` | `$SCRATCH/helix`: `launcher-venv/`, `trees/`, `cache/` (XDG_CACHE_HOME) | not set |

**NERSC containers:** shifter in batch (submit.sh jobs, `corpus.sh`, `HELIX_INTERACTIVE=0`),
podman-hpc on an interactive TTY; `HDF5_USE_FILE_LOCKING=FALSE` comes from the profile. The
image is pinned by digest (`container.image`); a new one is built by `docker.yml` on push, then
`shifterimg pull <ref>` and `podman-hpc pull <ref>`, and the digest edited into the profile.
