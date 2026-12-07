# CLAUDE.md

Guidance for Claude Code working in this repository.

HELIX: LArTPC wire data -> coherent-noise removal and wavelet sparsification -> a coefficient
corpus (`coeff_tpc_f3`) -> a masked-autoencoder FM trained on noisy coefficients (scored by
held-out nats and the probe card) -> a fine-tuned denoiser, evaluated against simulation truth.
Read `docs/ARCHITECTURE.md` (the code), `docs/RUNBOOK.md` (commands) and `docs/STATUS.md`
(recipes, evidence, decisions, open work) before changing anything substantial. History is in
git and the tags `archive-2026-11`, `eval-probes-final` and `f3-grid-2026-12`; docs describe
the code as it is, not how it got there.

## The boundary

`helix.core` and `helix.tpc` must NEVER import `pimm_data` (pimm-data requires torch>=2.5 and
hdf5plugin; the corpus builder must not depend on it). torch is allowed there and is imported
at module scope by `helix.core.robust` and `helix.tpc` (chain, gate, noise, thresholds). Only
`helix/data/dataset.py` and `helix/integrations/*` import pimm-data / pimm at module scope;
`helix.build.SimSource` defers one import (`densify`) and `helix.provenance` imports pimm-data
inside `provenance()` (it is never imported at module scope). `tests/test_boundary.py` also requires a `LIGHT`
list (the packages, `helix.paths`, `helix.data.{bins,verify,cells,denoise}`,
`helix.model.tokenize`, `helix.model.checkpoint`, `helix.eval`, `helix.eval.events`) to import
with neither torch nor pimm-data, because `pimm submit` loads training configs on a host without
them, and forbids the string `'cells'` in pretraining code. Read it before moving code.

## Commands

Everything runs in the site's container; nothing names it. Runtime, image, interpreter, binds,
roots and scheduler facts are in `helix/sites/<site>.yaml`.

```bash
source scripts/helix_env.sh && $HELIX_PYTHON -m helix.paths   # FIRST: site, roots, container, scheduler
scripts/helix_run.sh python -m pytest tests -q
scripts/submit.sh fm                                          # training (4 nodes), through pimm submit, on the host
scripts/helix_run.sh python -m helix.eval heldout RUN --out h.json   # FM: held-out nats (an A100)
scripts/card.sh RUN card.json                                 # FM: the probe card (submits itself)
scripts/helix_run.sh python -m helix.eval RUN --out e.json    # denoiser
```

`$HELIX_PYTHON` is the host venv `scripts/make_host_env.sh` builds (once; the system python3 is
3.6). The site is `HELIX_SITE`, or detected from `$NERSC_HOST` / `/sdf`. Submitting happens on the
host (sbatch is not in the container), in that venv.

`helix_run.sh` sets `PYTHONNOUSERSITE=1` (a bound home would leak `~/.local` packages into the
image), `PYTHONPATH=pimm:helix` followed by the caller's, and the site's `env:`. Only `HELIX_*`,
the profile's `env:` and the names in `HELIX_FORWARD_ENV` reach a containerised job; anything
else is silently dropped. The image installs pimm-data: to test a working tree,
`HELIX_INTERACTIVE=0 PYTHONPATH=<pimm-data>/src scripts/helix_run.sh python -m pytest ...`.

**pimm is pinned per site** (`scheduler.train.pimm_rev`); `submit.sh` refuses another or a dirty
checkout. At NERSC the pin is a local, unpushed pimm-private commit (bundle
`$HELIX_ARCHIVE/pimm-helix-min.bundle`) whose launch preflight skips custom imports. A new pin is
a NEW detached worktree plus both profile lines: running chains import the old one by path.

**Two runtimes at NERSC.** podman-hpc is interactive and single-node (no NCCL plugin: 1.23 GiB/s
across nodes against shifter's 4.9). shifter is the batch runtime pimm's launcher drives.
`helix_run.sh` picks podman-hpc on a TTY; `HELIX_INTERACTIVE=0` forces shifter.

## Patterns worth knowing

- **The corpus is compression; the tokenizer is interpretation.** Shards store raw
  coefficients plus a `norm_sigma` table applied at tokenize. Changing the wavelet, gate,
  threshold or `tau` is a full rebuild and a new `basis_digest`, incomparable with every
  checkpoint; changing patch size, `n_bands` or masking is a config change and a retrain.
  Every shard carries its format stamp; there are no legacy read paths.
- **One recipe per component.** `fm.py` / `fm_cooldown.py`, `denoise.py`, and `fm_smoke.py` for
  wiring; a variant is a `key=value` override, and a study's configs are archived at a tag once
  written up, not kept beside the recipe. No backwards compatibility for removed options: a run
  that recorded one at another value is refused, not reinterpreted.
- **Configs state intent.** No step counts (`"auto"` warmup, `"epoch"` saves), no world size.
  Warm starts are `model.init=<run>@epoch<k>` / `model.fm=<run>`, never pimm's `weight=`.
- **Reading a run has one owner:** `helix.model.checkpoint.load_run` on pimm's run directory
  (`resolved_config.json`, `model/last`, `provenance.json`). Nothing is exported.
- **`plane_id` serves four roles** (FiLM index, RoPE axis, masking group, plane identity). A
  second modality would separate them.

## Settled: do not reopen without new evidence

STATUS decisions 1 and 18-20: `toff` (U -17.4, V 2.6, Y 5.5 ticks) is each plane's response-time
offset, not a mistiming; pretraining never depends on simulation; latent / JEPA / hybrid
objectives are NO-GO; missing absolute wire position is refuted as a cause.

**Test, don't assume.** Report measured results apart from hypotheses; recompute a subagent's
headline numbers before relaying them. Single-run noise: ±0.03 held-out block nats, ±0.09 view,
±0.03 uprobe, ±0.002 card.

## Traps that have cost real time

- **The global batch IS the rank count.** One event per rank (no event separation);
  `FMTrainer` refuses anything else. Configs hold one rank's batch; `submit.sh` appends
  `batch_size=<nodes x GPUs>`. Never write the global batch into a config.
- **Provenance refuses a dirty tree.** A corpus built from an uncommitted checkout records
  `git_dirty: True` and `helix.data.verify` refuses it; this once cost a full rebuild. Build
  and train from a frozen worktree, and never delete a `$HELIX_SCRATCH/trees/run-<sha>` that a
  queued or running chain, or a study script, imports.
- **`scancel` does not stop an interactive chain:** pimm's scron watchdog requests a new
  allocation into the same run dir. Run `pimm watchdog rm` from the pinned checkout, `scancel`
  the `<run>-watchdog` cron job, then the training job; confirm with `squeue`.
- **`#SBATCH` directives cannot read shell variables**, so scheduler facts live in the site
  profile, split by job kind (`train`, `eval`, `corpus`; at S3DF corpus and training use
  different accounts), and reach sbatch / pimm as CLI flags via `scripts/helix_env.sh`.
  `sacctmgr -n show assoc user=$USER format=Account,Partition,QOS` lists yours.
- **A root a site lacks is `null`**, and asking for it raises `SiteError` with a named cause
  (NERSC has no `HELIX_JAXTPC_ROOT`). A test that only LOADS configs must catch `SiteError` and skip.
- **`save_path` must resolve through `helix.paths`**, never relative to the checkout: a relative
  one once wrote a run into the repo.
- **GPFS does not support the locks HDF5 and uv take.** At NERSC every shard read fails
  `OSError: [Errno 524] unable to lock file` without `HDF5_USE_FILE_LOCKING=FALSE` (the
  profile's `env:` sets it, and puts `XDG_CACHE_HOME` (uv, pip) on Lustre scratch).
- **Training and evaluation need sm80+** (flash varlen attention): A100, never turing.
  Corpora are built on one GPU type.
- **Held-out nats pair only on identical tokens and events.** The noise floor is measured on the
  60 held-out events of `coeff_tpc_f3`; on another corpus `reducible` is null, by design.
- **Never bypass the `basis_digest` refusal.** A run trained at another site has its corpus
  and FM run relocated by `helix.eval` (or `--corpus` / `--fm`); a different digest means
  another corpus.
