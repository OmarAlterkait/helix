# Architecture

What the code is and how data moves through it. Procedures are in `docs/RUNBOOK.md`; the
current numbers and standing decisions in `docs/STATUS.md`.

## 1. Data flow

```
JAXTPC wire campaign (HELIX_SIM_ROOT)      SBND extracted files
        |  python -m helix.build sim            | ... sbnd
        v                                       v
helix.build: event loop -> TPCChain (gate, DWT, threshold) / OpticalChain -> ShardWriter
scripts/corpus.sh: plan -> calibrate norm_sigma -> build, as Slurm arrays
        v
corpus root  <run>/sim_wire_coeff_NNNN.h5   noisy coefficients        helix-coeff-2
             <run>/sim_wire_cells_NNNN.h5   simulation truth          helix-cells-4  (scripts/build_truth.py)
             <run>/<ds>_optical_NNNN.h5     optical streams           helix-optical-2
             _calib/ CHUNKS.txt RUNS.txt <run>.npy norm_sigma_global.npy
        v
helix.data.CoeffTPCDataset -> helix.model.tokenize.CoeffTokenize -> CoeffCollect
        v
python -m pimm.train + helix.integrations.pimm     (FM pretraining; denoiser fine-tuning)
        v
<save_path> = $HELIX_EXP/<run>  -> helix.model.checkpoint.load_run -> python -m helix.eval
```

## 2. Packages and the boundary

| package | imports pimm-data / pimm | what it is |
|---|---|---|
| `helix.core` | never pimm-data | wavelet transform, robust statistics and hysteresis (`robust`), the coeff shard codec (`coeff_io`), the event and its provenance (`coeff_event`) |
| `helix.tpc` | never pimm-data | the TPC chain (`chain`), coherent gate, threshold, noise model, readouts and plane geometry, the JAXTPC and SBND readers |
| `helix.build` | defers one (`SimSource` uses pimm-data's `densify`) | the build pipeline and its CLI |
| `helix.optical` | no | the optical codec, calibration, optical shards |
| `helix.data` | pimm-data, in `dataset` only | reader and dataset, verifier and corpus identity, bin grid, `cells` truth, the denoiser's labels |
| `helix.model` | no (`helix.integrations.pimm` registers its transforms) | tokenizer, FM, denoiser, schedule and muP, reading a run |
| `helix.eval` | through `helix.data` when events are read | `python -m helix.eval`: held-out nats, the probe card, the denoiser's scoring, `compare` |
| `helix.integrations.pimm` | pimm and pimm-data | registry adapters into pimm's trainer |

**The one real boundary: `helix.core` and `helix.tpc` never import `pimm_data`.** pimm-data
requires torch>=2.5 and hdf5plugin unconditionally; the corpus-builder side must not depend
on it. torch itself is not excluded: `helix.core.robust` and the TPC chain import it at
module scope. `tests/test_boundary.py` checks, importing in clean interpreters: (1) no
submodule of `helix.core` / `helix.tpc` pulls in `pimm_data`; (2) its `LIGHT` list (`helix`,
`helix.core`, `helix.tpc`, `helix.integrations`, `helix.paths`, `helix.data` and its `bins` / `verify` / `cells` /
`denoise`, `helix.model.tokenize`, `helix.model.checkpoint`, `helix.eval`, `helix.eval.events`)
imports with neither torch nor pimm-data, as `pimm submit`'s preflight (a config loaded on a
host without torch) and DataLoader workers need, which is why `helix/data/__init__.py` and
`helix/model/__init__.py` resolve heavy names lazily; (3) `helix.data.dataset` does need
pimm-data; (4) the bundled JAXTPC geometry JSON is byte-identical to pimm-data's; (5) no
pretraining source (configs except `denoise.py`, `helix/model`, `helix/integrations/pimm`)
contains the string literal `'cells'`.

The pimm-data revision is named once, in `pyproject.toml` (`[tool.uv.sources]`);
`container/install.sh` reads it, CI checks it is a full revision, and
`tests/test_pimm_config.py` checks the pimm checkout pins the same one.

## 3. Building a corpus (`helix/build.py`, `scripts/corpus.sh`)

A source is a class that only reads: `SimSource` (the JAXTPC campaign) and `SBNDSource` (SBND
extracted files, read through `helix/tpc/io_sbnd.py`), both in `helix/build.py`.
`python -m helix.build SOURCE` (`sim`, `sbnd` or `module:Class`) runs it; the source
protocol and every option are in `helix/build.py`'s docstring. Everything after the read is
shared: per `--events-per-shard` events, shard k is written as `PREFIX_coeff_k.h5` (and
`PREFIX_optical_k.h5` when the source has light), each as `.part`, audited
(`coeff_io.audit_shard`) and renamed, so a file under its final name is complete and
`--skip-complete` resumes. `--norm-sigma TABLE` gives every shard the corpus table;
`--calibrate TABLE` writes a table and no shards.

`python -m helix.build SOURCE plan OUT RUN_DIR...` lists the tasks
(`PREFIX FIRST COUNT EVENTS_PER_SHARD SHARD_START INPUT...`). `scripts/corpus.sh` writes the
plan to `_calib/CHUNKS.txt` and the runs to `_calib/RUNS.txt`, calibrates one `norm_sigma`
per run and their mean (`_calib/norm_sigma_global.npy`), then submits arrays over the plan.

**The simulation source** is the JAXTPC wire campaign `doraemon_2026_f3_10k` (format 3;
`helix.tpc.io`). `HELIX_SIM_ROOT` is the campaign's `data/` directory: the wire stage
`jaxtpc_wire/<group>/<task>/{sensor,hits,step_deposit}/sim_wire_{kind}_<task>.h5`, pysupera's
labels `supera_wire/<group>/supera_wire_<jobs>/`, and the edep-sim steps
`edepsim/<group>/edepsim_j<job>-<job>_step.h5`. A task is 5 generator jobs x 200 = 1000 events.
A corpus run is a group, a build task is one task's sensor file, and shard k holds campaign
events `200k .. 200k+199`. `/ident` is (run = group, source_file = sensor file name, event =
campaign `event_id`); the noise seed (blake2b of the identity) and the holdout split are
functions of it, not of helix's sharding. Other formats are not read.

## 4. The TPC chain (`helix/tpc`)

`helix.tpc.chain.TPCChain`, torch on one device, one chain for simulation and data:

1. pedestal; channel status (dead, noisy and baseline-step rows excluded);
2. DWT: **coif3, level 4**, periodization (`helix.core.wavelet`);
3. **coherent gate** (`helix.tpc.coherent_gate`), per plane on the readout's integer group
   labels (`ReadoutMap.labels`; -1 = excluded row). Per band and group: the shared waveform M is
   a clipped mean over non-signal rows; own noise s, shared noise c (MAD of M) and r = shared /
   own are measured per group (groups under `min_group` rows use the band's pooled values); M is
   kept (refused) where `|M| >= K c` and subtracted elsewhere, K = `ksig` (3) if r < floor / ksig
   else `khi` (5), floor = `threshold.floor`. Where the local level of M (window `burst_window`
   of the band; positions where the pass-1 clip left out more than `burst_occ` of the rows do
   not count) exceeds `burst_factor` x c, c is the local level. Signal is re-detected between
   passes; a position refused in pass 1 is released in pass 2 only if at least `guard` of the
   group's rows there are signal-free. The settings are the same for every detector
   (`coherent_gate.DEFAULTS`); only `groups` differs: SBND `femb` (a front-end board's segment
   on each plane), simulation `block` (the noise model's 64-wire blocks). `groups: null`
   disables removal;
4. **hysteresis threshold** (`helix.tpc.threshold_rows`): sigma per plane and band, seeds at
   kappa = 1.0 times the universal threshold, grown through floor = 2.0 sigma; the finest band
   **D1 is dropped**; kept values rounded to a power-of-two step <= sigma / 16.

**The noise model** (`helix.tpc.noise`): incoherent ENC `sqrt(white^2 + (y + z L)^2)` with the
measured MicroBooNE series spectrum (`DEFAULT_ENC = (0.90, 0.79, 0.22)`), plus one coherent
waveform per group of 64 contiguous wires with the same spectrum, at `coh_ratio` (0.5) x the
plane's median intrinsic RMS and a per-group log-normal level (sd of log `coh_group_sigma`,
0.4), then `digitize`. Both components need the wire lengths. It runs at build, seeded per
event, so the corpus holds exactly one noise realisation per event.

Float32 reductions depend on the GPU generation, so one GPU type builds a corpus.

## 5. Shard formats

**`helix-coeff-2`** (`helix/core/coeff_io.py`, the schema of record; flat columnar):

```
/config  attrs: format, n_events, dataset_name, file_index, global_event_offset, readout_type,
                wavelet, dwt_level, dwt_mode, n_ticks_raw, pad, sigma_norm, basis_digest,
                removal_json, threshold_json, has_coords, noise_json, provenance_json
         datasets: band_lengths (n_bands,), gids (G,), n_wires (G,), norm_sigma (G, n_bands)
/coord   band u8, plane_gid i32, wire i32, tau i32 (M,); event_offset i64 (n_events+1,);
         coord_digest u64 (n_events,); sigma_threshold f32 (n_events, G, n_bands);
         wire_valid u8 (n_events, G, ceil(max n_wires / 8))   absent = all valid
/value   f32 (M,)   raw coefficients
/ident   run, source_file, event (n_events,)  [+ noise_seed for simulation]
```

`format` is required by every reader (no legacy paths). `basis_digest` hashes the basis
(wavelet, level, mode, ticks, pad, band lengths, removal, threshold, sigma_norm): changing any
of them is a rebuild and a new digest, and a checkpoint is refused on a corpus of another
digest. Values are raw; the tokenizer applies `asinh(value / norm_sigma[row of gid, band])`,
rows following the POSITION of a gid in `gids`. `sigma_threshold` (per event, defines the kept
set) and `norm_sigma` (per corpus, normalises) are different tables. `provenance_json` records
the helix `git` commit and `git_dirty`.

**`helix-cells-4`** (`helix/data/cells.py`): simulation truth on a cell grid the file records
(`/config` `grid_fw`, `grid_ft`). The truth of record is 1 x 1 (one cell per pixel); every
coarser grid sums from it exactly (`aggregate`, `build_truth.py --from`). One `{name}_cells_<k>.h5` per coeff shard (same events and order, `/ident` copied),
built by `scripts/build_truth.py` from the campaign's format-3 truth chain: hits sample ->
JAXTPC group -> its edep-sim steps (`step_deposit`) and its pysupera fragment (label file).
Four per-event CSR tables: `/cells` (charge `q`, the dominant hits group's share and (y, z)),
`/cell_track`, `/plane_track` (per-track charge centroids), `/tracks` (one row per (volume,
Geant4 track, fragment): energy, motif, pid; a track's groups can lie in different fragments,
so each row's class is exactly pysupera's). `q` is the hits file's electrons after JAXTPC's
per-sample cut (10 e- in `doraemon_2026_f3_10k`); the cut is recorded (`label_json`
`hits_threshold`) and reported by `helix.eval` as `truth.q_cut`. `Q0` (the charge scale of every
`log1p(q / Q0)`) is defined here once.

## 6. Reading the corpus (`helix/data`)

- `CoeffTPCReader` / `CoeffTPCDataset` (`dataset.py`, pimm-data): modalities `coeff` (always)
  and `cells`, joined by identity and checked; one `shard_signature` per corpus (digest,
  removal, gids, n_wires, norm_sigma); the shard tables ride in `sample['coeff']['_meta']`.
  Training reads only `cells/key` and `cells/q` (`cells_columns`).
- **Holdout by identity:** `holdout=dict(seed, fractions)` with `split_role` hashes
  blake2b(run/source_file) + event, so the split survives rebuilds and reshards (fm.py: train /
  val / probe = 0.95 / 0.03 / 0.02). `n_events` + `subset_seed` give a fixed nested label subset.
- **Event rejection:** `max_event_size` drops events above that many coefficients (fm.py:
  1.2M, a guard no format-3 event reaches). With `cells`, an event whose truth puts more than
  1e-3 of a plane's charge off its planes is skipped (a JAXTPC int16 wire overflow).
- `verify.py`: `verify(root)` checks a corpus against its plan (planned shards with their
  events, nothing extra, one signature, one clean commit, no identity twice), or a run dir;
  `compare` byte for byte; `corpus_runs`, `corpus_identity`, `check_corpus_matches`, and
  `resolve_corpus`, which finds a run's recorded corpus at another site and holds it to the
  recorded digest.
- `bins.py`: the value grid (section 7); `denoise.py`: `DenoiseBlocks` (section 8).

## 7. The foundation model (`helix/model`)

- **Tokenizer** (`tokenize.CoeffTokenize`, numpy; `PatchConfig`): coefficient rows -> one token
  per plane x 8 wires (`pw`) x 32 ticks (`tt`) holding every band (A4, D4, D3, D2): per wire
  n_tau = tt / 2**lev coefficients of each band (2, 2, 4, 8), shifted so the bands' spans line up,
  128 slots. Per slot the normalised value `inp` and occupancy `occ`; `slot_band` names each
  slot's band, and its value is binned with that band's edges. A token's key names band 0 and its
  time `t_phys` is the centre of band 0's span in drift ticks, `(tau + delta) * 2**lev - toff`:
  `delta` is each band's atom position and `toff` each plane's response-time offset (U -17.4,
  V 2.6, Y 5.5; the induction response reads later). The target is the input itself (noisy-only), with no
  augmentation.
- **Encoder** (`fm.FMModel`, `blocks.py`): d1024, 12 blocks, 16 heads, QK-norm with trained
  gains, muP (`schedule.py`, d_base 128). Each block attends within fixed-size chunks of the
  whole event along one of **four token orders**: plane x time, time, plane x wire x time, and
  time shifted by half a chunk (`gp` 4,096 / `gd` 8,192 tokens); masking only removes tokens
  from them. Chunks run unpadded through flash varlen attention (sm80+); a per-chunk SDPA
  reference runs on CPU. `fused_qk` is the Triton QK-norm + RoPE kernel.
- **FiLM** (`ResponseFiLM`) conditions every token on (plane, wire feature); its band input is
  0 for every token (a token holds every band; `band_emb` goes at the next canonical retrain). **RoPE** is
  axial on (time, wire) in every layer.
- **Masking** (`helix.model.mask`, one transform `hide`): each step draws one family of boxes:
  a single-view box (a location, 16 wires x 128 ticks, times 2**s on both axes), an all-view
  drift-time slab of a volume (128 x 2**s ticks), or one whole view per volume (probabilities
  `p_view` 0.1, `p_slab` 0.3, boxes otherwise; s from 0..`max_scale` 3). Boxes lie on a randomly
  offset grid over the whole detector, empty ones included, and are hidden per volume until the
  step's share of its tokens is (U[`ratio_lo`, `ratio_hi`] = U[0.5, 0.95]); a view step ignores it.
  A volume never loses all its tokens (the box that would complete it stays visible; a view step
  skips a view holding all of a volume's tokens). The hidden
  EMPTY positions are queried too (sampled at min(1, hidden tokens / hidden empty), weight
  1 / rate): the objective scores the region's existence map (`existence`, one `Linear(d, 1)`
  head) beside its content. The mask is drawn inside the model, not by a data transform: it is
  part of the objective, the evaluator replays it with fixed generators, and feature readers
  (probes, denoiser) never draw one. Grouped by `plane_id`, the token set is order-free.
- **Decoder:** 4 CrossMAE blocks; masked queries cross-attend the visible encoded tokens in
  drift-time chunks: the keys in equal counts, each query in the chunk covering its time. A chunk
  with queries and no keys joins the previous keyed chunk; one with keys and no queries is dropped,
  so every varlen group has both (flash refuses a launch whose largest group is empty). A step
  with nothing visible or nothing hidden has no objective: its loss is 0, still a function of
  every parameter, so DDP's reduction completes.
- **Head and loss** (`loss.py`): per slot an occupancy logit and a **categorical value head**
  over K = 128 bins; the loss is occupancy BCE + value cross-entropy summed in nats per occupied
  hidden slot. The grid (`helix.data.bins`) is uniform in asinh on each side of zero with one bin
  over the sub-threshold gap and open outer bins (stored as +-1e18); edges and centroids are
  persistent buffers in every checkpoint. The production grid is named in
  `helix/data/data/reference_bins.json`.
- `lin_amp_scale` S > 0 adds the linear amplitude `sinh(inp) / S` as input columns (zero at the
  start). **One event per rank:** the FM has no event separation (`FMTrainer.check_world`).
- **Reading a run** (`checkpoint.load_run`): pimm's run directory (`resolved_config.json`,
  `model/last`, `provenance.json`) or one weight file in it -> the model with its bins, the train
  split's tokenizer, the provenance. A run that recorded a removed option at another value is
  refused. Nothing is exported.

## 8. The denoiser (`helix/model/denoise.py`, `helix/data/denoise.py`)

`DenoiseModel` = an FM run's encoder (`FMModel.encode`: every token visible) + `CellDecoder`.
`build_denoise(fm, pretrained, ...)` takes the FM run's architecture and
tokenizer and, with `pretrained`, its `last` weights (`pretrained=False` is the from-scratch
baseline). A pretrained FM loads into a `lin_amp_scale` encoder with the new columns at zero
(`pad_input_columns`). Param groups: the encoder's muP groups plus the head at `lr_head`.

- **The join** (`helix.model.cells_join`): a 1 x 4 cell's covering token is band 0's, the token
  whose span holds the cell's centre tick; its neighbourhood is the 3 x 3 tokens around it
  (wire block x time block).
- **`CellDecoder`:** each cell's query (its offsets and the covering token's input slots)
  cross-attends the encoder features of that neighbourhood, with a learned null key. Its readout
  is ONE categorical over the cell's charge `log1p(q / Q0)`: bin 0 = no charge (q <= 25 e-), 256
  bins in y, HL-Gauss targets. Presence is 1 - p0 (a hurdle by construction), the charge the mean
  given charge; it returns `(charge, presence_logit, logits)`.
- **Labels** (`DenoiseBlocks`, a transform after `CoeffTokenize` on a `("coeff", "cells")`
  sample): cells drawn from the INPUT alone -- every covered cell of 2,000 random 16-wire x
  128-tick blocks -- so presence is calibrated on natural cells. The loss is the categorical's
  cross-entropy averaged over those cells, the plain likelihood (logged as its chain-rule
  factors, presence `bce` and charge given presence `ce`).

## 9. Training through pimm (`helix/integrations/pimm`)

helix uses pimm's training engine and launcher; pimm is not modified for helix beyond the
local commits on the site's pinned checkout (`docs/STATUS.md`). A config's
`custom_imports = dict(imports=["helix.integrations.pimm"])` registers:

| registry | names |
|---|---|
| TRANSFORMS | `CoeffTokenize`, `DenoiseBlocks`, `CoeffCollect` |
| DATASETS | `CoeffTPCDataset` |
| MODELS | `Coeff-FM` (with `init=<run>@epoch<k>` or `@last`: a warm start, the cooldown's), `Coeff-Denoise` |
| TRAINERS | `FMTrainer`: the one-event-per-rank check, muP param groups, the sde rule at a rank count other than `lr_ref_world`, `"auto"` warmup and `"epoch"` / auto save cadence from the step count, a model and tokenizer that must agree, the denoiser's tokenizer from its FM run |
| SCHEDULERS | `WSDStableLR`, `WSDCooldownLR`, `WarmupCosineLR` |
| HOOKS | `HelixProvenance` (provenance.json; refuses a resume on another corpus), `FiniteGuard`, `StepWatchdog`, `TimedCheckpointSaver` (added by `save_every_minutes`) |

`StepWatchdog` (300 s, `faulthandler`, listed after the saver so saves are not timed) makes a
stuck rank dump its stacks and exit before NCCL's 600 s timeout; `configs/launch/_common.yaml`
turns on the NCCL flight recorder. helix and pimm reach every link on the `PYTHONPATH`
`scripts/submit.sh` exports: the job inherits the submitting environment (sbatch for a batch
chain; pimm's scron driver restores it from `env.sh` for an interactive one). Checkpoints are
pimm's standard (DCP), written by `CheckpointSaverIteration` to `model/last`, plus one
`iter_<N>.pth` per epoch (`save_freq="epoch"`). There is no in-training evaluation, no
`model_best`, no EMA.

Configs (`configs/pimm/`) state intent and hold one rank's batch; `scripts/submit.sh` appends
the batch for nodes x GPUs. There is one per component: `fm.py` the stable phase, `fm_cooldown.py`
its 20 % cooldown branch (`model.init=<run>@epoch<k>`, required), `fm_smoke.py` a wiring check, `denoise.py`
the denoiser on `model.fm`.

## 10. Evaluation (`helix/eval`)

An FM checkpoint is scored twice, on fixed events, so any two checkpoints pair:

- **Held-out nats** (`helix.eval.heldout`, `python -m helix.eval heldout RUN...`): the training
  objective on the first 60 probe-split events under fixed masks per event: block75 (75 % in
  location blocks drawn among the tokens, as every run before `helix.model.mask` trained; content
  only), view (one whole view per volume), box75 and slab75 (`hide` at scale 0; view, box75 and
  slab75 query every empty hidden position, so `exist` is exact). Beside the content,
  `reducible` = content - `NOISE_FLOOR`, the loss of the exact noise posterior on these events
  (block75 3.226, view 3.247); it is reported only on the corpus and event count the floor was
  measured on.
- **The probe card** (`helix.eval.card`, `scripts/card.sh RUN out.json`): the encoder's
  final-layer features at the label rows of 2,000 fixed train events (fit) and 200 fixed probe
  events (test); heads `fit_probe(linear=True)` (the headline) and the MLP, for motif and PID
  balanced accuracy, plus the along-wire `uprobe` (a diagnostic). Stages `extract`, `uprobe`,
  `fit`, `assemble`, each resumable. `headroom` places a score between the untrained floor and
  the fine-tuned ceiling (`FLOOR`, `CEILING`); `python -m helix.eval pairs A.work B.work` gives
  two cards' paired event-bootstrap differences from the saved predictions.

A denoiser run is scored by `python -m helix.eval <run>` on every probe-split event of its
corpus (`helix.eval.denoise`):

- **Windows** (`helix.eval.events`), 32 wires x 128 ticks: `iso` windows hold one compact
  isolated particle, `clear` when no other charge is in the +-16 w / +-128 t padding, `crowded`
  when some is but none within a cell. Backgrounds: `bg` (FAR: no charge in the padding) and
  `near` (no charge within a cell, some in the padding), both placed uniformly in area and kept
  only with >= 1 kept coefficient inside.
- **The key:** LAUC, the efficiency averaged over log FPR 1e-3..1e-1 against each view's far
  (clear) or near (crowded) windows, by deposited energy, per view, with an event bootstrap. A
  window's score is its largest presence log-odds; the fit-free `amplitude` is scored on the same
  windows. A cell no token covers scores as a miss.
- **Charge** on every charged cell: median and hw68 of log(pred / true) per truth bin,
  linearity, per-event closure, presence calibration (ECE, Brier, log-loss).
- The JSON records the run's provenance, the corpus and its `basis_digest`, the FM run and
  `truth.q_cut`; per-window scores go to `<out>.windows.npz`. **`compare`** (`--a ... --b ...`)
  gives paired A - B of every window number over shared event resamples (several files per side
  are training seeds, paired seed by seed); `views` shows whether a pooled difference is carried
  by one view.
- A run trained at another site is found through `verify.resolve_corpus` and
  `helix.eval.resolve_exp` (or `--corpus` / `--fm`).

## 11. Sites and paths

`helix/paths.py` resolves every external root from `HELIX_<NAME>` in the environment, else
the site profile `helix/sites/<site>.yaml` (`HELIX_SITE`, or detected: `/sdf` -> s3df,
`$NERSC_HOST` -> nersc). Roots: `HELIX_CORPUS_ROOT`, `HELIX_CORPUS` (one run dir; its parent is
the corpus), `HELIX_SIM_ROOT`, `HELIX_ARCHIVE` (bin tables), `HELIX_EXP` (runs),
`HELIX_PIMM_ROOT`, `HELIX_JAXTPC_ROOT`, `HELIX_SCRATCH` (transient: the launcher venv, frozen
code trees, caches). A root a site lacks is `null`, and asking for it raises
`SiteError`. The profile also holds the container (runtime, image, in-image python, binds,
NERSC's interactive runtime) and scheduler facts per job kind (`train`, `eval`, `corpus`;
`train.pimm_rev` pins pimm).

`scripts/helix_env.sh` (sourced) exports them as `HELIX_*`, `HELIX_CONTAINER_*` and
`HELIX_SLURM_<KIND>_*`. `scripts/helix_run.sh CMD` runs CMD in the site's container (apptainer,
shifter or podman-hpc) with `PYTHONNOUSERSITE=1`, `PYTHONPATH=pimm:helix`, both checkouts bound
and the site's `env:`; podman-hpc on a TTY at NERSC, `HELIX_INTERACTIVE=0` forces the batch
runtime. `container/install.sh` is the one image recipe (`helix-train.def`, `Dockerfile`,
`Dockerfile.nersc`); it installs dependencies only, helix and pimm arrive by bind mount.

`HELIX_CORPUS` is `coeff_tpc_f3/j000000` at NERSC; `s3df.yaml` still names the retired d1m corpus.

| | S3DF (`s3df.yaml`) | NERSC (`nersc.yaml`) |
|---|---|---|
| container | apptainer `helix-train.sif` | shifter `helix-nersc@sha256:8a4fbb6f...` (by digest); podman-hpc interactive |
| train | `mli:cider-ml`, ampere, QOS normal; pimm not pinned | `m5238_g`, `-C gpu`, QOS preempt (2 h `time_min`); pimm pinned |
| eval | ampere, 1 GPU, 32 cores, 64 GB | QOS shared, 2 GPUs' share (64 cores, 112 GB) |
| corpus | `mli:default`, turing, preemptable, `--requeue` | `m5238_g`, `-C gpu`, QOS shared |

## 12. Optical

`helix.optical` compresses SBND PMT and X-ARAPUCA waveforms and goop's simulated PMTs with one
codec (`codec.py`): per channel the noise and pedestal from light-free samples, the light as a
sparse non-negative deconvolution with the measured single-photon response
(`calibrate.fit_response`), and storage as the integer Haar transform of the raw ADC, keeping a
difference where the light reaches one noise sigma or the data depart from the light model by
5 sigma; decoding is the exact inverse transform. `python -m helix.build sbnd` writes optical
shards (`helix-optical-2`, `helix/optical/shard.py`, joined on identity) beside the TPC ones
(`--no-optical` skips them). Nothing feeds light to the model. The validation numbers are in
`docs/ARCHITECTURE.md` §5 at git tag `eval-probes-final`.
