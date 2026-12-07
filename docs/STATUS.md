# Status

Where HELIX stands (2026-12-07): the data, the one recipe per component, how a checkpoint is
scored, the decisions in force and what is open. History is in git and its tags:
`archive-2026-11` (design notes and study records), `eval-probes-final` (the frozen d1m probes)
and `f3-grid-2026-12` (the 104 format-3 study configs: the LR x width bracket, epoch branches,
data and repetition axes, A/Bs). The d1m line (corpus `coeff_tpc_d1m`, band tokens, the ft_eval
fine-tune key) is retired; its numbers are in `git show f3-grid-2026-12:docs/STATUS.md`.

## Data

| | |
|---|---|
| corpus | `coeff_tpc_f3/j000000`: group j000000 of the JAXTPC format-3 campaign `doraemon_2026_f3_10k`, 100k events, 500 `helix-coeff-2` shards, each with its `helix-cells-4` 1 x 1 truth beside it. NERSC: `$SCRATCH/coeff_tpc_f3`, durable copy `$CFS/m5238/users/oalter/coeff_tpc_f3` |
| basis | `basis_digest` `b24257cf5d4949f3f686f5be29c4b97cc7b45ac9822319d43b556fe70170c266`: coif3, level 4, periodization, D1 dropped, the per-group coherent gate (decision 3a), hysteresis threshold kappa 1.0 / floor 2.0 |
| truth | 1 x 1 cells: the hits file's electrons after JAXTPC's 10 e- per-sample cut, recorded as `q_cut`. Presence is q > 25 e-. The denoiser's 1 x 4 grid is summed from it exactly (`$HELIX_SCRATCH/data_1x4_f3`) |
| value grid | `coeff_bins_f3_j000000_noisy`: K = 128 per band, uniform in asinh with one gap bin, from 120 events; registered in `helix/data/data/reference_bins.json` with its digests |
| holdout | identity hash, train / val / probe = 0.95 / 0.03 / 0.02 (94,944 train events) |
| size cap | 1.2M coefficients per event, a guard: no format-3 event reaches it |
| S3DF | `helix/sites/s3df.yaml` still names the d1m corpus (`/sdf/data/neutrino/omara/coeff_tpc_d1m/j000000`); nothing trains there now |

## The FM (`configs/pimm/fm.py`, `fm_cooldown.py`)

| | |
|---|---|
| tokens | every band (A4, D4, D3, D2) of 8 wires x 32 ticks in one 128-slot token (`PatchConfig()`); each slot binned with its own band's edges |
| model | d1024, 16 heads, 12 encoder + 4 decoder blocks; muP (d_base 128, LR reference d768); QK-norm with trained gains; flash varlen attention over event chunks, `gp` 4,096 / `gd` 8,192; `fused_qk`, `compile_blocks` |
| masking | one transform (`helix.model.mask.hide`): per step one family, placed over the whole detector without looking at the tokens: single-view boxes (a location, 16 wires x 128 ticks, x 2**s), all-view drift-time slabs of a volume (`p_slab` 0.3), or one whole view per volume (`p_view` 0.1); s from 0..`max_scale` (3); the hidden share per step from U[0.5, 0.95]. Runs before it (block masks among the tokens, `block_scales` 3, `plane_frac` 0.1) read back unchanged |
| objective | the hidden region's likelihood: existence BCE (hidden tokens vs sampled hidden empty positions, weight 1 / rate) + occupancy BCE + categorical value CE, summed nats per occupied hidden slot |
| optimizer | AdamW 3.11e-3 at 16 ranks, wd 0.05, betas (0.9, 0.95); at another rank count the sde rule (LR x sqrt(k), beta2^k, wd x sqrt(k), k = world / 16) |
| schedule | WSD: 16 epochs stable (`WSDStableLR`, warmup "auto"), then a cooldown branch from `model.init=<run>@epoch<k>` or `@last` (no default): `cooldown_frac` 0.2 of the events the run had seen there (`WSDCooldownLR`, 1 - sqrt, floor 1e-3), as whole passes over a nested hashed subset of the split (from e16: 4 passes over 75,955 events); the init run's architecture and optimizer, AdamW moments from zero |
| saves | one `iter_<N>.pth` per epoch (the branch points), `model/last` every 20 minutes; no EMA, no `model_best`, no in-training evaluation |
| batch | one event per rank; launched on 4 nodes (16 A100) |

Evidence (one seed per arm; held-out nats block75 / view and the card's linear balanced
accuracy motif / PID; noise: ±0.03 block, ±0.09 view, ±0.002 card). Sources are under
`/pscratch/sd/o/oalter/helix_work/f3train/`.

| choice | measured | source |
|---|---|---|
| width d1024 | cooled at 16 epochs: 5.172 / 4.352 nats, motif 0.848, PID 0.739; d768 5.192 nats, 0.838 / 0.728 | `lanes/eval/*_long_cd_e16.json` |
| LR 3.11e-3 | 5-epoch width x LR bracket: best or flat at 3.1e-3 for d512-d1536; d1024 at 4.4e-3 stalls (5.415 vs 5.270, a QK-gain runaway) | `lanes/eval/heldout_w*_lr*.json` |
| sde rule | 4 vs 16 ranks: 5.351 / 4.629 vs 5.353 / 4.632, cards equal | `ab/` |
| 16 epochs | d768 cooled at e2 / e4 / e8 / e16: 5.459 / 5.320 / 5.239 / 5.192, probes still rising | `lanes/eval/` |
| repetition | 4x repetition costs nothing: 24k unique events 5.338 vs 95k 5.347 | `lanes/eval/heldout_rep*.json` |
| 20 % cooldown | 5.258 vs 10 % 5.284 (at noise) | `lanes/eval/heldout_merged_ms_cd_e8c20.json` |
| one token for every band | on d1m, vs a token per band: type 0.874 vs 0.833, PID 0.705 vs 0.680 | 2026-12-02 |
| block masking | r1 along-wire probe: locations 0.573, random 0.527, per band 0.526; without view steps 0.330 | 2026-11-30 / 12-01 |
| event chunks | held-out at 5 % masking 4.13-4.23 vs visible-count groups 6.03-6.98 | 2026-11-28 |
| noise floor | block75 3.226 (occ 1.123, val 2.103), view 3.247: the reducible loss of d1024 at e16 is 1.95 / 1.10 nats. Existence: 0.104 on view / box75 / slab75 (74 % of it at signal-free positions; 43 % of tokens sit there) | `noise_floor/`; `existence/floor_summary.json` |

## Removed (2026-12-07)

The runs that used these stay readable at the tag `f3-grid-2026-12`.

- `qk_gain` (the QK-norm gains train at the base LR). Its one test (d1024, 3 epochs, one seed,
  no held-out score) kept the gains bounded and lowered the training loss 6.103 -> 6.021; the
  runaway it addresses is at 4.4e-3, above the recipe's 3.11e-3.
- `shared_mask_draw` (one masking draw per step for every rank): held-out 5.367 / 4.675 vs
  control 5.353 / 4.632; its card never finished.
- `mask_mode` ("random", "block", "plane"), `block_scales`, `plane_frac`, `n_planes`, `mask_ratio`:
  one transform, `helix.model.mask.hide`, replaced the modes (2026-12-07); its knobs are scalars
  (`p_view`, `p_slab`, `max_scale`, `ratio_lo`, `ratio_hi`).
- `rope_split` / `wire_rope`: RoPE runs by time and wire in every layer. A run recording another
  value is refused on read.
- `batch_scaling`: the sde rule is the only one.
- Band tokens (`pt`), the d1m tokenizer. A run that recorded them (every d1m run, S3DF
  `fm_cooldown` among them) no longer reads here.
- EMA / best weights (`load_run(weights=)`, `--weights`), `helix.eval subcell` and `coarsen`, the
  `ft_eval` config, `configs/sweeps/`, `helix.optical.tokens` and the SBND channel map.
- The frozen probe suite (`python -m helix.eval --probe`): the card ranks, its uprobe diagnoses.
- `python -m helix.eval rescore` (re-scoring saved window files); `GoopSource` (goop's light is
  not a build source); `helix.eval --presence-q` (the presence threshold is the run's head's
  `support_min_q`); `RETIRED_TRAIN_OPTS` (a run's training options are never read back: only
  its architecture).
- `freeze_encoder` (denoiser); `CoeffTokenize`'s `dead_frac` augmentation, `seed` and metadata
  overrides; `data.train.max_len` / `loop` (a length is `epoch` over `n_events`, or `events`);
  `eval_epoch` and `batch_size_val` / `test` (pimm's defaults, inherited); `heads`, `mup`,
  `qk_norm`, `d_base`, `ffn_mult` and the RoPE wavelengths as options (fixed in `fm.py`; a run
  recording another value is refused).

## The denoiser (`configs/pimm/denoise.py`)

The cooled FM's encoder (pretrained, not frozen) plus `CellDecoder` on 1 x 4 cells: ONE
categorical (bin 0 = no charge, q <= 25 e-; 256 bins up to y 7.5, HL-Gauss 0.75), the linear
amplitude input (`lin_amp_scale` 30), labels from the input alone (`DenoiseBlocks`: every
covered cell of 2,000 random 16 x 128 blocks) and the plain cross-entropy over them. Encoder LR
3e-3 (absolute), head 1e-2, cosine to 2 %, 4 epochs.

| choice | measured |
|---|---|
| pretrained | over scratch: LAUC +0.072 [0.062, 0.082] (d1m, clear 0.1-0.2 MeV) |
| one categorical | cat vs point vs gauss (d1m): charge hw68 at 64-256k e- 0.015 / 0.019 / 0.010 vs 0.027 / 0.031 / 0.024, for -0.015 detection |
| input-only labels, plain loss | calibrated with no offset (ECE 2-3e-4 vs 0.034-0.052 truth-drawn); plain - C3 LAUC +0.0074 [0.0059, 0.0091] |
| f3 over d1m | charge at 16-64k e- 0.032 vs 0.038 at 1 x 4 |

**Against Wire-Cell** (the same corpus noise draw; WCT runs raw -> its own noise filter ->
signal processing; `/pscratch/sd/o/oalter/helix_work/wirecell/results/v2/score_v2.json`): detection LAUC by visible
charge per plane, mean over U / V / Y: 1k-3k e- 0.450 vs tuned WCT 0.329 (+0.121 [0.089,
0.151]), 3k-10k 0.951 vs 0.770. The gap is all induction; on Y tuned WCT is slightly ahead,
-0.042 [-0.089, 0.000]. These used the arm-A FM (`fm_f3_merged_loc_cooldown`), not the canonical
one. Scoring: `/pscratch/sd/o/oalter/helix_work/wirecell/scripts/score_v2.py` (not in the package).

## Evaluation

| | how | noise | read as |
|---|---|---|---|
| held-out nats | `python -m helix.eval heldout RUN...` (`helix.eval.heldout`): 60 probe events under fixed masks (block75: 75 % location blocks among the tokens; view; box75; slab75); nats per occupied hidden slot (`exist`, `occ`, `val`) and `reducible` = content - floor | ±0.03 block, ±0.09 view | the objective; widths and lengths compare on the reducible part |
| probe card | `scripts/card.sh RUN out.json` (`helix.eval.card`): heads on the final-layer features of 2,000 fixed train events, tested on 200 fixed probe events; motif and PID balanced accuracy, linear (the headline) and MLP; `headroom` = (score - floor) / (ceiling - floor). `python -m helix.eval pairs A.work B.work`: paired event-bootstrap CIs | ±0.002 (head seed) | the representation. Floor: the untrained encoder of the run's width (`card.FLOOR`; linear motif / PID d512 0.391 / 0.410, d768 0.401 / 0.428, d1024 0.406 / 0.441, d1536 0.413 / 0.457); ceiling: d768 fine-tuned (0.947 / 0.913; PID still rising, provisional) |
| uprobe | in the card | ±0.03 (pretraining seed) | diagnostic only; never ranks. Floor: the untrained encoder of the run's width (d512 0.044, d768 0.051, d1024 0.059, d1536 0.073); ceiling 0.786 (d768 fine-tuned) |
| denoiser | `python -m helix.eval RUN`: LAUC clear and crowded@near at 0.1-0.2 MeV per view, ECE, charge spread; `compare`: paired | | the downstream task |

Out-of-repo analysis scripts the numbers above come from: the noise floor
(`/pscratch/sd/o/oalter/helix_work/f3train/noise_floor/final_floor.py` over `aggregate.py`'s
output -> `floor_summary.json`), the reducible-loss scaling fit
(`/pscratch/sd/o/oalter/helix_work/f3train/noise_floor/fit_reducible.py` -> `fit_reducible.json`),
the Wire-Cell scoring (`/pscratch/sd/o/oalter/helix_work/wirecell/scripts/score_v2.py`), the
cross-plane study (`/pscratch/sd/o/oalter/helix_work/xplane/`) and the card's floor and ceiling
(`/pscratch/sd/o/oalter/helix_work/probe3d/floor.json`, `ceil.json`).

## Standing decisions

| # | decision | why |
|---|---|---|
| 1 | Pretraining is noisy-only: the target is the input, and the objective must not depend on simulation | real data has no noise-free counterpart |
| 2 | Pretraining never reads `cells` (`tests/test_boundary.py`) | truth is simulation-only |
| 3 | Basis: coif3 L4, D1 dropped; hysteresis seeds at kappa 1.0, grown through 8-connected coefficients >= 2 sigma | r1 / d1m; a lower seed has not been shown to recover deposits the model then finds |
| 3a | The coherent gate: per group own noise s, shared c, r = shared / own; refuse at 3c if r < 2/3 else 5c; burst rule on M's local level with the 5 % row mask; 2 passes, guard 0.75 (`coherent_gate.DEFAULTS`, SBND and simulation alike) | faint-point energy at 2 false candidates per event equals or beats the tau gate on every plane; without the mask the burst rule took showers for bursts |
| 3b | Simulated coherent noise: the intrinsic spectrum, median group at 0.5 x the plane's intrinsic RMS, per-group log-normal level (sd 0.4) | the model the gate was measured on |
| 3c | The simulation is JAXTPC format 3, read only in that format; a `/tracks` row is a (track, pysupera fragment) pair | user decision 2026-12-02 |
| 4 | One GPU type per corpus | GPU generations differ on 0.016 % of kept coefficients |
| 5 | One noise realisation per event, seeded from its identity | real data has one |
| 6 | No charge-scaling augmentation or fresh noise in the denoiser (user decision) | it needs clean shards, which data never has |
| 7 | Raw values plus one frozen `norm_sigma` per corpus, applied at tokenize | the corpus stays reversible, the tokenizer changeable |
| 8 | Every shard carries a format stamp; no legacy read paths; no backwards compatibility for removed options | a reader that accepts anything cannot say what it read |
| 9 | Value grid frozen per corpus, verified by digest | re-deriving breaks comparability |
| 10 | One recipe per component: `fm.py` / `fm_cooldown.py`, `denoise.py` (`fm_smoke.py` is a wiring check); a study's configs are archived at a tag once written up | a recipe stated twice drifts |
| 11 | WSD: the cooldown is a separate branch, warm-started by `model.init`, read at `last` | the stable phase commits to no length |
| 12 | One weight per run, `model/last`; one loader, `load_run` | EMA and cooldown `last` scored the same; an export layer duplicated the run |
| 13 | Configs are world-size-free; batch = rank count, one event per rank | the FM has no event separation |
| 14 | Comparisons are paired, seed-aware, read per view | a pooled gain carried by one view is not a win |
| 15 | Backgrounds uniform in area with >= 1 kept coefficient; thresholds per view | kept-weighted windows biased every arm |
| 16 | Training launches through `pimm submit` (`scripts/submit.sh`) at NERSC, pimm pinned; multi-node on shifter | 4.9 GiB/s vs podman-hpc's 1.23 |
| 17 | A step gets the whole node (`configs/launch/_common.yaml`: `cpus_per_proc` 32, `mem` 0) | the 24-CPU shape overflowed NUMA node 0 and froze jobs in squashfs page faults |
| 18 | The objective stays the pixel likelihood; a latent / hybrid objective is NO-GO | d512 hybrid vs control: motif 0.823 vs 0.820, PID 0.708 vs 0.712, uprobe 0.580 vs 0.615, held-out 5.422 / 4.781 vs 5.382 / 4.714, at 1.64x the compute (tag `archive/jepa-latent`) |
| 19 | `toff` (U -17.4, V 2.6, Y 5.5 ticks) is each plane's response-time offset: response physics, kept | each plane's field response peaks at a different time; `toff` puts the three planes on one drift-time axis |
| 20 | Absolute wire position is not a cause of the probes' gaps | an MLP reads it from block-12 features at R^2 0.97-0.99, and cross-plane attention runs at 16-21x chance (`/pscratch/sd/o/oalter/helix_work/xplane`) |
| 21 | The uprobe reads between its floor 0.051 (d768 untrained; 0.044-0.073 over d512-d1536) and ceiling 0.786 (d768 fine-tuned) | `/pscratch/sd/o/oalter/helix_work/probe3d/floor.json`, `ceil.json`; per width `helix.eval.card.FLOOR` |

## Open

| item | state | what decides it |
|---|---|---|
| max_scale (was block_scales) 0 vs 3 | now the transform's `max_scale`. Under the old block masks: cooled held-out A (0) 5.176 / 4.417 vs B (3) 5.284 / 4.527, 3-4x the seed noise (B's 20 % cooldown 5.258 / 4.489); cards tie (motif 0.841 / 0.840); B wins the uprobe, 0.616 vs 0.578. The held-out block mask uses locations, which favours A | the paired card of both cooled arms, a second seed of each, held-out under a multi-scale mask |
| objective | the loss scored content given the token occupancy map, never where charge is; per-view blocks left ~46% of hidden tokens visible in another view at the same time → one general masking transform (per-view boxes, all-view time slabs, whole views; data-independent placement) plus the existence term (the full likelihood of the hidden region). `fm.py` trains it; untested at scale. Pilot `fm_f3_w512_exist` (4 stable epochs at d512, only the masking changed) prepared, not launched | its held-out (block75, view content; box75, slab75) and card against the control `fm_f3_w512_lr07`'s `iter_23736.pth` (the same stable phase, step for step) |
| flagship width | d1536 has only e2 (5.434); at 5 epochs d1536 ~ d1024 held-out, higher on linear probes | resume `w1536_long` and its branches |
| LR at 16 epochs | 3.1e-3 is monotone to e16; optimality untested | one 2.2e-3 16-epoch run with its cooldown |
| unique data | 4x repetition free; the unique-data axis never ran | u11k / u23k / u47k, then whether to build j001000+ |
| long-range context | `gp` / `gd` untested on f3 | `gp` / `gd` x2 at d768 |
| ratio_lo / ratio_hi range | user decision, no A/B | one A/B on f3 |
| value bins K | K = 16 ties K = 128 on d256 probes | a d768 card A/B (held-out nats do not compare across K) |
| beta2 / wd / depth | never run; `optimizer.beta2` is a scalar override | wd x {1/2, 2}; beta2 0.99 vs 0.999 |
| cooldown data | the branch reads a nested hashed subset; the file-order prefix it replaced was never compared | one branch of each, held-out nats |
| denoiser | its encoder is arm A; convergence unknown; a ~3 % per-cell floor unexplained | retrain on the canonical cooled FM; a 2-epoch convergence rerun |
| probe head and ceiling | an attentive probe on a random encoder reaches 0.747 motif | probe3d's ceil768 / ceil1024 / attp |
| Wire-Cell Y | tuned WCT >= denoiser on Y; earlier charge numbers carry +11 % (kernel fixed in exact2) | rerun with the canonical denoiser and exact2 |
| container | the NERSC image still carries jax | rebuild, repoint by digest, run the gate with `HELIX_REQUIRE_PIMM=1 HELIX_REQUIRE_DATA=1` |
| pimm | pimm-private has local, unpushed commits (GLOO-DCP, external config by path, preflight `import_custom_modules=False`) | push or upstream them |
| cooldown optimizer state | a branch starts AdamW from zero moments (`iter_N.pth` holds weights only); restored moments were better by +0.0015 held-out nats after 150 steps (d512, 6 blocks; `/pscratch/sd/o/oalter/helix_work/consolidate-code/adam_branch.json`), far inside seed noise | nothing; not changed |
| at the next canonical retrain | the architecture keeps three things only so trained weights load: `band_emb` and the FiLM band embedding (every token's band is 0), the centroid buffers `bin_cent_asinh` / `bin_cent_ratio`, and `cells_join`'s `one=` (the denoiser always joins one column); also the 0.87% of card label rows whose band-0 column finds no token (`idx[:, 0] == -1`) | drop them together with the retrain, which breaks every checkpoint once |

## Live (2026-12-07)

- **probe3d** (62797770): `probe_frz.py`, `sup.py` on `fm_f3_w{768,1024}_long_cd_e16`; ceilings in
  progress.
- **jaxinv** (62806685): imports wt-inverse (branch `inverse`) and reads the frozen d1m
  `exp_s3df/fm_cooldown` (band tokens), which this tree no longer reads.
- **Scaling lanes**, stopped 2026-12-06: `w1536_long` at epoch 3/16 and `w256_long`, resumable;
  their configs are at `f3-grid-2026-12`.

## Caveats

- Event-bootstrap intervals hold the model fixed; the seed spread needs seeds.
- The noise floor is measured on the 60 held-out events of this corpus; another corpus or event
  count reports no reducible loss.
- The 1 % FPR threshold is in-sample per view, recomputed per bootstrap draw.
- Assumed, not measured: the noise model stands in for the detector; one noise realisation per
  event suffices at 16 epochs.
