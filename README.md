# helix

A foundation model for liquid-argon TPC wire data and the signal processing that feeds it.
Raw wire ADC goes through coherent-noise removal and a thresholded wavelet transform (coif3,
level 4) into a sparse **coefficient corpus**. A **masked autoencoder** is pretrained on the
noisy coefficients alone, because real data has no noise-free counterpart; it is scored on
held-out nats over the noise floor and a probe card of frozen features. Its encoder is then
**fine-tuned as a denoiser**: from noisy tokens to pre-response charge per 1-wire x 4-tick
cell, which is denoising and deconvolution in one, scored against simulation truth. The same
chain reads JAXTPC simulation and SBND data. An optical codec writes PMT / X-ARAPUCA shards
beside the TPC ones; the model does not read them yet.

## Install

Everything runs in one container per site. The site profile `helix/sites/<site>.yaml` names
the image, the roots and the scheduler; `scripts/helix_run.sh CMD` runs CMD in that container
with helix and pimm (`HELIX_PIMM_ROOT`, pinned per site) on `PYTHONPATH`. Both are
bind-mounted, so editing either needs no rebuild. The host that submits jobs needs only a small
venv (`scripts/make_host_env.sh`). Outside the container, `pip install -e .` gives the paths,
the verifier and the tokenizer; the DSP and the model need `.[torch]`, the dataset, training and
evaluation `.[pimm]` plus a pimm checkout, and the truth step `.[probe]`.

## The short path

    scripts/make_host_env.sh && source scripts/helix_env.sh    # host venv; exports HELIX_*
    $HELIX_SCRATCH/launcher-venv/bin/python -m helix.paths     # site, roots, container, scheduler

    scripts/corpus.sh all sim $HELIX_CORPUS_ROOT/coeff_tpc_new $HELIX_SIM_ROOT/jaxtpc_wire/j00*   # plan, calibrate, build
    scripts/helix_run.sh python -m helix.data.verify $HELIX_CORPUS_ROOT/coeff_tpc_new
    export HELIX_CORPUS=$HELIX_CORPUS_ROOT/coeff_tpc_new/j000000                   # train on it
    scripts/helix_run.sh python scripts/build_truth.py --corpus $HELIX_CORPUS   # 1 x 1 truth beside each shard
    # the denoiser's and the card's 1 x 4 truth: docs/RUNBOOK.md §4

    scripts/submit.sh fm                                        # pretrain: 16 epochs, stable phase, 4 nodes
    scripts/submit.sh fm_cooldown -- model.init=fm@last         # then the 20 % cooldown branch
    scripts/helix_run.sh python -m helix.eval heldout $HELIX_EXP/fm_cooldown --out heldout.json
    scripts/card.sh $HELIX_EXP/fm_cooldown card.json            # the probe card (submits itself)
    scripts/submit.sh denoise                                   # the denoiser on the cooled FM
    scripts/helix_run.sh python -m helix.eval $HELIX_EXP/denoise --out eval.json

Training and evaluation need an A100 (sm80+). `docs/RUNBOOK.md` gives each step with its Slurm
form and the NERSC / S3DF differences.

## Documents

| | |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | data flow, packages and the boundary, the TPC chain, shard formats, model, denoiser, training, evaluation, sites |
| [docs/RUNBOOK.md](docs/RUNBOOK.md) | procedures as commands: host env, corpus, verify, truth, train, evaluate |
| [docs/STATUS.md](docs/STATUS.md) | the data, the recipes and their evidence, evaluation, standing decisions, open work |
| [CLAUDE.md](CLAUDE.md) | guidance and traps for agents working in this repository |

History (retired designs, study records, the frozen probes, the format-3 study configs) is in
git and the tags `archive-2026-11`, `eval-probes-final` and `f3-grid-2026-12`.
