"""pimm config: the denoiser (``denoise.py``) on the format-3 corpus and its merged-token FM.

Everything is ``denoise.py``'s recipe -- the plain likelihood on every covered cell of 2,000
input-drawn blocks per event (``DenoiseBlocks``), the categorical head, ``lin_amp_scale`` 30,
encoder LR 3e-3 / head 1e-2, warmup then cosine, 4 epochs, the FM's identity-hash HOLDOUT, no
in-training evaluation, one rolling ``model/last`` -- except:

* the encoder: ``$HELIX_EXP/fm_f3_merged_loc_cooldown`` (``fm_f3_merged_loc_cooldown.py``): merged
  tokens of 8 wires x 32 ticks (``PatchConfig(pw=8, tt=32)``), its own value grid
  ``coeff_bins_f3_j000000_noisy`` carried in the checkpoint. With merged tokens the head joins a
  cell to ONE covering token (band 0's) and its 3 x 3 neighbourhood, not one per band
  (:func:`helix.model.cells_join.n_columns`);
* the data: ``$HELIX_SCRATCH/data_1x4_f3``, the format-3 corpus and its 1 x 4 truth as one run::

      data_1x4_f3/coeff -> $HELIX_CORPUS_ROOT/coeff_tpc_f3   (j000000: 500 shards of 200 events)
      data_1x4_f3/cells/j000000/sim_wire_cells_<k>.h5        (summed exactly from the 1 x 1 truth
                                                              beside each shard, build_truth.py --from)

  its run list the corpus's own (``_calib/RUNS.txt``);
* ``checkpoint_decoder``: the head recomputes its attention blocks in the backward (the d1m 1 x 4
  run's setting; the same numbers, less memory).

Presence stays ``q > 25 e-`` (``support_min_q``): the format-3 truth (helix-cells-4) records cells
down to 10 e- (its hits threshold), but 25 is d1m's cut and is kept so the two are comparable.

Length: 4 epochs of the ~95k-event train split is ~23.7k steps at 16 GPUs (d1m's 4 epochs of
~190k events were 47,460).

    scripts/submit.sh denoise_f3 --recipe interactive --resources.nnodes 4
"""
from helix.paths import root as _root                            # noqa: E402
from helix.data.verify import corpus_runs as _corpus_runs       # noqa: E402

_base_ = ["./denoise.py"]

save_path = str(_root("HELIX_EXP") / "denoise_f3")

model = dict(fm=str(_root("HELIX_EXP") / "fm_f3_merged_loc_cooldown"), checkpoint_decoder=True)
data = dict(train=dict(data_root=str(_root("HELIX_SCRATCH") / "data_1x4_f3"),
                       split=_corpus_runs(str(_root("HELIX_CORPUS_ROOT") / "coeff_tpc_f3"))))

del _root, _corpus_runs
