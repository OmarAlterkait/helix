#!/bin/bash
# The probe card of one FM checkpoint (helix/eval/card.py has the protocol), every stage on one node.
#
#   scripts/card.sh <run_dir_or_checkpoint> <out.json> [--baselines]
#
# Outside a job it submits itself as one job of the site's `eval` kind (helix/sites/<site>.yaml:
# account, QOS, GPUs, cores, memory; scripts/sweep.py's after-jobs take the same), log in
# <out>.work/card-<jobid>.out; CARD_TIME sets its wall time (default 02:00:00). Inside a job or an
# allocation it runs the stages: CARD_SRUN="srun --jobid=<id> --overlap -w <node>" scripts/card.sh ...
# Stages (each resumable: a stage whose output exists is skipped; logs in <out>.work/<stage>.log),
# each in the container (scripts/helix_run.sh):
#   extract  final-layer label rows of the card events, CARD_RANKS processes (default 2 per
#            extraction GPU) over all GPUs but one
#   uprobe   the along-wire probe on CARD_UPROBE_EVENTS probe events (default 400) on the last GPU,
#            CONCURRENT with extract
#   fit      linear + MLP heads, particle type and PID (GPU 0); CARD_SEEDS head seeds (default 0)
#   assemble <out.json>; then <out>.work/feat (~9 GB) is deleted unless CARD_KEEP_FEAT=1
# --baselines adds the untrained and raw-input arms (once per architecture).
set -uo pipefail
CKPT=${1:?checkpoint or run dir}; OUT=${2:?out.json}; BL=""
[ "${3:-}" = "--baselines" ] && BL="--baselines"
TREE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT=$(realpath -m "$OUT"); WORK=${OUT%.json}.work
mkdir -p "$WORK"

if [ -z "${SLURM_JOB_ID:-}" ] && [ -z "${CARD_SRUN:-}" ]; then
  source "$TREE/scripts/helix_env.sh" >/dev/null || exit 1
  [ -n "${HELIX_SLURM_EVAL_GPUS:-}" ] || { echo "card.sh: this site declares no scheduler.eval" >&2; exit 1; }
  sb=(sbatch --parsable --nodes=1 "--time=${CARD_TIME:-02:00:00}" --job-name=card "--output=$WORK/card-%j.out")
  for fk in account:ACCOUNT qos:QOS constraint:CONSTRAINT partition:PARTITION gpus:GPUS \
            cpus-per-task:CPUS_PER_TASK mem:MEM; do
    v=HELIX_SLURM_EVAL_${fk#*:}
    [ -n "${!v:-}" ] && sb+=("--${fk%%:*}=${!v}")
  done
  jid=$("${sb[@]}" "--wrap=$(printf '%q ' "$TREE/scripts/card.sh" "$CKPT" "$OUT" $BL)") || exit 1
  echo "card: job $jid -> $OUT (log $WORK/card-$jid.out)"
  exit 0
fi

SRUN="${CARD_SRUN:-srun --overlap} --cpu-bind=none"
G=${CARD_GPUS:-${SLURM_GPUS_ON_NODE:-4}}
NCPU=${CARD_CPUS:-${SLURM_CPUS_ON_NODE:-64}}
NU=${CARD_UPROBE_EVENTS:-400}
SEEDS=${CARD_SEEDS:-0}
CORPUS=${CARD_CORPUS:+--corpus $CARD_CORPUS}
XG=$(( G > 1 ? G - 1 : 1 ))                      # extraction GPUs; the last one runs the uprobe
R=${CARD_RANKS:-$(( 2 * XG ))}
UG=$(( G > 1 ? G - 1 : 0 ))
log() { echo "[card $(date '+%F %T')] $*" | tee -a "$WORK/card.log"; }
py() {  # gpu-expression logname args...   (gpu-expression is evaluated inside the task)
  local gx=$1 lg=$2; shift 2
  bash -c "export CUDA_VISIBLE_DEVICES=\$(( $gx )) PYTHONUNBUFFERED=1 && $TREE/scripts/helix_run.sh python -m helix.eval card $*" >> "$WORK/$lg.log" 2>&1
}
stage_time() {  # name t0 gpus ranks
  python3 -c "import json,time; json.dump({'$1': dict(seconds=round(time.time()-$2,1), gpus=$3, ranks=$4)}, open('$WORK/time_$1.json','w'))"
}
export -f py; export TREE WORK
log "checkpoint $CKPT -> $OUT; $G GPUs ($R extraction ranks on $XG, uprobe on GPU $UG, $NU events) ${BL:+(+baselines)}"

nd=$(ls "$WORK"/feat/meta_r*.npz 2>/dev/null | wc -l)
if [ "$nd" -ge "$R" ] || [ -s "$WORK/time_fit.json" ]; then log "extract: done before, skipped"; X_PID=""; else
  t0x=$(date +%s.%N)
  ( $SRUN -N1 -n "$R" --gpus="$G" -c "$(( NCPU / (R + 1) ))" --mem=$(( 12 * R ))G \
      bash -c "py 'SLURM_LOCALID % $XG' extract_r\$SLURM_LOCALID extract $CKPT --work $WORK --rank \$SLURM_LOCALID --world $R $BL $CORPUS" \
    && stage_time extract "$t0x" "$XG" "$R" ) &
  X_PID=$!
fi
if [ -s "$WORK/uprobe.json" ]; then log "uprobe: done before, skipped"; U_PID=""; else
  t0u=$(date +%s.%N)
  ( $SRUN -N1 -n1 --gpus="$G" -c "$(( NCPU / (R + 1) ))" --mem=60G \
      bash -c "py $UG uprobe uprobe $CKPT --work $WORK --events $NU $BL $CORPUS" && stage_time uprobe "$t0u" 1 1 ) &
  U_PID=$!
fi
ok=1
[ -n "$X_PID" ] && { wait "$X_PID" || ok=0; }
nd=$(ls "$WORK"/feat/meta_r*.npz 2>/dev/null | wc -l)
[ "$nd" -ge "$R" ] || [ -s "$WORK/time_fit.json" ] || { log "extract FAILED ($nd/$R shards; see $WORK/extract_r*.log)"; ok=0; }
if [ "$ok" = 1 ] && [ -s "$WORK/time_fit.json" ]; then log "fit: done before, skipped"
elif [ "$ok" = 1 ]; then
  t0f=$(date +%s.%N)
  $SRUN -N1 -n1 --gpus="$G" -c 16 --mem=80G bash -c "py 0 fit fit --work $WORK --seeds $SEEDS $BL" \
    && stage_time fit "$t0f" 1 1 || { log "fit FAILED (see $WORK/fit.log)"; ok=0; }
fi
[ -n "$U_PID" ] && { wait "$U_PID" || { log "uprobe FAILED (see $WORK/uprobe.log)"; ok=0; }; }
[ "$ok" = 1 ] || exit 1
$SRUN -N1 -n1 -c 4 --mem=20G bash -c "py 0 assemble assemble $CKPT --work $WORK --out $OUT $CORPUS" \
  || { log "assemble FAILED"; exit 1; }
log "card written: $OUT"
[ "${CARD_KEEP_FEAT:-0}" = 1 ] || { rm -rf "$WORK/feat"; log "removed $WORK/feat (CARD_KEEP_FEAT=1 keeps it)"; }
tail -n 1 "$WORK/assemble.log"
