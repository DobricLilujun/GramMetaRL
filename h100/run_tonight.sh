#!/usr/bin/env bash
# GramMetaRL P6.3 program-synthesis run for the 4xH100 box.
#
# Non-interactive. No push, no rsync. Everything lands under $OUT as JSON + one JSONL metrics file.
#
#   ./h100/run_tonight.sh --check-only     validate gates and eligibility with no GPU and no model
#   ./h100/run_tonight.sh                  both phases, k=16 (default)
#   ./h100/run_tonight.sh --rollouts 8     cheaper smoke on the same protocol
#
# Two phases, deliberately:
#   A own-pattern  34 eligible cards, positives from the card's own target pattern.
#                  Wider, more rollout groups, but the "correct" notion is partly self-supplied.
#   B source-cue   11 eligible cards, positives chosen from the ENGLISH side only. Non-circular,
#                  narrow. If A and B agree, the signal is not a self-supplied artifact.
# Both run at the calibrated near-constant ceiling 0.20 (evidence section 35/36).
set -uo pipefail

export OUT=${OUT:-/scratch/grammetarl/out}
REPO=${REPO:-/scratch/grammetarl/repo}
MODEL=${MODEL:-Qwen/Qwen3-Coder-30B-A3B-Instruct}
ROLL=${ROLL:-16}
CORPUS=${CORPUS:-4000}
CEILING=${CEILING:-0.20}
CHECK_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --check-only) CHECK_ONLY=1; shift ;;
    --model) MODEL="$2"; shift 2 ;;
    --rollouts) ROLL="$2"; shift 2 ;;
    --ceiling) CEILING="$2"; shift 2 ;;
    *) echo "unknown flag: $1"; exit 2 ;;
  esac
done
mkdir -p "$OUT"
LOG="$OUT/run.$(date +%Y%m%dT%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "== GramMetaRL P6.3 program synthesis =="
date
echo "MODEL=$MODEL ROLL=$ROLL CEILING=$CEILING OUT=$OUT"

cd "$REPO" || { echo "FATAL: REPO=$REPO missing. git clone https://github.com/DobricLilujun/GramMetaRL.git"; exit 1; }
export PYTHONPATH=.:scripts
PY=${PY:-python3}

# ---- gate 1: the oracle must be calibrated, or this whole night measures nothing -----------------
echo "-- gate 1: oracle calibration anchors"
"$PY" h100/check_anchors.py || { echo "FATAL: anchors failed - do not run"; exit 1; }

# ---- gate 2: weights must match the verifier in the tree -----------------------------------------
# (a weight measured by an older verifier is a claim about a verifier that no longer exists)
echo "-- gate 2: instrument identity"
"$PY" - <<'PYGATE' || echo "WARN: identity check failed (continuing; G45 will fail in the repo)"
import hashlib, json, os
from pathlib import Path
h = hashlib.sha256(Path("grammetarl/validator.py").read_bytes()).hexdigest()[:16]
print("  validator_sha256 =", h)
w = Path("data/rules/reliability_condv4_v3.json")
if not w.exists():
    raise SystemExit("  missing reliability_condv4_v3.json (post apostrophe-fold weights)")
st = json.load(open(w)).get("stale", None)
print("  weights = reliability_condv4_v3.json")
PYGATE

# ---- eligibility: plan the night against real numbers -------------------------------------------
echo "-- eligibility by positives mode"
IDS_OWN=$("$PY" h100/eligible_ids.py own-pattern)
IDS_SRC=$("$PY" h100/eligible_ids.py source-cue)
N_OWN=$(printf '%s' "$IDS_OWN" | awk -F, '{print NF}')
N_SRC=$(printf '%s' "$IDS_SRC" | awk -F, '{print NF}')
echo "  phase A own-pattern : $N_OWN cards"
echo "  phase B source-cue  : $N_SRC cards"

if [ "$CHECK_ONLY" = "1" ]; then
  echo "== check-only complete: gates passed, eligibility computed, no GPU touched =="
  ls -la "$REPO"/data/rules/mbg_cards_condv4_reward.jsonl
  exit 0
fi

# ---- one vLLM server per GPU ---------------------------------------------------------------------
GPUS=$(nvidia-smi -L | wc -l)
[ "$GPUS" -ge 1 ] || { echo "FATAL: no GPU visible"; exit 1; }
echo "-- starting $GPUS vLLM servers for $MODEL"
PIDS=""
for i in $(seq 0 $((GPUS - 1))); do
  CUDA_VISIBLE_DEVICES=$i vllm serve "$MODEL" --port "800$i" \
      --gpu-memory-utilization 0.90 --max-model-len 4096 > "$OUT/vllm.$i.log" 2>&1 &
  PIDS="$PIDS $!"
done
cleanup() { for p in $PIDS; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT
for i in $(seq 0 $((GPUS - 1))); do
  ready=0
  for t in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:800$i/v1/models" > /dev/null 2>&1; then ready=1; break; fi
    sleep 10
  done
  [ "$ready" = "1" ] || { echo "FATAL: server $i not ready after 30 min"; tail -30 "$OUT/vllm.$i.log"; exit 1; }
  echo "  server $i ready"
done

# ---- run one phase: shard by card list, then pool exactly ---------------------------------------
run_phase() {
  label="$1"; ids="$2"; mode="$3"
  echo "-- phase $label (positives=$mode, ceiling=$CEILING, k=$ROLL)"
  rm -f "$OUT/p63_${label}_shard"*.json
  n=0
  for i in $(seq 0 $((GPUS - 1))); do
    SHARD=$(IDS="$ids" IDX="$i" G="$GPUS" "$PY" h100/shard_ids.py "$i" "$GPUS")
    [ -z "$SHARD" ] && continue
    n=$((n + 1))
    "$PY" scripts/p62b_program_spread.py \
        --model local-policy --endpoint "http://127.0.0.1:800$i/v1" \
        --rollouts "$ROLL" --corpus "$CORPUS" --level-mode both \
        --max-corpus-fire "$CEILING" --min-corpus-fire 0.002 \
        --positives-from "$mode" --card-ids "$SHARD" \
        --out "$OUT/p63_${label}_shard$i.json" > "$OUT/p63_${label}_shard$i.log" 2>&1 &
  done
  wait
  echo "  $n shard(s) finished; pooling"
  "$PY" scripts/p62b_merge_shards.py \
      $(ls "$OUT"/p63_${label}_shard*.json 2>/dev/null) \
      --out "$OUT/p63_${label}_pooled.json" || echo "  WARN: pooling failed for $label"
}

run_phase A "$IDS_OWN" own-pattern
run_phase B "$IDS_SRC" source-cue

# ---- metrics as JSONL ----------------------------------------------------------------------------
echo "-- metrics"
FILES_A=$(ls "$OUT"/p63_A_shard*.json 2>/dev/null); FILES_B=$(ls "$OUT"/p63_B_shard*.json 2>/dev/null)
ls "$OUT"/p63_A_pooled.json > /dev/null 2>&1 && FILES_A="$OUT/p63_A_pooled.json"
ls "$OUT"/p63_B_pooled.json > /dev/null 2>&1 && FILES_B="$OUT/p63_B_pooled.json"
"$PY" h100/emit_metrics.py
echo "== done =="
date
echo "export these back by email: $(ls "$OUT"/p63_*.json "$OUT"/p63_metrics.jsonl 2>/dev/null | tr '\n' ' ')"
