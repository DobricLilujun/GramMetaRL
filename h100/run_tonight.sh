#!/usr/bin/env bash
# H100 P6.3 supplemental run: generate once, score both positive-axis arms.
set -euo pipefail
fail() { echo "FATAL: $*" >&2; exit 1; }
REPO=${REPO:-$(cd -- "$(dirname -- "$0")/.." && pwd)}
cd "$REPO"
PY=${PY:-python3}
MODEL=${MODEL:-Qwen/Qwen3-Coder-30B-A3B-Instruct}
SERVED_MODEL=${SERVED_MODEL:-local-policy}
ROLL=${ROLL:-64}
CORPUS=${CORPUS:-4000}
PAIRS=${PAIRS:-$PWD/data/external/pairs_en_lb.jsonl}
OUT=${OUT:-/scratch/grammetarl/runs/p63-paired-$(date -u +%Y%m%dT%H%M%SZ)}
PORT_BASE=${PORT_BASE:-8000}
MODE=run
case "${1:-}" in
  --check-only) MODE=check; shift ;;
  --endpoint) [[ $# == 2 ]] || fail 'usage: --endpoint http://127.0.0.1:8000/v1'; MODE=endpoint; EXTERNAL_API=${2%/}; shift 2 ;;
esac
[[ $# == 0 ]] || fail "unknown arguments; set ROLL/MODEL/CORPUS as environment variables"
if [[ $MODE == endpoint ]]; then
  [[ $EXTERNAL_API =~ ^http://127\.0\.0\.1:[0-9]+/v1$ ]] || fail 'endpoint rehearsals must use loopback'
else
  if [[ $MODE == run ]]; then
    [[ -d $MODEL ]] || fail 'set MODEL to the pre-staged local checkpoint directory; see h100/README.md'
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  fi
fi
[[ "$ROLL" =~ ^[1-9][0-9]*$ && $ROLL -ge 2 && "$CORPUS" =~ ^[1-9][0-9]*$ ]] || fail "invalid ROLL/CORPUS"
[[ $CORPUS -le 8972 ]] || fail "CORPUS exceeds the available pool"
[[ -s $PAIRS ]] || fail "missing corpus $PAIRS; see h100/README.md (not shipped by git clone)"
export HF_HOME=${HF_HOME:-/scratch/grammetarl/hf}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
PY=$(command -v "$PY") || fail 'Python not found'
"$PY" h100/check_anchors.py
args=(--paired-positives --pairs "$PAIRS" --model "$SERVED_MODEL" --rollouts "$ROLL" --corpus "$CORPUS" --timeout 120)
ids=$("$PY" scripts/p62b_program_spread.py "${args[@]}" --list-eligible) || fail 'failed to select paired cards'
IFS=, read -ra cards <<< "$ids"
(( ${#cards[@]} > 0 )) || fail 'no paired cards'
printf 'eligible paired cards (%s): %s\n' "${#cards[@]}" "$ids"
[[ $MODE != check ]] || exit 0
mkdir -p "$(dirname -- "$OUT")"
mkdir -- "$OUT" || fail "OUT must be a new directory: $OUT"
OUT=$(realpath "$OUT")
exec > >(tee "$OUT/run.log") 2>&1
servers=() workers=() files=() apis=()
cleanup() {
  local pid
  for pid in "${workers[@]}" "${servers[@]}"; do kill "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'model=%s served=%s rollouts=%s corpus=%s cards=%s\n' "$MODEL" "$SERVED_MODEL" "$ROLL" "$CORPUS" "$ids" > "$OUT/run_config.txt"
git rev-parse HEAD >> "$OUT/run_config.txt"
if [[ -d $MODEL ]]; then
  model_revision=$(git -C "$MODEL" rev-parse HEAD 2>/dev/null || true)
  printf 'model_revision=%s\n' "${model_revision:-unknown}" >> "$OUT/run_config.txt"
fi
sha256sum "$PAIRS" grammetarl/validator.py scripts/p62b_program_spread.py \
  data/rules/mbg_cards_condv4_reward.jsonl artifacts/audit/relevance_audit_condv4.json >> "$OUT/run_config.txt"
model_ready() {
  curl -fsS --max-time 4 "$1/models" | "$PY" -c 'import json,sys; sys.exit(not any(x["id"] == sys.argv[1] for x in json.load(sys.stdin)["data"]))' "$SERVED_MODEL"
}
if [[ $MODE == endpoint ]]; then
  model_ready "$EXTERNAL_API" || fail "model $SERVED_MODEL not advertised at $EXTERNAL_API/models"
  n=${SERVERS:-2}
  [[ $n =~ ^[1-9][0-9]*$ ]] || fail 'SERVERS must be positive'
  for ((i=0;i<n;i++)); do apis+=("$EXTERNAL_API"); done
else
  command -v vllm >/dev/null || fail 'activate a vLLM environment first'
  if [[ ${CUDA_VISIBLE_DEVICES+x} ]]; then
    IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
  else
    gpu_ids=$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits) || fail 'nvidia-smi failed'
    readarray -t devices <<< "$gpu_ids"
  fi
  n=${SERVERS:-${#devices[@]}}
  [[ $n =~ ^[1-9][0-9]*$ && $n -le ${#devices[@]} ]] || fail 'SERVERS exceeds the visible GPU list'
  [[ $PORT_BASE =~ ^[1-9][0-9]*$ && $((PORT_BASE+n-1)) -le 65535 ]] || fail 'invalid PORT_BASE'
  for ((i=0;i<n;i++)); do
    port=$((PORT_BASE+i)); api="http://127.0.0.1:$port/v1"
    if curl -sS --max-time 2 "$api/models" >/dev/null 2>&1; then fail "port $port already occupied"; fi
    apis+=("$api")
    CUDA_VISIBLE_DEVICES=${devices[$i]} vllm serve "$MODEL" --served-model-name "$SERVED_MODEL" \
      --host 127.0.0.1 --port "$port" --max-model-len 4096 --gpu-memory-utilization 0.90 \
      > "$OUT/vllm.$i.log" 2>&1 &
    servers+=("$!")
  done
  deadline=$((SECONDS+1800))
  for ((i=0;i<n;i++)); do
    until model_ready "${apis[$i]}" >/dev/null 2>&1; do
      if ! kill -0 "${servers[$i]}" 2>/dev/null || (( SECONDS >= deadline )); then
        tail -n 25 "$OUT/vllm.$i.log" >&2
        fail "vLLM $i did not advertise $SERVED_MODEL"
      fi
      sleep 5
    done
  done
fi
(( n <= ${#cards[@]} )) || n=${#cards[@]}
for ((i=0;i<n;i++)); do
  part=$(IDS="$ids" "$PY" h100/shard_ids.py "$i" "$n")
  [[ -n $part ]] || fail "empty shard $i"
  files+=("$OUT/paired_shard$i.json")
  timeout --kill-after=20s "${WORKER_TIMEOUT:-2h}" "$PY" -u scripts/p62b_program_spread.py "${args[@]}" \
    --endpoint "${apis[$i]}" --card-ids "$part" --out "${files[$i]}" > "$OUT/paired_shard$i.log" 2>&1 &
  workers+=("$!")
done
for ((i=0;i<n;i++)); do
  if ! wait "${workers[$i]}"; then
    tail -n 25 "$OUT/paired_shard$i.log" >&2
    fail "worker $i failed; no combined result produced"
  fi
done
workers=()
"$PY" h100/emit_paired.py --ids "$ids" --rollouts "$ROLL" --out "$OUT/p63_paired.jsonl" "${files[@]}"
printf 'DONE. Return %s/p63_paired.jsonl (plus run_config.txt).\n' "$OUT"
