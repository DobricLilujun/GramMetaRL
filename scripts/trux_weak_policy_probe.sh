#!/usr/bin/env bash
# Weak-policy probe, run on trux (self-submitted local compute; watson/spark have no route from trux).
#
# Question from evidence 20/23: the certified structural cards never fire on the 12B policy
# (0 violations in 707 card-independent hypotheses). Is that because these models never produce the
# error, or because the 12B policy is too good? Sample from much weaker policies and re-score.
#
# Design: CARD-INDEPENDENT prompts only (--breadth), k=3 rollouts (spread needs k>=2), and the
# capability floor is reported next to the violation rate, because a model that answers in
# gibberish has violations that mean nothing (measured in evidence 10).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-/raid/yewei/.venvs/gm-lite/bin/python}
CARDS=data/rules/mbg_cards_condv4.jsonl
REL=data/rules/reliability_condv4.json
QUAL=artifacts/audit/rule_quality_poslite_merged.json
ENDPOINT=${ENDPOINT:-http://127.0.0.1:11434/v1}
BREADTH=${BREADTH:-80}
ROLL=${ROLL:-3}
for MODEL in "${@:-gemma3:latest}"; do
  tag=$(echo "$MODEL" | tr ':/' '__')
  echo "== $MODEL breadth=$BREADTH rollouts=$ROLL"
  $PY scripts/p1_reward_smoke.py --cards "$CARDS" --reliability "$REL" --quality "$QUAL" \
      --breadth "$BREADTH" --rollouts "$ROLL" --temperature 0.9 \
      --policy-endpoint "$ENDPOINT" --policy-model "$MODEL" --timeout 300 --max-tokens 200 \
      --rollout-log "artifacts/p1/rollouts_${tag}_breadth80.jsonl" \
      --out "artifacts/p1/reward_smoke_${tag}_breadth80.json"
  echo "== $MODEL done -> artifacts/p1/rollouts_${tag}_breadth80.jsonl"
done
