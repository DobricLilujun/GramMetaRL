# P6.3 supplementary experiment — matched candidates on H100

This is a non-interactive **inference and evaluation** job. No training, no Lean
certificate claims, no network export, no `rsync`, no `git push`. The language
package / Lean 4 integration and human adjudication are separate CPU/editor work.

## Files staged on the batch host

- Clone this repo and checkout the exact revision in the handoff.
- The input archive `h100/inputs/techgov_lu_en_cc0.jsonl.gz` contains only the
  public Tech-in-GOV CC0 EN→LB split (8,972 accepted pairs), not LuxAlign or any
  judge labels. Decompress following the commands below.
- Use the approved existing vLLM/CUDA runtime with `python` (≥3.11, with
  `pydantic>=2.8`), `vllm`, `curl`, `timeout`, and `git` on `PATH`. Do **not**
  install the GramMetaRL PDF/training dependencies into that runtime.
- Stage the model via pull-only HF clone with all LFS weights resolved, or use
  an approved pre-staged local snapshot. Default model family is
  `Qwen/Qwen3-Coder-30B-A3B-Instruct`. Pin the HF revision if preparing your own model.

## Batch shell body (submit via the existing 4×H100 batch mechanism)

```bash
set -euo pipefail
cd /scratch/grammetarl/repo
# Activate the batch host's approved vLLM environment before this point.
export PY="$(command -v python)"
export MODEL=/scratch/grammetarl/models/Qwen3-Coder-30B-A3B-Instruct
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PAIRS=/scratch/grammetarl/input/techgov_lu_en_cc0.jsonl
export OUT="/scratch/grammetarl/runs/p63-paired-$(date -u +%Y%m%dT%H%M%SZ)"
export SERVERS=4 ROLL=64 CORPUS=4000
mkdir -p "$(dirname "$PAIRS")"
gzip -dc h100/inputs/techgov_lu_en_cc0.jsonl.gz > "$PAIRS.tmp"
printf '%s  %s\n' 5a4e9d99aa318e52415405e0adf5e575f28744e0b5e2a8f7482e2823ea258ba3 "$PAIRS.tmp" | sha256sum -c -
mv -- "$PAIRS.tmp" "$PAIRS"
test -d "$MODEL"
./h100/run_tonight.sh --check-only
./h100/run_tonight.sh
```

Preflight prints the actual common eligible card IDs (8 for the pinned inputs).
The default job makes exactly 512 candidate calls, with no adaptive repair or
shown held-out witnesses. `PORT_BASE` lets an operator reserve an alternative
loopback port block. `OUT` must be a fresh directory. Set `SERVERS=1 ROLL=4` for
an inexpensive rehearsal on another host; do not use the H100 interactively.

A uses the historical book-example and own-pattern positive axes. B uses targets
selected by the English source guard (deduplicated and without book-example
targets). Both use the **same generated candidate**, same books-only prompt,
fixed corpus firing band [0.002, 0.20] (both named anchors rechecked on the actual
corpus slice in preflight), and **shared legacy-pattern perturbations**
as negatives. B is not an independent linguistic gold standard; A/B also have
different thresholds, so a change in admission is a *protocol sensitivity*
measurement, not identification of one causal mechanism or a gain in accuracy.
Candidate regexes are evaluated at their declared target-side level in both
arms. Invalid/unsupported model outputs count as non-admissions; infrastructure
errors block export instead of becoming non-admissions.

## Receipt

A complete run prints `DONE` and produces `p63_paired.jsonl` with summary,
per-card and per-candidate results, including the paired admission transitions
and scorer outputs. Return this file through the **authorized email-only result
channel**. The batch wrapper itself sends nothing off-host. If it fails, do not
export partial scores as a completed run; use the local run and shard logs to
identify the failure. The JSONL summary embeds the run config and input hashes.
