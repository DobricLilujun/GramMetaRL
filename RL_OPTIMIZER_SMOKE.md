# Actual RL optimizer smoke on trux (2026-12-15)

**Status: one single-GPU GRPO-style optimizer step and exact adapter reload passed.**
This is not the earlier reward-side probe, the H100 P6.3 inference job, a
multi-step training run, or a verified `verl` launcher.

## Reproduction on trux

Use the existing `gm-sft` environment (Python 3.11+, PyTorch 2.7.1+cu128,
Transformers 4.53.2, PEFT 0.15.2) and the pre-staged local model. The lab copy of
the training split is **not included in a clean clone**. The tested split is
`data/processed/gated_condv4_rel_minagg063/train.jsonl`, SHA-256
`429e1e48950691713ac3ed32b5b228d810ea3edeb57eef66b9d6777eb8965fdd`.

```bash
cd /raid/yewei/projects_yewei/GramMetaRL
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
PY=/raid/yewei/.venvs/gm-sft/bin/python
MODEL=/raid/yewei/.cache/huggingface/hub/models--etamin--Letz-MT-gemma2-2b-en-lb/snapshots/ef28e838e9bc0ca0ee2088fdd5451988c75d1a22
OUT=/raid/yewei/grammetarl_runs/rl-smoke/$(date -u +%Y%m%dT%H%M%SZ)
"$PY" scripts/grpo_optimizer_smoke.py --model "$MODEL" --out "$OUT-mixed"
"$PY" scripts/grpo_optimizer_smoke.py --model "$MODEL" --out "$OUT-mt-only" --grammar-weight 0
```

Four short, licensed EN→LB training prompts sampled at seed 2027, four
fresh translations per prompt, including EOS and masking later padding. No
constructed negatives. One completion-averaged clipped policy-gradient step,
starting-policy KL, LoRA rank 8 and AdamW (`1e-4`), with held-out translation
quality deliberately not tested. Scored with character n-gram F2 (not SacreBLEU
chrF) and the applicability-gated, measured reliability-weighted grammar
verifier on the labeled rules; this does not use a Lean-backed runtime.

## Observed results

| Condition | Optimizer steps | Gradient norm before clipping | Maximum parameter delta | Reload |
|---|---:|---:|---:|---|
| 0.85 MT + 0.15 grammar | 1 | 0.7476365 | 0.00009999995 | Adapter tensor-exact; saved optimizer step = 1 |
| 1.00 MT | 1 | 0.7622266 | 0.00009999995 | Same checks passed |

- Same 16 decoded translations and completion lengths in both runs. Grammar
  changed within-group advantages in 3/4 groups (12/16 slots); observed maximum
  difference between the two adapters was 0.00019999960. That demonstrates an
  effect on this update, not a benefit or held-out result.
- 4/4 groups had mixed-reward spread and 16/16 rollouts received at least one
  grammar decision; prompts were selected from a grammar-labeled train subset.
- Peak allocated memory: ~5.35 GiB. Maximum initial sampled-vs-teacher-forced
  token log-probability discrepancy was 0.289 despite the same weights. The
  actual sampled scores are used for old-policy log-probs; numerical/backend
  parity remains a gate before scaled RL. Do not treat this smoke as validation
  of 4-GPU distributed rollouts or their likelihood alignment.
- Verification caught BF16 rounding on adapter reload in PEFT 0.15.2. The
  smoke loads into a pre-created FP32 adapter slot and requires exact equality.
  The saved optimizer state was read and its step verified; no second/resume
  update was attempted.

Evidence is on trux under `/raid/yewei/grammetarl_runs/rl-smoke/`:
`letz-mt-20261215T222324Z/` and `letz-mt-mt-only-20261215T222401Z/` contain
`grpo_smoke.jsonl` and `checkpoint-1/`. Only a passing run publishes the JSONL.
