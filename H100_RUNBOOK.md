# Running the GramMetaRL jobs on the 4×H100 box

Everything below is one-shot, non-interactive, and writes JSONL. The H100 box is only needed for the
jobs listed under "what actually needs it"; the current experiments run on trux.

## What needs 4×H100, and what does not

| job | size | where |
|---|---|---|
| P6.2b program-spread probe (34 cards × 6 rollouts, 12B-30B) | ~0.1 GPU-hour | **trux** (done there) |
| LoRA SFT warmup, gemma-3-12b, 2,183 rows, 270 steps | ~1 GPU-hour, 24 GiB | **trux** |
| LoRA SFT at BOTH admission bars (0.65 and 0.63) | ~2 GPU-hours | trux, or 1 H100 |
| **full-parameter** SFT / DPO of 12B (optimizer + ref model resident) | ~216 GB peak | **4×H100** (FSDP/ZeRO-3) |
| **GRPO/PPO** with k=8-16 rollouts on a 30B policy + reference | ~120-200 GB, and rollout throughput dominates | **4×H100** |
| rule-program synthesis at scale (thousands of cards, 30B+ policy, k=16) | throughput-bound | **4×H100** |

Rule of thumb from measurements in this repo: anything LoRA + 12B fits one card; anything that keeps a
policy + a reference + optimizer states for >12B, or samples k>8 rollouts from a >20B policy, needs the
H100 box.

## Transfer rules honoured here

`git clone` in only; no push; no rsync; results come back as JSONL (images allowed, limited). The
harness never writes outside `OUT=/scratch/grammetarl`.

## Step 1 — get the code and data in

The repo is public, so cloning is allowed:

```bash
cd /scratch
git clone https://github.com/DobricLilujun/GramMetaRL.git
cd GramMetaRL
```

The labelled assets are tracked in git (`data/processed/labeled_*.jsonl`, `data/rules/*.json*`,
`artifacts/audit/*.json`), so a clone carries them. The card sets and the two admission bars are:

```
data/rules/mbg_cards_condv4.jsonl           # 95 cards, full set
data/rules/mbg_cards_condv4_reward.jsonl    # 81 cards, measured-filtered
data/processed/gated_condv4_rel_minagg065/  # 722/80/534 (train/valid/rule-heldout)
data/processed/gated_condv4_rel_minagg063/  # 2183/243/129
```

Model weights: `git clone` the HF repo into `$HF_HOME` as usual (pull only). Gemma-3-12B needs
`HF_ENDPOINT`/token permission on `google/gemma-3-12b-it`.

## Step 2 — environment

```bash
python3 -m venv /scratch/gm-sft
/scratch/gm-sft/bin/pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu128
/scratch/gm-sft/bin/pip install "transformers==4.53.2" "peft==0.15.2" "accelerate==1.6.0" \
    "bitsandbytes==0.45.3" "pydantic==2.14.3" pandas pyarrow
```

The pinned versions are the ones every published number in this repo was produced with; a different
transformers version changes the policy stack and must be recorded as a different stack.

## Step 3 — the runs (each writes JSONL, no interactivity)

`GRADIENT_CHECKPOINTING IS MANDATORY` for 12B bf16: without it one micro-batch OOMed at 31 GiB.

```bash
export PY=/scratch/gm-sft/bin/python
export OMP_NUM_THREADS=4           # the box reports many cores; unbounded OpenMP stalls small fits
export PYTHONPATH=.

# (a) SFT warmup at both admission bars - the open protocol decision
for BAR in 065 063; do
  CUDA_VISIBLE_DEVICES=0 $PY scripts/sft_warmup.py \
      --dataset-dir data/processed/gated_condv4_rel_minagg$BAR \
      --model /scratch/models/gemma-3-12b-it \
      --out-dir /scratch/out/sft_minagg$BAR \
      --max-len 192 --steps 270 > /scratch/out/sft_minagg$BAR.log 2>&1
done

# (b) rule-program synthesis at scale: the axis-scored probe, many more cards and rollouts
for M in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$M $PY scripts/p62b_program_spread.py \
      --rollouts 16 --corpus 4000 \
      --endpoint http://127.0.0.1:800$M/v1 --model local-policy \
      --out /scratch/out/p62b_shard$M.jsonl &
done
wait
```

`p62b_program_spread.py` gained two regimes measured on 2026-12-12: `--repair N` (single-turn repair
when the examples axis fails) and `--show-heldout N` (print held-out positives in the prompt). Both
**change the prompt fingerprint**, so they are separate regimes and must not be pooled with the plain
probe; `--show-heldout` also sets `heldout_axis_is_generalization=false` in the protocol block, because
an axis the model was shown is no longer a generalization test. On trux, sharding by `--card-ids` across
the four cards is still the right shape - the probe itself is HTTP plus regex scoring.

(b) assumes a vLLM/OpenAI-compatible server per GPU (`vllm serve /scratch/models/Qwen3-Coder-30B
--port 800$M --gpu-memory-utilization 0.9`). The probe script needs no GPU itself - it is HTTP +
regex scoring - so sharding by card list is the cheap way to use four cards: pass `--card-ids` per
shard.

## Step 4 — results back

Only these files are worth exporting, and they are small:

```bash
ls -la /scratch/out/*.jsonl /scratch/out/*_metrics.json /scratch/out/*.log
# every artifact this repo tracks is JSON/JSONL; add Figures/*.pdf only if a plot is needed
```

Print the summary block of each artifact to stdout as well, so the numbers arrive even if the file copy
fails - `p62b_program_spread.py` and `sft_warmup.py` both print their headline.

## Two traps that cost this project real time

1. **Record the protocol with the numbers.** `gated_pipeline_measurement.py` writes a `protocol` block;
   if a run's admission bar is not recorded, the number cannot reproduce itself (a published headline
   was produced at 0.63 while the documented bar was 0.65, and the gap was one rule carrying half the
   labels).
2. **Never compare two stacks whose prompt fingerprints differ** (`prompt_fingerprint` in every signal
   artifact). Positive gaps replicated 0/2 across serving stacks; negative gaps replicated 2/2.
