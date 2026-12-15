# Running tonight (4×H100)

One command. It is non-interactive, writes only under `$OUT`, and never pushes.

```bash
git clone https://github.com/DobricLilujun/GramMetaRL.git /scratch/grammetarl/repo
cd /scratch/grammetarl/repo
OUT=/scratch/grammetarl/out ./h100/run_tonight.sh --check-only     # no GPU; validates gates
OUT=/scratch/grammetarl/out ./h100/run_tonight.sh                  # full run, k=16
```

## What it runs

Two phases over the same policy servers, so a result in one can be checked against the other:

| phase | positive axis | eligible cards | what it can and cannot show |
|---|---|---|---|
| **A** | the card's own target pattern (self-supplied) | **34** | widest sample, most rollout groups; cannot rule out circularity |
| **B** | professional targets whose **English** side matches the condition | **11** | non-circular, but few cards → few groups |

Both use the calibrated near-constant ceiling `--max-corpus-fire 0.20` (see below). Phase B replaces the
grammar-book example axis entirely — it does not add to it — so `axes` in its artifact reads
`["source-positives","corpus","minimal"]`.

## Two gates run before any GPU is touched

1. **`h100/check_anchors.py` — refuses to run against an uncalibrated oracle.** The earlier "closed"
   conclusion was produced with a ceiling of 0.05, which rejects the three-axis-certified comparative rule
   for firing on 11.4% of professional text (evidence §35). The ceiling is now pinned by two named
   witnesses: certified `LB_9789dfb15623` must pass (0.114), measured-vacuous `LB_d121073f582e` must fail
   (0.812), and 0.15/0.20/0.30 must agree. Cost: seconds. Value: the night cannot repeat that mistake.
2. **Instrument identity.** Prints `validator_sha256` and requires the post-fold weights
   (`reliability_condv4_v3.json`), because weights measured by an older verifier are claims about a
   verifier that no longer exists (§34, §36).

## Expected wall time

The probe is HTTP-bound, not GPU-bound. Phase A ≈ 34 cards × 16 rollouts ≈ 544 calls; phase B ≈ 11 × 16
≈ 176 calls. Across four servers at ~1–2 s/call that is roughly 10–30 minutes plus vLLM model load
(10–20 min for 30B). Budget ~1 h including load. `vllm serve` startup is the slow part, not the probe.

## Results to export back (email-friendly, line-oriented)

```
$OUT/p63_metrics.jsonl        one summary line + one per file: spread, CI, admitted, decisive pairs,
                              prompt fingerprint, ceiling, positives_from
$OUT/p63_A_pooled.json        full per-card rows (large; send only if the summary needs a follow-up)
$OUT/p63_B_pooled.json
$OUT/run.*.log                includes the gate output, so the run record carries its own instrument state
```

## Interpretation guardrails, before reading the numbers

- **Only 11 of 81 reward cards have any non-circular applicability notion.** That, not spread, is the
  binding constraint on this line. A good phase-B number on 11 cards is still a 11-card result.
- Judge with **decisive pairs**, not spread. Below roughly 100 decisive pairs, intervals in this project
  have repeatedly flipped the same conclusion (§33.6: a 11.8% candidate at 27 pairs became 5.9% at 103).
- **Admission ≠ semantic correctness.** Admitted programs are often surface-cue matches (`\bouni\b`); the
  oracle proves coverage and non-vacuity, not that the rule is the rule.
- If phase A is much better than phase B, the likely cause is self-supplied positives, not a stronger
  objective.
