# P0 data / P1 verifier evidence — 2026-11-20

Reproducible commands and the measured numbers behind the current P0 gate state
(`PASS=19 FAIL=3 WARN=9`).

## 1. Sentence-level parallel data (license-first)

| corpus | origin | license | raw | usable pairs |
|---|---|---|---|---|
| Tech-in-GOV `Meisproochegen Iwwersetzungskorpus` LU-EN.jsonl | professional translators, Open Data portal LU | **CC0 1.0** | 10,880 | 8,972 |
| `fredxlpy/LuxAlign` v3 `lb-en` | RTL.lu news-derived sentence pairs | **CC BY-NC 4.0** | 43,357 | 39,464 |
| `mbarnig/Tatoeba-en-lb` | community sentences (HF) | CC BY 2.0 FR | 42.8k | probe only (junk targets) |

Ingest: `python -m grammetarl.data_sources.external_pairs`
→ `data/external/pairs_en_lb.jsonl` (48,436 rows, `source` + `license` per row) + `MANIFEST.json`.

Access notes (for the paper's data appendix):
* `data.public.lu` answers **the portal homepage** for `/api/1/...` and `/api/explore/v2.1/...` from
  this host; the real assets are direct zips on `download.data.public.lu`, and the corpus ships
  JSONL **and** TMX. No crawling was needed.
* `LuxAlign` is not gated; the HF datasets-server looked empty only because its config name is
  `lb-en` (not `default`). Its own card warns pairs are semantically similar rather than exact
  translations, so they are used as label candidates, never as gold MT references.

## 2. Verifier-based `gold_rules` labeling over the full pool

`python scripts/pilot_rule_tagging.py --from-file data/external/pairs_en_lb.jsonl --rows 50000`

| measure | value |
|---|---|
| pairs loaded | 48,436 |
| pairs with ≥1 candidate executable card | 47,348 (97.8%) |
| pairs with ≥1 constraint fired → labeled | **25,025 (51.7%)** |
| executable cards that ever fire on natural data | **38 / 61** |
| vacuous exclusion checks (matched nothing) | 34,725 |
| retrieved-rule check failures | **192,771 / 226,403 = 85.2%** |

Per-corpus 1,500-pair samples:

| corpus | ≥1 candidate | labelable | firing cards | fail rate |
|---|---|---|---|---|
| Tatoeba (noisy) | 23% | 6% | 16/61 | 92.0% |
| Tech-in-GOV (CC0) | 93% | 53% | 25/61 | 83.2% |
| LuxAlign (NC) | 98% | 52% | 26/61 | 84.8% |


## 2b. Correction after the three-valued verifier (same 3,000-pair sample)

The 51.7% "labelable" figure above counts a constraint as evidence even when the rule never
governed the sentence. Once checks require decided applicability, the honest numbers are:

| | no applicability (old cards) | compiled applicability (21/87 cards) |
|---|---|---|
| decided checks | **0 / 15,285 (0%)** | **890 / 15,268 (5.8%)** |
| satisfied / violated | - | 368 / 522 |
| provably not applicable (would have been false penalties) | 0 | **1,543 (10.1%)** |
| applicability undecidable (triggers still prose) | 100% | **84.1%** |
| pairs with >=1 decided label | 0 | **93 / 3,000 (3.1%)** |
| executable cards producing decidable checks | 0 | **6 / 61** |

Reading: the three-valued verifier removes a whole class of guaranteed-false penalties, but it
also exposes that the *usable* grammar signal is only 5.8% of checks. Applicability compilation
is the bottleneck, not retrieval and not the constraint engine:
  - 21 predicates accepted, 73 rejected, and **69 of the rejections are the model honestly
    answering `llm_check`** (e.g. "the referent is a female person" is not surface-observable);
  - therefore rule induction must optimize for *decidability*: every card should ship at least
    one surface-observable trigger. Decidability rate (5.8% today) becomes a reported property of
    the card set.

Two ways to raise it: (a) execute `llm_check` predicates offline at dataset-build time (never in
the RL hot loop), then keep the machine-checked output constraint as the label; (b) re-compile
triggers with surface-observable proxies plus a card-design guideline that requires one regex-
decidable trigger per card.

## 3. Dataset splits (P0 → trainable, P1 → falsifiable)

`python -m grammetarl.training.build_dataset --no-lexicon --external-tagged data/processed/tagged_all.jsonl`

| file | rows | purpose |
|---|---|---|
| `data/processed/train.jsonl` | **18,342** | pair-level train (mean src 19.1 tokens, `gold_rules` coverage 100%) |
| `data/processed/valid.jsonl` | 2,038 | pair-level dev |
| `data/processed/valid_rules_heldout.jsonl` | 4,645 | **rule-level held-out** (6 of 38 labeled rules never appear in train) |
| `data/processed/heldout_rules.json` | 6 rule ids | audit trail for the split |
| `data/processed/pairs_subsentences.jsonl` | 150 | grammar-book word/paradigm drills (P4 curriculum) |

License mix inside the training pool: CC0 4,258 / CC BY-NC 4.0 20,767.
A commercially-clean subset means CC0-only (4,258 pairs) — flag before any non-academic release.

## 4. What is still blocking RL (gate state)

| gate | status | meaning |
|---|---|---|
| G12 sentence data | **PASS** | was: 1.6-token glosses, 0/200 gold rules |
| G20 pair leakage | **PASS** | no exact pair in both splits |
| G23 rule-level split + licenses | **PASS** | held-out rules absent from train, every row licensed |
| G10 `grammar_apply` | **FAIL** | tool returns the source sentence as the draft (placeholder) |
| G13 eval replay | **FAIL** | hypothesis == source; consequence of G10 |
| G21 applicability | **FAIL** | 100 trigger conditions exist across 87 cards, but only **5 (5%)** are in executable form |

The 85% failure rate is now explained: rules are retrieved for 97.8% of all sentences and
checked without any applicability test, so most checks are of rules that do not govern the
sentence. Three concrete fixes, in order:
1. compile the existing 100 prose triggers into executable applicability predicates
   (only 5/100 are regex-shaped today, and the verifier never evaluates triggers at all);
2. three-valued verifier: `violated / satisfied / not-applicable` (no reward term when not applicable);
3. re-measure fire/fail per card on the 25,025 labeled pairs; drop or re-synthesize cards that
   stay dead (23 of 61 executable cards never fired once).


## 2c. Constraint precision (judged-applicable checks against human translations)

`scripts/audit_constraint_precision.py` replays the cached applicability judgements and runs only the
machine constraints (no LLM in the loop):

| card set | applicable checks | satisfied | violated | violation rate |
|---|---|---|---|---|
| `mbg_cards_app` (as extracted) | 138 | 50 | 88 | **63.8%** |
| `mbg_cards_repaired` (4 constraints downgraded on evidence) | 110 | 59 | 51 | **46.4%** |

Professional human translations should satisfy the grammar of their own language, so a ~46-64%
violation rate means the compiled programs are wrong. Root causes from the counter-examples:
  - identifiers pasted into regex slots (`same_suffix_for_definite_and_indefinite`);
  - **negative or paradigm-identity statements compiled as `must_include`** ("nouns do not take case
    markers", "nominative and accusative forms are identical") - not expressible as containment at
    all. These need equivalence/optionality constraint kinds, which is exactly the P3
    "rules as code" argument, now with numbers;
  - wrong allomorph sets (`datts|wéinis` vs the book's own example `datt s du`).

Repair is non-destructive: downgraded checks become `llm_check` and every change is annotated in the
constraint description, so a later re-compilation can undo it. New gate G25 asserts no prose or
identifier sits in a regex slot: it FAILs on `mbg_cards_app` and PASSes on `mbg_cards_repaired`.

## 2d. Constraint kinds: measured cost of "card -> executable program" (P3 evidence)

Same 1,200 CC0 Tech-in-GOV pairs, same cached applicability judgements (4,196 decisions), zero new
model calls per re-measurement. Verdicts come only from machine constraints.

| card set | applicable checks | satisfied | violated | violation rate | verified labels | distinct rules |
|---|---|---|---|---|---|---|
| `mbg_cards_app` (as extracted) | 493 | 137 | 356 | 72.2% | 133 | 11 |
| `mbg_cards_repaired` (evidence-driven downgrade) | 325 | 144 | 181 | 55.7% | 140 | 11 |
| `mbg_cards_recompiled` (kind re-choice + admission tests) | 371 | 167 | 204 | **55.0%** | **162** | 11 |

Kind re-compilation changed 48 constraints:
27 -> `must_include_any_regex` (real disjunctions), 17 -> `must_include_regex`, 19 -> `llm_check`,
8 -> `optionality`, 3 -> `equivalence`, 5 -> `must_exclude_regex`; 11 got no proposal, 7 were rejected.

Two findings that only a machine check can produce:

1. **~13% of the rules that extraction turned into output constraints cannot be expressed as a
   containment test at all** (8 optionality + 3 equivalence out of the recompiled set). Examples:
   "nominative and accusative forms are identical", "the particle may be omitted". They are kept as
   explicit *deferred* checks that abstain, and deciding them requires a morphology engine - the
   concrete, measurable motivation for P3 (rules as code).
2. **Admission tests caught compilation errors without any human linguist**: 2 exclusions fired on
   their own card's example sentence (a rule contradicting its own illustration), 4 includes never
   fired on any own example. Those were rejected rather than shipped.

Accounting corrections made along the way (each one moved a reported number):
- undecidable constraints used to certify: a card whose constraints were all deferred / vacuous /
  un-routed llm_check was reported "satisfied". Now a verdict requires >=1 decidable constraint.
- exclusions are one-sided evidence: an absent forbidden shape carries no information, so it no
  longer yields "satisfied"; its presence still penalizes. This lowered `satisfied` (179 -> 144)
  while making the labels trustworthy.
- legacy kind names (`must_not_include_regex`) silently degraded to `llm_check` in the extractor's
  mapping, so a supposedly machine-checkable exclusion was never checked.

Residual problem, quantified: the single most productive card (`LB_0c9c0e28da81`, definite article
full vs contracted forms) is applicable 154 times and still wrong 43.5% of the time on professional
translations. Yield is capped by constraint precision, not by data volume: 162 verified labels out of
1,200 pairs (13.5%), concentrated in 11 rules.

## 2e. Precision vs coverage, measured (the P1 reward-design problem in one table)

`scripts/triage_constraints.py` demotes, by evidence only, any machine constraint that violated on
>= 30% of its judge-applicable professional pairs with >= 10 applicable pairs. The measured numbers
are written into the constraint description, so each demotion is auditable and reversible.

| card set | applicable | satisfied | violated | violation rate | verified labels | distinct rules |
|---|---|---|---|---|---|---|
| as extracted | 493 | 137 | 356 | 72.2% | 133 | 11 |
| repaired | 325 | 144 | 181 | 55.7% | 140 | 11 |
| recompiled | 371 | 167 | 204 | 55.0% | 162 | 11 |
| **triaged** | 61 | 40 | 21 | **34.4%** | **39** | **7** |

Diagnosis from the dossiers (`artifacts/audit/violations_recompiled.json`): the compiled constraints
were derived from the card's EXAMPLE MORPHEME, not from the rule -
`^(deen|déin|d'|den|dem|der)$` for "the article has a full and a reduced form",
`^dënn-en$` for "there is no strong/weak adjective distinction",
`(mäin|däin|säin|hir|eis|är)` for "possessive articles agree with the possessor",
`(datt|wéini)\s*s\b` for "the complementizer takes {-s} with a 2sg subject".
The rule can genuinely govern a sentence while that token is absent, so the check fails on
professional translations at a measured rate.

The tension is explicit: the 8 demoted cards supplied 123 of the 162 verified labels. The surviving
58 machine constraints certify only 39 pairs (3.3% of 1,200) but at ~66% agreement with human
translations. Consequences for P1:
1. a rule-compiled grammar reward is either high-coverage/noisy or low-coverage/precise;
2. the demoted majority needs phrase-level applicability (does this sentence contain an attributive
   adjective / a possessive NP / a subordinate clause with a 2sg subject), i.e. POS + morphology -
   the concrete P3 unlock, not a rhetorical one;
3. the alternative is per-rule reliability weighting instead of binary keep/drop: the audit already
   measures per-rule precision, so the reward can weight each verdict by it (next implementation step).

## 3. Reliability-weighted grammar reward: measured, not asserted

A professional human translation must not be punished by the grammar term, so any pair whose grammar
reward is negative is a *false penalty* - directly measurable with the judge cache replayed (no LLM).
`scripts/reward_sanity_check.py` compares the naive unweighted mean over verdicts with the
reliability-weighted mean, where each rule's weight = clamp(2p-1, 0, 1) and p is its agreement with
human translations, shrunk toward the coin flip by support: p_hat = (satisfied + 2)/(applicable + 2)
(`grammetarl/rewards/reliability.py`, built by `scripts/build_reliability_table.py`).

| card set | pairs scored | false-penalty rate (unweighted) | false-penalty rate (weighted) | mean reward unweighted | mean reward weighted |
|---|---|---|---|---|---|
| recompiled | 359 | **52.9%** | **25.1%** | -0.134 | +0.187 |
| triaged | 66 | 33.3% | 6.1% | 0.333 | 0.561 |

Sign flips on the recompiled set: weighting removed 102 false penalties and introduced 2.

This is the third option the triage section asked for, and it dominates the binary keep/drop choice:
recompiled+weights keeps 5.4x the coverage of the triaged set (359 vs 66 scored pairs) at a lower
false-penalty rate than triaged-unweighted (25.1% vs 33.3%). A hard triage was throwing away signal
that soft weighting keeps.

Table contents (`data/rules/reliability.json`): 35 rules measured, 11 with weight > 0, best 0.88
(29/29 agreement), and the refuted cards land at 0.24 / 0.14 / 0.00 - they can no longer move the
reward in either direction.

Reward invariants now enforced by tests:
- uniform weights reproduce `grammar_reward_verdicts` exactly (a generalization, not a new metric);
- an unmeasured or coin-flip rule has weight 0 and cannot change the reward;
- 2/2 observations do not certify a rule (shrinkage): weight(SMALL) < 0.5 < weight(BIG at 60/60).
Gate G26 requires the table to exist, weights in [0,1], >=5 rules with weight > 0, and the
reward-sanity artifact to show the weighted false-penalty rate strictly below the unweighted one.
Wired into `run_eval` (`--reliability`, default `data/rules/reliability.json`); `grammar_verify`
now returns `rule_ids` aligned 1:1 with `verdicts` so weights can be attached downstream.

## 4. Applicability predicates: measured precision, and the gated verifier

Applicability is the gate that decides whether a check runs, so a bad predicate is worse than a bad
constraint: a false positive re-imports the false penalty, a false negative silently deletes signal.
The judge cache is ground truth for this, so predicates are scored with zero model calls
(`scripts/validate_triggers.py`).

| predicate source | judge-applicable checks | predicate fires | agreement | precision | recall |
|---|---|---|---|---|---|
| bulk LLM-compiled (Strata, precise subset) | 17 | 341 | 14 | **0.041** | 0.824 |
| hand-authored from judge-labeled examples | 123 | 199 | 69 | **0.347** | 0.561 |
| same, held-out half (rows 601-1200) | 69 | 112 | 40 | **0.357** | 0.580 |

Per card (held-out P/R): possessive determiner 0.77/0.57, present perfect 0.67/0.55, default -en
plural 0.50/0.40 - kept; subordinate clause 0.19/0.65 and 1sg present 0.30/0.75 - rejected for
precision. Guided authoring beats bulk compilation by ~8.5x on precision at similar recall, and the
held-out half shows it is not fit to the pool.

Two structural findings:
1. **The judge labels applicability of the card's stated trigger, not of the whole rule
   configuration.** For LB_353e50a17df4 ("complementizer takes {-s} with a 2sg subject") the judge
   marks "subordinate clause present" applicable (31/369) while none of the positives contain a 2sg
   subject. A predicate fitted to the *rule* rather than the *trigger* cannot agree with it.
2. **For always-surface-present rules, applicability is near-degenerate**: LB_0c9c0e28da81 is judged
   applicable on 162 pairs and not applicable on 157 - a coin flip on a corpus where almost every
   sentence contains a definite article. Fitting a predicate to that label set would be fitting
   noise; these rules need phrase-level structure (which NP, is an adjective intervening), i.e. P3.

### Gated composition (`scripts/gated_pipeline_measurement.py`)
A card may emit a verdict only if (a) its predicate validated at precision >= 0.5 against the judge
and (b) its machine constraints have reliability weight > 0. Over the 1,200 judged CC0 pairs:

| stage | labeled pairs | decided checks | false-penalty rate | rules |
|---|---|---|---|---|
| unweighted, recompiled constraints | 162 | 371 | 55.0% violation rate | 11 |
| reliability-weighted, recompiled | 359 scored | 371 | 25.1% | 11 |
| **predicate-gated + reliability-weighted** | **440** | 558 | **8.9%** | 2 |

So the pipeline now produces 2.7x the verified labels of the best previous configuration at ~6x
lower error. Honest limitation: those 440 labels come from just **2 rules** (possessive determiners,
default -en plural), so `valid_rules_heldout` is empty for this split (0 rows) - rule-generalization
cannot be measured until more rules pass the gate. Getting there is a predicate-quality problem, not
a data-volume problem.

## 5. One denominator: reliability measured under the gating the pipeline actually uses

Correction of a real error in section 4. The 8.9% false-penalty figure was computed with weights
built from a JUDGE-gated audit while the pipeline gates on the card's own PREDICATE. Two different
meanings of "this rule applies here". Re-measuring with `scripts/predicate_gated_audit.py` (every
decision from the compiled predicates, no judge) and rebuilding weights from it:

| gate (predicate precision >= 0.5) | allowed cards | scored pairs | labeled pairs | decided checks | FP rate |
|---|---|---|---|---|---|
| agreement > 0 (any weight) | 3 | 632 | 510 | 838 | **19.9%** (was reported as 8.9% under the mismatched denominator) |
| agreement >= 0.6 | 2 | - | 440 | 558 | 8.9% |
| agreement >= 0.7 | 1 | - | 359 | 359 | **0.0%** |

So the honest statement is a frontier, not a single number: the verifier can certify 359 CC0 pairs
with ZERO false penalties (one rule: default -en plural), or 440 pairs at 8.9% (adding possessive
determiners), or 510 pairs at 19.9% (adding a present-perfect rule whose predicate validated but
whose constraint agrees only 51% of the time - a coin flip).

Predicate-gated, ungated-by-quality over the same 1,200 pairs: 6,046 decided checks but 63.2%
violation rate. Again: unvalidated predicates manufacture yield.

The high-agreement cards waiting on predicate validation (from `reliability_predicate_gated.json`):
LB_9789dfb15623 comparative particle 0.94 agreement on 146 checks, LB_e51077fe7961 pronoun forms
0.80 on 249 checks - both had ZERO judge coverage, which is why they could not pass the predicate
gate. The `--judge-all` run in progress targets exactly them.

## 6. Scale check: subset estimates were biased; the full professional pool is the honest base

Section 5's numbers came from the first 1,200 pairs of the pool. Measuring on ALL 8,972 CC0
professional pairs (`--source-filter techgov_lu_en --rows 0`) moves them materially:

| gate | allowed cards | labeled pairs | decided checks | FP rate |
|---|---|---|---|---|
| min-agreement 0.6 | 2 | 2,810 | 3,639 | 13.2% |
| min-agreement 0.65 | 1 | **2,041** | 2,041 | **0.0%** |
| (subset 1,200, same gate 0.6) | 2 | 440 | 558 | 8.9% <- optimistic |

Per-rule agreement, full pool vs the 1,200 subset, is the reason:
`LB_946a24dd25d6` (possessive determiners) 0.66 on the subset -> **0.51 on 1,826 observations**.
A coin flip once measured properly. Support matters: every rule now carries its n in the table.

The actual bottleneck is now isolated. These rules already have constraints that agree with
professional translations at full scale, and reliability weight > 0:

| card | n (predicate-gated) | agreement | weight | predicate validated? |
|---|---|---|---|---|
| LB_d121073f582e default -en plural | 2,041 | 1.00 | 1.00 | yes (0.50 held-out) |
| LB_27c64c1f7e4b 2nd person plural address forms | 1,993 | 1.00 | 1.00 | **never judged** |
| LB_374581869ba8 1sg present = infinitive | 676 | 1.00 | 0.99 | yes but P=0.30 (rejected) |
| LB_9789dfb15623 comparative particle | 680 | 0.92 | 0.84 | **never judged** |
| LB_e51077fe7961 1st/2nd person pronoun case | 1,940 | 0.80 | 0.59 | **never judged** |

So the P1 dataset size is bounded by predicate validation, not by constraint quality or data volume:
if those three unjudged rules validate at precision >= 0.5, the allowed set goes 1 -> 4 rules and the
certified CC0 pairs go from 2,041 to several thousand (their predicate-gated check counts total ~4.6k)
at essentially the same 0% false-penalty rate. That targeted judge pass is running on gpu7.

## 7. The verifier quality matrix: agreement x discrimination (this changes the P1 pick)

Agreement against correct translations is only half of verifier quality. A constraint that cannot
fail scores agreement 1.00 and 0% false penalties while contributing a CONSTANT reward term. Measured
directly (`scripts/verifier_discrimination.py`, `scripts/rule_quality_matrix.py`): take a check that
passed on a professional translation, apply a minimal perturbation designed to break THAT rule
(token-level: singularize, swap the plural marker, mangle the inflection), and require a `violated`
verdict.

| rule | agreement (n) | discrimination | verdict |
|---|---|---|---|
| LB_d121073f582e default -en plural | 1.00 (2,041) | **5.3%** (247 tests) | **vacuous** |
| LB_374581869ba8 1sg present = infinitive | 1.00 (676) | 8.4% (249) | vacuous |
| LB_e51077fe7961 1st/2nd person pronoun case | 0.80 (1,940) | 17.6% (125) | vacuous |
| LB_27c64c1f7e4b 2nd person plural address forms | 1.00 (1,993) | **70.2%** (104) | **usable** |
| LB_9789dfb15623 comparative particle | 0.92 (680) | **60.7%** (300) | **usable** |
| LB_f73c08e1e60c present perfect | 0.64 (1,598) | 66.0% (294) | weak (agreement) |
| LB_2ebda66afe75 French kinship borrowings | 0.59 (33) | 100% (60) | weak (agreement) |

Consequences, stated plainly:
1. The rule promoted in section 6 (2,041 CC0 labels, 0.0% false penalties) is **not usable dense
   supervision**: its constraint is `^.*en$` at token level - "some token ends in -en" - which holds
   for almost any sentence, so it catches 5% of targeted violations. Reward terms like this are
   constants dressed as signals.
2. Why it happened: the constraint was compiled from the rule's *surface vocabulary*, not from its
   *structure*. "The default plural marker is -en" requires knowing WHICH noun is plural, i.e.
   aligning the source plural to a target noun. Containment regexes cannot express that; this is the
   P3 argument with a number attached.
3. The two rules that are genuinely usable (comparative particle, 2nd-person-plural address) are
   exactly the ones blocked only by missing predicate validation - which is what the targeted
   `--judge-all` pass is producing. The right gate is therefore two-sided:
   agreement >= 0.65 AND discrimination >= 0.5 AND predicate precision >= 0.5.

## 8. Third criterion, and the honest bottom line: 0 rules pass all three

The discrimination test has a blind spot: perturbations are built FROM the constraint, so a rule can
bite on its own span and still verify nothing about the translation. Inspection shows exactly that -
the two "usable" rules restate their own trigger:

| rule | applicability predicate | output constraint |
|---|---|---|
| LB_27c64c1f7e4b polite address | target token `^(?:dir|der|iech)$` | `^dir$` OR `^der$` OR `^iech$` |
| LB_9789dfb15623 comparative | target `\bméi\b` | `méi\s+\w+` |

Both fire exactly when the constraint is satisfied, so the "check" is the trigger wearing a hat.
`scripts/rule_quality_matrix.py` now flags this mechanically (predicate and constraint reduce to the
same literal surface material).

Result under the three-sided gate (agreement >= 0.65, discrimination >= 0.5, not self-restating):

**usable rules: 0 of 8 candidates.** Breakdown: 3 vacuous (discrimination 5-18%), 2 tautological,
3 weak (agreement 0.59-0.64, or n=1). G27 now fails with that breakdown instead of passing on a
weaker criterion.

What this demands, stated as a specification rather than a complaint: a machine-checkable grammar
rule over a parallel pair must be **conditional on the source**, i.e.
`if the SOURCE exhibits X then the TARGET must realize Y` - which is what a translation rule is.
Containment checks on the target alone are either vacuous (always true) or tautological (equal to
their own trigger). That is the single concrete unlock for P1: a `source_conditional` constraint kind
(source pattern => target pattern), plus an honest verdict of "undecidable from this language pair"
for rules the source cannot condition at all - e.g. polite address forms, because English marks no
clusivity/formality, so LB_27c64c1f7e4b should be dropped from the machine-checked set, not tuned.

## 9. Closing the loop: targeted judge pass gives the real applicability base rate

`label_with_judge.py --judge-all` judged 26 predicate-bearing cards x 292 pairs (4,672 new
decisions; cache now 8,868) on gpu7/Strata. This removes the coverage hole from section 4.

Applicability base rate under unbiased judging: **402 of 7,592 checks (5.3%)** - far below what the
retrieval-mode judge implied, because retrieval mode both pre-selected related cards and skipped
cards that already had predicates.

Predicate quality with full coverage (micro): precision **0.254**, recall 0.637; held-out half
0.262 / 0.615 - so the number generalizes, but the gate is far from usable.

| card | judge-applicable /292 | predicate fires | P (held-out) | R (held-out) |
|---|---|---|---|---|
| LB_34e781490e7b reduced article form | 93 | 204 | 0.31 (0.33) | 0.69 (0.70) |
| LB_9d86392ccf45 feminine article case | 63 | 144 | 0.31 (0.36) | 0.72 (0.72) |
| LB_473d56626cdb masculine article case | 67 | 94 | 0.34 (0.43) | 0.48 (0.49) |
| LB_9789dfb15623 comparative particle | 24 | 34 | 0.50 (0.42) | 0.71 (0.80) |
| LB_27c64c1f7e4b polite address | **0** | 81 | 0.00 | 0.00 |
| LB_e51077fe7961 pronoun case | 4 | 20 | 0.20 (0.38) | 1.00 |
| LB_2ebda66afe75 / LB_bf1449011785 / LB_55471d5dc4b4 loanwords | 0 | 0 | - | - |

Two conclusions:
1. **LB_27c64c1f7e4b is undecidable for en->lb**, not merely hard: the judge marked the rule
   applicable in 0 of 292 pairs (English marks no formality distinction), while its predicate fires
   on 81. It must be removed from the machine-checked set - a card being "correct about
   Luxembourgish" does not make it checkable from this source language.
2. Even the best hand-authored predicate (comparative) falls to held-out precision 0.42, and the
   strongest bulk-compiled ones sit at 0.31-0.43. Surface regexes on a single side cannot express
   "the clause contains an attributive adjective between article and noun".

Bottom line for P1, all three axes measured on real data: 0 of 8 candidate rules satisfy
agreement >= 0.65 AND discrimination >= 0.5 AND non-tautological, and the applicability predicates
that would gate even those sit at precision 0.25-0.43. The card-to-verifier compiler is the
bottleneck, and the required upgrade is structural: source-conditional constraints
(source pattern => target pattern) plus explicit `undecidable_for_pair` handling.

## 10. Source-conditional constraints: the first rule that passes all three axes

Implemented `source_conditional` (schema + validator): IF the source matches `source_pattern` the
target must realize one of `values`; if the source does not match, the constraint abstains (the rule
does not govern the pair). Applicability now comes from the source, so it no longer depends on a
target-side predicate - the axis where every compiled predicate scored 0.25-0.43 precision.

Hand-authored conditionals pass the same admission tests, and two of my three first attempts were
REJECTED for a real reason: the source pattern did not fire on the card's own illustration
(the comparative card's sources are bare comparatives `nicer`/`older`, not `X-er than`; the perfect
card's example is `they have built`, whose participle my `-ed`-based pattern missed). Fixing the
patterns to fit the card's own examples is what made them admissible - evidence that the admission
test is doing work, not just gating.

Agreement of the SAME rules, target-only vs source-conditional (full 8,972 professional pairs):

| rule | target-only | source-conditional |
|---|---|---|
| LB_946a24dd25d6 possessive articles | 0.51 (n=1,826) | **1.00 (n=1,433)** |
| LB_9789dfb15623 comparative | 0.92 (n=680) | **0.96 (n=507)** |
| LB_f73c08e1e60c present perfect | 0.64 (n=1,598) | 0.63 (n=162, condition rarely fires) |

Full three-axis matrix on the conditional set:

| rule | agreement (n) | discrimination | verdict |
|---|---|---|---|
| LB_9789dfb15623 comparative | 0.96 (507) | **59.3%** | **USABLE** |
| LB_f73c08e1e60c present perfect | 0.63 (162) | 63.7% | weak on agreement |
| LB_946a24dd25d6 possessive | 1.00 (1,433) | **1.7%** | vacuous: 11 alternatives cover nearly every possessive form, so breaking one token changes nothing |
| LB_d121073f582e / LB_374581869ba8 / LB_e51077fe7961 | 0.80-1.00 | 5-18% | vacuous |

So the possessive rule shows the failure mode from the other direction: perfect agreement, no biting.
Raising the alternatives' specificity is the next fix.

End-to-end with the source-conditional rules allowed by the gate (no predicate needed), over ALL
8,972 CC0 professional pairs: **3,580 pairs scored, 3,566 labeled pairs (39.7%), 3,981 decided
checks, false-penalty rate 0.39%** across 3 rules. Gate G27 now passes with a real rule behind it
(PASS=26 FAIL=2).

> **Superseded by section 11**: the 0.39% false-penalty rate came from a card set in which 2,041 of
> the 3,981 checks belonged to a rule with 5.3% discrimination - a rule that cannot bite, so it could
> not penalise anything. With discrimination measured, the honest number is 14.9%.

## 11. Held-out certification, two measurement artifacts that flattered us, and one that we flattered ourselves

**Source-derived applicability.** The validator now derives applicability from a
`source_conditional` constraint's own condition, and the audit/matrix accept such cards without a
target-side predicate. This is what made two rules measurable at all (they had n=0 before).

**The condition is measured with the same ruler as predicates** (`scripts/validate_triggers.py` now
scores source conditions against the judge cache):

| applicability signal | micro precision |
|---|---|
| bulk LLM-compiled predicates | 0.041 |
| hand-authored predicates | 0.347 |
| comparative source condition (tightened) | 0.50 (recall 0.71) |
| present-perfect source condition | 0.57 (recall 0.36) |

Two failed attempts recorded as evidence: `\b\w+er\b` matched *after/under/number*, and
`more [a-z]+` matched *more than / more or less* — idioms, not comparatives. The second failure
collapsed agreement 0.96 → 0.71, i.e. **a loose condition is as damaging as a loose predicate**.

**Two bugs in my own discrimination probe, found by the probe itself.**

(a) *Prefix-preserving corruption was a no-op.* `_break_word` used to keep the word stem and append
garbage, but the constraint patterns end in `\w*` on purpose (they must match an inflected paradigm),
so `hiren` -> `hirxx5` still satisfied `\bhir\w*\b`: **126/126** single-token perturbations failed to
flip for that reason alone. Corruption now replaces the whole matched span.

(b) *Per-occurrence rules need every instance broken.* A rule that must hold for each possessor
cannot be discriminated by breaking one of several (405 of 1,968 possessive pairs carry 2+ possessors).
`corrupt_all` breaks the span-union of all matches (overlapping alternatives count once).

With both fixed, full-pool discrimination: possessive **92.6%**, polite address 70.2%, comparative
75.3%, `een`-initial prohibition 100%, pronoun case 17.6%, 1sg present 8.4%, `-en` plural 5.3%.
The possessive and pronoun verdicts flipped: the possessive is not vacuous at all - it bites on 93% of
its targeted perturbations; it simply disagrees with professional translations often (0.61).

**Form lists over-matched.** `\bdäi\w*\b` matched `däischtere` ("those darker") and `\bsen\w*\b`
matched `sent` ("sand"), so the possessive check fired on non-possessives. Replaced with explicit
paradigms (`\bmäi(n|en|em|er)?\b` etc.); agreement moved 0.54 -> 0.61 and support stayed at 1,968.

**Held-out certification** (weights fit on pairs 0-3999; agreement measured on pairs 4000+, and
discrimination on those same pairs - the matrix now measures agreement in-run instead of re-printing
the reliability table, which previously made a `--skip` run look held-out while quoting fit numbers):

| rule | agreement (checks) | discrimination | verdict |
|---|---|---|---|
| LB_9789dfb15623 comparative | 0.66 (118) | 71.4% | **usable** |
| LB_363a21684c8f `een` may not open the sentence | 1.00 (13) | 100% | provisional (support 13 < 30) |
| LB_e51077fe7961 pronoun case | 0.79 (1,181) | 42.1% | weak discrimination |
| LB_374581869ba8 1sg present | 1.00 (392) | 34.5% | weak discrimination |
| LB_27c64c1f7e4b polite address | 1.00 (947) | 86.1% | tautological |

Same rules, full 8,972-pool run (so both halves, weights from the whole pool): comparative
**0.76 / n=310 / 75.3% usable**; possessive 0.61 / n=1,968 / 92.6% (weak agreement); `een`
prohibition 1.00 / n=29 / 100% provisional; `-en` plural 5.3% and 1sg present 8.4% stay vacuous.

**Discrimination is sample-sensitive and I do not hide it.** The `-en` plural rule measured 5.3%
(full-pool samples) but 31.5% (held-out samples) with the same code and card. Roughly 100 satisfied
samples x 3 perturbations gives a standard error of a few percent, and the satisfied-pair composition
changes between halves; a single number per rule over-claims. Reported as measured, no interval yet.

**Support floors.** `LB_55471d5dc4b4` passed all three axes on **n=1 check**. `usable` now requires
n>=30 decided checks and >=20 attempted perturbations; quality-passing-but-thin rules are reported as
`provisional`. Without the floor, gate G27 could be satisfied by a single lucky pair.

**The 0.39% false-penalty claim was Goodhart.** That run allowed only rules with agreement >= 0.65,
and the rule carrying 2,041 of its 3,981 checks was `LB_d121073f582e` (`^.*en$`, discrimination 5.3%)
- a rule that never bites, so of course it never penalised a professional translation. With
discrimination measured and the vacuous rules still admitted, the honest end-to-end number over all
8,972 CC0 pairs is: **3,836 pairs scored, 3,269 labeled pairs, 4,319 decided checks, 14.9% of
professional translations receive a negative grammar reward.** That 14.9% is the real disagreement
rate of rules that bite (comparative violates 29%, possessive 30%); part of it is my un-encoded
exception set (Luxembourgish uses the definite article for inalienable possession: `their schools` ->
`an d'Schoul`; `under her leadership` -> `an der Verantwortung`), part is genuine over-breadth.

Consequence for P1: `violated` must be treated as a **noisy** negative whose weight is the measured
agreement, never as ground truth. Labels on the `satisfied` side carry precision = agreement.

---

## 12. Support expansion, the possessive decomposition, and the first reward-side RL smoke (2026-11-26)

### 12.1 Support expansion on the second corpus (license split kept)

The `een`-prohibition rule (LB_363a21684c8f, "the indefinite pronoun `een` may not open the sentence")
had passed all three quality axes on n=1 check. Sourcing more support: 391 sentence-initial
`one/someone/somebody` pairs exist, but only 29 are CC0 (techgov); 362 come from luxalign (CC BY-NC
4.0). The measurement was therefore run as a **separate pool**, `artifacts/audit/condonly_luxalign.json`
and `artifacts/audit/rule_quality_condonly_luxalign.json`, not merged into the CC0 numbers. Result: the
prohibition moved from provisional to **USABLE (agreement 0.95, n=361, discrimination 100%)**, and
kinship borrowing (LB_2ebda66afe75) also certified. Two further rules were VACUOUS, one TAUTOLOGICAL —
adding data did not rescue them.

### 12.2 My first violation decomposition was wrong, and why the buckets are nameless

To fix the possessive rule's 30% disagreement I first bucketed its violations by "article + capitalized
token = proper-name recast". That bucket was **invalid**: Luxembourgish capitalizes every noun, so the
pattern also matched `den Attentater` ("the attackers") and `d'Nathalie Jacoby`. `scripts/
violation_decomposition.py` now takes buckets as `NAME=REGEX` arguments and adds no interpretation,
because interpretation is exactly what produced the false finding.

The real decomposition (rule LB_946a24dd25d6, 8,972 CC0 pairs, 1,209 satisfied / 759 violated):

| bucket (surface pattern, no claim attached) | n | share of violations |
|---|---|---|
| possessive article present, other possessor number | 396 | **52.2%** |
| residual | 363 | 47.8% |

Over half of the "violations" contained a possessive article at all — with the *other* number. The
cause is linguistic, not translator error: Luxembourgish "their" admits both `är-` and `hir-` variants
(`hirer Zäit` = their time), so **possessor number is undecidable for that person**, while "our" ->
`eis-` is decidable. Encoding the undecidable half manufactured false violations.

Fix: the rule is now two constraints with explicit claims —
- `our/ours` -> `\beis(e|en|em|er)?\b` (decidable: no homophonous singular),
- `their/theirs` -> *some* possessive (`är-|hir-|eis-`), description stating that possessor number is
  **not** claimed for this person.

Held-out agreement went 0.64 -> **0.74 at n=1,180**, discrimination **95.2%** -> certified **USABLE**
(full pool 0.70 / n=1,973). This is a data-driven correction of the form list, not a loosening of the
gate: the same thresholds (agree>=0.65, disc>=0.5, not self-restating, n>=30, >=20 perturbations) were
applied before and after.

### 12.3 The label gate now depends on the quality matrix

`gated_pipeline_measurement.py --quality` admits only rules the three-axis matrix certifies `usable`
(`--allow-provisional` opts into thin support). This dropped `LB_d121073f582e` (discrimination 5.3%: a
rule that cannot bite) and the then-provisional `een` rule. Honest yield on 8,972 CC0 pairs:

```
allowed rules           2 (comparative, possessive)
pairs_scored            2,228      labeled_pairs      1,585
decided_checks          2,283      false_penalty_rate   28.9% (weighted 29.2%)
```

Previously the same pipeline reported 3,367 labels and 12.8% false penalties; ~2,000 of those checks
belonged to a rule with 5.3% discrimination. A constant reward cannot generate a false penalty, so the
low rate was an artifact — recorded in §11 and now structurally impossible.

### 12.4 First P1 reward-side smoke (no training, verl deliberately absent)

`scripts/p1_reward_smoke.py` samples k rollouts per source from an OpenAI-compatible policy, scores each
with the reliability-weighted grammar reward over **only the certified rules**, and reports what decides
whether an RL launch is worth its cost. `gemma3:12b`, 24 groups x 3 rollouts,
`artifacts/p1/reward_smoke_gemma3_12b.json`:

| metric | value | reading |
|---|---|---|
| `nonzero_spread_rate` | **29.2%** | 71% of GRPO groups have zero advantage -> zero gradient, wasted compute |
| `mean_spread` / median | 0.583 / 0.0 | bimodal: groups are either saturated or informative |
| `reference_penalized_rate` | **12.5%** | measured noise floor: professionals losing reward on these 2 rules |
| `policy_minus_reference` | **-0.056** | a 12B generalist is nearly indistinguishable from professionals on this rule set |
| `abstain_rollout_rate` | 0.0 | both certified rules decide on every pair (source conditions fire) |

Capability is the first-order effect, found by running it: `qwen2.5-coder:7b`, `qwen2.5:14b` and
`gemma3:4b-it-fp16` do not produce Luxembourgish (e.g. `Ou sinn wëssen dëmmët dëmmen dëmmen?`), score
-1.0 on **every** rollout, and yield **zero** advantage spread. RL cannot learn from a policy with no
target-language competence; this is the empirical argument for the SFT warmup in P1, not a stylistic
preference. `qwen3:32b` and `gpt-oss:20b` did not answer within 400 s on this host.

### 12.5 A failure mode agreement and discrimination both miss: false-satisfy

One `qwen2.5-coder:7b` rollout earned **+1.0** while being gibberish, because `\bmeng(en)?\b` matched
the verb **mengen** ("to mean/think"), not a possessive article:

```
EN  How much does AI already meddle with our everyday life?
LB  Wéi vill mengt Dir, mengen AI schonn eis alleschdeemschttes Liewen?   -> r_grammar = +1.0
```

Agreement-vs-professionals and discrimination-vs-perturbations are both blind to this: the check never
penalized anything, it silently *rewarded* nothing-of-interest. `scripts/match_context_audit.py`
quantifies it by classifying the token after each match. In professional references (1,603 possessive
matches): **79.9% followed by an uppercase token, 19.2% lowercase, 0.9% digit/end**. The lowercase
minority is legitimate — an adjective sits between possessive and noun (`eis elektronesch ...`,
`sengem éischte`, `hire privaten`) — so the tempting fix (require a following capitalized noun) would
manufacture **19.2% false violations** on professional text. Verdict: **not fixable at surface level**;
it needs POS/morphology, i.e. the P3 argument.

Consequence for reward design, stated as a requirement: the grammar term must never be the whole reward.
`R = w_mt*R_mt + w_g*R_grammar` with `w_mt > 0` — the MT term is what stops a policy from farming
grammar checks with content-free output. An earlier draft of the P1 plan set `w_mt = 0`; that is now
ruled out by measurement.

## 13. README rewritten as a usage report (2026-11-26), and what that audit found

The README is now the operating manual for the measurement stack: environments, machine reachability,
license policy, every pipeline command, the three-axis certification protocol, the gate table, artifact
inventory, and the failure modes. Every number in it was re-read off the artifacts rather than from memory.
Writing it surfaced four things:

1. **A cited file did not exist.** I wrote `scripts/check.sh` (it belongs to a different project in this
   session). The trux env simply has no `ruff`. Removed.
2. **Numbers quoted from memory were wrong.** Possessive discrimination is **91.4%** in the tracked matrix
   artifact (92.6% came from a different perturbation sample), and my verdict tally mis-binned two rows.
   Artifact-exact tally on the CC0 pool (`artifacts/audit/rule_quality_conditional.json`, keys
   `n_agreement` / `perturbations_tested` / `predicate_restates_constraint`):
   usable 2 · provisional 2 · vacuous 3 · self-restating 1 (`LB_27c64c1f7e4b`, n=1,993, disc 70.2%) ·
   below-floor 1 (`LB_2ebda66afe75`, 0.595 at n=33).
   On the CC BY-NC pool a **different** pair certifies (`LB_363a21684c8f` 0.945/n=361,
   `LB_2ebda66afe75` 0.762/n=38) while the comparative rule **drops to 0.626 and fails**. Certification is
   pool-dependent; the README now states this instead of implying portability.
3. **Pool tags are `techgov_lu_en` (8,972 CC0) and `luxalign_v3_lb_en` (39,464 CC BY-NC).** Community
   Tatoeba-style rows were never ingested; the README previously implied a third pool that does not exist
   in the file.
4. **A real dead code path, found by running the README example.** `main.py verify` crashed with
   `AttributeError: 'VerificationReport' object has no attribute '__dict__'`: both `VerificationReport` and
   `RuleCheckResult` are `@dataclass(slots=True)`, and slots dataclasses have no `__dict__`. The subcommand
   had never worked since the slots conversion. Fixed with `dataclasses.asdict`, plus a CLI-level
   regression test that runs the subcommand and asserts both certified rules decide `satisfied` in the
   right order (so the weight-alignment contract is covered too). **Tests: 31 passed.**

Also rebuilt the training dataset on the current labels so the README's commands reproduce what is on disk:
`data/processed/gated_condonly/` = train 1,427 / valid 158 / valid_rules_heldout **0** (100% CC0-1.0).
The empty rule-held-out split is reported, not hidden: with 2 certified rules, a rule-level held-out split
is undefined, so cross-rule generalization remains unmeasurable until coverage grows.

New limitation recorded (measured, not inferred): `main.py retrieve --top-k 3` on
"Our children are taller than their parents." returns the possessive card plus two irrelevant
phonotactics cards, all tied at 0.336, and **misses the comparative card**. Measurement passes named
`--card-ids`, so no published number depends on retrieval; the P1 agent trajectory will.

## 14. Expanding certified rules 2 to 8, and the negative result that killed "coverage is the bottleneck" (2026-11-27)

The P1 plan named certified-rule count (2) as the binding constraint on reward signal density. This
section records the attempt to lift it, what was built, and the measurement that contradicted the
hypothesis in its strong form.

### 14.1 Why hand-authoring more conditionals did not work

`data/rules/source_conditionals_v2.json` fixed the present-perfect patterns (window 120 chars,
loan-verb participles `-eiert/-iert`, `gewiescht/gewuer`) and added four hand-authored conditionals
(past perfect, proper-name article, 2sg clitic `s du`, `eng` + cardinal). Applied to the card set
(10 constraints accepted, 0 rejected), audited on the fit half and certified on the held-out half:

| rule | held-out agreement |
|---|---|
| perfect (fixed) | 0.402 |
| past perfect | 0.30 |
| 2sg clitic `s du` | 0.23 |
| `eng` + cardinal | 0.08 |
| possessive (previous) | 0.74 |
| comparative (previous) | 1.00 |

Every new rule was refuted. The violation decomposition of the perfect rule explains why without any
appeal to intuition: of 388 "violations", 34.8% contained a `hu*` auxiliary, 26.3% a copula, 14.7% a
`ge-` word, so about 76% of them already had the correct morphology somewhere in the clause. Fixing
that took agreement from 0.215 to 0.402 - still far below the 0.65 floor. **The binding property is
target-form obligatoriness, not regex quality.** English tense/aspect at phrase level maps many-to-many
onto Luxembourgish, so a source cue does not license a single required target form. A rule can be
perfectly implemented and still be wrong as a reward.

One candidate died at admission for a harness reason worth recording: the proper-name article rule
depends on capitalisation, and `grammetarl/validator.py:82` `normalize_text` NFKC-normalises and
**casefolds** before any pattern runs. Capitalisation-dependent constraints are untestable in this
harness; the admission test caught it rather than a green number hiding it.

### 14.2 Screening instead of authoring

`scripts/screen_source_conditionals.py` screens candidate conditionals against the corpus directly
(screen on the fit half, certify on the held-out half, ship only if **both** halves clear the floor).
22 candidates in `data/rules/screened_conditionals.json`, mined from the corpus by reading which
English function words have stable Luxembourgish counterparts, then corrected from measured violations:

- `than` needed **`eweéi/ewéi`**: agreement 0.49 to 0.76 (LLB writes `ewéi` for `than` frequently).
- the `-est` superlative source condition fired on `interest`, `request`, `suggest` (they end in
  `-est`); requiring `the X-est` fixed the trigger, agreement still 0.43 because LLB often uses the
  analytic superlative.
- `as ... as` matched across unrelated `as` tokens in one sentence; restricted to an adjective list,
  agreement still 0.15, so the candidate was dropped.

The screening probe also had a bug, found because `tested` came out far below the number of samples:
`verifier_discrimination.corrupt_all` defaults to `min_instances=2` and refuses to perturb when the
target contains a single instance ("single-token corruption is enough"). For function-word cues that is
almost always the case, so 40 sampled targets produced 9 tested perturbations and the rules were
labelled "support too thin" by a probe limitation, not by the data. Screening now calls it with
`min_instances=1`, and `tested` reached 120 per candidate.

Certified on both halves (fit, held-out agreement, held-out n = pairs where the source condition fires):

| mined rule | fit | held-out | disc (matrix) |
|---|---|---|---|
| `negation_not` (not/n't -> net/keen/keng/...) | 0.92 / 581 | 0.89 / 177 | 96.7% |
| `cond_if` (if -> wa/wann/falls) | 0.82 / 281 | 0.81 / 115 | 100% |
| `comp_that` (that + subject -> datt/dass) | 0.75 / 326 | 0.75 / 103 | 100% |
| `every_each` (every/each -> all/jidd) | 0.76 / 170 | 0.77 / 86 | 100% |
| `than` (than -> weéi/ewéi) | 0.76 / 172 | 0.85 / 71 | 96.7% |
| `without` (without -> ouni) | 0.69 / 94 | 0.72 / 43 | 100% |

The screening probe's own discrimination column is **1.00 for all 22 candidates**, including the garbage
ones; the 96.7-100% above comes from the three-axis matrix (`rule_quality_condv3_heldout.json`), which
corrupts all instances. See 14.6 - this axis does not do the work people assume it does.

`also_too` scored 0.74 on the fit half and **0.64 on the held-out half, so it is refuted**: selecting on
the fit half alone over-fits, which is exactly what the two-half criterion is for. Rejected by genuine
divergence: `superlative` 0.42, `ability_can` 0.43 (fit 0.54), `oblig_must` 0.63, `reflexive_self` 0.27,
`while_durative` 0.12, `both` 0.06, `as_as` 0.08. LLB restructures the clause instead of using a
never/both-style adverb, so those source cues license no single target cue.

### 14.3 Mined rules are cards, with provenance that says they are mined

`scripts/make_mined_cards.py` emits `data/rules/mbg_cards_mined.jsonl` (6 cards). They carry
`source.source_id = CORPUS_MINED_TECHGOV`, an excerpt that says "no book evidence: derived from corpus
agreement, not extracted", `rule_status = "variable"` (the schema has no `statistical`), and the
measured agreement in the statement. Their examples are corpus instances taken from the **fit half**
with the licence and pair id in the note, so the card self-test does not leak the held-out certification.
Merged set: `data/rules/mbg_cards_condv3.jsonl` = 87 book cards + 6 mined = 93.

Three-axis matrix on the held-out half (`artifacts/audit/rule_quality_condv3_heldout.json`):
**8 rules USABLE** - `LB_9789dfb15623` comparative, `LB_946a24dd25d6` possessive, and
`LB_MIN01..06`. Discrimination 96.7-100%. Still 1 vacuous (`LB_55471d5dc4b4`), 1 tautological
(`LB_27c64c1f7e4b`), and several weak-on-discrimination suffix rules.

End-to-end over all 8,972 CC0 pairs with only the certified rules (`--quality` gating):

| | 2 rules | 8 rules |
|---|---|---|
| pairs scored | 2,228 | 3,270 |
| pairs labelled | 1,585 | **2,555** |
| decided checks | 2,283 | 3,907 |
| professional translations receiving a negative grammar reward | 28.9% | **22.3%** (weighted 23.9%) |

Coverage up a third, false penalty rate down. On the label side the expansion was an unqualified win.

### 14.4 The RL readout went the other way

Same protocol as the previous smoke (gemma3:12b, 24 prompts, 3 rollouts, first rollout greedy, rest at
temperature 0.9), 2 certified rules vs 8:

| | 2 rules | 8 rules |
|---|---|---|
| nonzero_spread_rate | 29.2% | **16.7%** |
| mean spread | 0.583 | 0.333 |
| reward mean | 0.694 | 0.833 |
| reference mean | 0.750 | 0.833 |
| policy minus reference | -0.056 | **0.000** |

More rules made the GRPO advantage **rarer**, and the policy now scores exactly like the professional
reference. Before interpreting that as a regression, the confound: `p1_reward_smoke.py` selects prompts
as "the first pairs whose reference has a decided check", so changing the rule set also changes the
prompt set, and the two runs were not on the same pairs.

`scripts/p1_signal_by_rule.py` removes the confound by re-scoring the **stored hypotheses** offline
(zero model calls) under different rule subsets. It first reproduced the online number exactly
(29.2% on the old log with the 2-rule set), which validates the offline path:

| hypothesis set | 2 rules | 8 rules |
|---|---|---|
| old prompt set (selected by 2 rules) | 29.2% | 29.2% |
| new prompt set (selected by 8 rules) | 12.5% | 16.7% |

So on identical hypotheses the 6 mined rules changed the spread rate by at most +4.2pp (one group,
`cond_if`), and the apparent 29.2% to 16.7% drop was **mostly the prompt set**.

Per-rule signal on the new prompt set (policy violated rate vs the professional reference's, same rules):

| rule | policy n | policy viol | ref viol | gap | groups where it creates spread |
|---|---|---|---|---|---|
| `LB_946a24dd25d6` possessive | 36 | 11.1% | 16.7% | **-5.6%** | 3/24 |
| `LB_MIN02_cond_if` | 3 | 66.7% | 0.0% | +66.7% | 1/24 |
| `LB_MIN04_negation_not` | 12 | 0.0% | 0.0% | 0 | 0/24 |
| `LB_MIN01_comp_that` | 12 | 0.0% | 0.0% | 0 | 0/24 |
| `LB_MIN05_than` | 9 | 0.0% | 0.0% | 0 | 0/24 |
| `LB_9789dfb15623` comparative | 9 | 0.0% | 0.0% | 0 | 0/24 |

This is the whole story in one table. A high-support certified rule can be **saturated**: `negation_not`
fires on 12 rollouts and the 12B satisfies it every time, exactly like the professionals, so it adds
decided checks and zero advantage. The only rule with a positive gap is `cond_if`, on n=3 checks. And
the possessive rule's gap is **negative** - it penalises professional translations (16.7%) more often
than the model (11.1%) - which is the same noisy-negative fact from section 11, now visible inside the
reward.

### 14.5 What the P1 plan now has to say

The claim "certified-rule count is the binding constraint on signal density" is **falsified in its strong
form**: going 2 to 8 certified rules did not raise advantage coverage. The measured levers are:

1. **Rule difficulty relative to the policy.** Select/derive rules where the policy violates and the
   professional reference satisfies (positive gap). Saturated function-word cues are useful for labels
   and for the eval, useless for GRPO advantage.
2. **Prompt sampling.** Advantage is a within-group property; which pairs are sampled dominates the
   measured rate. `p1_reward_smoke.py` now takes `--prompts-per-rule N` to stratify selection so every
   certified rule gets its own groups instead of whatever the first decidable pairs happen to contain.
3. **Statistical power.** 7/24 vs 4/24 is not a difference. The smoke now emits a Wilson interval
   (`nonzero_spread_rate_ci95`); at n=24 it is about +/-18pp, larger than every effect reported above.
   A stratified run (8 rules x 6 prompts) is the first experiment in this line with a defensible n.

Operational fact found while polling that run: on `/raid` a log file created by a background process is
not visible to a new exec for roughly 30-60s. Polling with `ls`/`grep` on the log looks like a failed
launch; `ps` shows the process immediately. Do not relaunch on the basis of a missing log - that is how
a job gets run twice.

### 14.6 The discrimination axis does no work on cue-type rules

`artifacts/audit/screen_conditionals_{fit,heldout}.json` report `discrimination = 1.00` for **all 22**
candidates, including the ones the corpus refutes outright: `both` 0.06 agreement, `as_as` 0.08,
`while_durative` 0.12. A rule with essentially zero agreement and perfect discrimination is not a paradox:
discrimination asks whether the check flips when the **target cue** is corrupted, and for a
`source_conditional` whose check is "target contains one of these cue tokens", corrupting that token flips
the check by construction.

What discrimination was built for is suffix/surface shape rules (`-en` plural at 5.3% = cannot bite). For a
cue rule it degenerates: a single-token cue list is self-certifying, and the only reason `negation_not` and
`than` read 96.7% instead of 100% in the matrix is that their cue lists contain synonyms, so corrupting one
leaves another valid.

Consequence for the measurement contract, stated plainly: **for cue-type `source_conditional` rules the
three axes collapse to two effective ones** - agreement against professional translations, and
non-tautology. The support floors (`n >= 30` decided checks, `>= 20` perturbations) and the two-half
protocol are therefore carrying the entire burden of proof for the 6 mined rules, and a future hardening
step is a discrimination probe that breaks the *source* condition instead of the target cue (i.e. test
whether removing `if` from the English side makes the constraint abstain - an applicability-sensitivity
axis, not a target-flip axis).

---

## 15. Mining rules from the policy's own errors: three candidate families, zero reward-ready rules (2026-11-27)

§14.5 concluded that rule *coverage* is not the binding constraint on GRPO signal and named the next
lever: mine constraints from the difference between stored policy rollouts and professional references.
This section reports executing that lever. It produced one new tool (`scripts/mine_policy_gaps.py`),
one new metric (gradient alignment), one new gate (G31), and a negative result on every candidate
family tried. The negative result is the finding.

### 15.1 Unbiased prompt sampling: the first number was an artifact, the corrected one is 6.2%

To mine gaps I first needed rollouts over prompts *not* selected to make a rule fire. Added
`--breadth N` to `scripts/p1_reward_smoke.py` (card-independent stride over the whole pool). 140 prompts
x **1** greedy rollout -> `artifacts/p1/rollouts_gemma3_12b_breadth.jsonl`, and it printed

    nonzero_spread_rate = 0.0

**That 0.0 was arithmetic, not data.** A GRPO group with one rollout has max(rewards) - min(rewards) = 0
by definition, so a corpus run (`--rollouts 1`, built to mine errors, not to measure signal) cannot
produce a coverage number at all. I quoted it in the commit message, README §0/§8.2 and §15.8 before
checking. The tooling now refuses to produce it again: `p1_reward_smoke.py` writes
`"nonzero_spread_rate": null` plus a `spread_undefined` string when `--rollouts < 2`, and
`p1_signal_by_rule.py` hard-stops on a log with one hypothesis per group
(`tests/test_p0_gates.py::test_spread_is_reported_as_undefined_not_zero_below_two_rollouts`,
`::test_signal_script_refuses_a_one_rollout_log`).

Re-measured properly: 80 stride-sampled prompts x 3 rollouts, same 8 certified rules
(`artifacts/p1/reward_smoke_gemma3_12b_breadth3.json`, `artifacts/p1/signal_condv3_breadth3.json`):

| | stratified (42 groups x 3) | unbiased (80 groups x 3) |
|---|---|---|
| groups with nonzero advantage | 5/42 = 11.9% [5.2, 25.0] | **5/80 = 6.2% [2.7, 13.8]** |
| rollouts reaching >=1 verdict | 126/126 = 100% (by construction: prompts were chosen where rules decide) | **75/240 = 31.2%** |
| prompts where no rule fires at all | 0 | **55/80 = 68.8%** |
| pairs tied on reward | 89/120 | 155/240 |
| reference penalized | 14.3% | 11.3% |

Two conclusions replace the retracted one. (a) Stratification inflates coverage (11.9% vs 6.2%) but the
intervals overlap, so prompt selection is a bias of maybe ~6pp, not the whole story. (b) **Before
saturation there is applicability**: on card-independent prompts the rule set simply does not apply to
two thirds of sentences, which is a different failure than "the rules are saturated", and it says the
reward term is a *narrow* term no matter how it is weighted.

### 15.2 Mining tool design, and the bug that motivated it

First version mined (cue -> form) pairs out of the rollout corpus itself. Two bugs, both caught by
looking at the numbers rather than the exit code:

- hypothesis token sets were stored as `{hyp_text: token_set}`, so `form in ht` tested dict *keys* and
  every policy realisation rate printed 0.00. The guard now in the script
  (`every policy realisation rate is 0.0: the hypothesis token sets are broken, not the policy`) turns
  that class of bug into a hard stop instead of a plausible-looking table.
- corpus-level statistics (n = 6-17 pairs per cue) cannot estimate obligatoriness. Mining was restructured
  into two stages with different estimators: **stage A on the pool** (fit half only, index < `--fit-boundary`,
  so the existing two-half certification still measures unseen data) requiring pool support >= 30,
  professional agreement >= 0.5 and cue specificity `lift = p(form|cue)/p(form|cue absent) >= 2`;
  **stage B on the rollout corpus**, used only to rank by the policy-vs-reference gap.

The lift axis is not decoration: an earlier corpus-only run promoted `has -> den` with a 0.50 gap, but
`den` is a dative article professionals write roughly half the time regardless of the cue (lift ~1).
Same lesson as the 0.39% false-penalty Goodhart correction in section 12: a check that fires regardless
of the condition is not a check.

### 15.3 Family 1 - single-token cue, positive form: 0 certified

155 stage-A candidates -> 4 with policy gap >= 0.10 -> screened on both halves
(`artifacts/audit/screen_policygap_{fit,heldout}.json`):

| candidate | fit n | fit agree | heldout n | heldout agree | verdict |
|---|---|---|---|---|---|
| `after -> no` | 187 | 0.52 | 128 | 0.51 | refuted (agreement) |
| `language -> fir` | 71 | 0.52 | 11 | 0.45 | no-support / refuted |
| `if -> wann` | 281 | 0.60 | 115 | 0.63 | refuted (agreement) |
| `years -> joer` | 168 | **0.68** | 78 | 0.64 | fit USABLE, **refuted held out** |

The gap table itself is the diagnosis: for the high-obligatoriness cues (`an, fir, et, net, och, méi,
wéi, ouni, wann`) the policy realisation rate already equals the professional rate. Cue-level
obligatoriness is **saturated** for this 12B, which is why 155 pool-quality candidates collapse to 4
teachable ones and then to 0 certified.

### 15.4 Family 2 - ordered pairs: structurally impossible under the agreement floor

`--ordered` mines patterns `t1 .* t2` (order-type constraints, where the policy genuinely differs from
professionals). Result: **0 candidates** at support >= 60, agreement >= 0.45, lift >= 2.5. The reason is
arithmetic, not tuning: a multi-element constraint is satisfied by professionals strictly less often than
each element alone, so `P(t1 and t2 in order) ~ 0.3` while the certification floor is 0.65. Raising
agreement to 0.65 requires both elements individually near-obligatory - which is family 1 again.

Two ways out, both unresolved and both honest to name:
- *conditional applicability* ("if the cue fires **and** both tokens appear, they must be ordered"):
  lifts agreement by construction, but applicability defined on the hypothesis is gameable - the policy
  can dodge the check by dropping a token. Any such rule needs an abstention penalty in the reward.
- *morphology/POS* (P3): order constraints in Luxembourgish are about finite-verb position and verb
  clusters, which cannot be expressed as token-order regexes over surface forms at all.

### 15.5 Family 3 - exclusions (professionals avoid it, policy uses it): mechanically works, semantically empty

`--negative` mines `negate: true` candidates with professional violation <= 5% under the cue and policy
violation >= 20%: 1,287 candidates, 739 with gap >= 0.10. Mechanically these are the ideal RL rules -
they fire on the policy and not on the reference, so they cannot be saturated or anti-professional.
Inspecting the shipped top-24 kills them as *grammar*:

    during -> während   so -> just      minister -> iwwer   every -> vum
    would -> wär        with -> vill    life -> iwwer       been -> all

These are near-synonyms and frequency variants professionals happen not to prefer. Penalising them is
reference imitation - exactly what a chrF/BLEU term already does - wearing a grammar label. Decision
recorded: **do not ship exclusion candidates mined this way**. They stay in
`data/rules/policy_gap_candidates.json` as evidence, not in a card set.

### 15.6 Excluding anti-professional rules lowers spread: spread was never the objective

Offline re-scoring of the identical 126 stratified hypotheses (`scripts/p1_signal_by_rule.py`, zero model
calls), 8 rules vs the 5 with non-negative policy-vs-reference gap:

| rule set | groups | nonzero spread |
|---|---|---|
| 8 certified rules | 42 | 5/42 = 11.9% [5.2, 25.0] |
| 5 rules (negative-gap rules dropped) | 42 | 3/42 = 7.1% [2.5, 19.0] |

Dropping the rules that penalise professionals harder than the policy *reduces* advantage coverage.
Spread counts any within-group reward difference, including differences that point the wrong way. So
"exclude anti-professional rules" is a correctness lever, not a signal-density lever.

### 15.7 Gradient alignment: the missing measurement, and it reads badly

New metric in `scripts/p1_signal_by_rule.py`: for every within-group rollout pair, compare the sign of
the grammar-reward difference with the sign of the lexical-similarity-to-reference difference (token F1
over normalised text). Concordant = the reward ranks rollouts the way a professional reference would.

    42 groups x 3 rollouts, 8 certified rules
    concordant = 2   discordant = 8   -> 20.0%  [95% CI 5.7, 51.0]
    ties: reward-only 89, similarity-only 0, both 27

Per-rule (only pairs where that rule's verdict differs): `cond_if` 1 concordant / 1 discordant;
`comp_that` 0/2; `every_each` 0/2; `possessive` 0/2; `without` 1/1.

Read it carefully. n = 10 decisive pairs, so the interval is huge and the discordance is *not*
significant. What is significant is the shape: 89 of 120 pairs tie on reward (the rules are blind), and
in the decisive remainder the reward more often opposes than supports the professional ranking. Combined
with 15.3 (saturated cues) this says the P0 certified set is **not reward-ready**. It is a label and
evaluation asset; as a training term it would mostly either do nothing or push against professional usage.

New gate G31 encodes that: PASS requires concordance >= 0.5 with >= 10 decisive pairs. Current state
**FAIL**.

**Superseded in part by 15.9:** "more often opposes than supports" was reading a 2-vs-8 split as a
direction. On the unbiased 80-prompt set the same rules score 6-vs-3 (66.7%), the opposite sign, and
neither rejects the 0.5 null. The defensible statement from 15.7 is the blindness (89/120 and 155/240
ties), not the direction. Gate tally with the documented command (which must include `--policy-endpoint`, otherwise two
policy-dependent gates silently change state): **PASS=29 FAIL=3 WARN=10** (the three FAILs: G21, G24,
G31). Tests: 35 passed.

### 15.8 What this changes in the plan

1. The next mining criterion is **concordance**, not gap: screen candidates by whether their verdict
   differences rank rollouts like the reference does. It is free offline once rollouts are stored
   (`scripts/p1_signal_by_rule.py`), and it is the axis that predicts useful RL signal.
2. The grammar weight band (G29) stops being belt-and-braces and becomes load-bearing: with an MT term
   present, a rule set that is blind on 89/120 pairs is harmless; a rule set that is discordant on the
   rest is only survivable because `w_grammar < w_mt + w_tool + w_trace`.
3. Surface cue mining is exhausted across three families. Teachable surface signal for a competent
   generalist is nearly gone; what remains needs morphology (P3) or a weaker policy (SFT warmup makes
   the policy's errors grammatical rather than stylistic, which is the only regime where these rules
   could bite).
4. Artifacts this section needs: `artifacts/p1/rollouts_gemma3_12b_breadth.jsonl` +
   `corpus_gemma3_12b_breadth.json`, `artifacts/p1/policy_gap_mining.json`,
   `data/rules/policy_gap_candidates.json`, `artifacts/audit/screen_policygap_{fit,heldout}.json`,
   `artifacts/p1/signal_condv3_stratified.json` (now with `alignment` + per-rule alignment),
   `artifacts/p1/signal_condv3_strat_pos5.json`.


---

## 16. Concordance screening, and why the null is the placebo band (2026-11-27, same session)

### 16.1 My alignment claim did not survive a second prompt set

`p1_signal_by_rule.py` re-run on the unbiased breadth corpus (80 groups x 3 rollouts,
`artifacts/p1/signal_condv3_breadth3.json`):

    stratified (42 groups): concordant 2, discordant 8 -> 20.0% [5.7, 51.0], p vs 0.5 = 0.109
    unbiased   (80 groups): concordant 6, discordant 3 -> 66.7% [35.4, 87.9], p vs 0.5 = 0.508

Same eight rules, opposite point estimates, neither significant. So the sentence I wrote in 15.7 - "the
reward more often opposes than supports the professional ranking" - is not supported by this data, and it
is retracted here and in README 12.18. What survives:

- the rules are **blind**: 89/120 (stratified) and 155/240 (unbiased) pairs tie on reward;
- on unbiased prompts **68.8% of prompts get no verdict at all** from the 8 rules, and only 31.2% of
  rollouts are judged - the reward term is narrow before it is ever saturated;
- the negative-gap rules replicate across prompt sets (`negation_not` -10pp stratified, -40pp unbiased),
  so excluding them from the reward is still right; `cond_if`'s +44pp did NOT replicate (0.0pp unbiased,
  it fires on 3 rollouts there).

### 16.2 `scripts/screen_concordance.py`: screening candidates by alignment, with the right null

Applying the alignment axis to the 46 **candidates** (22 screened source-conditionals + 24 policy-gap
exclusions, union in `data/rules/screened_conditionals_all.json`) exposed a second problem: the natural
null, concordance = 0.5, is wrong for a LEXICAL proxy. Token F1 to the reference rewards sharing surface
tokens, so a constraint that merely requires (or forbids) any frequent target token can score concordant
without encoding grammar.

The tool therefore runs a **placebo**: same source cue, same constraint kind, target forms replaced by
unrelated target tokens drawn from the same cue-applicable slice (present in both references and rollouts,
so the placebo actually fires). Reported per candidate: `decisive_pairs`, `concordance`, exact binomial
p vs 0.5, Wilson and cluster-over-groups CIs, `placebo_pooled_concordance`, `placebo_gap`, and a Fisher
exact p for candidate vs placebo.

Measured placebo behaviour (12 placebos/candidate, cue-targeted corpus): pooled placebo concordance is
nowhere near a fixed 0.5 - it ranges **0.14 to 0.83 across candidates** (`while_durative` placebos 0.83,
`pg_during_wär` 0.14). Any concordance number quoted against 0.5 is therefore uninterpretable; the
comparator is each candidate's own placebo band.

### 16.3 Cue-targeted prompts buy the power that stratified prompts could not

On the stratified log (built for the 8 certified rules), each of the 46 candidates had **0-2 decisive
pairs**, so alignment could not rank them at all. Selecting prompts by the CANDIDATE cue
(`--cue-specs ... --prompts-per-cue 6 --rollouts 6`, `artifacts/p1/rollouts_gemma3_12b_cue6.jsonl`)
raises applicable groups from 0-5 to 3-11 and, with 6 rollouts (15 pairs/group), decisive pairs per
candidate reach **up to 20**. Pairs scale as k(k-1)/2: the same prompts with 6 rollouts give 5x the
pairs of 3 rollouts. The screen also reports `groups_needed_for_decisive_floor` so the budget question
is explicit instead of guessed.

Results on the partial cue6 corpus (72 groups, 410 hypotheses; the full log is being regenerated):

| candidate | decisive pairs | concordant/discordant | placebo conc | placebo pairs | Fisher p | agreement fit / held-out | verdict |
|---|---|---|---|---|---|---|---|
| `than` | 6 | 6 / 0 (1.00) | 0.22 | 146 | 0.000 | 0.70 / 0.85 | right direction, **5-6 pairs is under the 10-pair floor** |
| `pg_government_gouf` | 5 | 5 / 0 (1.00) | 0.35 | 90 | 0.007 | 0.95 / 1.00 | right direction, too few pairs |
| `pg_during_während` | 5 | 4 / 1 (0.80) | 0.21 | 83 | 0.012 | 1.00 / 1.00 | right direction, too few pairs |
| `ability_can` | 19 | 18 / 1 (0.95) | 0.62 | 93 | 0.006 | 0.63 / **0.43** | plenty of pairs, but not what professionals do |
| `comp_that` | 17 | 9 / 8 (0.53) | 0.56 | 195 | 0.804 | 0.75 / 0.75 | indistinguishable from its placebo |
| `only` | 16 | 8 / 8 (0.50) | 0.50 | 180 | 1.000 | 0.54 / 0.55 | indistinguishable from its placebo |
| `cond_if` | 12 | 0 / 12 (0.00) | 0.30 | 93 | 0.033 | 0.83 / 0.81 | significantly **anti**-aligned (the rule whose gap was +44pp) |
| `pg_with_vill` | 9 | 0 / 9 (0.00) | 0.49 | 177 | 0.004 | 0.96 / 0.95 | significantly anti-aligned |
| `both` | 5 | 5 / 0 (1.00) | 0.44 | 68 | 0.021 | **0.07** / 0.06 | beats placebo while being nonsense: why agreement stays a gate |

No candidate clears every axis yet (agreement fit and held-out >= 0.65, >= 10 decisive pairs,
concordance >= 0.5, placebo gap >= 0.1, placebo Fisher p <= 0.05) - but the reasons differ, and that is
the useful part:

1. **Power-limited, not refuted (at 5-6 pairs)**: `than`, `pg_government_gouf` and `pg_during_während`
   beat their placebo band (p = 0.000 / 0.007 / 0.012) with agreement 0.70-1.00, and failed only the
   10-decisive-pair floor. **That reading was wrong, and 16.4 shows it.**
2. **The axes disagree.** `ability_can` has 19 decisive pairs and concordance 0.95 (beats placebo
   p=0.006) yet describes professional text poorly (agreement 0.63 fit, 0.43 held out) - the
   false-satisfy/lexical-shadow mode, caught only because agreement stays a separate gate. `both`
   (agreement 0.07) also beats its placebo.
3. **Gap and alignment are different axes, and gap mis-ranks.** The most teachable-looking candidate by
   gap (`cond_if`, +44pp) is the clearest anti-aligned one (0/12, p=0.033 against its own placebo band),
   and `pg_with_vill` (agreement 0.96) is anti-aligned too (0/9, p=0.004).

### 16.4 What is solid after this section

- spread/coverage: stratified 11.9% [5.2-25.0] vs unbiased 6.2% [2.7-13.8]; both low, difference inside
  the noise, so prompt selection biases coverage by a few points and no more;
- applicability on unbiased prompts: 68.8% of prompts, no rule fires; 31.2% of rollouts judged;
- blindness: 89/120 and 155/240 within-group pairs tie on reward;
- alignment direction of the certified set: **not established** (20% vs 67% across prompt sets);
- alignment of candidates against their own placebo band: one candidate beats placebo significantly
  (`ability_can`) while failing agreement, and two candidates are significantly anti-aligned;
- negative-gap rules replicate across prompt sets and are excluded from the reward term (G30).

Tooling added with this section: `scripts/screen_concordance.py` (candidate alignment + placebo +
Fisher), `--cue-specs/--prompts-per-cue` in `scripts/p1_reward_smoke.py`, `--breadth`,
`--exclude-rules`, the spread-undefined guards, exact binomial and Fisher tests, cluster CIs over
groups. Tests: 39 passed (added: spread guard x2, binomial null, concordance direction for both
constraint kinds, plus the earlier power/reader tests).

---

## 16.4. The powered re-test retracts the shortlist: three of five signals reversed (2026-11-28)

The shortlist corpus (`data/rules/shortlist_candidates.json`, 5 cues x 16 prompts x 6 rollouts = 78 groups,
446 hypotheses) multiplied the decisive pairs 2-10x. The result is a clean negative:

| candidate | pairs (was) | conc (was) | placebo conc (was) | Fisher p (was) | now |
|---|---|---|---|---|---|
| `pg_during_während` | 5 -> **51** | 0.80 -> 0.61 | 0.21 -> 0.49 | 0.012 -> **0.139** | no longer beats its placebo |
| `pg_government_gouf` | 5 -> **10** | 1.00 -> 0.20 | 0.35 -> 0.48 | 0.007 -> 0.108 | **reversed**: now discordant |
| `cond_if` | 12 -> **26** | 0.00 -> 0.38 | 0.30 -> 0.60 | 0.033 -> 0.038 | the **placebo** is now the aligned one |
| `pg_with_vill` | 9 -> **17** | 0.00 -> 0.71 | 0.49 -> 0.45 | 0.004 -> 0.048 | flipped from anti- to aligned: the only survivor, borderline |
| `than` | 6 -> 9 | 1.00 -> 0.67 | 0.22 -> 0.40 | 0.000 -> 0.168 | still thin (needs ~160 groups) |

So the partial-corpus screen produced four significant-looking effects and the powered screen kept none of
them at the same sign and strength. Two consequences:

1. **Never quote concordance from fewer than ~30 decisive pairs.** At 5-12 pairs the 95% interval is
   [0.3, 1.0], and placebo bands sit in 0.2-0.6, so every apparent win is inside the noise of the
   comparison it is judged against.
2. **Decisive pairs are capped by verdict diversity, not by prompt count.** The screen now reports
   `diversity_rate` (share of applicable groups whose verdicts differ across rollouts) and
   `groups_needed_for_decisive_floor`: `decisive ~= applicable_groups x diversity_rate x k(k-1)/2`.
   `pg_during_während` has divR 0.56 (18 groups suffice); `than` has 0.06 (160 groups); the exclusion
   candidates in the cue6 corpus have divR = 0.00 and produced **zero** decisive pairs at 161 groups.
   That is the real cost model for this axis: a rule that almost never distinguishes two rollouts cannot
   be alignment-tested at any reasonable budget.

On the full cue6 corpus (161 groups, 5.78 rollouts/group) exactly one candidate clears all axes:
`LB_MIN04_negation_not` - which is the rule with the **most negative** policy-vs-reference gap (-10pp
stratified, -40pp unbiased). The gap axis and the alignment axis disagree even about a certified rule,
which is the strongest form of the 16.3 point: single-axis screening is not a selection procedure.

---

## 16.5. Coverage by prompt targeting (positive), and the state of the Lean line (2026-11-28)

**Coverage is a curriculum variable.** The same eight rules give advantage coverage 6.2% on
card-independent prompts, 11.9% on stratified-per-rule prompts, and **18.0% [12.8-24.7]** when prompts are
selected so that a candidate cue is present (cue6: 161 prompts x 6 rollouts; shortlist set 17.9%
[11.0-27.9]). Nothing about the rules changed. This is a legitimate P4 lever - choose prompts the verifier
can judge - as long as the population number (6.2%) is reported next to the curriculum number, because the
latter is conditioning on applicability.

**The Lean line (branch `p6-lean-verified-grammar`, worktree `GramMetaRL_p6`) was re-checked against the
current card set and cannot ingest it.** Measured: `scripts/lean_pilot.py --cards
data/rules/mbg_cards_condv3.jsonl` dies with a pydantic `literal_error` on
`output_constraints.0.kind = 'source_conditional'`: the branch schema predates that kind. Its own numbers
(`artifacts/lean/summary.txt`, on the 87-card recompiled set) stand as a measurement:

- 87 cards / 97 constraints / alphabet 94: `ok` 63, `out_of_fragment` 29 (27 non-regex kinds, 2 use `(?!`),
  `dead` 4, `universal` 1;
- 59 cards carry a formalizable obligation; **9 cards are provably unsatisfiable** (`positives /\ not(exclusions) = empty`),
  which is an unavoidable penalty for every rollout that retrieves them;
- 596 pairwise card conflicts among 1,711 pairs tested;
- 12 automata claims emitted, **12/12 accepted by the Lean 4.15.0 kernel**, with minimal witnesses
  (`'s'` at depth 0, `'en'` at depth 1) - and getting there the kernel exposed 7 encoding bugs in the
  compiler, including one that made 24/59 look unsatisfiable when only 9 were.

Why this matters for the current bottleneck: the axes that sampling measures noisily are **decidable** in
that layer. `dead`/`universal` is exactly the vacuity that shows up as discrimination 5.3%; provable
emptiness of the region where two verdicts differ predicts `diversity_rate = 0` - the property that made
the exclusion candidates untestable at 161 groups - **without any GPU corpus**. Reconnecting the two lines
is a small, well-defined job: add `source_conditional` to the branch schema and lower it into the automata
layer (the obligation is `not(source_pattern) \/ target_form`, a regular language), then re-run
certificates on the 93-card condv3 set and gate on `dead`/`universal`/unsatisfiable there.

---

## 16.6. The SFT warmup was run, and the policy stack became part of the measurement (2026-11-28)

The plan said SFT warmup is empirically required (gibberish policies score -1.0 on every rollout, so the
spread is zero by construction). It is now executed rather than proposed:

- base **gemma-3-12b-it** (open weights, HF snapshot `96b6f1e…`), LoRA **r=16 alpha=32, all-linear,
  74.2M trainable parameters**, on `data/processed/gated_condv3/train.jsonl`: 2,183 rows, **2,163 trainable
  under max_len 192** (median sequence 67, p99 192), 2 epochs, **270 steps**, lr 1e-4 cosine, batch 2 x
  grad-accum 8, seed 0, rows_hash `6850cf52cad2`;
- loss **4.54 -> 1.21**, **valid NLL 1.25**;
- capability floor checked, not assumed: **7 of 8** held-out sample generations contain a common
  Luxembourgish function word (G33). Examples: ref `eisem Noper seng Kanner si richteg Schwäin!` ->
  gen `d'Kanner vun eisem Noper si e richtegen Hielemécher!` - Luxembourgish, wrong lexeme. That is
  exactly the error type cue rules are blind to, and it is what the warmup is *for*: it moves the policy
  from "stylistically different from the reference" to "grammatically checkable".

Two engineering consequences that are now code, not intentions:

1. **The policy stack is recorded.** `p1_reward_smoke.py` writes `policy_stack`
   (local-in-process vs HTTP endpoint, adapter path, quantisation, device). An SFT adapter measured
   through a different serving stack is a different policy, so `--policy-local-model`,
   `--policy-adapter`, `--policy-device` and `--policy-quantize` exist and are stamped.
2. **`import grammetarl` must not need a PDF library.** The package eagerly imported `pipeline` ->
   `pdf_ingest` -> `fitz`, so a training/RL venv (gm-sft, and any verl venv) could not import the verifier
   without PyMuPDF. `load_cards` moved to `grammetarl/cards.py`, the PDF entrypoint is resolved lazily, and
   a test blocks `fitz` in `sys.modules` to keep it that way.

The un-warmed base was re-measured **in-process at 4-bit** on the same 80 prompts:
`artifacts/p1/reward_smoke_localbase_breadth80.json` -> spread **5.0% [2.0-12.2]**, verifier coverage
**31.2%**, no-rule-fires 68.8%. Compare the Ollama GGUF numbers: 6.2% [2.7-13.8] and 31.2%.

## 16.7. Same prompts, two serving stacks: applicability replicates exactly, per-rule gaps do not (2026-11-28)

`scripts/stack_replication.py` compares two `p1_signal_by_rule.py` artifacts only if their
`prompt_fingerprint` matches (sha1 over the sorted (source, reference) pairs; both are
`sha1:3525f3bfedb9b103:80` here). Measured on 80 identical prompts x 3 rollouts, Ollama GGUF gemma3:12b vs
HF gemma-3-12b-it 4-bit in-process (`artifacts/p1/stack_replication_breadth80.json`):

| quantity | ollama-GGUF | local-4bit | verdict |
|---|---|---|---|
| rollouts reaching >=1 verdict | 31.2% | 31.2% | identical |
| per-rule decided counts | 54/15/9/6/3/3/3 | 54/15/9/6/3/3/3 | identical |
| advantage spread | 6.2% [2.7-13.8] | 5.0% [2.0-12.2] | same interval |
| gradient alignment | 6/3 (66.7%) | 5/3 (62.5%) | both consistent with 0.5 |
| pairs tied on reward | 155/240 | 178/240 | blindness reproduces |

The per-rule gaps, however, do not replicate (gap sign agreement **5/7**, max |delta| **0.333**), and the
failure is **asymmetric**:

| rule | gap (ollama) | gap (local-4bit) | replicates? |
|---|---|---|---|
| `LB_MIN04_negation_not` | **-0.400** | **-0.400** | yes (anti-professional) |
| `LB_9789dfb15623` comparative | -0.167 | -0.333 | yes (same sign, bigger) |
| `LB_946a24dd25d6` possessive | +0.093 | 0.000 | **no** |
| `LB_MIN03_every_each` | +0.333 | 0.000 | **no** |
| `comp_that`, `cond_if`, `than` | 0.000 | 0.000 | yes (both silent) |

**0 of 2 positive gaps replicated; 2 of 2 negative gaps did.** The reading is structural: a negative gap is
mostly a property of the rule measured against the *professional references* (the references violate while
the policy complies), which barely depends on which model instance generated the rollouts. A positive gap
comes from a handful of instance-specific deviations at n=3-54 decided rollouts, so it is the least stable
quantity in the whole pipeline. Gate **G34** records this and refuses to let a rule be selected for
training by a single-instance positive gap; the prompt fingerprint makes the comparison itself auditable.

---

## 16.8. The SFT warmup was re-scored: imitation **removed** the deviations the rules could catch (2026-11-28)

The warmed adapter was measured through the **same** in-process 4-bit stack as the un-warmed base, on the
**same 80 prompts** (fingerprint `sha1:3525f3bfedb9b103:80` in both artifacts):

| quantity | base 4-bit | + LoRA warmup | reading |
|---|---|---|---|
| advantage coverage (nonzero within-group spread) | **5.0%** [2.0–12.2] | **2.5%** [0.7–8.7] | CIs overlap, direction is worse |
| verifier coverage (rollouts with ≥1 verdict) | 31.2% | 31.2% | applicability depends on the source, not the policy |
| prompts where no rule fires | 68.75% | 68.75% | same |
| policy-minus-reference (weighted grammar reward) | +0.076 | **+0.089** | the warmup did move it toward professional usage |
| distinct hypotheses / group | 2.90 | 2.85 | sampling diversity unchanged |

The mechanism is visible in the new first-class metric in `p1_signal_by_rule.py`: of the within-group pairs
the verifier *could* judge, how many receive an **identical (rule_id, verdict) vector**?

| prompt regime | pairs | no verdict either side | identical | differing | identical rate |
|---|---|---|---|---|---|
| unbiased 80 prompts, Ollama GGUF base | 240 | 165 (69%) | 65 | 10 | 86.7% |
| unbiased 80 prompts, local 4-bit base | 240 | 165 | 67 | 8 | **89.3%** |
| unbiased 80 prompts, local 4-bit **+ warmup** | 240 | 165 | 71 | **4** | **94.7%** |
| stratified per-rule prompts | 126 | 0 | 116 | 10 | 92.1% |

Two conclusions, both uncomfortable:

1. **The reward's blindness is a property of the rule set, not of the policy.** Roughly nine of every ten
   judgeable pairs of *different* hypotheses already receive the same verdict; the remaining one in ten is
   where all the advantage lives, and it is 4–10 pairs per 80–126. No weighting fixes that.
2. **SFT warmup as implemented reduces signal density.** Training on the gated professional labels makes the
   policy closer to the reference (policy-minus-reference +0.076 → +0.089), which *removes* the deviations
   the cue rules were able to see: identical-verdict rate 89.3% → 94.7%, coverage 5.0% → 2.5%. The earlier
   hypothesis ("warm the policy so its errors become grammatical rather than stylistic") is **not supported
   at this scale**: imitation on 2,183 professional pairs moved the policy *inside* the rules' blind spot.

What this does to the plan: SFT remains the right thing for **capability** (and the gibberish-policy finding
still stands - a policy must speak Luxembourgish at all), but it is not a lever for **reward signal**. If RL
is to run on cue rules at all, it must start from a policy that actually deviates (fewer/no professional
SFT steps, or a deliberately weaker base), or the rules must see structure that imitation does not change
(P3 morphology/word order), or the signal must come from a source that is not the surface cue at all.

---

## 17. Missed applicability: the axis the certification protocol cannot see for cue rules (2026-11-28)

Certification has three axes: agreement (measured only on pairs where the rule already fires),
discrimination (vacuous for cue rules: corrupting a one-token cue flips the check by construction), and
non-tautology. **None of them measures how often a cue rule is blind.** `scripts/cue_recall_probe.py`
measures that model-free on the CC0 pool: for each constraint, decompose the 8,972 pairs into four cells -
source cue present & reference realizes a target form (`cue_and_form`), cue present without form,
**form present without cue**, neither. The third cell is a phenomenon instance (evidenced by the professional
reference) that the rule cannot see.

Because a card may hold one constraint per possessor (`LB_946a24dd25d6` has my/his/her/its, our, their), the
rule-level number must use the **union** of the card's cues and forms: the 'their' constraint alone looks
**0.80 blind** while the card is **0.23 blind**. That distinction is pinned by a test, because the
per-constraint view would have made the best-certified rule look like the worst.

| rule | scope | cue+form | cue-only | **form-only (blind)** | missed-applicability (upper bound) | cue-side precision proxy |
|---|---|---|---|---|---|---|
| `LB_946a24dd25d6` possessive | rule union (3 constraints) | 1,436 | 537 | **435** | **0.23** | 0.73 |
| `LB_MIN06_without` | constraint | 65 | 29 | 22 | 0.25 | 0.69 |
| `LB_MIN05_than` (comparative evidence frame) | constraint | 74 | 98 | 46 | 0.38 | **0.43** |
| `LB_MIN02_cond_if` | constraint | 231 | 50 | 260 | 0.53 | 0.82 |
| `LB_9789dfb15623` comparative (book) | constraint | 235 | 75 | 394 | 0.63 | 0.76 |
| `LB_MIN03_every_each` (frame) | constraint | 117 | 53 | 197 | 0.63 | 0.69 |
| `LB_MIN04_negation_not` | constraint | 534 | 47 | **932** | 0.64 | 0.92 |
| `LB_MIN01_comp_that` | constraint | 244 | 82 | 597 | 0.71 | 0.75 |

Three findings:

1. **Most of the low coverage is applicability recall, not policy competence.** The best rule (possessive)
   misses 23% of evidenced instances; `comp_that` misses 71%. Earlier (16.6) 68.8% of card-independent
   prompts produced no verdict at all - this table says why part of that silence is structural: English
   realizes the phenomenon without the cue word (negation via `no/without/unless/keen`, comparatives via
   synthetic `-er`, conditionals via inversion or `in case`).
2. **These are upper bounds, and the bound is loose where the target form is homophonous.** Bare-form
   matching counted `wéi wäit gräift d'KI` ('**how** far does AI reach') as a missed comparative, which made
   `than` look 0.85 blind. With a comparative evidence frame (`méi … wéi` within one clause) it is 0.38, and
   `every_each` 0.66 -> 0.63. The frames are supplied in `data/rules/cue_recall_evidence.json`, they tighten
   only the **evidence** side, and the probe prints the blind samples so the residual can be audited by hand.
3. **The same probe measures the other side of a false penalty.** With the comparative frame as evidence,
   the cue-side precision proxy for `than` is **0.43**: when English does contain 'than', the professional
   reference uses the analytic `méi … wéi` frame only 43% of the time (synthetic comparatives, `besser`,
   or the frame split across a clause). A rule that penalizes the other 57% is manufacturing false
   penalties, which is the mechanism behind its 22-30% false-penalty rate - now visible *before* any RL.

Gate **G35** reports these numbers so the recall axis travels with the certification verdicts. The fix is not
more cue words: it is applicability keyed to POS/morphology and multiple realizations (the P3 argument),
and the honest target metric is this table's blind cell, not the beat-naive-style share.

---

## 18. P3-lite executed: structural constraints measured, one certified, and its apparent payoff was an artifact (2026-11-29)

The recall table in §17 (gate G35) said the cue rules are blind on 23-71% of their own phenomena, so the
remaining teachable signal was hypothesised to be **structural** (verb position, negation placement,
inflection) - invisible to token regexes. This section reports the probe, the cards it produced, and the
retraction of the first number it seemed to give.

### 18.1 The instrument

`grammetarl/poslite.py`: lexicon + morphology POS-lite tagger, no dependency, no network, **self-declared
uncertainty** (content words become `U`; a constraint may not depend on `U`). Two properties were forced by
measurement, not taste:

* **proclitic splitting** - the normaliser keeps `d'ki` as one token, which silently shifts every position a
  word-order rule measures, so poslite splits `d'/l'/an'/...` internally (the validator's normalisation is
  untouched);
* **clause spans** - punctuation-based. Without them a verb in clause two was measured against the subject of
  clause one, which made the verb-second probe uninterpretable (agreement 0.416 with no diagnosis).

Tag mass on 48,436 professional pairs: `U` 47.9%, DET 10%, INF 7.5%, ADP 7.5%, FINITE 5.1%, CONJ_COORD 5%,
PRON/ADJ/CONJ_SUB ~2.6%, POSS 1.3%, NEG 1.2%. Casefolding removes the single best Luxembourgish noun cue
(capitalisation), which is why `U` is that large and why noun-dependent constraints are out of reach here.

### 18.2 Six structural hypotheses, two halves, two perturbation geometries

`scripts/p3_lite_probe.py`, 48,436 pairs split 24,000/24,436 (fit/held), agreement = fraction of applicable
professional translations satisfying the constraint; discrimination measured with **both** operators:

| hypothesis | fit agr (n) | held agr (n) | adjacent-swap disc | **movement** disc [95% CI] (trials) | verdict |
|---|---|---|---|---|---|
| S1 verb-second within 2 tokens (no subordinator) | 0.528 (17,334) | 0.491 (18,141) | 0.024 | 0.190 [0.14-0.25] (211) | **fails agreement** |
| S2 subordinate clause verb near end | 0.805 (1,656) | 0.807 (1,898) | 0.007 | 0.172 [0.13-0.22] (326) | fails discrimination |
| S3 negation after the clause's finite verb | 0.672 (1,584) | 0.663 (1,503) | 0.032 | 0.496 [0.45-0.54] (468) | just under both bars |
| S4 a declarative clause does not open with its finite verb | 0.911 (19,028) | 0.903 (20,089) | 0.031 | **0.537 [0.47-0.60]** (240) | **certified** |
| S6 English superlative realised analytically | 0.247 (186) | 0.244 (250) | - | 0.000 (61) | fails |
| S7 English negation surfaced as a target NEG | 0.797 (2,345) | 0.792 (2,286) | 0.000 | 0.000 (293) | order-blind by construction |

Two methodological results, both expensive to learn by reading:

1. **Perturbation geometry is part of the measurement.** Adjacent transposition - the operator the cue-rule
   discrimination probe uses - gives 0.007-0.045 for order constraints: swapping two content tokens leaves the
   verb where it was, so it cannot break an order rule. Relocating the verb/negation (movement) gives
   0.13-0.54. A strict zero-gate on the wrong operator would have failed every structural rule.
2. **S1's failure is a segmentation limit, not a refutation of V2.** Luxembourgish V2 counts *constituents*,
   and my spans count tokens: "Creative professions, such as X, or Y, are increasingly supported" puts the
   finite verb at token 4 of its punctuation-delimited span and satisfies V2. Verb-second is not
   token-decidable; it needs phrase structure. Reported as a requirement, not hidden behind the 0.53.

### 18.3 Two cards, and the verifier re-measures them

`scripts/make_poslite_cards.py` ships them as kind **`pos_conditional`** (regex over `word/TAG ...`), merged
into `data/rules/mbg_cards_condv4.jsonl` (95 cards). Every card is re-measured **through the production
verifier** before shipping, because that is what catches encoding defects that the probe cannot see:

| card | governed (source condition holds) | agreement via verifier | instrument blind | probe agreement | movement disc | admission |
|---|---|---|---|---|---|---|
| `LB_POS_v1_forbidden` | 11,981 | **0.993** | 4,318 (36%) | 0.911 / 0.903 | 0.537 [0.47-0.60] | **usable** (provisional: CI straddles 0.5) |
| `LB_POS_negation_after_finite` | 866 | 0.700 | 260 | 0.672 / 0.663 | 0.496 [0.45-0.54] | **not usable** |

Two encoding bugs found only by re-measuring: anchoring the required order right after the clause break sent
the negation card's agreement to **0.008**; and without a `requires_tags: ["FINITE"]` precondition the same
card penalised pairs where POS-lite had never seen a finite verb, giving **0.571**. With instrument-blindness
abstention it is 0.700. So the validator now abstains when its own instrument cannot see the construction,
and the blind count is reported per rule (36% for the V1 rule) rather than absorbed into the agreement number.

### 18.4 The 21.2% advantage coverage was manufactured, and the one-sided-evidence rule retracted it

Admitting the certified structural card and re-scoring the same stored rollouts looked like the breakthrough
the plan has been waiting for:

| card set | policy | advantage coverage | verifier coverage | identical-verdict rate |
|---|---|---|---|---|
| condv3 (8 cue rules) | base 4-bit | 5.0% | 31.2% | 89.3% |
| condv3 | + LoRA warmup | 2.5% | 31.2% | 94.7% |
| **condv4** (+ `LB_POS_v1_forbidden`) | base 4-bit | **21.2%** | **76.2%** | 81.5% |
| **condv4** | + LoRA warmup | **22.5%** | 75.0% | 79.5% |

It is not. The card's own row says **policy_violated_rate = 0.000 and reference_violated_rate = 0.000** over
166 decided policy hypotheses and 156 references: it penalises nobody. Every unit of that "signal" was the
difference between *certified* ("satisfied") and *not looked at* ("unknown"): whichever rollout happened to
contain an auxiliary the tagger knows got a reward term, and whichever did not got none. That is tagger recall
dressed as grammar.

Fix: a positional prohibition is **one-sided evidence** - absence of the forbidden order proves nothing - so
the validator marks that branch vacuous and the verdict stays `unknown`. Re-running the identical comparison:

| card set | policy | advantage coverage | verifier coverage | identical-verdict rate |
|---|---|---|---|---|
| condv3 | base / warmup | 5.0% / 2.5% | 31.2% / 31.2% | 89.3% / 94.7% |
| condv4 | base / warmup | **5.0% / 2.5%** | **31.2% / 31.2%** | **89.3% / 94.7%** |

Byte-identical. Gate **G36b** now executes that semantics as a probe in every gate run, and G36 reports the
certified structural rule next to its **punitive** rate (0 violations in 166 hypotheses), because certification
and punishability are different measurements.

### 18.5 What survives, and what the next step is

* Structural rules **can** be certified: agreement on both halves, verifier re-measurement, movement
  discrimination with a CI, support floors met. The V1 prohibition is the first rule with real applicability
  (11,981 governed pairs vs a few hundred for the cue rules).
* On this corpus it cannot **punish**: neither the policy nor the professionals break it. A rule that nobody
  violates is a good verifier and a zero-signal reward. The cue rules had the opposite profile (they punish,
  but the policy already satisfies them).
* Concordance on the unbiased 80-prompt set is **0.625 [0.306-0.863]** (base) and **0.75 [0.301-0.954]**
  (warmup) with only 16 and 8 decisive pairs - above 0.5 for once, but the null is not rejected, so G31 stays
  FAIL and the direction remains formally unestablished.
* Next instrument work, in the order the measurements demand: (1) **FINITE recall** - 36% of in-play pairs are
  instrument-blind because POS-lite knows only auxiliaries/modals; a corpus-induced verb-form lexicon is the
  cheapest fix and it is measurable (blind rate is now a first-class number); (2) **constituent-level spans**,
  the only way verb-second becomes decidable at all; (3) only after those, ask again whether any structural
  rule violates a non-trivial fraction of policy hypotheses - if none does, the reward needs an error model,
  not a better grammar.

---

## 19. The instrument gets better, and the decisive question gets answered: the structural cards BITE (2026-11-29)

### 19.1 Buying FINITE recall without breaking agreement

The closed FINITE list (auxiliaries + modals) leaves 34% of the pairs the structural rules govern
instrument-blind. Verbs are recoverable from **frames**, and the frames have very different precision:

```
VERB | net        high precision  (sentential negation follows the finite verb)
pronoun | VERB    loose           (an adverb or preposition also sits after a subject)
DET/POSS/ADP/NUM | X   the DISQUALIFIER (a nominal frame means the token is not a verb)
```

`scripts/poslite_lexicon_ab.py` induces on the **fit half only** and reports five variants on the
**held-out** half (12,000 pairs), scored by the effect on the four rules rather than by lexicon size:

| variant | types | targets with FINITE | S1 verb-second | S2 verb-final | S3 negation order | S4 no-V1 |
|---|---|---|---|---|---|---|
| A closed only | 0 | 0.670 | 0.486 | 0.788 | 0.697 | 0.905 |
| B loose (`neg>=2 or pron>=8`) | 101 | **0.790** | 0.524 | 0.739 | **0.736** | **0.870** |
| C strict (`neg>=3 and det<=neg`) | 10 | 0.684 | 0.489 | 0.790 | 0.701 | 0.902 |
| **D neg-backed (`neg>=2 and det<=2·neg`)** | **32** | 0.703 | 0.487 | **0.796** | 0.699 | **0.903** |
| E neg-or-strong-pron | 28 | 0.702 | 0.493 | 0.786 | 0.701 | 0.902 |

The loose variant buys +12 pp coverage and pays 3.5 pp on the V1 rule and 5 pp on verb-final: junk
entries (`deen`, `leit`, `dëst`, `domat`, `autoen`, `direkt`, `iwwert`) land in clause-initial position
and become forbidden verbs. **There is a cliff, and it is at the rule level, not the lexicon level.**
Variant D is shipped (`data/rules/poslite_verb_lexicon.json`, 32 types, per-type `neg/pron/det` counts
kept so a reader can see the junk channel): instrument-blind on the V1 card falls **36% → 32.6%** while
its agreement moves 0.993 → 0.992, i.e. free coverage at this size.

Because three code paths read the same cards, `grammetarl.poslite` **loads the shipped lexicon at
import** and records `LOADED_LEXICON`, which artifacts echo: the instrument must be a property of the
checkout, not of the caller (this project has been burned repeatedly by measurement stacks that differ
invisibly).

### 19.2 The bite experiment: do the cards catch the error when the error exists?

G36 recorded that the certified structural card violates 0 policies and 0 references. That is either a
broken detector or a policy that does not make the error — and the difference decides whether the
grammar reward can ever produce gradient. `scripts/structural_bite_probe.py` injects the exact order
error by **movement** (same tokens, same vocabulary, only position changes) into the model's own
hypotheses and measures sensitivity and the false-penalty floor separately:

| card | injected errors | flagged | **bite rate** | references governed | references flagged | **false-bite** |
|---|---|---|---|---|---|---|
| `LB_POS_v1_forbidden` | 53 | 47 | **0.887** | 80 | 0 | **0.000** |
| `LB_POS_negation_after_finite` | 6 | 6 | 1.000 | 6 | 2 | 0.333 |

(6 of the 53 perturbations stayed instrument-blind even after the error was injected; 27 candidates were
no-ops because the finite verb was already clause-adjacent.)

**The detector works.** For the V1 rule: sensitivity 0.89 against a false-penalty floor of 0.000 on 80
professional references (0.8% at corpus scale, the 1−0.992 agreement number). The negation card detects
perfectly on 6 trials but its false-bite floor is 0.33 — consistent with its 0.69 agreement — which is
why it stays out of the reward.

### 19.3 What this changes in P1

The zero RL signal is **not** a broken verifier. It is the absence of the error in the policy's output.
Three consequences, with the measured cost of each:

1. **Structure-error negatives are cheap and safe.** Adding an injected V1 violation to a preference
   pair costs one movement operation and carries a measured 0.0 false-penalty rate. This is the first
   place in the project where a grammar-defined negative is *provably* better than a random one.
2. **GRPO cannot honestly consume them.** An advantage is computed *within* a group of samples from the
   same policy; a hand-injected negative is not a sample from the policy, so it belongs in a pairwise /
   DPO-style objective or in a supervised warmup, not in a GRPO group. Stating this prevents the tempting
   but invalid experiment (inject negatives, watch coverage rise, report it as RL signal — that is the
   §18.4 artifact wearing a different hat).
3. **The remaining honest question is the policy's own error distribution.** The perturbation here is
   synthetic; whether this policy ever produces genuine V1 order errors (topicalisation mistakes,
   verb-first questions in declarative context) at a non-zero rate is measurable — score a larger rollout
   corpus for the card's violation rate — and if that rate is ~0, the grammar term cannot teach this
   phenomenon to *this* policy, and the paper should say so rather than scale the corpus.

Gates: **G36** (structural admission, applicability next to punitive rate), **G36b** (one-sided evidence
enforced), **G37** (bite ≥ 0.8 with false-bite ≤ 0.1 → PASS, 1 of 2 cards). Tests 55: instrument identity
is pinned (shipped lexicon, variant name, fit-half provenance, per-type frame counts) and the bite
artifact must carry sensitivity *and* false-penalty floor.

---

## 20. Teachability: which usable rules can teach THIS policy anything (2026-11-29)

§19 proved the structural detector is not broken. The complement question is now measurable without any
model calls: on the policy's own output, how often does each usable rule find the error it claims,
compared with the professional references? A rule can only contribute a gradient if the policy errs
**more** than the reference. Everything else is dead weight in the reward term.

`scripts/rule_teachability_table.py` scores all 9 usable rules over all 9 stored rollout corpora
(2,000+ governed hypotheses), separates the **two prompt-selection regimes**, and tests at the
**prompt** level (several rollouts of one prompt are not independent).

Headline = card-independent prompts (never the pooled number):

| rule | policy viol | reference viol | gap | Fisher p | profile |
|---|---|---|---|---|---|
| `LB_MIN02_cond_if` | 8/23 = 0.348 | 1/11 = 0.091 | **+0.257** | 0.282 | the only positive direction, not separated |
| `LB_946a24dd25d6` (possessive) | 87/290 = 0.300 | 38/126 = 0.302 | −0.002 | 0.714 | **nothing to teach**: policy and professionals err identically |
| `LB_MIN03_every_each` | 2/13 | 1/7 | +0.011 | 1.0 | nothing to teach |
| `LB_POS_v1_forbidden` | **0/707** | **0/288** | +0.000 | 1.0 | **verifier-only** |
| `LB_MIN01_comp_that` | 1/50 | 1/22 | −0.025 | 1.0 | weak anti-differential |
| `LB_MIN04_negation_not` | 1/66 = 0.015 | 7/26 = 0.269 | −0.254 | 0.598 | weak anti-differential |
| `LB_MIN05_than` | 1/29 | 1/13 | −0.042 | 1.0 | weak anti-differential |
| `LB_MIN06_without` | 0/3 | 1/3 | −0.333 | 1.0 | weak anti-differential (n too small) |
| `LB_9789dfb15623` (comparative) | 8/56 = 0.143 | 5/22 = 0.227 | −0.084 | 0.682 | weak anti-differential |

Same rules on the cue-targeted stratum, where prompts were chosen so the rule can decide:

| rule | policy viol | reference viol | gap | Fisher p |
|---|---|---|---|---|
| `LB_MIN02_cond_if` | 85/162 = 0.525 | 6/30 = 0.200 | **+0.325** | 0.080 |
| `LB_9789dfb15623` | 40/141 = 0.284 | 4/27 = 0.148 | +0.136 | **0.045** |
| `LB_946a24dd25d6` | 47/279 | 17/51 | −0.165 | 0.486 |

Five findings:

1. **`cond_if` is the one rule whose positive differential survives both prompt regimes** (+0.257
   card-independent, +0.325 cue-targeted). That is the first time in this project a *positive* rule
   signal has replicated across sampling regimes — earlier positive gaps replicated 0/2 across serving
   stacks (G34). It is still not significant at prompt level in either stratum (p = 0.282 / 0.080).
2. **The pooled n is a mirage.** Per-log counts are now recorded in the artifact: `cond_if` governs only
   3–6 hypotheses per 80-prompt card-independent corpus, so the pooled 8/23 is three tiny samples. Any
   per-stack claim from it would repeat G34's mistake in a new costume.
3. **`LB_946a24dd25d6` (possessive) is the purest null**: policy 0.300 vs professionals 0.302 on 290/126
   governed hypotheses. It violates plenty, but equally on both sides — a label feature, not a teacher.
4. **The certified structural card is verifier-only at scale**: 0 violations in 707 card-independent
   policy hypotheses and 0 in 288 references (9/1,295 on cue-targeted prompts, 0.7%). Combined with the
   bite experiment (sensitivity 0.887, false-penalty 0.000) this is the complete characterisation: a
   working detector for an error this policy does not make.
5. **Curriculum is therefore not optional** if grammar is to be a reward: the error must be made to exist.
   The safe version is pairwise/DPO-style negatives built by movement (§19.3), not injected samples in a
   GRPO group.

Gate **G38** (WARN) prints the counts, states that NONE of the card-independent rules reaches
prompt-level significance, and reminds the reader that a pooled n=23 can be three samples per stack.
Tests 57: the Fisher implementation is pinned against three known exact tables, and the artifact schema
is pinned so the headline can never become the pooled number and the verdict vocabulary stays closed.

---

## 21. The error model is built: grammar-defined pairwise negatives (2026-11-29)

§19–20 say the policy does not commit the certified structural errors, so a GRPO group contains no
error mass. The answer is not more grammar but an **error model**, and the version that is valid with
one-sided evidence is a **pairwise** one: chosen = a professional translation the rule does not flag,
rejected = the same sentence with the rule's error injected by movement.

`scripts/make_structure_negatives.py` + `grammetarl/rewrites.py` (one shared operator, so the bite
probe and the pair builder cannot drift apart). Output: `data/processed/grammar_pairs/<card>.jsonl`.

| card | pairs | admission | chosen side | rejected not detected | no injectable construction |
|---|---|---|---|---|---|
| `LB_POS_v1_forbidden` | **4,808** | 0.956 | `unknown` ×4,171 (**one-sided: an exclusion cannot certify "correct"**) | 215 (4.3%) | 3,915 |
| `LB_POS_negation_after_finite` | 188 | 0.740 | `satisfied` ×229 | 44 | 8,371 |

Three findings from building it:

1. **The first version admitted ZERO pairs and died with a fatal error — and that was correct.** It
   demanded `chosen verdict == satisfied`, but an exclusion card marks its absence branch vacuous
   (the §18.4 fix), so a correct sentence is `unknown`, never `satisfied`. The pair is valid because
   of the **contrast** (flagged vs not flagged), not because the reference is certified correct. The
   artifact now prints the `chosen_certified_unknown` vs `chosen_certified_satisfied` split so nobody
   can mistake a one-sided card's pairs for certified-correct positives.
2. **The movement operator had a punctuation bug that inflated the measured difficulty of the task.**
   Moving `"hoffnung,"` dragged the comma with it; the moved word then created a clause boundary in a
   new place, and a dangling comma got glued to its neighbour, so the "negative" differed in
   segmentation and sometimes in token identity. Fixed: the operator edits the **original** text
   (capitalisation kept), punctuation belongs to the **slot**, and a word carrying boundary
   punctuation is never moved. Effect on the instrument: V1 **bite rate 0.887 → 0.981** (53/54) with
   false-penalty still **0.000** — i.e. ~9% of the earlier "misses" were the operator's fault, not the
   card's. `not_a_pure_permutation` failures fell 3,939 → 24.
3. **Bucket honesty again mattered.** A refusal ("no such construction in this sentence") was being
   counted as "operator produced a non-permutation", which would have made the operator look broken
   at a 45% failure rate. The buckets are now `no_injectable_construction` vs
   `rejected_not_a_pure_permutation`, and the latter is 24/48,436.

Gate **G39** (PASS) requires ≥200 pairs at ≥50% admission and prints the unknown/satisfied split.
Tests 59: the operator is pinned (word multiset preserved, punctuation count and sentence-final period
preserved, capitalisation preserved), and 25 stored pairs per card are re-verified live — chosen not
flagged, rejected flagged, both under the shipped lexicon, CC0 only.

Use and limits: these pairs are for **pairwise objectives (DPO/IPO) or a supervised contrastive
warmup**, never inside a GRPO group (limitation 29). The negation card's 188 pairs are not usable as
positives because its chosen side is violated on professionals a third of the time (G36b), and the
V1 pairs carry no signal about anything except verb-first order — exactly one phenomenon.

---

## 22. The pairwise route is closed too: a word-order placebo beats the grammar error (2026-11-29)

§21 shipped 4,808 grammar-defined preference pairs, so the natural next step was a DPO warmup. The
smoke (`scripts/dpo_structure_pairs.py`, 12 pairs, adapter from the SFT warmup) already said the
route has no headroom: on **710 held-out pairs** the *starting* policy gives **pair accuracy 0.999,
mean margin +22.1 nats** — it ranks the professional translation above the injected V1 error almost
always, before any training.

That alone would be a boring result, so the confound was tested first (`scripts/pairwise_placebo_
control.py`, 250 pairs, two stacks, one shared `encode_pair`, three variants of the SAME sentence):

| stack | identity | placebo (random word shuffle) | error (the card's V1 fronting) | error − placebo |
|---|---|---|---|---|
| base gemma3-12b-it | 0.000 (null check exact) | **+158.5 nats**, pair-acc 1.000, card fires on **10.4%** | **+50.2 nats**, pair-acc 0.988, card fires on **100%** | **−108.3** |
| + SFT warmup adapter | 0.000 | +141.6 nats, 1.000, 10.4% | +29.5 nats, 1.000, 100% | −112.1 |

Three conclusions:

1. **A random permutation of the same words is rejected THREE TIMES HARDER than the grammatical
   error**, while the certified card fires on only 10.4% of those permutations and on 100% of the
   injected errors. So the pairs' likelihood ordering is dominated by generic word-order fluency;
   the grammar-specific component is not merely small, it is *negative* — the rule's error is closer
   to the reference in log-probability space than noise is.
2. **DPO on these pairs would train fluency, not grammar.** The gradient direction is set by the
   margin, and the margin says "unnatural order" far more loudly than "V1 fronting". Running the
   training would have produced a loss curve and a false attribution. The run was therefore stopped
   *before* spending the GPU hours, and the reason is recorded (gate G40).
3. **The SFT warmup moved the error margin the wrong way**: 50.2 → 29.5 nats. Imitation on
   professional translations makes the perturbed sentence relatively *more* likely, mirroring the
   §17 finding that warmup increases the identical-verdict rate. Warmup is a capability lever whose
   effect on reward signal is consistently negative.

Method note worth keeping: the placebo must be ONE draw per pair. Calling the shuffle twice (the
first version) scored a different sentence than the one the verifier checked, which would have made
the flag rate meaningless while still looking plausible.

Gate **G40** (WARN) prints the delta and states that the pairwise route is closed under this
criterion for this card. Tests 60: the identity margin must be exactly 0.0, the card must fire on
100% of errors and <50% of placebos, and the delta must be present in the artifact — so a future run
cannot quietly claim grammar learning from a fluency effect.

Where this leaves the reward question. Four routes to a grammar gradient are now measured and closed
for the certified rule set: corpus-average cue rules (saturated / anti-professional), policy-error
mining (nothing teachable found), structural rules under GRPO (policy never commits the error), and
pairwise negatives (no grammar-specific margin). What is NOT closed: (a) rules whose error class the
policy actually produces at a measurable rate — that requires an instrument with better recall on
*financial-register* text, or a weaker policy; (b) the P6/Lean decidable layer, which never depends on
sampled error rates at all.


---

## 23. A+B in parallel: instrument ceiling measured, decidable layer opened (2026-12-02)

**A — POS-lite recall.** Three new disqualifier channels (`after_fin`, `subj_after`, `stem_det`) and
morphological paradigm completion, evaluated with the existing fit/held-out protocol
(`artifacts/audit/poslite_lexicon_ceiling.json`):

* **The frame channel has saturated.** Variants F/G add 2 types and +0.001 finite coverage
  (0.702 → 0.703); the loose 101-type variant buys coverage 0.786 but costs rule agreement
  (S4 0.906 → 0.873). Selection stays on held-out agreement, so the shipped 32-type lexicon stands.
* **Frame counters do not separate verb from non-verb.** Over the shipped lexicon, 9 accepted types
  have `subj_after = 0` while one known non-verb reaches 18; the lexicon's own junk rate is
  **7 of 32** (`iwwerhaapt, absolut, absolutt, firwat, cotisatiounen, participanten, entitéiten`),
  i.e. precision ≈ 25/32. My earlier claim that the `VERB | net` frame is high-precision is wrong: a
  noun can sit immediately before `net` (`cotisatiounen net`), which is how three plural nouns entered.
* Verdict: the missing ~30% recall needs **lemma/morphology knowledge**, not more frames. That is the
  P3 argument now measured rather than asserted.
* Counter bug found by probing one sentence where the frame obviously held: the post-verbal subject
  frame was unreachable behind an `if not ok(b): continue`, so it measured zero for every verb and
  looked like evidence while being an empty instrument.

**B — decidable layer (p6).** Merged `main` into the formal branch (`a485378`), which is where
`source_conditional`, `pos_conditional` and one-sided evidence arrive. p6's formal gates renumbered
**G41** (decidable defects in the reward path) and **G42** (lean kernel certificates) to avoid
colliding with main's G26/G27. Lowering is explicit: a `source_conditional` target half becomes an
ordinary include/exclude obligation (`negate:true` → exclusion), its source half becomes a **guard**
decided by the new `analyze_applicability` over a corpus alphabet built from the `src` field; a
`pos_conditional` constraint is reported `out_of_fragment("alphabet is word/TAG pairs")` instead of
being forced into a character alphabet.

Measured on condv4 (95 cards / 136 constraints, lean 4.15.0, **kernel_pass 8/8**):
21 formalizable obligations, 1 dead pattern, 0 universal, **23 pair conflicts**, and
**3 provably unsatisfiable cards that are reward-active** (`LB_8925c39346bf`, `LB_374581869ba8`-era
set: `LB_37643acfef1c`, `LB_b6ca111c6511` — positives ∩ ¬exclusions = ∅ in Σ*). Such a card penalises
every rollout that retrieves it, and **no amount of sampling would have shown that**: G41 FAILs by
design so the blocker stays visible. The guard certificate is blocked by one named gap: **all 16
source-pattern guards came back `out_of_fragment` because the formal regex fragment rejects `\b`** —
implementing `\b` is the whole remaining task for that verdict, not a redesign.

---

## 24. The instrument ceiling is not a lexicon artifact: an independent UD tagger buys nothing (2026-12-04)

The A-line open item was whether the ~30 % FINITE blind rate is a defect of a hand-built lexicon or a
property of surface information. Executed with a third-party instrument: **spacy `de_core_news_sm`**
(German UD; there is no public Luxembourgish model, so German is the closest proxy), installed in a
separate venv `/raid/yewei/.venvs/gm-tag` and called through a subprocess
(`scripts/tagger_spacy.py --inner`) so `grammetarl` never imports a tagger.

`scripts/pos_tagger_ceiling.py` -> `artifacts/audit/pos_tagger_ceiling.json`, 48,436 pairs,
fit = first 24,000, held-out = 24,436.

| reading (share of target sentences) | POS-lite shipped | tagger strict finite | tagger any VERB |
|---|---|---|---|
| all 48,436 | 0.6957 | 0.7061 | 0.8609 |
| held-out 24,436 | 0.7036 | 0.7282 | 0.8745 |

An independent trained model on the closest available language sees **essentially the same finite
coverage** as the 32-type shipped lexicon (+1.0 pp on the strict reading). The 86 % "any VERB" figure
includes infinitives and participles, which is what a finite-class rule cannot use.

The substitution test is the decisive one. The tagger's finite **type** set learned on the fit half
(3,468 types) swapped into POS-lite and the structural constraints re-scored on the held-out half by
the same probe the lexicon A/B uses:

| constraint | before (shipped) | after (tagger types) | delta |
|---|---|---|---|
| `S2_subord_verb_final` | 0.786 (n=2,031) | 0.763 (n=4,578) | **-0.023** |
| `S3_neg_after_finite` | 0.704 (n=1,828) | 0.786 (n=3,005) | +0.083 |
| `S4_v1_only_if_question` | 0.900 (n=21,483) | 0.723 (n=46,385) | **-0.177** |

`targets_with_finite` goes 0.704 -> **0.993** (blind 0.296 -> 0.007) while two of three constraints get
**worse**. Blindness was bought, and paid for in agreement. The disagreement audit explains why: of
10,820 rows where POS-lite sees no finite verb and the tagger does, 9,763 are new candidate forms,
**985 are cases where the tagger called a closed-class word a verb** (certain proxy error), and only
72 confirm a form POS-lite already knew.

Verdict field: `no_gain_ceiling_is_not_a_lexicon_artifact`. The rule that produces it is itself a
measurement decision: a gain on one constraint while another collapses is not a better instrument, so
`not_broken` requires `max(delta) >= 0.01` **and** `min(delta) >= -0.01`. My first version used only
the maximum and reported `not_broken` on this data; that was wrong and is fixed in the same commit.

Consequence for the plan: route (a) "improve instrument recall so a rule can find an error class the
policy produces" is **closed at the surface level by two independent methods** (frame induction
saturated at ~70 %, external UD tagger no better). The missing ~30 % needs Luxembourgish-specific
lemma/morphology resources, which is the P3 argument measured rather than asserted.

---

## 25. A weaker policy does not produce the structural errors either, and the capability floor is now first-class (2026-12-04)

The other open half of route (a) was: if the 12 B policy never commits a V1 fronting error, would a
**weaker** policy commit it spontaneously? Run on trux with Ollama, card-independent breadth protocol
(80 prompts, k=3 rollouts), no external GPU needed:

| corpus | capability floor | `LB_POS_v1_forbidden` governed hypotheses | violated |
|---|---|---|---|
| `gemma3:latest` (~4 B, `rollouts_gemma3_latest_breadth80`) | 0.692 | 149 | **0** |
| `qwen2.5-3b-16k:latest` (`rollouts_qwen2.5-3b-16k_latest_breadth80`) | **0.104** | 8 | 0 |
| gemma3-12b-it, 7 card-independent/cue corpora | 0.69-0.96 | 864 (card-independent) | **0** |

Two different failures, and the capability floor is what separates them:

* `gemma3:latest` is capable enough to write Luxembourgish (floor 0.692) and the verifier governs 149
  of its hypotheses, yet **0** contain the V1 error. The instrument is not blind here - it looks and
  the error is absent. V1 fronting is not an error these models make; it is a property of the language
  they have imitated.
* `qwen2.5-3b` has capability floor **0.104**: nine of ten hypotheses are not Luxembourgish by the
  closed-class test, so only 8 hypotheses are governed at all. Any "0 violations" from this corpus is
  abstention on non-target text, not a grammatical finding.

`scripts/rule_teachability_table.py` therefore now carries the floor as a first-class quantity:
per-log `capability_floor_rate`, `capability_limited` (rate < 0.5), the exact `capability_markers`
list, and `capability_floor_by_log`. Markers are POS-lite's closed classes (DET, POSS, ADP, CONJ_SUB,
NEG, AUX, PRON, COMP; 130 forms) minus forms that are also ordinary French/English/German words and
minus 1-2 character proclitics, so the floor cannot be earned by code-switching or by two attached
`d'` clitics. `usable_rows` refuses a log whose final line is not newline-terminated (a corpus still
being written) and raises rather than silently scoring half a corpus.

The first run of this measure found its own defect: with the strictest marker set, the genuine
sentence "Hien huet datt Buch vum Mann gelies." scored 0 because `vum`/`hien` were not markers. Finite
auxiliaries and subject pronouns were added to the marker classes; a hand-checked probe now pins
LB=1.0, English=0.0, one-LB-word-in-English=0.0.

Gate G38 stays WARN and gains nothing from this: no rule's teachability changed. What changes is that
every future zero is published next to the corpus's capability floor, which is the condition under
which the zero means anything at all. Route (a) is now closed on both halves: the instrument cannot
find more of the error (section 24) and a weaker policy does not make more of it.

---

## 26. Decidable layer on the p6 branch: `\b` implemented, and three pre-existing formal defects found (2026-12-04)

Worktree `/raid/yewei/projects_yewei/GramMetaRL_p6`, branch `p6-lean-verified-grammar`, commits
`8c5ebf2`, `28391b7`. This is the B-line: the only part of the project whose verdicts do not depend on
sampling.

**`\b` is now supported, soundly.** A boundary is a property of an adjacency, so the NFA carries a
BOUNDARY edge that may be crossed only when the word-ness of the two sides differs, and DFA states are
pairs `(state set, word-ness of the last consumed symbol)`. Finality is evaluated with END as a
**non-word** right context, which is what makes a trailing `\b` close, matching `re`'s `$` adjacency.
The word set is the same one `\w` uses over the finite alphabet. Nothing is approximated: an
approximation would make a negative certificate wrong, and negative certificates are the only product.

**Implementing it exposed three pre-existing defects**, all unreachable before because every source
guard was refused before the code that used them:

1. **search wrapper was not a loop.** The accepting state had only an eps self-loop, so the suffix
   `.*` could consume one symbol, not many: `more` REJECTED `"morexx"` while `re.search` accepts.
   The dangerous direction: a too-small language makes `positives ∩ ¬exclusions = ∅` provable when it
   is not, i.e. **false unsatisfiability certificates**.
2. **`(?:` parsing.** The test was `self.pat.startswith("?")` - whether the *whole pattern* begins
   with `?` - so non-capturing groups were refused on essentially every real pattern (3 of the 16
   source guards), and on the rare pattern where it passed, the cursor left `:` as a literal.
3. **`+` was implemented as `*`.** The postfix added both eps directions, so `x+` accepted the empty
   word under fullmatch while `re.fullmatch("x+", "")` does not match. Conservative direction (a
   too-large language can only hide a defect) but it weakened every query involving `+`.
   Also `analyze_applicability` called `.overflow`/`.universal()` on an NFA - an `AttributeError`
   that could never fire while every guard was refused.

Differential proof (`scripts/wordboundary_differential.py` ->
`artifacts/audit/wordboundary_differential.json`): 29 compiled patterns (13 synthetic + 15 real card
guards) x 3,000 random strings over the **same** alphabet -> **0 disagreements with `re.search`**.

Verdicts after the fixes, on condv4 (95 cards): source-guard applicability went from **0/16 decided to
15/16 decided**; no guard is provably never-applicable and none is provably unguarded; the single
undecided guard is blocked by negative lookahead `(?!` - a named, still-open gap. Card level: 31 cards
with a formalizable obligation, 1 dead pattern, and the **same 3 provably unsatisfiable cards**
(`LB_8925c39346bf`, `LB_37643acfef1c`, `LB_b6ca111c6511`) - the certificates survive the fixes, which
is the part that matters. What did change: `pair_conflicts` **23 -> 15** under the same budget, so one
number previously quoted from this layer was an artifact of the broken suffix loop. Lean kernel 8/8.

**The quarantine was a report, not a filter.** `reward_active()` classifies condv4 as 28 active /
67 quarantined and correctly excludes the three unsatisfiable cards, but no reward, training or agent
module imports it: hand a pipeline the card file and it still gets the unavoidable-penalty cards.
`scripts/quarantine_unsatisfiable_cards.py` now writes
`data/rules/mbg_cards_condv4_formal_clean.jsonl` (95 -> 92) with `artifacts/audit/formal_quarantine.json`,
exits non-zero if it removes nothing while decidable defects exist, and removes only **decidable**
defects ("no machine-checkable constraint", true of most cards, removes nothing - that is the formal
layer having nothing to say). Tests on p6: 78 passed; gates PASS=31 FAIL=7 WARN=17 with G41 FAIL by
design (it records the defect) and G42 PASS.

---

## 27. The quarantine became a filter, and one CERTIFIED rule turned out to be penalty-only (2026-12-04)

§26 produced a clean card set but left it as a file a human could choose to point at. This section makes
the exclusion a property of the reward path and, in doing so, finds a second class of bad reward actor
that no amount of sampling-based certification caught.

### 27.1 The filter, at load time

`grammetarl/cards.py:load_cards_for_reward(cards, quarantine, strict=True)` loads a card set and removes
cards whose recorded reason contains a **decidable** defect (`obligation unsatisfiable in SIGMA*`,
`pattern dead in SIGMA*`). Returns `(cards, dropped)` so the removal is printed, never silent. Missing
evidence file + `strict=True` raises; `--keep-formally-defective` is the escape hatch. Gate **G43**
audits the card set the reward path loads (`--reward-cards`, default
`data/rules/mbg_cards_condv4_reward.jsonl`).

### 27.2 What the filter is worth, measured (`scripts/formal_defect_exposure.py`)

Pool `techgov_lu_en` (professional references), 4,000 pairs, production verifier with
`require_applicability=True` -> `artifacts/audit/formal_defect_exposure.json`:

| card | governed | penalised the professional | penalty rate |
|---|---|---|---|
| `LB_37643acfef1c` | 767 | 725 | **0.945** |
| `LB_b6ca111c6511` | 1,488 | 1,321 | **0.888** |
| `LB_8925c39346bf` | 0 | 0 | n/a (never applies in this pool) |

* those two cards **alone** govern 1,912 of 4,000 pairs (47.8 %) and put a negative grammar term on
  **1,761 pairs = 44.0 % of professional translations**;
* the **unweighted 95-card reward penalises 82.1 %** of professional pairs.

So the static proof ("no string satisfies this obligation") has exactly the sampled signature predicted:
it flags nearly everything it looks at.

### 27.3 Retest of the label pipeline: the filter changes nothing there, and that is the finding

Same 8,972-pair CC0 pool, same `reliability_condv4.json`, same three-axis `--quality` artifact:

| run | labeled | decided checks | FP unweighted | FP weighted |
|---|---|---|---|---|
| condv4, filter active | 2,555 | 3,986 | 0.2369 | 0.2547 |
| condv4, `--keep-formally-defective` | 2,555 | 3,986 | 0.2369 | 0.2547 |

Identical because `reliability_condv4.json` already assigns all three cards **weight 0.0** (agreement
0.057/0.113/0.333 -> `clamp(2p-1,0,1)` = 0). The exposure of the unsatisfiable cards is therefore on
paths that **forget `--reliability`** - which is every default - and that is why the removal belongs at
card selection rather than being delegated to weighting.

### 27.4 The new bad actor: a certified rule with no satisfiable branch

Per-rule penalty load is now first-class in the gated artifact (`per_rule_penalty_load`), which is how
this was seen:

| rule | decided | penalised the professional | rate |
|---|---|---|---|
| `LB_946a24dd25d6` possessive | 1,973 | 598 | 0.303 |
| `LB_MIN06_without` | 94 | 29 | 0.309 |
| `LB_MIN01_comp_that` | 326 | 82 | 0.252 |
| `LB_9789dfb15623` comparative | 310 | 75 | 0.242 |
| `LB_MIN03_every_each` | 170 | 41 | 0.241 |
| `LB_MIN05_than` | 172 | 41 | 0.238 |
| `LB_MIN02_cond_if` | 281 | 50 | 0.178 |
| `LB_MIN04_negation_not` | 581 | 47 | 0.081 |
| **`LB_POS_v1_forbidden`** | **79** | **79** | **1.000** |

`LB_POS_v1_forbidden` passed three-axis certification (§18: agreement 0.911/0.903 on the halves,
movement-discrimination 0.537) and through the verifier reported agreement 0.993. In the production
reward path it decides 79 checks and **every one of them penalises the professional translation**, while
contributing **zero teachable signal** (0 violations in 707 stored policy hypotheses, §20). Mechanism:
the §18.4 one-sided-evidence fix makes the absence branch of a positional prohibition vacuous, so the
card has **no `satisfied` branch at all** - inside a reward it can only subtract. The §18 agreement
figure was computed while the satisfied branch still existed.

This is G36's warning ("certification is not punishability") quantified, and it is invisible to all
three certification axes: agreement was measured on a path that could report satisfaction; the reward
path cannot.

### 27.5 Decision and re-measurement

Reward card set: `data/rules/mbg_cards_condv4_reward.jsonl` = condv4 (95) − 3 decidable formal defects
− 1 penalty-only certified rule = **91**. Labels and evaluation keep the full condv4 set (the V1 card is
still a legitimate eval feature and the source of the 4,808 pairwise negatives, §21).

| set | labeled | decided checks | FP unweighted | FP weighted |
|---|---|---|---|---|
| condv4 filtered (92) | 2,555 | 3,986 | 0.2369 | 0.2547 |
| reward set (91) | 2,555 | 3,907 | **0.2229** | **0.2388** |

The V1 card's 79 always-professional penalties were the **entire** condv4-vs-condv3 false-penalty delta
(condv3 measured 0.2229 in §15.5) - i.e. the structural card added 79 penalties and no label, and the
"certifying a 9th rule looked like a quality gain" story is again a counting artifact.

`scripts/p1_reward_smoke.py` defaults moved to the current asset set (`--cards
data/rules/mbg_cards_condv4_reward.jsonl`, `--reliability data/rules/reliability_condv4.json`,
`--quality artifacts/audit/rule_quality_poslite_merged.json`; the old defaults pointed at the pre-mining
`condonly` assets, a live footgun) and it applies the quarantine itself, so a stale `--cards` cannot
smuggle an unsatisfiable card back in.

Gates now **PASS=34 FAIL=3 WARN=16** (G43 PASS; FAILs remain G21, G24, G31). Tests: **66 passed**.

---

## 28. The last fragment gap is closed: `(?!` and `(?=` are decided, and all 16 source guards become decidable (2026-12-07, p6 branch)

§26 named one blocker for decidable applicability: negative lookahead. It is now implemented, and the
holdout card it was blocking — **`LB_9789dfb15623`, the comparative rule, one of the eight certified
reward rules** — is decided like the rest.

### 28.1 How it is compiled, and why the state had to grow

An assertion tests the **remainder** of the word, so it cannot be compiled into a plain state graph: at
the moment the assertion is passed the outcome is unknown. `(?!P)` / `(?=P)` become a zero-width `MARK`
edge, and the assertion's progress travels **in the NFA state** as `(base state, obligations, pw)`,
where `obligations` is a set of `(assertion id, sub-automaton state set)` and `pw` is the word-ness of
the symbol just consumed. `pw` is not redundant: an assertion's own `\b` edges need the **left**
adjacency, and the closure the subset construction calls after consuming a symbol is handed
`prev_word=None`.

The resolution happens inside `closure` / `raw_step` / `final_states` — the same three functions `\b`
already used — so `DFA` subset construction, `complement`, `intersect`, `is_empty`, `witness` and the
Lean export stay **single-sourced**. A parallel lookahead automaton would drift, and a drifting
certificate is worse than no certificate.

### 28.2 Two semantics bugs found by testing, both in the dangerous direction

1. **Sub-automaton start.** `_alt`'s start state is a fresh state, not 0. Spawning the sub-automaton
   from state 0 of an un-rooted graph made it unreachable: `a(?!b)` accepted `"ab"` (negative assertion
   never fires → language **too big**, which under-reports conflicts and can manufacture a false
   `guard_universal`). Fix: re-root the sub-pattern, and compile it **without** the search wrapper —
   an assertion is anchored at its position, and wrapping it in `.*` would let it match a later
   occurrence, which is not what an assertion means.
2. **END as a right context.** `final_states` must close the pair set with END treated as non-word, the
   same rule that lets a trailing `\b` close. Without it, `\b(?!a)b\b` rejected the single-character
   word `"b"`, which `re.search` accepts.

### 28.3 Proof, not examples (`scripts/wordboundary_differential.py`, one harness for both assertions)

Over the source-side alphabet of the real corpus (103 chars incl. pattern literals):
**41 patterns × 3,000 strings = 123,000 membership checks, 0 disagreements with `re.search`**
(`artifacts/audit/wordboundary_differential.json`, verdict `sound_on_this_alphabet`). The battery now
covers the cases where an obligation can only be decided late: a test ending on `\b` (decides on the
*next* adjacency), a test ending at end-of-word (decides only in the END-context finality check), and
an assertion inside a loop (re-entered per pass). Unit-level exhaustive checks (every string of length
≤ 4 over a 6-symbol alphabet, 16 assertion patterns) are pinned in `tests/test_formal_lookahead.py`.

### 28.4 What the card set gained, and what is still honestly refused

`artifacts/lean_condv4/analysis.json`, same 95 cards / 136 constraints:

| | before | after |
|---|---|---|
| constraints `ok` | 57 | **60** |
| constraints `out_of_fragment` | 67 | 64 |
| cards with a formalizable obligation | 31 | **32** |
| source guards decided | 15 / 16 | **16 / 16** (`never_applicable=[]`, `unguarded=[]`) |
| provably unsatisfiable cards | 3 | 3 (same ids) |
| pair conflicts | 15 | 15 |
| Lean kernel | 30/30 | 30/30 |

The 7 lookaround patterns did **not** all become decidable, and the remainder is named rather than
hidden: 4 decided, **3 refused under a new reason `$ inside a lookahead`** (an anchor inside a test
refers to the string edge, which the sub-automaton never consumes), and 1 lookbehind `(?<=`. Nested
assertions are refused too, with a stated resource cap `MAX_LOOKAHEADS = 4` because the obligation
product is exponential in the number of assertions — a cap stated up front beats an OOM in the middle
of a certificate run.

The guard verdicts matter for the reward argument: no source guard in the current set is provably
**never-applicable** (a silently inert rule) and none is **universal** (a "condition" that carries no
information). That is a static fact about the reward's applicability layer, obtained once, rather than
estimated by sampling.

p6 gates: **PASS=33 FAIL=6 WARN=16** (was 31/7/17; the FAILs remain the recorded-by-design G41 plus
G21/G23/G24/G31). p6 commit `cf7b657`.

---

## 29. Retraction: the "provably unsatisfiable" cards were not theorems (2026-12-07, p6 branch)

§26 reported three cards whose obligation is *provably* unsatisfiable in SIGMA\*, invisible to any
amount of sampling, and §27 used that as one justification for the 91-card reward set. **Two of the
three certificates were false, and the third was not an automata fact at all.** The count of sound
unsatisfiability certificates in the shipped set is now **0**.

### 29.1 Three causes, all found by a guard rather than by argument

A guard was added to the quarantine filter: every card flagged "no string can satisfy it" is
replayed against real corpus targets with the **production verifier**, and one `satisfied` verdict
aborts the deletion. It fired immediately, on `LB_37643acfef1c` and `LB_b6ca111c6511`:

```
FATAL: 2 card(s) flagged unsatisfiable in SIGMA* have a real satisfying witness
(LB_37643acfef1c: verifier says SATISFIED for e.g. 'Et war also insgesamt keen einfacht Ëmfeld, …')
```

| cause | what it was | effect |
|---|---|---|
| **scope split** | `analyze_constraint` resolved the level as `cons.level or "sentence"`; the verifier resolves it as `cons.level or infer_level(pattern)` → `token` for an anchored whole-form pattern like `^(dat|d')$`. `obligation_dfa` then **intersected per-token languages**, asking "is there ONE token that is both", not the card's actual obligation ("some token matches A **and** some token matches B") | 2 false unsatisfiability certificates |
| **raw anchors** | `compile_pattern` did not normalise `^`/`$`, and those characters are not in the alphabet, so `^der$` compiled to the **empty language** | any caller that forgot `normalize_anchor` manufactured a dead pattern, i.e. a false certificate |
| **data defect** | one constraint value is `adjective_suffix == '-em'` — source code, not a pattern | compiled as a literal, reported `dead`, condemned the card |

A fourth, self-inflicted finding made the danger concrete: passing a non-existent `--pairs` path
**silently collapsed the alphabet** to the 22 forced punctuation characters, and the filter then
condemned **21 live cards** — including certified rules — and exited **0**. `build_alphabet` now
raises on a missing file or an empty character count, the filter records the alphabet size in its own
evidence, and `--min-alphabet 25` refuses to run on a collapsed alphabet.

### 29.2 What replaced the unsound composition

Not a patch to the intersection: a stated **scope model**.

* All-token-scoped card: **provably satisfiable** when each constraint language is non-empty, and a
  witness is produced by concatenating one witness token per constraint (the joined string is
  re-checked token-wise by `re` in the tests). Pairs of such cards are **provably co-satisfiable**, so
  they cannot conflict.
* Mixed token/sentence scope: **no card-level certificate**, and the withheld card ids are printed.
* `compile_pattern` normalises anchors itself (idempotent for callers that already normalise).

### 29.3 Measured, same 95 cards (`artifacts/lean_condv4/analysis.json`)

| | §26/27 | now |
|---|---|---|
| unsatisfiable cards | 3 | **0** |
| cards with a formalizable obligation | 32 | 15 sentence-scoped (+ token-only witnesses) |
| pair conflicts | 15 | **5** (all involve `LB_20ad587cbb47`) |
| dead patterns / vacuous / universal | 0 / 0 / 0 | 0 / 0 / 0 |
| source guards | 16/16 ok | 16/16 ok, `never_applicable=[]`, `unguarded=[]` |
| Lean kernel | 30/30 | 30/30 |
| differential vs `re.search` | 0 disagreements | 41 patterns × 3,000 strings, **0** disagreements |

### 29.4 What survives, and the live risk this creates

The **decision** to keep `LB_37643acfef1c`, `LB_8925c39346bf`, `LB_b6ca111c6511` out of the reward
path still stands, but on **measurement**, not on a certificate: §27 measured that two of them
penalise **94.5 %** and **88.8 %** of professional translations (together 44.0 % of pairs), and the
fourth (`LB_POS_v1_forbidden`) penalised 79/79. Those numbers come from the production verifier, which
is the authority the formal layer must agree with.

Concrete risk to record: main's reward filter reads `artifacts/audit/formal_quarantine.json`, and
main's copy still lists the 3 removals. Re-running the p6 filter would now write **zero** removals and
silently return those cards to the reward path, undoing the measured improvement (false-penalty rate
22.29 % → 23.69 %, and the 44 % professional-penalty exposure back). Therefore the filter reason on
main must be re-expressed as **measured bad actor** (per-rule professional penalty rate, plus the
teachability gap), with the formal layer contributing only certificates it can still prove. Until that
re-justification is done, main's `formal_quarantine.json` must not be regenerated from p6 — the two
files are not interchangeable.

p6 tests: **108 passed** (5 new in `tests/test_formal_scope.py`). p6 commit `c3acc57`.

---

## 30. The reward filter's reason becomes measurement — and one of my published numbers turns out to be undocumented-protocol (2026-12-09)

### 30.1 Why the reason had to change

Sections 26-27 removed four cards from the reward path citing `obligation unsatisfiable in SIGMA*`.
Section 29 retracted that class of claim: the decidable layer now reports **zero** sound unsatisfiability
certificates. The removals were still right — they were measured — but they were *recorded* under a
reason that no longer exists, and the p6 branch's filter now removes nothing. A loader pointed at that
file would silently restore every bad actor.

### 30.2 The measurement, with the threshold in the open

`scripts/reward_bad_actors.py` scores every card against the professional references it decides, over
the whole CC0 pool used by the gated pipeline (8,972 `techgov_lu_en` pairs). Removal requires
`--min-governed 30` decided checks **and** `--min-rate 0.80` of them penalising the professional.

| card | decided | rate |
|---|---|---|
| LB_37643acfef1c | 767 | 0.945 |
| LB_0007 | 306 | 0.941 |
| LB_0009 | 257 | 0.930 |
| LB_9d86392ccf45 | 183 | 0.929 |
| LB_d24d2597cb78 | 295 | 0.925 |
| LB_b6ca111c6511 | 321 | 0.888 |
| LB_473d56626cdb | 131 | 0.863 |
| LB_POS_v1_forbidden | 49 | 1.000 |

`LB_353e50a17df4` sits at 0.815 on n=27 and is **reported, not removed** — thin support is not evidence.
Unweighted, the full 95-card set puts a negative on **82.1 %** of professional references.
Reward card set: `data/rules/mbg_cards_condv4_reward.jsonl`, **95 -> 87**.

Five of the eight were never removed before. Three were removed for the retracted formal reason and now
stand on measured rates (0.945 / 0.888 / 1.000). Only `LB_POS_v1_forbidden` was already removed by
measurement (section 27); its 49 decided checks here vs 79 there is sample size, not disagreement -
this scan runs on the pool the filter documents, the gated artifact scans the full pool, and the rate is
1.000 in both.

### 30.3 A hazard made structurally impossible

`load_cards_for_reward` now refuses (a) a missing evidence file and (b) an evidence file that records
**zero** measured removals. (b) is precisely what the p6 formal quarantine is today, so the file that
would have restored the bad actors now raises instead. Pinned by a test.

### 30.4 Defensive validator change, measured as no-op

A `must_include_regex` / `must_exclude_regex` / `must_include_any_regex` constraint with no pattern
returned `ok=False`, i.e. the verifier reported a **violation** for a constraint it never checked. It now
abstains. I first attributed the known false-penalty rates to this; that was wrong - a scan over every
tracked rule file finds **zero** such constraints, and re-running the gated pipeline at the old
threshold reproduces the published number bit-exactly (`0.22293577981651377`). The change is a guard,
not a repair, and a test fails if an empty-pattern constraint ever appears.

### 30.5 The finding that matters more: the admission bar was not in the artifact

Re-running the command the README documents (`--min-agreement 0.65`) did **not** reproduce the headline
false-penalty rate of 22.3 %. The committed artifact had been produced at `--min-agreement 0.63`, and the
artifact recorded no thresholds at all.

| protocol | allowed rules | labels | decided checks | FP unweighted | FP weighted |
|---|---|---|---|---|---|
| min-agreement **0.63** (what produced the published 22.3 %) | 8 | 2,555 | 3,907 | 22.29 % | 23.88 % |
| min-agreement **0.65** (the bar the README documents, and the certification bar) | 7 | 1,336 | 1,934 | **16.46 %** | 18.34 % |

The single rule the bar moves is `LB_946a24dd25d6` (possessive), agreement **0.6361** - admitted at 0.63,
refused at 0.65. It is one of the two rules the paper's teachability table treats as a null, so the bar
was deciding whether a null rule contributes half the labels.

Fix, not excuse: every gated artifact now writes a `protocol` block (cards path, min_agreement,
min_precision, quality, reliability, trigger-quality, bad-actor evidence, source filter, rows), and three
artifacts exist so the comparison is auditable: `gated_condv4_badactor.json` (95 cards + measured filter,
0.65), `gated_condv4_rewardset_v2.json` (87-card file, 0.65 - identical result, two routes one answer),
`gated_condv4_rewardset_v2_minagg063.json` (0.63 - reproduces the historical number exactly).

### 30.6 What this changes for the reader

* The reward set is **87 cards**, excluded by measurement with a stated floor.
> **SUPERSEDED (2026-12-13, see §34).** The 0.65 row in this section was produced by a reliability table
> whose agreement values predate the current verifier. Re-measured, `LB_946a24dd25d6` is 0.6965 at
> n=1,973, not 0.6361 at n=793, so it is admitted at 0.65 and **both floors give 8 rules / 2,555 labels /
> 3,907 checks / FP 0.22294**. The numbers in §30 are kept exactly as they were published so the
> supersession is auditable; they are not the current headline.

* The honest current false-penalty rate at the documented bar is **16.5 %** (weighted 18.3 %), on
  **1,336 labeled pairs** and **7** rewarded rules. The previously quoted 22.3 % / 2,555 labels remain
  correct **for the 0.63 protocol** and are now labelled as such.
* Open decision, not mine to take silently: the published SFT dataset was built at the looser bar.
  Either the certification bar for *reward admission* is 0.63, or the dataset must be rebuilt at 0.65.



---

## 31. Relevance: the axis the verifier, the three certification axes, and the Lean kernel all miss (2026-12-10)

Asked while opening the P6 (kernel-checked rules / code-RL) line: does the formal layer certify anything
linguistically useful? Two things came out of checking what it certifies today.

### 31.1 What the kernel actually proves

`artifacts/lean_condv4/summary.txt`: 95 cards, 136 constraints, **60 ok / 65 out_of_fragment** (58 of
those simply "not a regex constraint"), `cards_with_formalizable_obligation = 15`, `lean_cases = 30`,
`kernel_pass = 30`. So the kernel currently proves properties of **regex automata only** - a minority of
the constraint population.

And one emitted claim is `witness='null'`, for a card whose constraint value is the literal string
`null` (`LB_0004`, `must_exclude_regex`). The kernel correctly proved that a string exists matching the
pattern `null`. In production the rule is "penalise any translation containing the substring *null*",
which never fires. **Kernel-valid is not meaningful**, exactly the "vacuity by construction" risk P6 §6
predicted, arriving as a data defect that passes every check.

### 31.2 The audit (`scripts/relevance_audit.py`)

For every pattern-consuming constraint in the reward set: does its pattern match anything in the 8,972 CC0
professional targets? Over 52 constraints: **47 live, 4 inert obligations, 1 toothless guard**.

| card | kind | pattern | why it cannot fire |
|---|---|---|---|
| LB_8925c39346bf | must_include | `adjective_suffix == '-em'` | a code predicate stored where a regex belongs |
| LB_e934783fef93 | must_include | `d'\s+[A-Z]\w+ \| dat\s+\w+\s+[A-Z]\w+` | `[A-Z]` can never match: `normalize_text` casefolds |
| LB_55952182c95e | must_include_any | `^dënn-en$` | that word form is absent from this corpus |
| LB_bf1449011785 | must_include_any | `\bmof\b` | that loanword is absent from this corpus |
| LB_20ad587cbb47 | must_exclude | `^(den\|d'\|dem\|der)\s+[a-z]+\s+[a-z]+$` | whole-string anchor: only a 3-token sentence can match |

An **inert obligation** is the dangerous one: an inclusion that can never be satisfied is a constant that
guarantees a false penalty on every pair it ever governs. A **toothless guard** looks harmless and is not
(§31.3).

No existing axis sees either class: agreement, the false-penalty rate and discrimination are all computed
over checks that *fired*, and `is_empty` in the formal layer is non-emptiness over a corpus-derived
alphabet, not "matches real text". The new `reward_bad_actors.py` filter also misses them by construction -
it removes cards that penalise professionals too *often*, and a rule that cannot fire penalises nothing.

### 31.3 The Goodhart this exposes in the reliability table

| card | governed | violated | weight |
|---|---|---|---|
| **LB_20ad587cbb47** | 31 | **0** | **0.8857** |

It is the only exclusion-only card in the reward set with a weight above 0.5, and it is the card the
relevance audit flags as unable to fire. Mechanism: reliability weight is `clamp(2p-1,0,1)` on the
precision of decided checks; an exclusion that cannot match is **100% precise by construction**, so the
rule that does least earns the most confidence in its group. This is the mirror image of the
`LB_d121073f582e` case in §11 (an always-firing check hiding behind a fake 0.39% false-penalty rate):
there a rule could not *fail* to penalise, here a rule cannot *be able* to penalise.

Same card, third signal: it is the hub of **all 5** remaining formal pair conflicts
(`LB_20ad587cbb47` x 5, `artifacts/lean_condv4/summary.txt`). Whatever those conflicts mean formally, they
concern a constraint that is inert on real text.

### 31.4 Why this is the right entrance to the code-synthesis line

For the P3/P6 route (a policy writes rule programs, a checker admits them) this is not a side issue, it is
the admission test that makes the reward non-gameable: a generated predicate must make its **positives
pass and its negatives fail**, and a pattern that never matches fails its positives. So witness-based
admission kills this class automatically, without a corpus scan - which is the strongest concrete argument
in this repo for building rules as programs rather than editing regexes by hand.



---

## 32. Relevance wired into card selection, and both admission bars kept first-class (2026-12-10)

Two owner decisions were taken explicitly, not silently: (a) keep measuring **both** agreement floors
(0.63 and 0.65) instead of picking one; (b) let the **relevance** measurement of §31 enter card
selection.

### 32.1 The filter now has four measured classes

`scripts/reward_bad_actors.py` gained a third block fed by `scripts/relevance_audit.py`:

| class | definition | catches |
|---|---|---|
| measured bad actor | penalises >= 80% of the professional references it decides, n >= 30 | rules that are not grammar the references obey |
| measured penalty-only | as above, and no stored policy hypothesis commits the error | one-sided terms that can only subtract |
| **measured inert obligation** | its inclusion pattern matched **0 of 8,972** professional targets | constants that guarantee a false penalty |
| **measured toothless guard** | its exclusion pattern matched 0 targets | rules that cannot penalise yet collect a weight |

Result on the full CC0 pool: **14 removals, 95 -> 81 cards.** The five relevance-class removals are
`LB_55952182c95e`, `LB_8925c39346bf`, `LB_bf1449011785`, `LB_e934783fef93` (inert obligations) and
`LB_20ad587cbb47` (the toothless guard that had earned reliability weight **0.8857**).
`grammetarl/cards.py:MEASURED_BAD_ACTOR_CLASSES` now contains all four classes, and G43b checks that
the two independent artifacts agree instead of trusting one filter's vocabulary.

### 32.2 Raising the sample changed the removal list - and that is the point

The previous scan used the script's default `--rows 4000`. Re-measured over **all 8,972** pairs:

| | 4,000-pair sample | full 8,972-pool |
|---|---|---|
| removals | 8 | **14** |
| unweighted full-set professional penalty rate | 82.1% | **76.5%** |
| `LB_353e50a17df4` | WATCH at 0.815 / n=27 | **REMOVED** at 0.900 / n=70 |
| `LB_0007` / `LB_0009` | 0.941 / 0.930 | 1.000 / 1.000 |

A card that had been deliberately **watch-listed rather than removed** for thin support crossed the bar
once support grew. The floor did its job: the same evidence that refused a removal at n=27 granted it at
n=70. Any quoted bad-actor rate must now name the pool size, and the artifact records `pairs`.

### 32.3 The measured effect of relevance filtering on the published label path is **zero**

Both bars were re-run against the new 81-card reward set and reproduced bit-exactly:

| bar | rules | labels | decided checks | false-penalty (unweighted / weighted) |
|---|---|---|---|---|
| 0.65 | 7 | 1,336 | 1,934 | **0.16457286432160803** / 0.18341708542713567 |
| 0.63 | 8 | 2,555 | 3,907 | **0.22293577981651377** / 0.23883792048929664 |

Identical to the 87-card run, because a card that never fires never contributed a decided check. So
relevance filtering is **hygiene for the unweighted reward path and for the reliability table**, not a
correction to the published labels. Stating it the other way round would have sold a card-set change as
a quality improvement.

### 32.4 Both datasets now exist, and the 0.63 one reproduces the published asset

```
data/processed/gated_condv4_rel_minagg065   train 722 / valid 80 / valid_rules_heldout 534
data/processed/gated_condv4_rel_minagg063   train 2183 / valid 243 / valid_rules_heldout 129
```

`063` matches the published `gated_condv3` split exactly (2,183 / 243 / 129), so the published SFT asset
is reproducible from the current card set. Note the inversion in the 0.65 split: at 7 rules, holding one
whole rule out is 534 rows = 40% of the data. Rule-level held-out at a small rule count is not a small
slice, and a "held-out" number computed on it is not comparable to the 0.63 one.

### 32.5 The relevance audit itself had a coverage hole, and fixing it changed the axis

`patterns_of()` read only `cons.value`, but a `source_conditional` constraint carries its target
patterns in `cons.values` and has `value = null`. The six corpus-mined rules - the ones that carry half
the labels in §27 - were therefore **never measured at all**, and a constraint that is skipped reads
exactly like one that was found clean. Fixed:

* all `values` lists are read, for every pattern kind;
* `source_conditional` now also measures its **source guard** against professional *sources*, with a
  third verdict `dead_source_guard` (the cue never appears, so the rule is never applicable);
* constraint kinds this ruler cannot measure (`pos_conditional`, `llm_check`, ...) are emitted as
  `not_measured` rows instead of being skipped, so coverage is auditable.

Re-measured over the 95-card set: **122 rows, 117 live, 4 inert obligations, 1 toothless guard,
0 dead source guards, 33 not_measured.** The hole was real; nothing bad was hiding in it. The earlier
"52 constraints / 47 live" figures were measured on the 87-card reward set and are superseded by the
95-card run (`artifacts/audit/relevance_audit_condv4.json`).



---

## 33. P6.2b - rule-program synthesis measured against the same bar: the fifth closure (2026-12-12)

> **RETRACTED (2026-12-15, see section 35).** The "closed" verdict in this section was produced with an
> oracle ceiling (`max_corpus_fire` 0.05) that rejects the three-axis-certified comparative rule for
> firing on 11.4% of professional sentences. Re-scored under a ceiling calibrated between two named
> rules, the same stored programs give 32.4% [19.1-49.2] advantage spread, not 5.9%. The rollout counts
> and failure tallies below remain valid; the closure does not.


The proposal (P6 plan §7) was to stop scoring translations and start scoring **regex programs written
by the policy**, because a program's reward does not depend on the translator spontaneously making an
error. Two stacks, identical prompt fingerprint `77ea5d1467d0`, k=6 rollouts × 34 cards = 204 programs
each. `scripts/p62b_program_spread.py`, artifacts `artifacts/p62b_spread_*.json`.

### 33.1 The oracle needed three fixes before it could be trusted, and each was a gaming mode I created

1. **Example-copying.** The first oracle (positives + vacuity) was gamed immediately: gemma3 returned a
   400-character alternation of the card's own example phrases - perfect on the examples, ~0 corpus
   firing, admissible. Fixed by **held-out positives**: corpus pairs that the card's own live pattern
   matches, which its examples do not contain, independent of the candidate.
2. **An inert obligation admitted.** The corpus axis was an upper bound, so a program with corpus firing
   **0.000** was admitted - exactly the class §31 removed from the reward set. Fixed: the axis is a
   **band** (`0.002 <= fire <= 0.05`), plus `--require-heldout` so a card without held-out positives is
   reported as unverifiable rather than admittable.
3. **Scoring at one level only.** Every candidate was scored at sentence level, which fails anchored
   token patterns (`^mäin$`) that a human would read as token-level. 27.3% of the programs that failed
   the examples axis were anchored. Fixed with `--level-mode both`. **The fix does not change the
   verdict** (gemma3: 4/204 admitted and binary spread 2.9% at either convention), so the negative is
   not an instrument artifact.

A fourth failure was operational: one model-supplied regex backtracked catastrophically and held the
probe for **2h53m** on a single card. `safe_hits` now bounds every pattern/text-set (3 s) and reports a
budget blow-up as a failed rollout. An unguarded scorer turns a measurement into an outage, and a
pattern's runtime is part of the input distribution when the input is written by a model.

### 33.2 The measurement

| stack | level | binary spread [95% CI] | graded spread | programs admitted | cards with **zero** admitted programs |
|---|---|---|---|---|---|
| qwen3-coder:30b | sentence | 5.9% [1.6-19.1] | 38.2% | 6 / 204 | 32 / 34 |
| qwen3-coder:30b (rerun) | sentence | **0.0%** [0.0-10.2] | 32.4% | 6 / 204 | 33 / 34 |
| gemma3:latest (12B) | sentence | 2.9% [0.5-14.9] | 20.6% | 4 / 204 | 33 / 34 |
| gemma3:latest (12B) | both | 2.9% [0.5-14.9] | 17.6% | 4 / 204 | 33 / 34 |

Reference point, from the translator objective at the same protocol: advantage coverage **6.2%
[2.7-13.8]** (§15.1).

Three things kill it:

* **Admission is all-or-nothing per card.** Where programs get admitted, they get admitted on one card
  (6 admitted / 6 rollouts on the same card), which makes that group's advantage exactly zero, while 32-33
  of 34 cards yield nothing. A GRPO group over k=6 programs therefore has zero advantage in every
  measured regime - the same degenerate group structure that closed the four translator routes.
* **Run-to-run instability at this resolution.** The same stack and settings gave 5.9% then 0.0% binary
  spread. Quoting either point would have been indefensible; the CI is what matters, and it covers the
  translator's number.
* **The graded reward does not rescue it.** Graded spread looks better (17.6-38.2%), but
  `scripts/p62b_reward_consistency.py` re-scores every stored program on two disjoint halves of the
  evidence: the Kendall tau is **undefined on 32 of 34 cards** because the graded rewards are all zero,
  and the split-half binary agreement of 1.000 is agreement on *rejecting everything*. A reward that is
  zero on nearly every program has no ranking to be consistent about.

### 33.3 The diagnostic that is worth more than the verdict

Failure tally over 204 programs (gemma3, both levels): **examples 140**, corpus 43, unparsable 16,
invalid regex 1. The dominant failure is not grammar, and not the vacuity axes: **the model's own regex
does not match the 2-4 target sentences printed in its own prompt.** A 30B code model writes ~15 regexes
per 204 that are syntactically invalid under the production matcher, and copies surface strings rather
than the shape (`tatta|monni|cousin|cou...`, `bonjour|voilà`).

So the binding constraint on the rule-program line is **basic instruction-following over a formal
artifact**, which is a capability problem, not a signal-density problem. It also explains §32 of the
P6.2a result: the oracle admits nothing for 29 of 44 live cards not because the DSL is too small, but
because nothing in the pipeline proposes a candidate that satisfies even the first axis.

### 33.4 What this does and does not close

Closed: **GRPO/Best-of-N over policy-written regex programs at k=6, with these models and this oracle.**
Recorded as gate **G44** so it stays next to the coverage number rather than disappearing into a plan.

Not closed, and now cheaply testable in order:
1. **Few-shot/repair-in-the-loop**: feed the failing examples back and let the model patch its own
   regex; the examples axis is the wall, so a repair loop attacks the actual bottleneck.
2. **Give the model the held-out positives** (as constraints, not as a hidden test). It is currently
   being graded on 40 sentences it never sees.
3. **A different program space** (finite-state templates with slots, or the POS-lite serialisation of
   §18) where matching the examples is easy by construction, so the experiment measures grammar rather
   than regex writing.

If a repair loop cannot move the examples axis above ~80%, the code-synthesis line is closed on
capability grounds and the honest conclusion is the one §9 of the paper already states: the verifiable
object is not the trainable one.


### 33.5 Amendment after the repair / show-heldout regimes (same night, six regimes)

The two levers §33.4 named were run the same night, same 34 cards, k=6, `--level-mode both`, so every
comparison shares one card set and one oracle. `--repair 2` re-prompts once with the failed pattern and
the examples it missed; `--show-heldout 8` prints 8 held-out positives in the prompt (which makes the
held-out axis in-sample, and the artifact records `heldout_axis_is_generalization=false`).

| stack | repair | held-out shown | programs admitted | binary spread [95% CI] | examples-axis pass, first pass → after repair | model calls |
|---|---|---|---|---|---|---|
| gemma3:latest | – | – | 4 | 2.9% [0.5-14.9] | – | 204 |
| gemma3:latest | 2 | – | 5 | 2.9% [0.5-14.9] | 0.216 → 0.319 | 484 |
| gemma3:latest | – | 8 | 5 | 8.8% [2.8-23.4] | 0.216 | 204 |
| qwen3-coder:30b | – | – | 6 / 6 | 5.9% [1.6-19.1] / 0.0% | – | 204 |
| qwen3-coder:30b | 2 | – | 6 → 7 | 5.9% [1.6-19.1] | 0.392 → 0.461 | 429 |
| qwen3-coder:30b | – | 8 | 1 | 2.9% [0.5-14.9] | 0.309 | 204 |
| qwen3-coder:30b | 2 | 8 | 4 → 7 | **11.8% [4.7-26.6]** | 0.343 → 0.412 | 436 |

What this changes, precisely:

* **The examples axis is partly soft.** One repair turn raises it by +9.3 pp (12B) and +6.9 pp (30B) at
  2.1-2.4x the model calls. So "the model cannot match the examples in its own prompt" is not a fixed
  capability floor; feedback helps. That is the honest amendment to §33.3.
* **It does not convert into reward.** Admitted programs move 4→5 and 6→7, `all_admitted_cards` stays 0,
  and the binary spread stays inside the same interval. The zero-advantage group structure survives
  every regime tried: repair, leaked held-out positives, or both.
* **Held-out leakage is not a lever.** It helps on the 12B (4→5) and *hurts* on the 30B (6→1). Opposite
  signs across stacks on identical prompts is the signal not to tune it; it is also the regime where the
  held-out axis stops being a generalization test, so its numbers are weaker evidence by construction.
* **The one regime with real within-group variance** is repair+held-out-leak on the 30B: 27 decisive
  pairs (against 5-8 elsewhere), spread 11.8% [4.7-26.6]. That interval still covers the translator
  objective's 6.2% [2.7-13.8], so it is a **candidate, not a result** - at 27 decisive pairs it is below
  the resolution floor this project set for any directional claim.

Cost of a real test of that candidate, measured rather than guessed: 436 model calls took 247 s on trux
with no GPU used. Raising it to k=16 over all 44 relevance-live cards is ~3,000 calls, roughly 30
minutes on one trux core - it does **not** need the 4xH100 box. What would need H100 is the next step
after a positive spread: an actual optimization run over programs (policy + reference + k rollouts).



---

## 34. The reliability table was a stale measurement, and that — not the admission bar — was deciding the label path (2026-12-13)

I was asked whether relevance should reshape the reliability weights. The honest answer turned out to be
sharper: **the weights were measured by a verifier that no longer exists**, and fixing that changed the
published headline. `scripts/reliability_staleness_check.py` re-derives every positive weight with the
*current* verifier over a strided sample of the CC0 pool and compares.

### 34.1 What staleness looks like

| card | weight in `reliability_condv4.json` | same card, measured now | why the old number existed |
|---|---|---|---|
| `LB_20ad587cbb47` | **0.8857** (31 checks, 0 violations) | **decides nothing** — 0 checks in 8,972 pairs | its exclusion pattern matches no real text, and at the time an unmatched exclusion certified `satisfied`. Precision weighting then crowned the one rule that cannot act |
| `LB_POS_v1_forbidden` | **0.9838** (agreement 0.993 over 11,981) | **weight 0** — decides 79, violates **79/79** | the `agreement_via_verifier` number predates the one-sided-evidence fix: a positional prohibition's *absence* used to count as satisfied. Today only its violations are decidable, and they are all against professionals |
| 5 more cards | positive weight | 0 decided checks | same class |

Across the whole table, **7 of 22 positive-weight rules decide nothing under the verifier that runs**, and
11 of 22 fail a 0.15 tolerance on re-derivation. That is what `G45` now fails on for the legacy table and
passes on the rebuilt one.

Relevance and staleness agree on `LB_20ad587cbb47` from opposite directions — relevance says *the pattern
never fires*, the re-derivation says *so it decides nothing* — and they are complementary: relevance can
see an inert obligation (`LB_8925c39346bf`, a code predicate stored where a regex belongs) that a
low-support audit row hides, while re-derivation catches a rule whose verdict *semantics* changed. Both are
now enforced: `build_reliability_table.py --relevance` zeroes the relevance-inert cards, and G45 catches
everything else.

### 34.2 Two bugs I introduced while building the fix, both silent

1. **A missing `continue` in an `elif` chain.** The branch that *refuses* a pre-fix agreement number fell
   through into the code that writes the row, so the refused card inherited the **previous iteration's**
   `applicable`/`satisfied`. It fabricated `LB_POS_v1_forbidden` a weight of 0.2727 with statistics
   belonging to another card. Diagnosed by printing every row the builder writes.
2. **A prefix sample passed off as a subsample.** My first staleness check read the first 2,000 pairs of a
   pool that is ordered by provenance, then compared them to a full-pool table: `LB_946a24dd25d6` measured
   0.12 on that prefix against 0.39 over the pool, so the check "found" 8 stale rules in a table built
   minutes earlier. Sampling is now strided, and a delta only counts as staleness when the re-derivation
   has ≥50 decided checks — below that a difference is sampling noise, which is now reported separately
   from staleness instead of failing the gate.

Both were silent: exit 0 and a confident table. That is the recurring failure mode in this project, and it
is why the gate, not my reading of the output, is what has to be green.

### 34.3 The consequence: the admission-bar question was an artifact

The open decision was whether the reward bar is 0.63 or 0.65, because `LB_946a24dd25d6` (possessive) sat
between them — 0.6361 admitted at 0.63, refused at 0.65 — and it carries half the labels. Measured with
the current verifier over the full pool instead of the subset audit that produced the old number, its
agreement is **0.6965 at n=1,973** (support 793 → 1,973). It clears 0.65.

| | old table | rebuilt table (`reliability_condv4_v2.json`) |
|---|---|---|
| bar 0.65 | 7 rules, 1,336 labels, FP 0.16457 / 0.18342 | **8 rules, 2,555 labels, FP 0.22294 / 0.23486** |
| bar 0.63 | 8 rules, 2,555 labels, FP 0.22294 / 0.23884 | **8 rules, 2,555 labels, FP 0.22294 / 0.23486** |

The two bars now give **identical** rule sets, labels and false-penalty rates: the discrepancy was never a
protocol choice, it was the stale agreement estimate for one rule. Consequences stated plainly:

* **The headline number changes.** The paper currently claims 1,336 labeled pairs at 16.5% false-penalty
  rate as the 0.65-floor result. That figure came from the stale table. The current measurement is
  **2,555 labeled pairs at 22.3% unweighted / 23.5% weighted**, at both bars, and the paper is being
  corrected back to it — with the mechanism reported, since it is the same class of defect as §30
  (an artifact that did not record its admission bar) and §29 (a formal claim that disagreed with the
  verifier).
* **No dataset rebuild is required.** The published 2,183/243/129 split is the split the current code
  produces at either bar, so the earlier "either the bar or the dataset" dilemma does not arise.
* **Three weights are zeroed by support floor** (`--min-weight-support 30`, same floor as the
  certification gate): a weight earned on one decided check is not an estimate, and it was enough to make
  the staleness check fail and to move a weighted reward by a fifth of a point.

### 34.4 Standing rule

**A reliability weight is a measurement, not an attribute.** Any artifact whose values were produced by
`_check_constraint` must either be regenerated when the verifier's decision semantics change, or be
carried with an explicit marker that it predates them. `--extra-measured` now *refuses* the
pre-one-sided-fix quality artifact (`agreement_via_verifier`) instead of importing it, and tells you to
use `--from-current-scan` — which takes the counts from a scan actually run with the current verifier.



### 33.6 The candidate regime, replicated at k=16: it was sampling noise (2026-12-13)

> **RETRACTED (2026-12-15, see section 35).** "Sampling noise" is correct about the k=6
> point estimate; the closure itself was an oracle artifact, not a property of the objective.

The one regime that looked worth pursuing was repair + held-out leakage on qwen3-coder:30b, which at k=6
gave 11.8% spread [4.7-26.6] on 27 decisive pairs. The translator objective sits at 6.2%, so the interval
covered it but the point estimate was double. That is exactly the situation this project has repeatedly
been burned by, so it was re-run at k=16 (544 programs, 1,191 model calls). A SIGKILL at card 17 of the
first attempt cost three hours, which is why the probe now records a per-card prompt digest
(`prompt_sha1`) and is run in three shards pooled by `scripts/p62b_merge_shards.py`; pooling is exact
because spread, admission and decisive pairs are all per-card properties.

| regime | k | programs admitted | cards yielding any | decisive pairs | binary spread [95% CI] |
|---|---|---|---|---|---|
| repair + leak | 6 | 7 / 204 | 4 / 34 | 27 | 11.8% [4.7-26.6] |
| **repair + leak** | **16** | **9 / 544** | **2 / 34** | **103** | **5.9% [1.6-19.1]** |
| plain | 16 | 10 / 544 | 2 / 34 | 78 | 5.9% [1.6-19.1] |

The candidate does not survive contact with its own sample size: tripling the rollouts moved the point
estimate from 11.8% to 5.9%, landing exactly on the plain-k16 value and on the translator objective's 6.2%.
With 103 decisive pairs this is now the sharpest statement available on this objective, and it says the
rule-program route has **no measurable advantage over the translator objective**, not a doubled one. Two
cards produced every admitted program in both k=16 runs, so the concentration is structural: admission is
a property of the card (does the corpus band admit any pattern at all), not of sampling effort.

Repair still does what §33.5 measured - the examples-axis pass rate rose 0.322 → 0.414 - and still does
not convert: 4 programs admitted on first pass, 9 after repair, on the same two cards.

**Status: closed at k=6 and k=16, in four regimes, on two model stacks.** The remaining untried lever is
§33.4(iii): a program space where matching the examples is easy by construction (slotted templates, or
POS-lite serialisation), which changes what is being asked of the model rather than asking more of it.



---

## 35. The rule-program closure was my instrument, not the objective (2026-12-15)

Sections 33 and 33.6 closed the rule-program route: at k=6 and k=16, four regimes, two stacks, the
advantage spread was 5.9% [1.6-19.1] — "indistinguishable from the translator objective's 6.2%". That
conclusion is **retracted**. It was produced by an oracle whose anti-vacuity ceiling rejected rules for
being *frequent*, and frequency in grammar is coverage, which is the property the reward is supposed to
have.

### 35.1 How I found it

I did not set out to re-open the route. I was testing the last untried lever (§33.4(iii): a program space
where matching the examples is easy) by **removing the model entirely** — mechanical enumeration over a
legible template space, which bounds what any search-based policy could find. It admitted 0 of 34 rules
(`artifacts/audit/p63_template_oracle.json`), which would have closed the route a sixth time.

Before accepting that, I ran the control I owed the oracle: **score each card's own production pattern
through the same four axes.** Held-out positives are *defined* as corpus pairs that pattern matches, so
that axis is satisfiable by construction — if a card cannot pass its own oracle, the oracle is the
problem. It passed **1 of 34**. The binding axis over cards: `examples` 19, `corpus` 12, `held-out` 2
(`artifacts/audit/p63_own_pattern_control.json`).

The `corpus` rejections were the tell. The rules were being rejected as near-constant at a 5% ceiling:

| rule | firing rate on professional sentences | status |
|---|---|---|
| `LB_MIN04_negation_not` (`net`) | **0.208** | a certified cue rule |
| `LB_MIN05_than` (`wéi`) | **0.114** | a certified cue rule |
| `LB_9789dfb15623` (comparative `méi … wéi`) | **0.114** | **three-axis CERTIFIED** |
| `LB_3432e8148f68` | 0.973 | genuinely near-constant |

A ceiling of 0.05 therefore rejects rules this project certified. The closure was an artifact of the
instrument, exactly like the admission-bar case in §34 — a threshold I had chosen by intuition rather
than measurement.

### 35.2 Calibrating the axis against named rules instead of taste

The fix is not to loosen the band — the loose version is also wrong, and I measured that too. At a 0.85
ceiling the oracle re-admits `\b\w*en\b` (firing **0.812**): that is `LB_d121073f582e`, the repo's
reference case of a VACUOUS rule (agreement 1.00, discrimination **5.3%**, "a rule that cannot fail to
penalise", §11). Two published measurements therefore bracket the ceiling, and they are the only honest
way to set it:

* **must pass** — `LB_9789dfb15623`, three-axis certified, fires at 0.114;
* **must fail** — `LB_d121073f582e`, measured vacuous, fires at 0.812.

`scripts/oracle_axis_calibration.py` sweeps the ceiling and reports what each value admits, together with
whether both anchors hold (`artifacts/audit/oracle_axis_calibration.json`, gate **G46**):

| ceiling | programs admitted | cards yielding any | advantage spread [95% CI] | decisive pairs | anchors |
|---|---|---|---|---|---|
| 0.05 *(old default)* | 14 / 544 (2.6%) | 4 / 34 | 11.8% [4.7-26.6] | 174 | **inconsistent** — certified rule rejected |
| 0.10 | 27 / 544 (5.0%) | 6 / 34 | 17.6% [8.3-33.5] | 257 | inconsistent |
| **0.15** | 49 / 544 (9.0%) | 9 / 34 | **26.5% [14.6-43.1]** | 393 | consistent |
| **0.20** | 61 / 544 (11.2%) | 11 / 34 | **32.4% [19.1-49.2]** | 515 | consistent |
| **0.30** | 63 / 544 (11.6%) | 11 / 34 | **32.4% [19.1-49.2]** | 523 | consistent |
| 0.50 | 70 / 544 (12.9%) | 14 / 34 | 41.2% [26.4-57.8] | 618 | consistent |
| 0.85 | 143 / 544 (26.3%) | 18 / 34 | 47.1% [31.4-63.3] | 747 | **inconsistent** — vacuous rule admitted |

The plateau 0.15-0.30 agrees to within 6 pp of spread, so the default is now **0.20**, and the two anchors
are pinned by a test. The same stored programs, no new model calls.

### 35.3 What is now measured, and what is not

**Measured:** under a correctly calibrated corpus axis, the rule-program objective at k=16 produces a
non-zero grammar advantage in **32.4% [19.1-49.2]** of rollout groups with **515 decisive pairs** across
11 of 34 rules, against 5.9% [1.6-19.1] for the translator objective on the same protocol. The intervals
are adjacent, not overlapping; the earlier "identical to the translator objective" is not supportable.
Admission is still concentrated — 11 of 34 rules yield any admissible program — so the objective is not
uniformly richer, only substantially less degenerate than I reported.

**Not measured, and I am not claiming it:** that the resulting gradient improves translation (nothing was
trained); that admitted programs are semantically correct (many are surface-cue matches, e.g. `\bouni\b`
for `without`, `\bméi\s+\w+` for the comparative — right shape, not necessarily right rule); and whether
the remaining binding axis (`examples`, which rejects ~94 programs per shard) is a card-quality problem or
a model problem.

The same measurement also appeared to expose a card-set defect: **19 of 34 cards fail the examples axis
with their own shipped pattern**. *That number is wrong and is corrected in section 36* — it was my
axis, scored ALL-OF over patterns that are an ANY-OF disjunction; the genuine figure is 6, and of those
only one is a card defect at all.

### 35.4 A second instrument bug found on the way, and its own calibration error

While re-scoring, a run stalled on one card with CPU and RAM free. `safe_hits` enforces a wall-clock
budget **between** texts, which cannot save it: a catastrophically backtracking match never returns to
Python, so it is never interrupted. This is why a "2h53m hang" happened *after* I added that budget and
reported the guard as fixed. The only reliable guard is refusal before matching (`unsafe_pattern`,
static detection of nested unbounded quantifiers and unboundedly repeated alternation).

My first version of that guard was itself miscalibrated: it refused **18.9% of stored programs and three
patterns the production card set uses** — the identical error as the corpus band, caught by the identical
method. The final guard refuses 0 of 169 card-set patterns (asserted by a test) and 11.2% of model-written
programs, which are genuinely the catastrophic class or invalid regex. **A guard that rejects real rules is
a measurement error, not a safety margin** — and in this project I have now made that mistake three times:
the corpus band, the blow-up guard, and the `usable` gate's silent `0.0` default.



---

## 36. The card-set "defect" I reported was mostly my axis; the real defect was in normalization (2026-12-15)

In section 35 I recorded a new card-set defect: "19 of 34 cards fail the examples axis using their own
shipped pattern". That number was wrong, and chasing it down produced a larger finding. The audit is
`scripts/card_example_consistency.py` → `artifacts/audit/card_example_consistency.json`.

### 36.1 My own three mis-specifications of the examples axis, in one afternoon

1. **ALL-OF instead of ANY-OF.** A card's inclusion patterns are a disjunction — `^kanner$` OR `^biller$` —
   and each example is legitimately exercised by a different alternative. Requiring a *single* pattern to
   cover *every* example makes almost every card look broken. Re-scored as any-of, the genuine misses
   drop from 19 to **6**.
2. **Discarding examples that merely carry notation.** Grammar books write optional endings as `mäi(n)`,
   gender as a trailing letter (`hiertF`, `säi(n)N`), paradigm lists as `ech / mech / mir`, and context
   omissions as `...`. My first detector called all of these "unusable example" and wrote off 13 cards.
   Stripping the notation instead moved `consistent` from 32 to **42** and eliminated the class.
3. **Treating a card's contrast set as a positive.** `LB_27c64c1f7e4b` is the polite-address rule
   (`Dir/Der/Iech`); its second example is the *informal* set `du / de / dech`, which the rule exists to
   exclude. Demanding that the card's patterns cover it is simply a wrong question.

I stopped there rather than writing a fourth heuristic, because a rule that separates these correctly
would be fitted to these few cards — the failure mode this project keeps hitting. The conclusion is about
the **axis, not the cards**: grammar-book examples cannot gate a card. Any axis that reads them must be
corpus-derived (the held-out axis is), and `examples_unreliable` is now reported as a flag, never as a
retirement.

### 36.2 What survived: one card removed by measurement, not by name

Exactly one card is retired, on a criterion that never names it: a pattern with **no anchors, no word
boundaries and no character classes that nevertheless matches more than half of unrelated professional
sentences**. `LB_430c8fe9970a` carries `den|en` and fires on **91%** of the corpus, while its rule (loan-
words take masculine gender) is about inflection, which no surface alternation of two substrings can
express. Reward set 81 → 80 in `data/rules/mbg_cards_condv4_reward_repaired.jsonl`.

The threshold is deliberately loose (0.50), because the mistake of section 35 was rejecting *frequent*
rules; frequency alone is not the defect, specificity-free frequency is.

### 36.3 My own repair, rejected by my own instrument

Two article cards needed the proclitic realisation (`d'Sara`) added to space-based patterns
(`(^|\s)de\s+word`). I wrote the repair, then priced every pattern it introduced against the calibrated
band from section 35:

| card | pattern added | corpus firing | verdict |
|---|---|---|---|
| `LB_34e781490e7b` | `(^|\s)(de\|den\|dat\|dem\|der\|d)'[A-Za-zÀ-ÿ]` | **0.385** | **rejected**, rolled back — it names the entire elided-article system, not this rule |
| `LB_ab00cf7fe49b` | `^de'\s*[A-Za-zÀ-ÿ]`, `^den'\s*…`, `^d'\s*…` | **0.101** | accepted, in band |

The repair is now gated by the same ceiling used everywhere else, and a rejected repair rolls back to a
pristine copy captured before any mutation. I had written a pattern to satisfy an axis and the anti-junk
threshold I built caught it — which is the instrument being useful rather than inconvenient.

### 36.4 The actual defect: the corpus has no ASCII apostrophes

Why did my proclitic repairs first appear to fire on **nothing**? `normalize_text` never folded typographic
quotes, and the licensed CC0 pool uses U+2019 exclusively: **4,420 occurrences of `’`, zero ASCII `'`,
present in 3,364 of 8,972 professional sentences (37.5%)**. Every constraint written with a literal
apostrophe — which is how elision is written, and Luxembourgish elides constantly (`d’KI`,
`d’Méiglechkeet`) — silently matched nothing. I very nearly recorded "the proclitic article is absent from
this corpus" while the corpus contains the form outright. This is the same species as section 34: a
measurement made through an instrument whose actual behaviour I had assumed.

The fold is now in `normalize_text` (U+2019/U+2018 → `'`, U+201C/U+201D → `"`). Its effect, measured rather
than asserted:

| quantity | before fold | after fold |
|---|---|---|
| decided checks, full-pool audit (95 cards) | 28,100 | **32,058** (+3,958, +14.1%) |
| certified `usable` rules | 8 | **8** (same set, no gain, no loss) |
| published label path: labels / checks / FP (both bars) | 2,555 / 3,907 / 0.22294 | **2,555 / 3,907 / 0.22294** (bit-identical) |

So the fold is real and corpus-wide, and it changes nothing that is currently published: the eight certified
rules simply do not use literal-apostrophe patterns. I state it that way because the tempting version of
this finding — "we were blind to 37.5% of the corpus" — is true of the corpus and false of the headline,
and the difference is the whole point.

Per the standing rule from section 34, changing what the verifier decides invalidates every weight
measured before it. The staleness guard caught this on its own: G45 failed the pre-fold artifact with
`recorded validator_sha256=d91a471024583b41, current 367845409f39b178`, which is precisely the behaviour
it was written to have. Weights rebuilt as `data/rules/reliability_condv4_v3.json` (36 rules, 14 positive,
**0 stale** on re-derivation).

### 36.5 Two bugs in my own tooling, found by running it

- G45 emitted **twice** in the gate table: the sha-mismatch branch fell through into the normal verdict.
  A guard that reports itself twice is a guard nobody trusts; now a single emission.
- A gate crashed the entire table with `KeyError: 'progs'` by assuming an artifact's schema. A gate must
  never be able to take down the run that is checking it — the field is now read defensively.

Gates after this section: main **PASS=39 FAIL=3 WARN=16**, the three FAILs still G21, G24, G31. 76 tests.
