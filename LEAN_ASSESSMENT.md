# Lean for grammar-rule checking: what it can carry here, measured against our own artifacts

Position taken up front. **Lean is worth keeping as a checker of the rule artifacts, and is not worth
using as a grammar of Luxembourgish.** Those are different projects with different costs, and our own
numbers say which one paid.

## 1. What we already ran, and what it actually bought

From `artifacts/lean_condv4/` (branch `p6-lean-verified-grammar`):

| measurement | value |
|---|---|
| cards / constraints | 95 / 136 |
| constraints in the decidable fragment | **60** (65 out-of-fragment; 58 are simply "not a regex constraint") |
| cards with a formalizable obligation | **15** |
| kernel cases proved | **30 / 30** |
| applicability guards decided | **16 / 16** (`\b` and `(?!`/`(?=` folded into the DFA; lookbehind, anchors inside assertions and nesting refused by name) |
| pairwise conflicts found | **5** |
| "provably unsatisfiable" cards | **3 → 0** after retraction |

The two findings that paid came from Lean-adjacent machinery **pointed at the rules, not at sentences**:
the pair-conflict check, and the guard that replays every static verdict against real corpus targets
through the production verifier. That guard retracted our own three unsatisfiability certificates
(evidence §29): the formal layer resolved an unlabelled pattern's level as whole-sentence while the
verifier resolves it token-wise, so card obligations were built by intersecting per-token languages — a
question no card ever asked. Root causes were a scope split, an un-normalised anchor compiling to the
empty language, and one constraint value that was source code, not a pattern.

Note what the kernel did in that episode: it was **right, and useless**. `30/30` held throughout. One
certificate was even `witness='null'` for a card whose constraint value is the literal string `null` —
the kernel correctly proved a string matches `null`, while in production that rule means "penalise any
translation containing the substring null" and never fires. **Kernel-valid is not meaningful in
isolation.** That single fact is the strongest argument in this whole note.

## 2. Why a Lean-encoded Luxembourgish grammar would not move the ceiling

Three measured results, all independent of proof quality:

1. **The failure is representational, not deductive.** Instrument ceiling probe: substituting an external
   German UD verb inventory drives instrument blindness 0.296 → 0.007, and held-out agreement for the
   verb-first rule *falls* 0.900 → 0.723. Coverage and agreement move in opposite directions. A more
   trustworthy prover over the same representation buys the same wrong thing.
2. **Verb-second is not decidable at the granularity we operate at.** The language counts constituents; a
   punctuation-delimited token span puts a finite verb at index four inside a grammatical clause. Encoding
   constituency in Lean means writing a parser, and that parser's correctness is then the unverified thing
   the proofs rest on.
3. **The applicability axis is where rules actually fail, and it is not a proof problem.** Phenomenon base
   rate 5.3%; compiled predicate micro-precision 0.041 bulk / 0.347 hand-authored / 0.50–0.57 for
   source-side conditions. Nothing about the *consequence* clause was unsound — the applicability test was
   wrong. Lean cannot repair a predicate that does not correspond to the language.

To use Lean as a grammar you would have to hand-write Luxembourgish morphology and validate that
morphology. Validation is exactly what we have been doing all along — against professional translations —
and the proofs would sit on top of it without adding anything: the soundness you gain is about your
encoding, and the encoding is the part that is uncertain.

## 3. What Lean genuinely earns its keep on

Ordered by cost, cheapest first. All of these check *artifacts about rules*, which is the class where our
two retractions actually came from.

1. **Decidability + non-vacuity of the artifact we already run.** Already built and already paying:
   dead pattern / vacuous exclusion / universal obligation / unsatisfiable obligation / pair conflict, plus
   guard satisfiability. Cost is now near-zero because it runs in the build.
2. **A differential proof between the formal semantics and the production matcher.** We have the empirical
   version: 41 patterns × 3,000 corpus strings, **0 disagreements** with `re.search`
   (`artifacts/audit/wordboundary_differential.json`), 16/16 guards decidable. The Lean version would
   prove the two semantics agree instead of sampling that they agree — and that is the only kind of
   guarantee that transfers, because the §29 failure was precisely a semantics mismatch. This is the
   highest-value item on the list.
3. **Proof-carrying rule repair.** Given a conflict or an inert obligation, synthesise a minimal edit that
   removes it and prove the edit resolves it. We already do a manual version: the possessive rule was
   fixed by hand after violation decomposition showed `their` admits both `aer-` and `hir-` variants, so
   possessor *number* is undecidable for 3rd-person plural while `our → eis-` is decidable
   (agreement 0.64 → 0.74 at n=1,180, discrimination 95.2%). That decomposition is a small, checkable
   lemma — exactly the shape Lean handles.
4. **A certified subset language for program synthesis.** If the rule-program line (evidence §35, §36)
   keeps running, have it emit constraints in a fragment whose semantics is *defined* in Lean rather than
   regex-with-implicit-anchors. Then "near-constant" and "inert" stop being thresholds we calibrate
   against named witnesses (§35's fix) and become decidable properties of the program. This is the one
   place where Lean could change the experiment rather than audit it afterwards.

## 4. A bounded test that would settle whether the grammar-encoding route is worth anything

Don't build the grammar. Pick **one** phenomenon — the possessive, since it is the only rule where we had
to reason out a paradigm by hand — and encode just that as a small Lean transducer over a token lattice:
source number → allowed target paradigm, including the `aer/hir/eis` ambiguity as an explicit
*non-determination* rather than a bug. Then check the one number that matters: does the certified
agreement reproduce the measured **0.6965 at n=1,973**?

- If yes: Lean reproduces the measurement, and the interesting consequence is that the *ambiguity* is
  expressible as non-determinacy — which is precisely the thing our verifier has to abstain on, and the
  thing the §29 scope bug conflated.
- If no: the encoding is wrong, and we learn that at the cost of one afternoon instead of one grammar.

## 5. Bottom line

Keep Lean where it has already caught two of my own errors: as a **static consistency layer over the rule
artifacts**, and (worth doing next) as a **proof that the formal semantics and the production matcher
agree**. Do not spend it on a Luxembourgish grammar — the measurements say the missing thing is
morphology/constituency representation and source-side applicability, and a better prover over a wrong
representation gives you a more trustworthy wrong answer.

Everything in this note is from tracked artifacts: `artifacts/lean_condv4/{summary.txt,certificates.lean}`,
`artifacts/audit/wordboundary_differential.json`, `artifacts/audit/pos_tagger_ceiling.json`,
`artifacts/audit/reliability_condv4_v3.json`, evidence sections 29, 31, 34, 35, 36.
