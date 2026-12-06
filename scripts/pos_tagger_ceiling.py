#!/usr/bin/env python3
"""Does an INDEPENDENT POS tagger break the POS-lite finite-verb ceiling on Luxembourgish?

POS-lite finds a finite verb in only ~70 % of target sentences, and both frame induction and
morphological paradigm completion are saturated (artifacts/audit/poslite_lexicon_ceiling.json). The
open question is whether that ceiling is an artifact of a hand-built lexicon or a property of surface
information itself. This probe answers it with a third-party instrument: spacy's German UD model, the
closest public proxy, since Luxembourgish has none.

Three measurements, in increasing order of meaning:
  coverage      how often each instrument sees a finite verb on the SAME sentences;
  substitution  the tagger's finite TYPE set, learned on the FIT half only, swapped into POS-lite and
                the structural constraints re-scored on the HELD-OUT half by the same probe the
                lexicon A/B used (scripts/poslite_lexicon_ab.py -> scripts/p3_lite_probe.py);
  disagreement  mechanical classes only, because a German model mislabels Luxembourgish forms and
                counting that as coverage would launder proxy error into an instrument gain.

The tagger never runs inside the repo interpreter: scripts/tagger_spacy.py re-invokes itself under
/raid/yewei/.venvs/gm-tag. grammetarl stays dependency-free so every stored artifact remains
verifiable without a downloaded model.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from grammetarl import poslite as PL  # noqa: E402

NON_VERB_CLASSES = ("DET", "POSS", "ADP", "NUM", "CONJ_SUB", "CONJ_COORD", "COMP")
STRUCTURAL = ("S2_subord_verb_final", "S3_neg_after_finite", "S4_v1_only_if_question")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def tag(targets: list[str], tagger_python: str, model: str) -> list[list[dict]]:
    """One JSON array per sentence, produced by the tagger venv through a subprocess."""
    driver = ROOT / "scripts" / "tagger_spacy.py"
    out: list[list[dict]] = []
    for i in range(0, len(targets), 4000):
        chunk = targets[i:i + 4000]
        p = subprocess.run([tagger_python, str(driver), "--inner", "--model", model],
                           input="\n".join(chunk) + "\n", capture_output=True, text=True,
                           timeout=14400)
        if p.returncode != 0:
            raise SystemExit(f"tagger subprocess failed: {p.stderr[-500:]}")
        lines = p.stdout.splitlines()
        if len(lines) != len(chunk):
            raise SystemExit(f"tagger misalignment: {len(lines)} lines for {len(chunk)} sentences")
        out.extend(json.loads(l) for l in lines)
    return out


def poslite_sees_finite(text: str) -> bool:
    toks = PL.split_tokens(text)
    return any(PL.is_finite(t) for t in toks) or "FINITE" in PL.tag_tokens(toks)


def _audit(recs: list[dict], finite_of) -> str:
    """Mechanical class for one disagreement row. Never a guess about Luxembourgish."""
    non_verb: set[str] = set()
    for cls in NON_VERB_CLASSES:
        non_verb |= {w.lower() for w in (getattr(PL, cls, None) or set())}
    known_verb = {w.lower() for w in PL.AUX} | {w.lower() for w in PL.EXTRA_FINITE}
    for r in recs:
        if not finite_of(r, True):
            continue
        tok = r["tok"].lower()
        if tok in non_verb:
            return "tagger_called_a_closed_class_word_a_verb"      # certain proxy error
        if tok in known_verb:
            return "confirms_a_form_POS_lite_already_knows"
        return "new_candidate_form"
    return "tagger_saw_no_finite_verb"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--fit", type=int, default=24000)
    ap.add_argument("--model", default="de_core_news_sm")
    ap.add_argument("--tagger-python", default="/raid/yewei/.venvs/gm-tag/bin/python")
    ap.add_argument("--out", default="artifacts/audit/pos_tagger_ceiling.json")
    ap.add_argument("--audit-n", type=int, default=25)
    a = ap.parse_args()

    ab = _load("poslite_lexicon_ab")             # production probe + its evaluate()
    finite_of = _load("tagger_spacy").finite_ud  # one finite reading, shared, never re-defined
    rows = [json.loads(l) for l in (ROOT / a.pairs).read_text("utf-8").splitlines() if l.strip()]
    fit_n = a.fit
    fit, held = rows[:fit_n], rows[fit_n:]
    targets = [r["tgt_ref"] for r in rows]
    recs = tag(targets, a.tagger_python, a.model)
    if len(recs) != len(rows):
        raise SystemExit("tagger row count != pair count")

    def cov(idx: range) -> dict:
        n = len(idx)
        return {
            "n": n,
            "poslite_finite": round(sum(1 for i in idx if poslite_sees_finite(targets[i])) / n, 4),
            "tagger_strict_finite":
                round(sum(1 for i in idx if any(finite_of(r, True) for r in recs[i])) / n, 4),
            "tagger_any_verb":
                round(sum(1 for i in idx if any(finite_of(r, False) for r in recs[i])) / n, 4),
        }

    shipped = set(PL.EXTRA_FINITE)
    before = ab.evaluate(held, shipped)
    tagger_lex: set[str] = set()
    for i in range(fit_n):
        tagger_lex |= {r["tok"].lower() for r in recs[i] if finite_of(r, True)}
    after = ab.evaluate(held, tagger_lex)
    PL.set_extra_verbs(shipped)                  # leave the shipped instrument intact

    disagree = [i for i in range(len(rows))
                if not poslite_sees_finite(targets[i])
                and any(finite_of(r, True) for r in recs[i])]
    classes = collections.Counter(_audit(recs[i], finite_of) for i in disagree)
    examples = [{"src": rows[i]["src"], "tgt": targets[i],
                 "tagger_verb_tokens": [r["tok"] for r in recs[i] if r["pos"] == "VERB"],
                 "class": _audit(recs[i], finite_of)}
                for i in disagree[:a.audit_n]]

    gains = {n: round(after[n]["agree"] - before[n]["agree"], 4) for n in STRUCTURAL}
    out = {
        "instrument_identity": PL.LOADED_LEXICON,
        "tagger": f"spacy {a.model} (German UD; proxy because Luxembourgish has no public model)",
        "coverage_all": cov(range(len(rows))),
        "coverage_fit": cov(range(fit_n)),
        "coverage_heldout": cov(range(fit_n, len(rows))),
        "tagger_finite_types_learned_on_fit": len(tagger_lex),
        "heldout_before": {k: before[k] for k in ab.CONSTRAINTS},
        "heldout_after": {k: after[k] for k in ab.CONSTRAINTS},
        "agreement_delta": gains,
        "governed_delta": {n: after[n]["n"] - before[n]["n"] for n in STRUCTURAL},
        "blind_rate_before": round(1 - before["targets_with_finite_rate"], 4),
        "blind_rate_after": round(1 - after["targets_with_finite_rate"], 4),
        "disagreement_audit": {"n": len(disagree), "classes": dict(classes), "examples": examples},
        # A gain on one constraint while another collapses is not a better instrument: it is
        # the proxy mislabelling Luxembourgish forms, which the disagreement audit counts.
        "verdict": ("not_broken" if max(gains.values()) >= 0.01 and min(gains.values()) >= -0.01
                    else "no_gain_ceiling_is_not_a_lexicon_artifact"),
        "notes": [
            "the shipped lexicon file and grammetarl/poslite.py were NOT modified: the tagger type "
            "set is passed in-memory to set_extra_verbs for this measurement, then restored",
            "grammetarl never imports the tagger; the tagger runs in a separate venv through a "
            "subprocess (scripts/tagger_spacy.py --inner)",
            "the German model is a proxy, so coverage that does not survive substitution on the "
            "held-out half is proxy error, not instrument gain",
            "before = shipped 32-type lexicon; after = tagger finite types learned on the fit half "
            "only; both scored by the same probe scripts/poslite_lexicon_ab.py uses",
        ],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", "utf-8")

    print(f"instrument={PL.LOADED_LEXICON}  tagger={a.model}")
    for k in ("coverage_all", "coverage_heldout"):
        print(f"{k:17} {out[k]}")
    print(f"tagger finite types learned on fit: {out['tagger_finite_types_learned_on_fit']}")
    for c in STRUCTURAL:
        b, af = out["heldout_before"][c], out["heldout_after"][c]
        print(f"  {c:24} before n={b['n']:5d} agree={b['agree']:.4f}   "
              f"after n={af['n']:5d} agree={af['agree']:.4f}   delta={gains[c]:+.4f}")
    print(f"targets_with_finite  before={before['targets_with_finite_rate']:.4f}  "
          f"after={after['targets_with_finite_rate']:.4f}")
    print(f"disagreements={len(disagree)}  classes={dict(classes)}")
    print(f"verdict={out['verdict']}  -> {a.out}")


if __name__ == "__main__":
    PL.load_shipped_lexicon()
    main()
