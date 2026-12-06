#!/usr/bin/env python3
"""Independent-POS instrument: tag sentences with a German UD model (spacy de_core_news_sm).

Two roles, one file, selected by a flag, so the boundary is explicit:

  (default)  REPO side. Reads one sentence per line on stdin and prints one JSON array per line.
             It re-invokes THIS file under the tagger venv with --inner, so grammetarl never
             imports a tagger and the tagger never imports grammetarl. The shipped instrument stays
             dependency-free on purpose: an optional heavyweight dependency inside the reward path
             would make every stored artifact unverifiable without that dependency.
  --inner    TAGGER side. Runs inside /raid/yewei/.venvs/gm-tag, loads the German UD model, and
             prints one JSON array per input line: [{"tok","pos","feat"}].

German is the proxy because Luxembourgish has no public UD model; that limitation is part of the
measurement and is echoed into the artifact.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys


FINITE_MOODS = {"Ind", "Sub", "Imp", "Cnd"}


def is_finite_ud(rec: dict, strict: bool) -> bool:
    """strict: the UD finite-verb reading (VerbForm=Fin). non-strict: any token the model calls VERB."""
    if rec.get("pos") != "VERB":
        return False
    if not strict:
        return True
    feat = rec.get("feat") or {}
    if feat.get("VerbForm") == "Fin":
        return True
    return bool(feat.get("Mood")) and feat.get("VerbForm") not in ("Inf", "Part", "Ger")


def inner(a: argparse.Namespace) -> None:
    import spacy

    nlp = spacy.load(a.model, disable=["parser", "lemmatizer"])
    for line in sys.stdin:
        line = line.rstrip("\n")
        if not line.strip():
            print("[]")
            continue
        print(json.dumps(
            [{"tok": t.text, "pos": t.pos_, "feat": t.morph.to_dict()} for t in nlp(line)],
            ensure_ascii=False))


def outer(a: argparse.Namespace) -> None:
    sentences = [l.rstrip("\n") for l in __import__("sys").stdin]
    for i in range(0, len(sentences), a.batch_lines):
        chunk = "\n".join(sentences[i:i + a.batch_lines])
        p = __import__("subprocess").run(
            [a.tagger_python, __file__, "--inner", "--model", a.model],
            input=chunk + "\n", capture_output=True, text=True, timeout=7200,
        )
        if p.returncode != 0:
            raise SystemExit(f"tagger subprocess failed: {p.stderr[-400:]}")
        lines = p.stdout.splitlines()
        if len(lines) != len(sentences[i:i + a.batch_lines]):
            raise SystemExit(
                f"tagger returned {len(lines)} lines for "
                f"{len(sentences[i:i + a.batch_lines])} sentences; refusing to misalign rows")
        for line in lines:
            print(line)


def finite_ud(rec: dict, strict: bool) -> bool:
    """strict: the UD finite reading. non-strict: anything the model calls a VERB."""
    if rec.get("pos") != "VERB":
        return False
    if not strict:
        return True
    feat = rec.get("feat") or {}
    if feat.get("VerbForm") == "Fin":
        return True
    return bool(feat.get("Mood")) and feat.get("VerbForm") not in ("Inf", "Part", "Ger")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inner", action="store_true",
                    help="tagger role: runs under the tagger venv and loads spacy")
    ap.add_argument("--model", default="de_core_news_sm")
    ap.add_argument("--tagger-python", default="/raid/yewei/.venvs/gm-tag/bin/python")
    ap.add_argument("--batch-lines", type=int, default=512)
    a = ap.parse_args()

    if a.inner:
        inner(a)
    else:
        outer(a)
