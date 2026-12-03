"""Package exports.

The PDF-extraction entrypoint is resolved lazily on purpose: `pipeline` imports PyMuPDF (`fitz`), and the
consumers that never touch a PDF - the verifier, the reward, the dataset builder, the SFT/RL entrypoints,
and any verl environment - should not have to install a PDF library to `import grammetarl`. Same reason
`run_grpo.py` imports verl lazily.
"""
from __future__ import annotations

from .schema import MBGCard, RuleConstraint, RuleDependency, RuleExample, SourceInfo
from .cards import load_cards
from .example_agent import ExampleAgent
from .index import RuleIndex
from .validator import TranslationVerifier
from .workspace import WorkspacePaths, get_workspace_paths, resolve_namespace, resolve_project_root

_LAZY_PIPELINE = {"build_mbg_from_pdf"}

__all__ = [
    "MBGCard",
    "RuleConstraint",
    "RuleDependency",
    "RuleExample",
    "SourceInfo",
    "ExampleAgent",
    "build_mbg_from_pdf",
    "load_cards",
    "RuleIndex",
    "TranslationVerifier",
    "WorkspacePaths",
    "get_workspace_paths",
    "resolve_namespace",
    "resolve_project_root",
]


def __getattr__(name: str):
    if name in _LAZY_PIPELINE:
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
