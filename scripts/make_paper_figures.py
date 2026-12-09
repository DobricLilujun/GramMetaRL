#!/usr/bin/env python
"""Generate the paper's figures from TRACKED artifacts only.

Every number drawn here is re-read from a committed JSON artifact; nothing is typed by hand.
The script also writes paper/Figures/figure_data.json so the prose in the paper can be diffed
against the same source of truth (the rule we apply to the README applies to the paper).

Run:
  /raid/yewei/.venvs/gm-plot/bin/python scripts/make_paper_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / "artifacts" / "audit"
P1 = ROOT / "artifacts" / "p1"
FIG = ROOT / "paper" / "Figures"
FIG.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colour-blind-safe palette, deliberately no default purple/teal gradient
C = {
    "keep": "#0072B2",
    "drop": "#D55E00",
    "grey": "#6B6B6B",
    "light": "#B9B9B9",
    "green": "#009E73",
    "orange": "#E69F00",
    "violet": "#56B4E9",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "savefig.bbox": "tight",
    "mathtext.fontset": "cm",
})


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def despine(ax, keep_bottom=True, keep_left=True):
    for side, on in (("top", False), ("right", False), ("bottom", keep_bottom), ("left", keep_left)):
        ax.spines[side].set_visible(on)


def short(cid: str) -> str:
    """Readable short label for a card id."""
    name = {
        "LB_9789dfb15623": "comparative",
        "LB_946a24dd25d6": "possessive",
        "LB_MIN01_comp_that": "comp-that",
        "LB_MIN02_cond_if": "if-clause",
        "LB_MIN03_every_each": "every-each",
        "LB_MIN04_negation_not": "negation",
        "LB_MIN05_than": "than",
        "LB_MIN06_without": "without",
        "LB_MIN07_superlative": "superlat.",
        "LB_d121073f582e": "-en plural",
        "LB_374581869ba8": "1sg present",
        "LB_e51077fe7961": "pronoun case",
        "LB_27c64c1f7e4b": "polite addr.",
        "LB_363a21684c8f": "een-front",
        "LB_2ebda66afe75": "kinship borrow",
        "LB_55471d5dc4b4": "n=1 probe",
        "LB_POS_v1_forbidden": "V1 (struct.)",
        "LB_POS_negation_after_finite": "neg-after-fin.",
    }.get(cid)
    if name:
        return name
    return cid.replace("LB_", "")[:12]


DATA: dict = {}


# --------------------------------------------------------------------------------------
# Figure 1 - the certification plane: agreement vs movement discrimination
# --------------------------------------------------------------------------------------
def fig_certification() -> None:
    q = load(AUD / "rule_quality_poslite_merged.json")
    fig, ax = plt.subplots(figsize=(3.35, 1.9))
    classes = {"usable": ([], [], []), "provisional": ([], [], []),
               "cannot-bite": ([], [], []), "self-restating": ([], [], []),
               "below-floor": ([], [], [])}
    rows = []
    for cid, v in q.items():
        agree, disc = v.get("agreement"), v.get("discrimination")
        n, tested = v.get("n_agreement") or 0, v.get("perturbations_tested") or 0
        if disc is None:
            continue
        if v.get("predicate_restates_constraint"):
            cls = "self-restating"
        elif v.get("usable"):
            cls = "usable"
        elif agree is not None and agree >= 0.65 and (disc or 0) < 0.5:
            cls = "cannot-bite"
        elif agree is not None and agree < 0.65:
            cls = "below-floor"
        else:
            cls = "provisional"
        x = 0.60 if agree is None else agree
        y = disc
        size = 26 + 22 * min(6, (n or 1) ** 0.42)
        classes[cls][0].append(x)
        classes[cls][1].append(y)
        classes[cls][2].append(size)
        rows.append({"id": cid, "label": short(cid), "class": cls, "agreement": agree,
                     "n_agreement": v.get("n_agreement"), "discrimination": disc,
                     "perturbations_tested": v.get("perturbations_tested"),
                     "usable": bool(v.get("usable")), "provisional": bool(v.get("provisional")),
                     "self_restating": bool(v.get("predicate_restates_constraint"))})

    style = {
        "usable": (C["keep"], "o", True),
        "provisional": (C["orange"], "o", False),
        "cannot-bite": (C["grey"], "^", True),
        "self-restating": (C["drop"], "s", True),
        "below-floor": (C["light"], "x", False),
    }
    for cls, (xs, ys, ss) in classes.items():
        if not xs:
            continue
        col, mk, filled = style[cls]
        ax.scatter(xs, ys, s=ss, marker=mk,
                   facecolors=col if (filled or mk == "x") else "none",
                   edgecolors=col, linewidths=0.8, zorder=3)
    # gate floors
    ax.axvline(0.65, ls=(0, (3, 2)), lw=0.7, c=C["grey"], zorder=2)
    ax.axhline(0.50, ls=(0, (3, 2)), lw=0.7, c=C["grey"], zorder=2)
    ax.text(0.655, 0.035, "agreement floor", fontsize=6.5, color=C["grey"], rotation=90)
    ax.text(0.035, 0.515, "discrimination floor", fontsize=6.5, color=C["grey"])
    # label the members of each class that matter
    labels = [("LB_9789dfb15623", 4, 6), ("LB_946a24dd25d6", -6, -14),
              ("LB_MIN02_cond_if", 6, 4), ("LB_d121073f582e", 6, 6),
              ("LB_27c64c1f7e4b", 4, -12), ("LB_MIN04_negation_not", -10, 8),
              ("LB_363a21684c8f", 6, -4)]
    pos = {(v.get("agreement") if v.get("agreement") is not None else 0.60): k
           for k, v in q.items()}
    for cid, dx, dy in labels:
        v = q.get(cid)
        if not v or v.get("discrimination") is None:
            continue
        x = 0.60 if v.get("agreement") is None else v["agreement"]
        ax.annotate(short(cid), (x, v["discrimination"]), textcoords="offset points",
                    xytext=(dx, dy), fontsize=6.3, color=C["grey"])
    ax.set_xlabel("agreement with professional translations")
    ax.set_ylabel("movement discrimination")
    ax.set_xlim(0.55, 1.03)
    ax.set_ylim(-0.03, 1.10)
    despine(ax)
    handles = [Line2D([], [], marker=style[k][1], ls="none", markerfacecolor=style[k][0],
                      markeredgecolor=style[k][0], fillstyle="full" if style[k][2] else "none",
                      markersize=5, label=lbl)
               for k, lbl in (("usable", "certified (usable)"), ("provisional", "provisional"),
                              ("cannot-bite", "high agreement, cannot bite"),
                              ("self-restating", "predicate restates constraint"),
                              ("below-floor", "agreement below floor"))]
    leg = ax.legend(handles=handles, loc="lower left", frameon=False, handlelength=1.1,
                    borderaxespad=0.2, labelspacing=0.3)
    for h in leg.legend_handles:
        h.set_markersize(5)
    fig.savefig(FIG / "fig_certification.pdf")
    plt.close(fig)
    DATA["certification"] = rows


# --------------------------------------------------------------------------------------
# Figure 2 - teachability: does THIS policy err more than the professional reference?
# --------------------------------------------------------------------------------------
def fig_teachability() -> None:
    t = load(AUD / "rule_teachability_table.json")
    rows = []
    for cid, v in t["rules"].items():
        st = (v.get("per_stratum") or {}).get("card_independent")
        if not st:
            continue
        pol, ref = st.get("policy") or {}, st.get("reference") or {}
        if not pol or not ref:
            continue
        rows.append({"id": cid, "label": short(cid), "gap": st.get("gap"),
                     "p": st.get("fisher_p_prompt_level"), "verdict": st.get("verdict"),
                     "policy": pol, "reference": ref})
    rows.sort(key=lambda r: (r["gap"] if r["gap"] is not None else -99), reverse=True)

    fig, ax = plt.subplots(figsize=(3.35, 2.2))
    ys = list(range(len(rows)))
    for i, r in enumerate(rows):
        for d, col, mk in (("policy", C["keep"], "o"), ("reference", C["drop"], "s")):
            v = r[d]
            ci = v.get("ci95") or [v["rate"], v["rate"]]
            ax.plot([ci[0], ci[1]], [i, i], lw=1.0, c=col, zorder=2)
            ax.plot([v["rate"]], [i], marker=mk, ms=3.6, c=col, zorder=3)
        g = r["gap"]
        txt = f"{g:+.2f}" if g is not None else "n/a"
        if (r["p"] or 1) < 0.05:
            txt += "*"
        ax.text(1.02, i, txt, fontsize=6.6, va="center", color=C["grey"])
    ax.axvline(0.0, lw=0.7, c=C["grey"], ls=(0, (2, 2)))
    ax.set_yticks(ys)
    ax.set_yticklabels([r["label"] for r in rows])
    ax.set_xlabel("violation rate on governed outputs "
                  "(blue = policy, red = professional reference)")
    ax.set_xlim(-0.02, 1.0)
    ax.tick_params(axis="y", length=0)
    despine(ax, keep_left=True)
    ax.text(1.02, len(rows) - 0.2, "gap", fontsize=6.6, color=C["grey"], ha="left")
    fig.savefig(FIG / "fig_teachability.pdf")
    plt.close(fig)
    DATA["teachability"] = [{"id": r["id"], "label": r["label"], "gap": r["gap"],
                             "p_prompt_level": r["p"], "verdict": r["verdict"],
                             "policy": {k: r["policy"][k] for k in ("violated", "governed", "rate")},
                             "reference": {k: r["reference"][k] for k in ("violated", "governed", "rate")}}
                            for r in rows]


# --------------------------------------------------------------------------------------
# Figure 3 - the placebo control that closes the pairwise route
# --------------------------------------------------------------------------------------
def fig_placebo() -> None:
    d = load(AUD / "pairwise_placebo_control.json")
    stacks = d["stacks"]
    order = [("identity", "identity\n(no edit)"), ("error", "grammar error\n(V1 fronting)"),
             ("placebo", "placebo\n(word shuffle)")]
    names = list(stacks.keys())
    fig, ax = plt.subplots(figsize=(3.35, 1.85))
    w = 0.36
    for j, (key, label) in enumerate(order):
        vals, err = [], []
        for name in names:
            m = stacks[name]["margins"].get(key) or {}
            vals.append(m.get("mean_margin", 0.0))
            err.append((m.get("mean_margin", 0.0) - m.get("median_margin", 0.0)) / 2)
        xs = [i + (j - 1) * w for i in range(len(names))]
        col = [C["light"], C["keep"], C["grey"]][j]
        ax.bar(xs, vals, width=w * 0.92, color=col, edgecolor="none")
        for x, v in zip(xs, vals):
            ax.text(x, v + 3.5, f"{v:.0f}", ha="center", fontsize=6.6, color=C["grey"])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(["base policy", "policy + SFT"][: len(names)])
    ax.set_ylabel("log-likelihood margin, nats\n(reference $-$ candidate)")
    ax.set_ylim(0, 205)
    ax.grid(axis="y", lw=0.4, c="#DDDDDD")
    ax.set_axisbelow(True)
    despine(ax)
    h = [Line2D([], [], marker="s", ls="none", ms=6, markerfacecolor=c, markeredgecolor=c, label=l)
         for c, l in ((C["light"], order[0][0]), (C["keep"], order[1][0]), (C["grey"], order[2][0]))]
    ax.legend(handles=h, loc="upper left", frameon=False, ncol=1, handlelength=1.0,
              labelspacing=0.25)
    d0 = stacks[names[0]]["error_minus_placebo_nats"]
    # Top-right headroom: the tallest bar (159 nats) sits in the left group, so the
    # annotation cannot collide with any bar or value label.
    ax.text(1.0, 0.99, f"error $-$ placebo = {d0:+.0f} nats", transform=ax.transAxes,
            ha="right", va="top", fontsize=7, color=C["drop"])
    fig.savefig(FIG / "fig_placebo.pdf")
    plt.close(fig)
    DATA["placebo"] = {name: {k: v["margins"][kk]["mean_margin"]
                              for k, kk in (("identity", "identity"), ("error", "error"),
                                            ("placebo", "placebo"))}
                       for name, v in stacks.items()}
    DATA["placebo_delta"] = {n: stacks[n]["error_minus_placebo_nats"] for n in names}


# --------------------------------------------------------------------------------------
# Figure 4 - what the reward term does to professional translations, per rule
# --------------------------------------------------------------------------------------
def fig_penalty_load() -> None:
    kept = load(AUD / "gated_condv4_rewardset.json")
    full = load(AUD / "gated_condv4_filtered.json")
    kp = kept["per_rule_penalty_load"]
    fp = full["per_rule_penalty_load"]
    removed = sorted(set(fp) - set(kp), key=lambda c: -fp[c]["penalty_rate"])
    keep = sorted(kp, key=lambda c: -kp[c]["penalty_rate"])
    fig, ax = plt.subplots(figsize=(6.85, 1.85))
    xs, vals, cols, notes = [], [], [], []
    i = 0
    for cid in keep:
        xs.append(short(cid))
        vals.append(fp[cid]["penalty_rate"])
        cols.append(C["keep"])
        notes.append(f"{kp[cid]['decided']}")
        i += 1
    gap_at = i - 0.5
    for cid in removed:
        xs.append(short(cid))
        vals.append(fp[cid]["penalty_rate"])
        cols.append(C["drop"])
        notes.append(f"{fp[cid]['decided']}")
        i += 1
    ax.bar(range(len(xs)), vals, color=cols, width=0.72, edgecolor="none")
    for x, (v, n) in enumerate(zip(vals, notes)):
        ax.text(x, v + 0.012, f"{v:.2f}", ha="center", fontsize=6.4, color=C["grey"])
        ax.text(x, 0.012, f"n={n}", ha="center", fontsize=5.8, color="white")
    ax.axvline(gap_at + 0.5, lw=0.8, c=C["grey"], ls=(0, (3, 2)))
    # Group labels sit in the headroom above every bar and value label, clear of the 1.00 bar.
    ax.text(len(xs) - 1, 1.13, "kept out of the reward", fontsize=6.8, color=C["drop"],
            ha="right", va="center")
    ax.text(0, 1.13, "rewarded rules", fontsize=6.8, color=C["keep"], ha="left", va="center")
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(xs, rotation=42, ha="right", fontsize=6.6)
    ax.set_ylabel("share of governed pairs where the rule\npenalises the professional reference")
    ax.set_ylim(0, 1.22)
    ax.grid(axis="y", lw=0.4, c="#DDDDDD")
    ax.set_axisbelow(True)
    despine(ax)
    fig.savefig(FIG / "fig_penalty_load.pdf")
    plt.close(fig)
    DATA["penalty_load"] = {
        "rewarded": {c: kp[c] for c in keep},
        "removed_from_reward": {c: fp[c] for c in removed},
        "false_penalty_rate_unweighted_rewardset": kept.get("false_penalty_rate_unweighted"),
        "false_penalty_rate_unweighted_fullset": full.get("false_penalty_rate_unweighted"),
        "decided_checks_rewardset": kept.get("decided_checks"),
        "decided_checks_fullset": full.get("decided_checks"),
    }


# --------------------------------------------------------------------------------------
# Figure 5 - verdict coverage and advantage spread, across rule sets and policies
# --------------------------------------------------------------------------------------
def fig_coverage() -> None:
    spec = [
        ("signal_condv4_localbase_breadth80.json", "12B base \u00b7 card-independent prompts"),
        ("signal_condv4_localsft_breadth80.json", "12B + SFT warmup \u00b7 card-independent"),
        ("signal_condv3_stratified.json", "12B base \u00b7 cue-matched prompts"),
        ("reward_smoke_gemma3_latest_breadth80.json", "Ollama gemma3:latest \u00b7 card-independent"),
        ("reward_smoke_qwen2.5-3b-16k_latest_breadth80.json", "weak 3B policy \u00b7 card-independent"),
    ]
    fig, ax = plt.subplots(figsize=(3.35, 1.9))
    rows = []
    for i, (fn, label) in enumerate(spec):
        d = load(P1 / fn)
        ns = d["nonzero_spread_rate"]
        ci = d.get("nonzero_spread_rate_ci95") or [ns, ns]
        cov = (d.get("verifier_coverage") or {}).get("coverage_rate")
        iv = ((d.get("alignment") or {}).get("identical_verdict_pair_rate"))
        y = len(spec) - 1 - i
        ax.plot([ci[0], ci[1]], [y, y], lw=1.2, c=C["keep"], zorder=2)
        ax.plot([ns], [y], marker="o", ms=4.4, c=C["keep"], zorder=3)
        if cov is not None:
            ax.plot([cov], [y], marker="|", ms=11, mew=1.4, c=C["drop"], zorder=3)
        rows.append({"artifact": fn, "label": label, "nonzero_spread_rate": ns,
                     "ci95": ci, "verifier_coverage": cov, "identical_verdict_rate": iv})
    ax.set_yticks(range(len(spec)))
    ax.set_yticklabels([r["label"] for r in rows][::-1], fontsize=6.6)
    ax.set_xlabel("share of rollout groups with a non-zero grammar advantage\n"
                  "(dot: advantage spread, tick: rule-set verdict coverage)")
    # Coverage ticks reach 0.31+; a fixed 0.30 limit silently clipped every tick.
    hi = max([r["ci95"][1] for r in rows] + [r["verifier_coverage"] or 0.0 for r in rows])
    ax.set_xlim(0, min(1.02, 1.06 * hi))
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", lw=0.4, c="#DDDDDD")
    ax.set_axisbelow(True)
    despine(ax)
    h = [Line2D([], [], marker="o", ls="none", ms=4.4, color=C["keep"], label="advantage spread"),
         Line2D([], [], marker="|", ls="none", ms=10, mew=1.4, color=C["drop"],
                label="rule-set verdict coverage")]
    ax.legend(handles=h, loc="lower right", frameon=False, handlelength=1.0, labelspacing=0.25,
              fontsize=6.6)
    fig.savefig(FIG / "fig_coverage.pdf")
    plt.close(fig)
    DATA["coverage_and_spread"] = rows


def main() -> None:
    fig_certification()
    fig_teachability()
    fig_placebo()
    fig_penalty_load()
    fig_coverage()
    (FIG / "figure_data.json").write_text(json.dumps(DATA, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    print("figures ->", FIG)
    for k in DATA:
        n = len(DATA[k]) if isinstance(DATA[k], (list, dict)) else 1
        print(f"  {k}: {n} rows")


if __name__ == "__main__":
    main()
