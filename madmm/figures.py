"""Report figures F1-F7 in one style (validated categorical palette, single-hue sequential ramp, direct labels).

python -m madmm.figures <out_dir>
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from madmm import core  # noqa: E402

ROOT = core.ROOT
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GRAY = "#8f8e88"
MAGENTA = "#e87ba4"
SEQ = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
# colour follows the entity: debate family / sampling-voting family / Select-or-Debate (ours)
GRAYS = LinearSegmentedColormap.from_list("grays", ["#f3f2ef", "#dcdbd5", "#bdbcb5", "#9d9c95", "#7d7c76"])
FAMILY = {"debate": BLUE, "voting": ORANGE, "ours": AQUA}

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "lines.linewidth": 2})


def titled(ax, title, sub=None):
    ax.set_title(title, pad=18 if sub else 6)
    if sub:
        ax.text(0, 1.012, sub, transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")


def repel(ys, gap):
    """Nudge label y-positions apart (keeps order) so end-of-line labels never overlap."""
    order = np.argsort(ys); out = np.array(ys, float)
    for _ in range(50):
        moved = False
        for a, b in zip(order[:-1], order[1:]):
            if out[b] - out[a] < gap:
                mid = (out[a] + out[b]) / 2; out[a], out[b] = mid - gap / 2, mid + gap / 2; moved = True
        if not moved:
            break
    return out


def md_table(path, first_col_regex=None):
    """Parse '| name | 68.3 [..] | 6100 | ...' rows -> {name: (acc, tokens)}."""
    out = {}
    for line in open(path):
        m = re.match(r"\| ([^|]+?) \| ([\d.]+) \[[^\]]*\] \| (\d+) \|", line)
        if m:
            out[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    return out


# --------------------------------------------------------------------------- F1 pipeline
def f1(out):
    fig, ax = plt.subplots(figsize=(9.2, 4.6)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 57); ax.grid(False)

    def box(x, y, w, h, title, sub, accent=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc="#eef4fc" if accent else "#f3f2ef", ec=BLUE if accent else GRID, lw=1.2))
        ax.text(x + w / 2, y + h * 0.74, title, ha="center", va="center", fontsize=8.6, weight="bold", color=INK)
        ax.text(x + w / 2, y + h * 0.36, sub, ha="center", va="center", fontsize=7, color=INK2)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=INK2, lw=1))

    box(1, 19, 19, 13, "E1  Pool", "8 CoT samples / question\nQwen 2,867 q\nLlama 499 q", accent=True)
    rows = [(40, "E2  Debate replays", "MAD · M²(O) · M²(S)"),
            (29, "E3  Memory grid", "c correct + e wrong memories"),
            (18, "E4  Oracle mask", "keep only correct memories"),
            (7, "E5  Detectors", "score every pool answer")]
    for y, t, s in rows:
        box(28, y, 22, 8.5, t, s); arrow((19.8, 25.5), (27.5, y + 4.2))
    box(58, 29, 18, 10, "Response surface", "Acc(c, e, p), fitted\nvalidated vs E2 (±2 pp)")
    box(58, 9, 18, 10, "Break-even", "detector (t, r) needed\nto beat MAD")
    arrow((50.6, 33.2), (57.5, 34)); arrow((50.6, 22.2), (57.5, 33)); arrow((50.6, 11.2), (57.5, 14))
    arrow((67, 28.6), (67, 19.6))
    box(80, 20, 19, 11, "E6  Select-or-Debate", "policy tuned on cal,\nreal runs on test", accent=True)
    arrow((76.4, 14), (80.6, 24)); arrow((76.4, 34), (80.6, 27))
    box(80, 2, 19, 13, "E7  Stress tests", "injected errors\nJEE negative marking\nLlama transfer")
    arrow((89.5, 19.6), (89.5, 15.6))
    ax.text(1, 54, "F1. One pool, many replays: every method re-uses the same first-round answers", fontsize=10,
            weight="bold", color=INK)
    ax.text(1, 51, "Round-2 contexts are built from saved pool samples, so methods differ only in what they keep.",
            fontsize=8, color=INK2)
    fig.savefig(out / "F1_pipeline.png", dpi=180, bbox_inches="tight")


# --------------------------------------------------------------------------- F2 response surface
def f2(out):
    meas = {(0, 0): 51.1, (0, 1): 39.0, (0, 2): 38.0, (0, 3): 37.0, (1, 0): 98.0, (1, 1): 80.2, (1, 2): 70.2,
            (2, 0): 97.5, (2, 1): 85.8, (3, 0): 98.0}
    txt = open(ROOT / "results/main/e3e4_tables.md").read()
    m = re.search(r"### contested set.*?\n\n(\| c \\ e.*?)\n\n", txt, re.S)
    if m:  # read the measured cells from the table so the figure cannot drift from it
        for line in m.group(1).splitlines()[2:]:
            cells = [x.strip() for x in line.strip("|").split("|")]
            c = int(cells[0])
            for e, v in enumerate(cells[1:]):
                mm = re.match(r"([\d.]+)", v)
                if mm:
                    meas[(c, e)] = float(mm.group(1))
    alpha = float(re.search(r"alpha=([\d.]+)", txt).group(1))
    G = np.full((4, 4), np.nan)
    for (c, e), v in meas.items():
        G[c, e] = v
    fig, ax = plt.subplots(figsize=(5.6, 4.4)); ax.grid(False)
    im = ax.imshow(G, cmap=SEQ, vmin=30, vmax=100, origin="upper")
    for (c, e), v in meas.items():
        dark = v > 62
        lab = f"{v:.0f}%" + ("\n(pool)" if (c, e) == (0, 0) else "")
        ax.text(e, c - 0.1, lab, ha="center", va="center", fontsize=10, weight="bold", color="white" if dark else INK)
        if c >= 1:
            ax.text(e, c + 0.24, f"A2.1: {100*np.exp(-alpha*e):.0f}%", ha="center", va="center", fontsize=7,
                    color="#eef4fc" if dark else INK2)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xlabel("e: wrong first-round answers shown"); ax.set_ylabel("c: correct first-round answers shown")
    titled(ax, "F2. Accuracy by memories shown (one round-2 agent)",
           "200 contested questions; c + e ≤ 3. Small text: Assumption 2.1, e^(−αe).")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03); cb.set_label("accuracy, %"); cb.outline.set_visible(False)
    fig.tight_layout(); fig.savefig(out / "F2_surface.png", dpi=180)


# --------------------------------------------------------------------------- F3 break-even
def f3(out):
    D = json.load(open(ROOT / "results/e5/breakeven_data.json"))
    g = np.array(D["grid"]); Z = 100 * np.array(D["Z"])
    fig, ax = plt.subplots(figsize=(6.6, 5.2)); ax.grid(False)
    cs = ax.contourf(g, g, Z, levels=np.arange(np.floor(Z.min()), np.ceil(Z.max()) + 1, 2), cmap=GRAYS)
    cb = fig.colorbar(cs, ax=ax, fraction=0.045, pad=0.03); cb.set_label("predicted accuracy, %"); cb.outline.set_visible(False)
    for lvl, name, sty in [(100 * D["mad_pred"], "= MAD", "-"), (100 * D["mad_pred"] + 2, "MAD + 2 pp", "--")]:
        cc = ax.contour(g, g, Z, levels=[lvl], colors=INK, linestyles=sty, linewidths=1.2)
        ax.clabel(cc, fmt={lvl: name}, fontsize=7.5, inline_spacing=4)
    show = [("combiner", "combiner (all signals)", AQUA), ("agreement", "agreement", BLUE), ("ptrue", "P(True)", ORANGE),
            ("verbal", "verbal YES/NO", YELLOW), ("prm", "maths verifier (PRM)", MAGENTA)]
    for s, lab, col in show:
        if s in D["curves"]:
            pts = np.array(D["curves"][s])
            ax.plot(pts[:, 0], pts[:, 1], color="white", lw=4, zorder=3)  # surface ring
            ax.plot(pts[:, 0], pts[:, 1], color=col, lw=2, zorder=4, label=lab)
            a, (r_, t_) = D["best"][s]
            ax.plot([r_], [t_], "o", ms=8, mfc=col, mec="white", mew=1.5, zorder=5)
            off = {"combiner": (14, 16), "prm": (8, -12)}.get(s, (6, -10))
            ax.annotate(f"{lab}: {100*(a - D['mad_pred']):+.1f} pp", (r_, t_), xytext=off, textcoords="offset points",
                        ha="right" if off[0] < 0 else "left",
                        fontsize=7.5, color=INK, zorder=6,
                        bbox=dict(boxstyle="round,pad=0.2", fc=SURF, ec="none", alpha=0.85))
    ax.plot([0.004], [0.995], "*", ms=12, color=INK, zorder=5, clip_on=False)
    ax.annotate(f"oracle mask: {100*D['oracle_pred']:.0f}%", (0, 1), xytext=(8, -12), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel("r: share of correct answers masked"); ax.set_ylabel("t: share of wrong answers masked")
    titled(ax, "F3. Masking beats MAD only above the solid line",
           "Fitted surface, Qwen test split. Lines: each detector as a mask; dot = best threshold (Δ vs MAD).")
    ax.legend(loc="lower right", fontsize=7.5)
    fig.tight_layout(); fig.savefig(out / "F3_breakeven.png", dpi=180)


# --------------------------------------------------------------------------- F4 accuracy vs tokens
def family(m):
    if m.startswith("SoD"):
        return "ours"
    return "debate" if m.startswith("MAD") else "voting"


LABEL = {"MAD-M2(S)": "M²(S)", "MAD-M2(O)": "M²(O)", "SoD-full-acc": "SoD-full", "SoD-free-cheap": "SoD-free-cheap",
         "SoD-free-acc": "SoD-free-acc", "CW-vote(6)": "CW-vote(6)", "Vote-R1(3)": "Vote(3)"}


OFFSET = {("Llam", "SoD-free-acc"): (-8, -12), ("Llam", "MAD"): (6, 4), ("Llam", "SoD-free-cheap"): (6, 4),
          ("Qwen", "CW-vote(6)"): (6, -9), ("Qwen", "CoT-SC"): (6, 3)}


def f4(out):
    q = md_table(ROOT / "results/e6/e6_real.md"); ll = md_table(ROOT / "results/llama/sod/llama_transfer_real.md")
    q = {k: v for k, v in q.items() if "ablation" not in k}
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, D, title in ((axs[0], q, "Qwen2.5-7B, test split (2,300 q)"), (axs[1], ll, "Llama-3.1-8B (499 q, Qwen thresholds)")):
        for m, (a, t) in D.items():
            fam = family(m)
            ax.plot(t / 1000, a, "o", ms=8 if fam != "ours" else 10, mfc=FAMILY[fam], mec="white", mew=1.5, zorder=3)
            off = OFFSET.get((title[:4], m), (6, 3))
            ax.annotate(LABEL.get(m, m), (t / 1000, a), xytext=off, textcoords="offset points", fontsize=7.5, color=INK)
        if "MAD" in D:
            ax.axhline(D["MAD"][0], color=INK2, lw=0.8, ls=":", zorder=1)
        ax.set_title(title); ax.set_xlabel("tokens per question (thousands, measured)")
        ax.set_xlim(left=0)
    axs[0].set_ylabel("accuracy, %")
    for fam, lab in (("debate", "debate (MAD, M²)"), ("voting", "sampling / voting"), ("ours", "Select-or-Debate")):
        axs[1].plot([], [], "o", ms=8, mfc=FAMILY[fam], mec="white", label=lab)
    axs[1].legend(loc="lower right", fontsize=7.5)
    fig.suptitle("F4. Accuracy against measured tokens; dotted line = MAD", x=0.01, ha="left", weight="bold", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "F4_acc_tokens.png", dpi=180)


# --------------------------------------------------------------------------- F5 flips
def f5(out):
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.4))
    for ax, path, title in ((axs[0], "results/main/e2_per_question.json", "Qwen2.5-7B, full set (2,867 q)"),
                            (axs[1], "results/llama/e2_per_question.json", "Llama-3.1-8B (499 q)")):
        per = json.load(open(ROOT / path))
        ms = ["MAD", "MAD-M2(O)", "MAD-M2(S)"]; nets = []
        for i, m in enumerate(ms):
            c = Counter()
            for k, v in per.items():
                f = v.get(f"{m}_flips")
                if f:
                    c[(int(f["r1_majority"]), int(f["r2_majority"]))] += 1
            gain, loss = c[(0, 1)], c[(1, 0)]
            ax.barh(i + 0.19, gain, height=0.36, color=BLUE, label="wrong → right" if i == 0 else None)
            ax.barh(i - 0.19, -loss, height=0.36, color=ORANGE, label="right → wrong" if i == 0 else None)
            ax.text(gain + 3, i + 0.19, f"+{gain}", va="center", fontsize=7.5)
            ax.text(-loss - 3, i - 0.19, f"−{loss}", va="center", ha="right", fontsize=7.5)
            nets.append(gain - loss)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(range(3)); ax.set_yticklabels([f"{LABEL.get(m, m)}\nnet {n:+d}" for m, n in zip(ms, nets)])
        ax.set_title(title); ax.set_xlabel("questions whose majority answer flips in round 2")
        lim = max(abs(x) for x in ax.get_xlim()) * 1.25; ax.set_xlim(-lim, lim)
        ax.grid(axis="y", visible=False)
    axs[0].legend(loc="lower left", fontsize=7.5)
    fig.suptitle("F5. Round-2 flips of the 3-agent majority, by method", x=0.01, ha="left", weight="bold", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "F5_flips.png", dpi=180)


# --------------------------------------------------------------------------- F6 JEE abstention
def f6(out):
    D = json.load(open(ROOT / "results/jee/jee_abstain.json"))["curves"]
    g = np.linspace(0, 1, 41)
    show = [("SC-8, vote share (JEEBench)", "SC-8 + vote share", BLUE), ("SC-8, detector", "SC-8 + detector", ORANGE),
            ("MAD, round-2 agreement", "MAD + round-2 agreement", AQUA), ("M2(S), round-2 agreement", "M²(S) + round-2 agreement", YELLOW)]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for j, (s, title) in enumerate((("cal", "Calibration years 2016-21 (376 q)"), ("test", "Test years 2022-23 (139 q)"))):
        ax = axs[j]
        ends = [D[m][s][-1] for m, _, _ in show]; span = ax.get_ylim() if False else (min(min(D[m][s]) for m, _, _ in show), max(max(D[m][s]) for m, _, _ in show))
        ly = repel(ends, 0.07 * (span[1] - span[0]))
        for (m, lab, col), yl in zip(show, ly):
            y = np.array(D[m][s]); ax.plot(g, y, color=col, label=lab if j == 0 else None)
            ax.annotate(lab, (g[-1], y[-1]), xytext=(1.03, yl), textcoords="data", fontsize=7, color=INK, va="center",
                        arrowprops=dict(arrowstyle="-", color=GRID, lw=0.8))
        ax.set_title(title); ax.set_xlabel("abstain when confidence below τ (MCQ and multi-correct)")
        ax.set_xlim(0, 1.45); ax.set_xticks(np.linspace(0, 1, 6))
    axs[0].set_ylabel("total exam marks")
    fig.legend(loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("F6. JEE-Advanced marks with negative marking against the abstention threshold", x=0.01, ha="left",
                 weight="bold", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(out / "F6_jee_abstain.png", dpi=180)


# --------------------------------------------------------------------------- F7 E8 predicted vs measured
def f7(out):
    rows = json.load(open(ROOT / "results/e8/results.json"))
    TASKC = {"math": BLUE, "mmlu_pro": ORANGE, "csqa": AQUA}; TASKN = {"math": "MATH", "mmlu_pro": "MMLU-Pro", "csqa": "CSQA"}
    MARK = {"qwen7": "o", "llama8": "s", "phi4": "^", "qwen32": "D"}; MODN = {"qwen7": "Qwen-7B", "llama8": "Llama-8B", "phi4": "Phi-4-mini", "qwen32": "Qwen-32B"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 4.3))
    lo, hi = 20, 95
    a1.plot([lo, hi], [lo, hi], color=GRAY, lw=1, ls="--", zorder=1)
    a1.text(hi - 1, hi - 4, "prediction = result", color=INK2, fontsize=7.5, ha="right")
    for r in rows:
        x, y = 100 * r["B"], 100 * r["MAD"]
        a1.scatter(x, y, s=46, marker=MARK[r["model"]], color=TASKC[r["task"]], edgecolor="white", lw=0.6, zorder=3,
                   alpha=1 if r["blind"] else 0.45)
    for t, c in TASKC.items():
        a1.scatter([], [], color=c, marker="o", label=TASKN[t])
    for m, mk in MARK.items():
        a1.scatter([], [], color=GRAY, marker=mk, label=MODN[m])
    a1.legend(loc="upper left", fontsize=7.5, ncol=2, handletextpad=0.3, columnspacing=0.8)
    a1.set_xlim(lo, hi); a1.set_ylim(lo, hi); a1.set_aspect("equal")
    a1.set_xlabel("predicted debate accuracy, % (frozen, surface B)"); a1.set_ylabel("measured debate accuracy, %")
    titled(a1, "F7a. Predicted vs measured debate, 12 cells", "200 held-out questions each; faded = Qwen-7B cells known in advance")
    # per-agent accuracy by c, pooled over the 9 cells (weighted by questions)
    txt = open(ROOT / "results/e8/exploratory.md").read()
    acc = {c: [0.0, 0.0, 0] for c in range(4)}
    for line in txt.splitlines():
        cells = [x.strip() for x in line.strip("|").split("|")]
        if len(cells) == 8 and re.match(r"^[a-z0-9]+/[a-z_]+$", cells[0]) and cells[1].isdigit():
            c, n = int(cells[1]), int(cells[2])
            acc[c][0] += n * float(cells[3]); acc[c][1] += n * float(cells[4]); acc[c][2] += n
    cs = [c for c in range(4) if acc[c][2]]
    meas = [acc[c][0] / acc[c][2] for c in cs]; pred = [acc[c][1] / acc[c][2] for c in cs]
    a2.plot(cs, pred, color=GRAY, marker="o", label="predicted (surface B)")
    a2.plot(cs, meas, color=BLUE, marker="o", label="measured")
    for c, m_, p_ in zip(cs, meas, pred):
        a2.annotate(f"{m_:.0f}", (c, m_), textcoords="offset points", xytext=(-14 if c else 8, 4), color=BLUE, fontsize=8, weight="bold")
        a2.annotate(f"{p_:.0f}", (c, p_), textcoords="offset points", xytext=(8, -10), color=INK2, fontsize=8)
    a2.set_xticks(cs); a2.set_xlabel("right answers among the three first-round answers"); a2.set_ylabel("one round-2 agent right, %")
    a2.set_ylim(0, 105); a2.legend(loc="upper left", fontsize=8)
    titled(a2, "F7b. One agent's accuracy in round 2", "Pooled over the 12 cells. The surface is too steep: it underrates rescue and overrates keeping")
    fig.tight_layout(); fig.savefig(out / "F7_e8_predictions.png", dpi=180)


# --------------------------------------------------------------------------- F8 when debate beats the vote of 8
def f8(out):
    th = json.load(open(ROOT / "results/theory/debate_gain.json"))
    TASKC = {"math": BLUE, "mmlu_pro": ORANGE, "csqa": AQUA}; TASKN = {"math": "MATH", "mmlu_pro": "MMLU-Pro", "csqa": "CSQA"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    ns = np.arange(9)
    for d, c in TASKC.items():
        a1.plot(ns, 100 * np.array(th["g8"][d]), color=c, marker="o", ms=4, label=TASKN[d])
    a1.legend(loc="lower right", fontsize=8)
    a1.text(4.4, 78, "With 2 of 8 right, the vote is right:\n" + "\n".join(f"{TASKN[d]} {100 * th['g8'][d][2]:.0f}%" for d in TASKC),
            fontsize=7.5, color=INK2, va="top")
    a1.set_xticks(ns); a1.set_ylim(-3, 108); a1.set_xlabel("right answers among the 8 first-round answers")
    a1.set_ylabel("vote of 8 right, %")
    titled(a1, "F8a. How the vote of 8 behaves", "E8 first rounds, 3 models. Wrong maths answers scatter, so 2 right of 8 often win")
    for d, c in TASKC.items():
        curves = [th["cells"][f"{m}/{d}"]["curve"] for m in ("qwen7", "llama8", "phi4")]
        p = np.array([r["p"] for r in curves[0]])
        for cv in curves:
            a2.plot(p, [100 * r["gain8"] for r in cv], color=c, lw=0.8, alpha=0.35)
        mean = np.mean([[100 * r["gain8"] for r in cv] for cv in curves], 0)
        a2.plot(p, mean, color=c, lw=2.2)
        a2.plot([], [], color=c, lw=2.2, label=TASKN[d])
    a2.legend(loc="upper right", fontsize=8)
    a2.axhline(0, color=INK2, lw=0.9)
    a2.text(0.6, 0.8, "debate better", ha="center", fontsize=7.5, color=INK2); a2.text(0.6, -2.4, "vote of 8 better", ha="center", fontsize=7.5, color=INK2)
    a2.set_xlim(0, 1); a2.set_xlabel("p, the chance one first-round answer is right (hard → easy)")
    a2.set_ylabel("debate minus vote of 8, points (predicted)")
    titled(a2, "F8b. Where debate beats the vote of 8", "Predictor C, fitted on E8. Thin: one model; thick: mean of three")
    fig.tight_layout(); fig.savefig(out / "F8_debate_theory.png", dpi=180)


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for f in (f1, f2, f3, f4, f5, f6, f7, f8):
        f(out); plt.close("all"); print("wrote", f.__name__)


if __name__ == "__main__":
    main(sys.argv[1])
