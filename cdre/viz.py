"""Cloud Dynasty branded figures (Celestial Sovereignty Palette)."""
import numpy as np, networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

CD = dict(black="#030509", midnight="#080F1D", surface="#101827", ivory="#F4F3EF", silver="#D9E0E8",
          platinum="#AAB7C8", gold="#C8A96B", blue="#315D91", violet="#6550A0", muted="#929CAB", border="#252F3D")
DOM_COL = {"ERP/BPO": CD["blue"], "Green BPM": CD["gold"], "Energy-efficient computing": CD["violet"]}
plt.rcParams.update({"font.family": "DejaVu Serif", "axes.edgecolor": CD["border"], "axes.labelcolor": CD["midnight"],
                     "text.color": CD["midnight"], "xtick.color": CD["midnight"], "ytick.color": CD["midnight"],
                     "figure.facecolor": CD["ivory"], "axes.facecolor": CD["ivory"], "savefig.facecolor": CD["ivory"]})

def _foot(fig, txt):
    fig.text(0.01, 0.005, "CLOUD DYNASTY  |  " + txt, fontsize=6.5, color=CD["muted"], family="DejaVu Sans Mono")

def knowledge_graph(G, path):
    """Domain-anchored layout: papers sit on three arcs, concepts at the barycentre of the papers that mention them."""
    papers = [n for n, d in G.nodes(data=True) if d["kind"] == "paper"]
    concepts = [n for n, d in G.nodes(data=True) if d["kind"] == "concept"]
    doms = list(DOM_COL)
    pos = {}
    for di, dname in enumerate(doms):
        ps = sorted([p for p in papers if G.nodes[p]["domain"] == dname])
        ang0 = np.pi / 2 + di * 2 * np.pi / 3
        for i, p in enumerate(ps):
            ang = ang0 + (i - (len(ps) - 1) / 2) * 0.30
            pos[p] = np.array([2.6 * np.cos(ang), 2.6 * np.sin(ang)])
    for c in concepts:
        nb = [m for m in G.neighbors(c) if m in pos and G.edges[c, m]["rel"] == "MENTIONS"]
        w = np.array([G.edges[c, m]["weight"] for m in nb], float)
        pos[c] = sum(pos[m] * wi for m, wi in zip(nb, w)) / w.sum() * 0.72 if nb else np.zeros(2)
    rng = np.random.default_rng(3)
    for _ in range(600):  # repel overlapping concept nodes
        for i, c1 in enumerate(concepts):
            for c2 in concepts[i + 1:]:
                d = pos[c1] - pos[c2]; dist = np.linalg.norm(d) + 1e-6
                if dist < 0.8:
                    push = d / dist * (0.8 - dist) * 0.08 + rng.normal(0, 0.002, 2)
                    pos[c1] += push; pos[c2] -= push
    fig, ax = plt.subplots(figsize=(10, 8))
    for u, v, d in G.edges(data=True):
        if d["rel"] == "MENTIONS":
            col = DOM_COL[G.nodes[u]["domain"]] if G.nodes[u]["kind"] == "paper" else DOM_COL[G.nodes[v]["domain"]]
            ax.plot(*zip(pos[u], pos[v]), color=col, alpha=0.28, lw=0.9, zorder=1)
    for n in papers:
        d = G.nodes[n]; x, y = pos[n]
        ax.scatter(x, y, s=330, color=DOM_COL[d["domain"]], edgecolor=CD["midnight"], lw=1.2, zorder=3)
        ax.text(x, y, n[1:], ha="center", va="center", fontsize=7, color="white", family="DejaVu Sans Mono", zorder=4)
    for n in concepts:
        d = G.nodes[n]; x, y = pos[n]
        ax.scatter(x, y, s=40 + 5 * G.degree(n), marker="D", color=CD["ivory"], edgecolor=CD["midnight"], lw=1, zorder=3)
        ax.text(x, y - 0.13, d["label"], ha="center", va="top", fontsize=6.6, color=CD["midnight"], zorder=5,
                bbox=dict(fc=CD["ivory"], ec="none", alpha=0.85, pad=0.8))
    for dname, c in DOM_COL.items():
        ax.scatter([], [], s=90, color=c, label=f"Paper: {dname}")
    ax.scatter([], [], s=50, marker="D", color=CD["ivory"], edgecolor=CD["midnight"], label="Concept (size = degree)")
    ax.legend(loc="lower left", fontsize=7.5, frameon=False)
    ax.set_axis_off(); ax.set_aspect("equal")
    ax.set_title(f"Knowledge graph: {len(papers)} papers, {len(concepts)} concepts (concepts sit between the domains that use them)", fontsize=9.5, loc="left")
    _foot(fig, "Fig. 1 Knowledge graph"); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)

def heatmap(concepts, doms, M, path):
    keep = [i for i in range(len(concepts)) if M[i].sum() > 0]
    order = sorted(keep, key=lambda i: (-(M[i] > 0).sum(), -M[i].sum()))
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("cd", [CD["ivory"], CD["platinum"], CD["blue"], CD["midnight"]])
    A = M[order]
    im = ax.imshow(A, cmap=cm, aspect="auto")
    ax.set_xticks(range(len(doms))); ax.set_xticklabels([d.replace("Energy-efficient computing", "Energy-efficient\ncomputing") for d in doms], fontsize=8)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([concepts[i] for i in order], fontsize=8)
    for r in range(A.shape[0]):
        for c in range(A.shape[1]):
            if A[r, c] > 0:
                ax.text(c, r, int(A[r, c]), ha="center", va="center", fontsize=8, color="white" if A[r, c] > 3 else CD["midnight"])
    ax.set_title("Concept coverage by domain (papers mentioning)", fontsize=10, loc="left")
    _foot(fig, "Fig. 2 Cross-domain coverage"); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)

def hypothesis_bars(hyps, stab, weights, path):
    n = len(hyps)
    fig, ax = plt.subplots(figsize=(8, 0.9 * n + 1.6))
    cols = [CD["blue"], CD["platinum"], CD["gold"], CD["violet"], CD["muted"]]
    keys = list(weights)
    for i, h in enumerate(hyps):
        left = 0
        for k, c in zip(keys, cols):
            w = weights[k] * h["components"][k]
            ax.barh(i, w, left=left, color=c, edgecolor=CD["ivory"], height=0.6)
            left += w
        ax.text(left + 0.01, i, f'{h["score"]:.2f}   (top-3 in {stab[i]["top3_freq"]*100:.0f}% of weight perturbations)', va="center", fontsize=7.5)
    ax.set_yticks(range(n)); ax.set_yticklabels([f'H{i+1}' for i in range(n)], fontsize=9)
    ax.invert_yaxis(); ax.set_xlim(0, 1.45)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=f"{k} ({weights[k]:.2f})") for k, c in zip(keys, cols)], fontsize=7, ncol=3, loc="upper center",
              bbox_to_anchor=(0.45, -0.07), frameon=False)
    ax.set_xlabel("Weighted score"); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    ax.set_title("Hypothesis ranking: weighted criteria", fontsize=10, loc="left")
    _foot(fig, "Fig. 3 Hypothesis ranking"); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)

def retrieval_chart(res, path):
    ms = list(res); mets = ["P@1", "Recall@5", "MRR", "nDCG@5"]
    splits = [("lexical", "Lexical queries"), ("paraphrase", "Paraphrase queries")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    cols = [CD["blue"], CD["gold"], CD["violet"], CD["midnight"]]
    for ax, (sp, ttl) in zip(axes, splits):
        w = 0.2
        for j, m in enumerate(ms):
            vals = [res[m][sp][k] for k in mets]
            lo = [res[m][sp][k] - res[m][sp][k + "_ci"][0] for k in mets]
            hi = [res[m][sp][k + "_ci"][1] - res[m][sp][k] for k in mets]
            ax.bar(np.arange(4) + (j - 1.5) * w, vals, w, color=cols[j], label=m, yerr=[lo, hi], error_kw=dict(lw=0.8, ecolor=CD["muted"]))
        ax.set_xticks(range(4)); ax.set_xticklabels(mets, fontsize=8); ax.set_ylim(0, 1.08)
        ax.set_title(f'{ttl} (n={res[ms[0]][sp]["n"]})', fontsize=9, loc="left"); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    axes[0].legend(fontsize=7, frameon=False, ncol=4, loc="lower left")
    fig.suptitle("Retrieval evaluation (paper-level, 95% bootstrap CI over queries)", fontsize=10, x=0.01, ha="left")
    _foot(fig, "Fig. 4 Retrieval evaluation"); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)

def gap_map(concepts, doms, M, co, T, path):
    """Triadic-closure map: three focal concepts as nodes, edge widths = papers containing the pair, centre = 0 papers with all three."""
    fig, ax = plt.subplots(figsize=(6.6, 5.6)); ax.set_axis_off(); ax.set_aspect("equal")
    t = T[0]; a, b, c = t["triple"]
    P = {a: (0, 1.0), b: (-0.95, -0.55), c: (0.95, -0.55)}
    for (x, y) in [(a, b), (a, c), (b, c)]:
        n = co.get((x, y), co.get((y, x), 0))
        ax.plot(*zip(P[x], P[y]), color=CD["gold"], lw=1.5 + 2.2 * n, solid_capstyle="round", zorder=1)
        mx, my = (P[x][0] + P[y][0]) / 2, (P[x][1] + P[y][1]) / 2
        ax.text(mx, my, f"{n} papers", ha="center", va="center", fontsize=8, bbox=dict(fc=CD["ivory"], ec="none", pad=1.5), zorder=3)
    for k, (x, y) in P.items():
        ax.add_patch(FancyBboxPatch((x - 0.42, y - 0.13), 0.84, 0.26, boxstyle="round,pad=0.02,rounding_size=0.08", fc=CD["midnight"], ec=CD["platinum"], zorder=4))
        ax.text(x, y, k, ha="center", va="center", color=CD["ivory"], fontsize=8.5, zorder=5)
    ax.scatter([0], [-0.03], s=520, facecolor="none", edgecolor=CD["violet"], lw=2, ls="--", zorder=2)
    ax.text(0, -0.03, "0 papers\nhave all\nthree", ha="center", va="center", fontsize=7.5, color=CD["violet"], zorder=3)
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-0.95, 1.35)
    ax.set_title("Triadic-closure gap: three pairs are studied, the triple is not (within this corpus)", fontsize=9, loc="left")
    _foot(fig, "Fig. 5 Research gap map"); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)

def spread_chart(numeric, path):
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    ys = {"energy": 2, "carbon": 1}
    for it in numeric:
        y = ys.get(it["kind"])
        if y is None:
            continue
        ax.scatter(it["value_pct"], y, s=150, color=DOM_COL[it["domain"]], edgecolor=CD["midnight"], zorder=3)
        ax.text(it["value_pct"], y + 0.22, f'{it["pid"]}: {it["value_pct"]:.0f}%', ha="center", fontsize=8)
    ax.set_yticks([1, 2]); ax.set_yticklabels(["carbon reduction", "energy reduction"]); ax.set_ylim(0.4, 2.7); ax.set_xlim(0, 34)
    ax.set_xlabel("Reported reduction (%) as stated by each paper\nDifferent baselines and settings: NOT directly comparable", fontsize=8)
    [ax.spines[s].set_visible(False) for s in ("top", "right")]
    ax.set_title("Reported magnitude spread", fontsize=10, loc="left")
    fig.subplots_adjust(bottom=0.27)
    _foot(fig, "Fig. 6 Reported effect sizes"); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)

def architecture(path):
    fig, ax = plt.subplots(figsize=(10, 3.6)); ax.set_axis_off(); ax.set_xlim(0, 10); ax.set_ylim(0, 3.6)
    stages = [("Ingest", "corpus.json\nPDF / TXT"), ("Extract", "concept lexicon\nnumeric claims"), ("Graph", "papers + concepts\nco-occurrence"),
              ("Retrieve", "TF-IDF, BM25\nLSA, hybrid RRF"), ("Discover", "bridges, gaps\ntensions"), ("Hypothesise", "templates +\n5-criterion score"), ("Report", "figures, CSV\nDOCX / PDF")]
    w = 1.25
    for i, (t, s) in enumerate(stages):
        x = 0.25 + i * 1.4
        ax.add_patch(FancyBboxPatch((x, 1.2), w, 1.5, boxstyle="round,pad=0.02,rounding_size=0.1", fc=CD["midnight"], ec=CD["platinum"]))
        ax.text(x + w / 2, 2.42, t, ha="center", va="center", color=CD["gold"], fontsize=9.5, fontweight="bold")
        ax.text(x + w / 2, 1.78, s, ha="center", va="center", color=CD["ivory"], fontsize=7)
        if i < len(stages) - 1:
            ax.annotate("", xy=(x + 1.38, 1.95), xytext=(x + w + 0.0, 1.95), arrowprops=dict(arrowstyle="->", color=CD["gold"], lw=1.3))
    ax.text(0.25, 0.7, "Human review gate: every hypothesis is a CANDIDATE until a researcher verifies the evidence and designs the test.", fontsize=8, color=CD["violet"])
    ax.set_title("CDRE pipeline architecture", fontsize=10, loc="left")
    _foot(fig, "Fig. 0 Architecture"); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
