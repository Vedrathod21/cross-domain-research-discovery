"""Run the full CDRE demo: python run.py  ->  outputs/*.json|csv|graphml, figures/*.png"""
import json, csv, os, sys
import networkx as nx
from cdre.engine import *
from cdre import viz

os.makedirs("outputs", exist_ok=True); os.makedirs("figures", exist_ok=True)
papers, chunks = load_corpus("data/corpus.json")
chunk_c, paper_c = extract_concepts(chunks)
cites = []
if os.path.exists("data/citations.csv"):
    cites = [tuple(r) for r in csv.reader(open("data/citations.csv")) if r and not r[0].startswith("#")]
G, co = build_graph(papers, paper_c, cites)
concepts, doms, M = concept_domain_matrix(papers, paper_c)
brs = bridges(concepts, doms, M)
names, sim = context_vectors(chunk_c, chunks)
numeric = extract_numeric_claims(chunks)
tensions, spreads = detect_tensions(chunk_c, chunks, numeric)
pair_gaps = gap_candidates(concepts, doms, M, co, paper_c, names, sim)
by_cid = {c["cid"]: c for c in chunks}
LEARN = {"reinforcement learning", "multi-agent RL", "offline learning", "Bayesian optimization"}

def best_chunk(k):
    cs = [c for c, ks in chunk_c.items() if k in ks]
    return sorted(cs, key=lambda c: (-len(chunk_c[c]), c))[0]

def conventional(problem):
    return "cycle time" if problem in ("process optimization", "resource allocation") else "quality of service"

hyps = []
for t in triadic_gaps(concepts, M, co, paper_c, names, sim, numeric, chunk_c):
    if t["method"] not in LEARN:
        continue
    m, p, o = t["method"], t["problem"], t["objectives"][0]
    conv = conventional(p)
    stmt = (f"Applying {m} to {p} with {o} as an explicit objective, alongside {conv}, will reduce {o} "
            f"relative to the strongest non-learning baseline while keeping {conv} within a pre-set tolerance.")
    ev = [{"side": k, "cid": best_chunk(k), "pid": by_cid[best_chunk(k)]["pid"], "text": by_cid[best_chunk(k)]["text"]} for k in t["triple"]]
    hyps.append({"order": 3, "a": m, "b": p, "c": o, "statement": stmt, "components": t["components"], "score": t["score"],
                 "evidence": ev, "gap": {"observed": 0, "expected": t["expected"], "pair_counts": t["pair_counts"]},
                 "protocol": {"independent": f"policy type ({m} vs heuristic / time-shift baselines)",
                              "dependent": f"{o} (primary); {conv} (guard-rail)",
                              "benchmark": "process simulator with archetypal flows (cf. P02) coupled to grid carbon-intensity or energy traces",
                              "falsified_if": f"no statistically significant {o} reduction over >=30 seeds, or {conv} degrades beyond tolerance"}})
for h in make_hypotheses(pair_gaps, co, M, concepts, doms, paper_c, chunks, chunk_c, papers):
    h["order"] = 2
    h["protocol"] = {"independent": f"{h['a']} vs {h['b']} treatment", "dependent": "the objective metric named in the statement (primary) plus a guard-rail metric",
                     "benchmark": "reuse an existing simulator or benchmark from the evidence papers", "falsified_if": "no significant improvement over the strongest heuristic baseline across >=30 seeds"}
    hyps.append(h)
hyps.sort(key=lambda h: -h["score"])
for i, h in enumerate(hyps):
    h["id"] = f"H{i+1}"
stab = rank_stability(hyps)
for h, s in zip(hyps, stab):
    h["stability"] = s

R = Retriever(chunks)
qrels = json.load(open("data/qrels.json"))
ret = evaluate_retrieval(R, qrels)

# ---- exports
nx.write_graphml(nx.relabel_nodes(G, {n: n for n in G}), "outputs/knowledge_graph.graphml")
with open("outputs/hypotheses.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "score", "order", "statement", "evidence", "top3_freq"] + list(WEIGHTS))
    for h in hyps:
        w.writerow([h["id"], round(h["score"], 3), h["order"], h["statement"], "; ".join(e["pid"] for e in h["evidence"]), h["stability"]["top3_freq"]] +
                   [round(h["components"][k], 3) for k in WEIGHTS])
json.dump({"corpus": {"papers": len(papers), "chunks": len(chunks), "concepts_found": int((M.sum(1) > 0).sum()),
                      "graph_nodes": G.number_of_nodes(), "graph_edges": G.number_of_edges(),
                      "edges_by_rel": {r: sum(1 for *_, d in G.edges(data=True) if d["rel"] == r) for r in ("MENTIONS", "CO_OCCURS", "CITES")},
                      "verified_citation_edges": len(cites)},
           "bridges": brs, "tensions": tensions, "numeric": numeric, "pair_gaps": pair_gaps, "hypotheses": hyps, "retrieval": ret,
           "weights": WEIGHTS}, open("outputs/results.json", "w"), indent=1, default=float)

# ---- figures
viz.architecture("figures/fig0_architecture.png")
viz.knowledge_graph(G, "figures/fig1_knowledge_graph.png")
viz.heatmap(concepts, doms, M, "figures/fig2_coverage.png")
viz.hypothesis_bars(hyps[:8], stab[:8], WEIGHTS, "figures/fig3_hypotheses.png")
viz.retrieval_chart(ret, "figures/fig4_retrieval.png")
T = triadic_gaps(concepts, M, co, paper_c, names, sim, numeric, chunk_c)
viz.gap_map(concepts, doms, M, co, T, "figures/fig5_gap_map.png")
viz.spread_chart(numeric, "figures/fig6_spread.png")

print("papers", len(papers), "| nodes", G.number_of_nodes(), "edges", G.number_of_edges(), "| hypotheses", len(hyps))
for m, v in ret.items():
    print(m, {s: {k: round(x, 3) for k, x in d.items() if not k.endswith("_ci") and k != "n"} for s, d in v.items()})
for h in hyps[:8]:
    print(h["id"], round(h["score"], 3), h["order"], "|", h["statement"][:110], "| top3", round(h["stability"]["top3_freq"], 2))
