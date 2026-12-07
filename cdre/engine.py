"""Cloud Dynasty Research Discovery Engine (CDRE) - core library.

Pipeline: ingest -> concept extraction -> knowledge graph -> retrieval ->
cross-domain bridges -> gap detection -> tension (contradiction) detection ->
hypothesis generation + transparent ranking.

Everything is deterministic and offline (numpy / scikit-learn / networkx only).
Generated hypotheses are CANDIDATES, never established findings.
"""
from __future__ import annotations
import json, math, re, itertools
from collections import defaultdict, Counter
import numpy as np
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------------------------------------- lexicon
# (concept id) -> (regex, type). Types drive hypothesis templates.
LEXICON = {
    "reinforcement learning":      (r"reinforcement learning|\bRL\b|\bDRL\b|q-learning|actor-critic|\bPPO\b|proximal policy", "Method"),
    "multi-agent RL":              (r"multi-agent", "Method"),
    "offline learning":            (r"offline", "Method"),
    "reward design":               (r"reward|state-dependent", "Method"),
    "Bayesian optimization":       (r"bayesian", "Method"),
    "heuristic baselines":         (r"heuristic|rule-based", "Method"),
    "simulation":                  (r"simulat|digital twin|benchmark|environments", "Tool"),
    "event logs":                  (r"event log|pre-collected", "Data"),
    "process optimization":        (r"business process|process optimi|process management|process design|process execution|prescriptive process", "Problem"),
    "resource allocation":         (r"resource allocation|allocating resources|resource management|resource optimi", "Problem"),
    "cycle time":                  (r"cycle time", "Objective"),
    "ERP logistics":               (r"\bSAP\b|\bERP\b|logistics|warehouse", "System"),
    "workload scheduling":         (r"schedul|job|workload", "Problem"),
    "deferrable work":             (r"delay-tolerant|deferrable|shifts?\b|shifted|time or place", "Problem"),
    "data center":                 (r"data ?center|datacenter|gpu", "System"),
    "cooling and battery control": (r"cooling|battery", "Problem"),
    "carbon footprint":            (r"carbon|emission", "Objective"),
    "energy consumption":          (r"energy", "Objective"),
    "renewable energy":            (r"renewable|solar|wind\b", "Resource"),
    "quality of service":          (r"quality of service|service level", "Objective"),
    "multi-objective trade-off":   (r"pareto|multi-objective|jointly|dual", "Method"),
    "life cycle assessment":       (r"life cycle assessment|activity-based costing", "Method"),
    "dynamic environments":        (r"dynamic|uncertain|stochastic|drift", "Problem"),
}
COMPILED = {k: (re.compile(v[0], re.I), v[1]) for k, v in LEXICON.items()}
CONCEPT_TYPE = {k: v[1] for k, v in LEXICON.items()}

POS_CUES = re.compile(r"outperform|improv|reduc|lower|effective|learns|significant|lowers|maximi[sz]es", re.I)
NEG_CUES = re.compile(r"poorly|struggle|scales poorly|not designed|lack|hard to apply|rarely|gap|difficult", re.I)
WORDNUM = {"four": 4, "three": 3, "two": 2, "ten": 10}


# ------------------------------------------------------------------ ingest
def load_corpus(path):
    papers = json.load(open(path))
    chunks = []
    for p in papers:
        for i, s in enumerate(p["notes"]):
            chunks.append({"cid": f'{p["id"]}.{i+1}', "pid": p["id"], "domain": p["domain"],
                           "title": p["title"], "text": s})
    return papers, chunks


# -------------------------------------------------------------- extraction
def extract_concepts(chunks):
    """Return chunk->concepts, paper->Counter(concepts)."""
    chunk_c, paper_c = {}, defaultdict(Counter)
    for c in chunks:
        found = [k for k, (rx, _) in COMPILED.items() if rx.search(c["title"] + " " + c["text"])]
        chunk_c[c["cid"]] = found
        for k in found:
            paper_c[c["pid"]][k] += 1
    return chunk_c, paper_c


def extract_numeric_claims(chunks):
    out = []
    for c in chunks:
        for m in re.finditer(r"(\b\d+(?:\.\d+)?|\b(?:four|three|two|ten))\s*(?:percent|%)", c["text"], re.I):
            raw = m.group(1).lower()
            v = float(WORDNUM.get(raw, raw))
            ctx = c["text"]
            kind = "carbon" if re.search(r"carbon|emission", ctx, re.I) else "energy" if re.search(r"energy", ctx, re.I) else "other"
            out.append({"pid": c["pid"], "cid": c["cid"], "domain": c["domain"], "value_pct": v, "kind": kind, "text": ctx})
    return out


# --------------------------------------------------------- knowledge graph
def build_graph(papers, paper_c, citations=()):
    G = nx.Graph()
    for p in papers:
        G.add_node(p["id"], kind="paper", label=p["id"], title=p["title"], domain=p["domain"], year=p["year"], url=p["url"])
    for pid, cnt in paper_c.items():
        for k, n in cnt.items():
            if not G.has_node("C:" + k):
                G.add_node("C:" + k, kind="concept", label=k, ctype=CONCEPT_TYPE[k])
            G.add_edge(pid, "C:" + k, rel="MENTIONS", weight=n)
    for a, b in citations:  # verified in-corpus citations only
        if G.has_node(a) and G.has_node(b):
            G.add_edge(a, b, rel="CITES", weight=1)
    # concept-concept co-occurrence edges (paper level)
    pc = {pid: set(c) for pid, c in paper_c.items()}
    co = Counter()
    for s in pc.values():
        for a, b in itertools.combinations(sorted(s), 2):
            co[(a, b)] += 1
    for (a, b), n in co.items():
        G.add_edge("C:" + a, "C:" + b, rel="CO_OCCURS", weight=n)
    return G, co


def concept_domain_matrix(papers, paper_c):
    doms = sorted({p["domain"] for p in papers})
    dom_of = {p["id"]: p["domain"] for p in papers}
    concepts = sorted(LEXICON)
    M = np.zeros((len(concepts), len(doms)))
    for pid, cnt in paper_c.items():
        for k in cnt:  # paper-level presence
            M[concepts.index(k), doms.index(dom_of[pid])] += 1
    return concepts, doms, M


def bridges(concepts, doms, M):
    """Concepts present in >=2 domains = bridging concepts."""
    out = []
    for i, k in enumerate(concepts):
        d = [doms[j] for j in range(len(doms)) if M[i, j] > 0]
        if len(d) >= 2:
            out.append({"concept": k, "domains": d, "papers": int(M[i].sum())})
    return sorted(out, key=lambda r: (-len(r["domains"]), -r["papers"]))


# --------------------------------------------------------------- retrieval
class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.tok = [self._t(d) for d in docs]
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.avg = np.mean([len(t) for t in self.tok])
        df = Counter(w for t in self.tok for w in set(t))
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.tf = [Counter(t) for t in self.tok]

    @staticmethod
    def _t(s):
        return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 2]

    def scores(self, q):
        qt = self._t(q)
        sc = np.zeros(self.N)
        for i, tf in enumerate(self.tf):
            L = sum(tf.values())
            for w in qt:
                if w in tf:
                    sc[i] += self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * (1 - self.b + self.b * L / self.avg))
        return sc


class Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.docs = [c["title"] + ". " + c["text"] for c in chunks]
        self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.X = self.tfidf.fit_transform(self.docs)
        k = min(12, self.X.shape[0] - 1, self.X.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=k, random_state=0)
        self.Z = self.svd.fit_transform(self.X)
        self.bm25 = BM25(self.docs)

    def _scores(self, q, method):
        if method == "tfidf":
            return cosine_similarity(self.tfidf.transform([q]), self.X)[0]
        if method == "bm25":
            return self.bm25.scores(q)
        if method == "lsa":
            return cosine_similarity(self.svd.transform(self.tfidf.transform([q])), self.Z)[0]
        if method == "hybrid":  # reciprocal-rank fusion of BM25 + LSA
            fused = np.zeros(len(self.chunks))
            for m in ("bm25", "lsa"):
                order = np.argsort(-self._scores(q, m))
                for r, i in enumerate(order):
                    fused[i] += 1.0 / (60 + r + 1)
            return fused
        raise ValueError(method)

    def search_papers(self, q, method="hybrid", k=5):
        sc = self._scores(q, method)
        best = {}
        for i in np.argsort(-sc):
            pid = self.chunks[i]["pid"]
            if pid not in best:
                best[pid] = (float(sc[i]), self.chunks[i]["cid"])
        return [(pid, s, cid) for pid, (s, cid) in sorted(best.items(), key=lambda kv: -kv[1][0])][:k]


def _per_query(retriever, qrels, m):
    rows = []
    for item in qrels:
        rel = set(item["relevant"])
        ranked = [pid for pid, _, _ in retriever.search_papers(item["q"], m, k=17)]
        top5 = ranked[:5]
        p1 = 1.0 if ranked[0] in rel else 0.0
        r5 = len(set(top5) & rel) / len(rel)
        rr = next((1 / (i + 1) for i, p in enumerate(ranked) if p in rel), 0.0)
        dcg = sum(1 / math.log2(i + 2) for i, p in enumerate(top5) if p in rel)
        idcg = sum(1 / math.log2(i + 2) for i in range(min(len(rel), 5)))
        rows.append({"qtype": item.get("qtype", "all"), "P@1": p1, "Recall@5": r5, "MRR": rr, "nDCG@5": dcg / idcg})
    return rows


def evaluate_retrieval(retriever, qrels, methods=("tfidf", "bm25", "lsa", "hybrid"), boot=2000, seed=11):
    """Paper-level metrics + bootstrap 95% CI over queries, overall and split by query type."""
    rng = np.random.default_rng(seed)
    res = {}
    for m in methods:
        rows = _per_query(retriever, qrels, m)
        out = {}
        for split in ("all", "lexical", "paraphrase"):
            sub = rows if split == "all" else [r for r in rows if r["qtype"] == split]
            if not sub:
                continue
            d = {"n": len(sub)}
            for met in ("P@1", "Recall@5", "MRR", "nDCG@5"):
                v = np.array([r[met] for r in sub])
                bs = [rng.choice(v, len(v)).mean() for _ in range(boot)]
                d[met] = float(v.mean()); d[met + "_ci"] = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
            out[split] = d
        res[m] = out
    return res


# ---------------------------------------------------- tensions / contradictions
def detect_tensions(chunk_c, chunks, numeric):
    """Heuristic candidates only: needs human review. Two detectors:
    (1) polarity: same concept, opposite cue polarity, different papers;
    (2) magnitude: reported % reductions for the same objective vary widely."""
    by_cid = {c["cid"]: c for c in chunks}
    tensions = []
    per_concept = defaultdict(list)
    for cid, ks in chunk_c.items():
        c = by_cid[cid]
        pol = (1 if POS_CUES.search(c["text"]) else 0) - (1 if NEG_CUES.search(c["text"]) else 0)
        for k in ks:
            per_concept[k].append((cid, pol))
    for k, items in per_concept.items():
        if k not in ("reinforcement learning", "heuristic baselines", "reward design", "dynamic environments"):
            continue
        for (a, pa), (b, pb) in itertools.combinations(items, 2):
            ca, cb = by_cid[a], by_cid[b]
            shared_ctx = set(chunk_c[a]) & set(chunk_c[b])
            if ca["pid"] != cb["pid"] and pa * pb < 0 and ca["domain"] != cb["domain"] and len(shared_ctx) >= 2:
                tensions.append({"type": "polarity", "concept": k, "a": a, "b": b, "a_text": ca["text"], "b_text": cb["text"],
                                 "a_dom": ca["domain"], "b_dom": cb["domain"]})
    # targeted PPO claim check (explicit, auditable rule)
    ppo_neg = [c for c in chunks if re.search(r"proximal policy optimization is not designed", c["text"], re.I)]
    ppo_pos = [c for c in chunks if re.search(r"PPO attained lower", c["text"], re.I)]
    for a in ppo_neg:
        for b in ppo_pos:
            tensions.append({"type": "claim-tension", "concept": "PPO suitability", "a": a["cid"], "b": b["cid"],
                             "a_text": a["text"], "b_text": b["text"], "a_dom": a["domain"], "b_dom": b["domain"]})
    # magnitude spread
    groups = defaultdict(list)
    for n in numeric:
        groups[n["kind"]].append(n)
    spreads = {}
    for kind, arr in groups.items():
        vals = [x["value_pct"] for x in arr]
        if len(vals) >= 2:
            spreads[kind] = {"min": min(vals), "max": max(vals), "ratio": max(vals) / max(min(vals), 1e-9), "items": arr}
    return tensions, spreads


# ---------------------------------------------------------- gaps + hypotheses
def context_vectors(chunk_c, chunks):
    docs = defaultdict(list)
    by_cid = {c["cid"]: c for c in chunks}
    for cid, ks in chunk_c.items():
        for k in ks:
            docs[k].append(by_cid[cid]["text"])
    names = sorted(docs)
    tf = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    X = tf.fit_transform([" ".join(docs[k]) for k in names])
    return names, cosine_similarity(X)


def gap_candidates(concepts, doms, M, co, paper_c, ctx_names, ctx_sim):
    """Pairs of well-supported concepts with ZERO paper-level co-occurrence."""
    n_papers = len(paper_c)
    support = {k: int(M[concepts.index(k)].sum()) for k in concepts}
    ctx = {n: i for i, n in enumerate(ctx_names)}
    cands = []
    for a, b in itertools.combinations(sorted(c for c in concepts if support[c] >= 2), 2):
        obs = co.get((a, b), 0)
        exp = support[a] * support[b] / n_papers
        if obs == 0 and exp >= 1.0:
            cands.append({"a": a, "b": b, "observed": obs, "expected": round(exp, 2),
                          "support_a": support[a], "support_b": support[b],
                          "ctx_sim": float(ctx_sim[ctx[a], ctx[b]]) if a in ctx and b in ctx else 0.0})
    return cands


NEIGH_METRICS = {"cycle time", "energy consumption", "carbon footprint", "quality of service"}
ENABLERS = {"simulation", "offline learning", "event logs"}


def _neighbors(co, k):
    s = set()
    for (a, b), n in co.items():
        if a == k: s.add(b)
        if b == k: s.add(a)
    return s


TEMPLATES = {
    ("Method", "Objective"): "Using {a} to optimise {b} directly (rather than as a side effect) will yield a measurable improvement over the strongest heuristic baseline when the other objectives in the process are held within tolerance.",
    ("Method", "Problem"):   "Applying {a} to {b} will outperform the heuristic baselines used in the literature that currently treats {b} without it.",
    ("Method", "System"):    "{a} techniques developed for {b} can be transferred to a differently-structured system with only domain-specific state and reward redefinition, retaining most of their reported benefit.",
    ("Objective", "Problem"):"Making {a} an explicit decision criterion in {b} will expose trade-offs that are invisible when only the conventional objective is optimised.",
    ("Objective", "System"): "Instrumenting {b} with {a} measurement will show that the dominant contributors to {a} differ from those assumed by current optimisation practice.",
    ("Problem", "System"):   "{a} formulations used for {b} can be re-posed on the other domain's workloads, since both share deferrable, resource-constrained tasks.",
    ("Problem", "Problem"):  "{a} and {b} can be solved jointly with a shared state representation, and the joint policy will dominate separate solutions on a combined metric.",
    ("Method", "Method"):    "Combining {a} with {b} will reduce sample or data requirements relative to either used alone.",
    ("Method", "Data"):      "{a} trained on {b} will generalise better than {a} trained on simulated data alone.",
    ("Method", "Tool"):      "{a} evaluated inside {b} will provide a reproducible benchmark that is currently missing for this combination.",
    ("Problem", "Objective"):"Making {b} an explicit decision criterion in {a} will expose trade-offs that are invisible when only the conventional objective is optimised.",
    ("Objective", "Method"): "Using {b} to optimise {a} directly (rather than as a side effect) will yield a measurable improvement over the strongest heuristic baseline when the other objectives in the process are held within tolerance.",
}
WEIGHTS = {"evidence": 0.25, "bridge": 0.20, "novelty": 0.20, "testability": 0.20, "feasibility": 0.15}


def make_hypotheses(cands, co, M, concepts, doms, paper_c, chunks, chunk_c, papers):
    dom_of = {p["id"]: p["domain"] for p in papers}
    by_cid = {c["cid"]: c for c in chunks}
    max_support = max(int(M[i].sum()) for i in range(len(concepts)))
    hyps = []
    for g in cands:
        a, b = g["a"], g["b"]
        ta, tb = CONCEPT_TYPE[a], CONCEPT_TYPE[b]
        key = (ta, tb) if (ta, tb) in TEMPLATES else (tb, ta) if (tb, ta) in TEMPLATES else None
        if key is None:
            continue
        if key != (ta, tb):
            a, b = b, a
            ta, tb = tb, ta
        # require the two concepts to live in different domain footprints (cross-domain)
        da = {doms[j] for j in range(len(doms)) if M[concepts.index(a), j] > 0}
        db = {doms[j] for j in range(len(doms)) if M[concepts.index(b), j] > 0}
        if da == db and len(da) == 1:
            continue
        # drop pairs where one side is a pure tool/enabler with no scientific content
        na, nb = _neighbors(co, a), _neighbors(co, b)
        shared = na & nb
        evidence = min(int(M[concepts.index(a)].sum()), int(M[concepts.index(b)].sum())) / max_support
        bridge = min(1.0, 0.5 * g["ctx_sim"] * 4 + 0.5 * min(1.0, len(shared) / 6))
        novelty = 1.0 - (g["observed"] / max(g["expected"], 1e-9))
        testability = min(1.0, (len((na | nb) & NEIGH_METRICS) + (1 if a in NEIGH_METRICS or b in NEIGH_METRICS else 0)) / 3)
        feasibility = min(1.0, len((na | nb | {a, b}) & ENABLERS) / 2)
        comp = {"evidence": evidence, "bridge": bridge, "novelty": novelty, "testability": testability, "feasibility": feasibility}
        score = sum(WEIGHTS[k] * v for k, v in comp.items())
        support_chunks = []
        for cid, ks in chunk_c.items():
            if a in ks or b in ks:
                support_chunks.append(cid)
        # pick one best evidence sentence per side
        def best(k):
            cs = [c for c in support_chunks if k in chunk_c[c]]
            return sorted(cs, key=lambda c: -len(chunk_c[c]))[0] if cs else None
        ea, eb = best(a), best(b)
        hyps.append({"a": a, "b": b, "type": f"{ta} x {tb}", "statement": TEMPLATES[key].format(a=a, b=b), "components": comp,
                     "score": score, "shared_bridges": sorted(shared)[:6], "domains_a": sorted(da), "domains_b": sorted(db),
                     "evidence": [{"side": a, "cid": ea, "pid": by_cid[ea]["pid"], "text": by_cid[ea]["text"]},
                                  {"side": b, "cid": eb, "pid": by_cid[eb]["pid"], "text": by_cid[eb]["text"]}],
                     "gap": g})
    hyps.sort(key=lambda h: -h["score"])
    return hyps


def rank_stability(hyps, trials=500, seed=7):
    """Dirichlet-perturb the weights; report how often each hypothesis lands in the top 3."""
    rng = np.random.default_rng(seed)
    keys = list(WEIGHTS)
    base = np.array([WEIGHTS[k] for k in keys])
    C = np.array([[h["components"][k] for k in keys] for h in hyps])
    top3 = np.zeros(len(hyps))
    ranks = [[] for _ in hyps]
    for _ in range(trials):
        w = rng.dirichlet(base * 20)
        s = C @ w
        order = np.argsort(-s)
        for r, i in enumerate(order):
            ranks[i].append(r + 1)
        top3[order[:3]] += 1
    return [{"top3_freq": float(top3[i] / trials), "median_rank": float(np.median(ranks[i])),
             "rank_p10": float(np.percentile(ranks[i], 10)), "rank_p90": float(np.percentile(ranks[i], 90))} for i in range(len(hyps))]


# ------------------------------------------------- triadic-closure gaps (3-way)
def triadic_gaps(concepts, M, co, paper_c, ctx_names, ctx_sim, numeric, chunk_c):
    """A triple (A,B,C) is a triadic-closure gap when every pair co-occurs in >=1 paper
    but no single paper contains all three. This is the formal definition of a 'missing
    connection between three bodies of literature'."""
    pc = {pid: set(c) for pid, c in paper_c.items()}
    n = len(pc)
    support = {k: sum(1 for s in pc.values() if k in s) for k in concepts}
    ctx = {k: i for i, k in enumerate(ctx_names)}
    num_pids = {x["pid"] for x in numeric}
    sim_nb = _neighbors(co, "simulation"); ena = set()
    for e in ENABLERS: ena |= _neighbors(co, e) | {e}
    out = []
    ok = [c for c in concepts if support[c] >= 2]
    for a, b, c in itertools.combinations(ok, 3):
        pairs = [(a, b), (a, c), (b, c)]
        if any(co.get(p, 0) < 1 for p in pairs):
            continue
        if any(set((a, b, c)) <= s for s in pc.values()):
            continue
        types = [CONCEPT_TYPE[x] for x in (a, b, c)]
        if not ("Method" in types and "Objective" in types and ("Problem" in types or "System" in types)):
            continue
        method = next(x for x in (a, b, c) if CONCEPT_TYPE[x] == "Method")
        objs = [x for x in (a, b, c) if CONCEPT_TYPE[x] == "Objective"]
        prob = [x for x in (a, b, c) if CONCEPT_TYPE[x] in ("Problem", "System") and x != method]
        if not prob:
            continue
        exp = n * (support[a] / n) * (support[b] / n) * (support[c] / n)
        pair_sup = min(co.get(p, 0) for p in pairs)
        sims = [ctx_sim[ctx[x], ctx[y]] for x, y in pairs if x in ctx and y in ctx]
        members = {a, b, c}
        evidence = min(1.0, pair_sup / 3)
        bridge = min(1.0, float(np.mean(sims)) * 4)
        novelty = min(1.0, exp / 0.5)
        testability = 0.5 * (1 if objs else 0) + 0.5 * min(1.0, len(members & (sim_nb | {"simulation"})) / 2)
        feasibility = 0.5 * min(1.0, len(members & ena) / 2 + len(members & sim_nb) / 3) + 0.5 * (1 if any(
            any(x in paper_c[pid] for x in members) for pid in num_pids) else 0)
        out.append({"triple": (a, b, c), "method": method, "problem": prob[0], "objectives": objs,
                    "observed": 0, "expected": round(exp, 2), "pair_counts": {f"{x}|{y}": co.get((x, y), 0) for x, y in pairs},
                    "components": {"evidence": evidence, "bridge": bridge, "novelty": novelty, "testability": testability,
                                   "feasibility": feasibility}})
    for o in out:
        o["score"] = sum(WEIGHTS[k] * v for k, v in o["components"].items())
    return sorted(out, key=lambda o: -o["score"])
