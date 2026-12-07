import unittest, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.chdir(os.path.join(os.path.dirname(__file__), ".."))
from cdre.engine import *

papers, chunks = load_corpus("data/corpus.json")
chunk_c, paper_c = extract_concepts(chunks)
G, co = build_graph(papers, paper_c)
concepts, doms, M = concept_domain_matrix(papers, paper_c)
names, sim = context_vectors(chunk_c, chunks)
numeric = extract_numeric_claims(chunks)

class T(unittest.TestCase):
    def test_extraction(self):
        self.assertIn("carbon footprint", paper_c["P10"])
        self.assertIn("cycle time", paper_c["P01"])
    def test_word_number_parse(self):
        self.assertIn(4.0, [n["value_pct"] for n in numeric if n["pid"] == "P10"])
    def test_graph_has_all_papers(self):
        self.assertEqual(sum(1 for _, d in G.nodes(data=True) if d["kind"] == "paper"), 17)
    def test_retrieval_exact(self):
        r = Retriever(chunks).search_papers("PPO versus A2C carbon footprint", "bm25", 1)
        self.assertEqual(r[0][0], "P13")
    def test_triadic_gap_demo(self):
        t = triadic_gaps(concepts, M, co, paper_c, names, sim, numeric, chunk_c)
        self.assertTrue(any(set(x["triple"]) == {"carbon footprint", "process optimization", "reinforcement learning"} for x in t))
    def test_triadic_has_zero_observed(self):
        pc = [set(c) for c in paper_c.values()]
        for x in triadic_gaps(concepts, M, co, paper_c, names, sim, numeric, chunk_c):
            self.assertFalse(any(set(x["triple"]) <= s for s in pc))
    def test_scores_bounded(self):
        for x in triadic_gaps(concepts, M, co, paper_c, names, sim, numeric, chunk_c):
            self.assertTrue(0 <= x["score"] <= 1.0001)
    def test_weights_sum_to_one(self):
        self.assertAlmostEqual(sum(WEIGHTS.values()), 1.0)
    def test_ppo_tension_detected(self):
        t, _ = detect_tensions(chunk_c, chunks, numeric)
        self.assertTrue(any(x["type"] == "claim-tension" for x in t))

if __name__ == "__main__":
    unittest.main(verbosity=2)
