const fs = require('fs');
const D = require('docx');
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, Header, Footer, PageNumber, AlignmentType,
  HeadingLevel, BorderStyle, WidthType, ShadingType, LevelFormat, PageBreak, TabStopType } = D;

const R = JSON.parse(fs.readFileSync('outputs/results.json'));
const C = { black:'030509', midnight:'080F1D', surface:'101827', ivory:'F4F3EF', silver:'D9E0E8', platinum:'AAB7C8', gold:'C8A96B', blue:'315D91', violet:'6550A0', muted:'929CAB' };
const HEAD = 'Georgia', BODY = 'Arial', MONO = 'Courier New';
const W = 9026; // A4, 1" margins

const f2 = x => x.toFixed(2);
const t = (text, o = {}) => new TextRun({ text, font: BODY, size: 21, color: C.midnight, ...o });
const p = (text, o = {}) => new Paragraph({ spacing: { after: 140, line: 300 }, ...o, children: Array.isArray(text) ? text : [t(text)] });
const h1 = s => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: s })] });
const h2 = s => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: s })] });
const bullet = (text, lvl = 0) => new Paragraph({ numbering: { reference: 'bul', level: lvl }, spacing: { after: 80, line: 290 }, children: Array.isArray(text) ? text : [t(text)] });
const b = (s) => t(s, { bold: true });
const label = s => new Paragraph({ spacing: { before: 120, after: 60 }, children: [new TextRun({ text: s.toUpperCase(), font: MONO, size: 16, color: C.violet, characterSpacing: 40 })] });

const bd = { style: BorderStyle.SINGLE, size: 4, color: C.platinum };
const borders = { top: bd, bottom: bd, left: bd, right: bd };
function cell(content, w, o = {}) {
  const runs = Array.isArray(content) ? content : [new TextRun({ text: String(content), font: BODY, size: o.size || 17, color: o.color || C.midnight, bold: !!o.bold })];
  return new TableCell({ width: { size: w, type: WidthType.DXA }, borders, margins: { top: 60, bottom: 60, left: 90, right: 90 },
    shading: o.fill ? { type: ShadingType.CLEAR, fill: o.fill, color: 'auto' } : undefined,
    children: [new Paragraph({ spacing: { after: 0, line: 250 }, alignment: o.align, children: runs })] });
}
function table(headers, rows, widths, o = {}) {
  const hdr = new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, widths[i], { fill: C.midnight, color: C.ivory, bold: true, size: 17 })) });
  const body = rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, widths[i], { fill: ri % 2 ? 'FFFFFF' : C.ivory, size: o.size || 17 })) }));
  return new Table({ width: { size: widths.reduce((a, c) => a + c, 0), type: WidthType.DXA }, columnWidths: widths, rows: [hdr, ...body] });
}
function img(path, widthPx, caption) {
  const buf = fs.readFileSync(path);
  const w0 = buf.readUInt32BE(16), h0 = buf.readUInt32BE(20);
  const h = Math.round(widthPx * h0 / w0);
  return [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
    children: [new ImageRun({ type: 'png', data: buf, transformation: { width: widthPx, height: h }, altText: { title: caption, description: caption, name: caption } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [new TextRun({ text: caption, font: MONO, size: 15, color: '5A6678' })] })];
}
const spacer = (n = 120) => new Paragraph({ spacing: { after: n }, children: [] });
const rule = () => new Paragraph({ spacing: { after: 160 }, border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: C.gold, space: 1 } }, children: [] });

// ------------------------------------------------------------------ data
const papers = JSON.parse(fs.readFileSync('data/corpus.json'));
const hyps = R.hypotheses;
const ret = R.retrieval;
const methodsName = { tfidf: 'TF-IDF', bm25: 'BM25', lsa: 'LSA (SVD-12)', hybrid: 'Hybrid (BM25+LSA, RRF)' };
const ci = (d, m) => `${f2(d[m])} [${f2(d[m + '_ci'][0])}, ${f2(d[m + '_ci'][1])}]`;

// ----------------------------------------------------------------- cover
const coverCell = (children) => new TableCell({ width: { size: W, type: WidthType.DXA }, shading: { type: ShadingType.CLEAR, fill: C.midnight, color: 'auto' },
  borders: { top: { style: BorderStyle.SINGLE, size: 12, color: C.gold }, bottom: { style: BorderStyle.SINGLE, size: 12, color: C.gold }, left: { style: BorderStyle.NONE, size: 0, color: 'auto' }, right: { style: BorderStyle.NONE, size: 0, color: 'auto' } },
  margins: { top: 700, bottom: 700, left: 500, right: 500 }, children });
const cp = (text, o) => new Paragraph({ spacing: { after: o.after ?? 120 }, alignment: o.align, children: [new TextRun({ text, font: o.font || HEAD, size: o.size, color: o.color, bold: o.bold, italics: o.italics, characterSpacing: o.cs })] });
const cover = [
  spacer(900),
  new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: [W], rows: [new TableRow({ children: [coverCell([
    cp('CLOUD DYNASTY  ·  RESEARCH INTELLIGENCE DIVISION', { font: MONO, size: 17, color: C.gold, cs: 60, after: 500 }),
    cp('Cross-Disciplinary', { size: 66, color: C.ivory, after: 0 }),
    cp('Research Discovery Engine', { size: 66, color: C.ivory, italics: true, after: 300 }),
    cp('Connecting ERP process optimization, reinforcement learning and energy-efficient computing', { size: 26, color: C.silver, after: 500 }),
    cp('BEYOND BOUNDARIES. BEYOND TIME.', { font: MONO, size: 18, color: C.platinum, cs: 80, after: 0 }),
  ])] })] }),
  spacer(500),
  p([t('Prototype report: ingestion, knowledge graph, retrieval evaluation, gap analysis, tension detection, ranked candidate hypotheses', { size: 22, italics: true })]),
  p([t('Version 1.0  ·  3 December 2026  ·  Built through the UM-PI, C & PES framework (Cloud Dynasty)', { size: 19, color: '5A6678' })]),
  spacer(300),
  new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: [W], rows: [new TableRow({ children: [new TableCell({ width: { size: W, type: WidthType.DXA },
    shading: { type: ShadingType.CLEAR, fill: C.ivory, color: 'auto' }, borders: { top: { style: BorderStyle.SINGLE, size: 4, color: C.violet }, bottom: { style: BorderStyle.SINGLE, size: 4, color: C.violet }, left: { style: BorderStyle.SINGLE, size: 4, color: C.violet }, right: { style: BorderStyle.SINGLE, size: 4, color: C.violet } },
    margins: { top: 140, bottom: 140, left: 200, right: 200 },
    children: [new Paragraph({ spacing: { after: 60 }, children: [new TextRun({ text: 'READ THIS FIRST', font: MONO, size: 16, color: C.violet, bold: true, characterSpacing: 40 })] }),
      new Paragraph({ spacing: { after: 0, line: 280 }, children: [t('Every hypothesis in this report is machine-generated and unverified. None is an established scientific finding. The corpus is a 17-paper demonstration set built from excerpts retrieved by web search, so every "gap" means "absent from this corpus", not "absent from the literature". Verify against the original papers before relying on any statement.', { size: 19 })] })] })] })] }),
  new Paragraph({ children: [new PageBreak()] }),
];

// ------------------------------------------------------------ exec summary
const top = hyps[0], top2 = hyps[1];
const bestNdcgLex = Math.max(...Object.values(ret).map(r => r.lexical['nDCG@5']));
const paraN = Object.values(ret)[0].paraphrase['nDCG@5'];
const paraVals = Object.values(ret).map(r => r.paraphrase['nDCG@5']);
const exec = [
  h1('Executive summary'),
  p('The Cross-Disciplinary Research Discovery Engine (CDRE) ingests research evidence, extracts concepts and numeric claims, builds a knowledge graph, and searches that graph for connections that the literature in hand does not yet make. This report documents a working Python prototype and a demonstration across three unrelated bodies of work: ERP / business-process optimization, green business-process management, and energy-efficient data-center computing, with reinforcement learning as the shared method.'),
  label('Headline results from the demonstration run'),
  bullet([b('Corpus and graph. '), t(`${R.corpus.papers} papers, ${R.corpus.chunks} evidence notes, ${R.corpus.concepts_found} concepts; knowledge graph of ${R.corpus.graph_nodes} nodes and ${R.corpus.graph_edges} edges (${R.corpus.edges_by_rel.MENTIONS} mention, ${R.corpus.edges_by_rel.CO_OCCURS} co-occurrence, ${R.corpus.edges_by_rel.CITES} verified citation edges).`)]),
  bullet([b('Bridges. '), t(`${R.bridges.length} concepts appear in at least two domains. Only simulation and resource allocation span all three.`)]),
  bullet([b('Main gap found. '), t(`Reinforcement learning, process optimization and carbon footprint are each studied in pairs (3, 4 and 3 papers per pair) but no paper in the corpus contains all three. This is the engine's top-ranked candidate (H1, score ${f2(top.score)}), followed by the energy-consumption variant (H2, ${f2(top2.score)}).`)]),
  bullet([b('Tensions. '), t('One explicit claim tension (PPO suitability) and two weak polarity candidates. These are leads for human review, not confirmed contradictions.')]),
  bullet([b('Retrieval. '), t(`On queries that share vocabulary with the notes, all four methods rank a relevant paper first every time (MRR 1.00). On paraphrased queries nDCG@5 falls to ${f2(Math.min(...paraVals))}–${f2(Math.max(...paraVals))} and the methods are statistically indistinguishable at n = 8.`)]),
  bullet([b('Ranking robustness. '), t('H1, H2 and H3 stay in the top three in at least 99% of 500 random weight perturbations. Ranks 4 to 13 are fragile and should be read as an unordered pool.')]),
  bullet([b('Verification. '), t('9 of 9 unit tests pass. The code was executed in this environment; the scientific hypotheses were not tested.')]),
  rule(),
  label('Contents'),
  ...['1  Task, scope and assumptions', '2  Professional team formation', '3  Specialized engine architecture', '4  Corpus and ingestion', '5  Knowledge graph and cross-domain bridges',
    '6  Retrieval evaluation', '7  Contradiction and tension detection', '8  Research gaps', '9  Ranked candidate hypotheses', '10  Quality assurance and requirements traceability',
    '11  Optimization recommendations and roadmap', '12  Limitations and pending work', 'A  Reproduction guide', 'B  Source list'].map(s => p([t(s, { size: 20 })], { spacing: { after: 40 } })),
  new Paragraph({ children: [new PageBreak()] }),
];

// ----------------------------------------------------------------- 1-3
const s1 = [
  h1('1  Task, scope and assumptions'),
  p('Task: build a platform that ingests research papers and technical documents, extracts concepts, methods and findings, constructs a citation and knowledge graph, identifies cross-domain relationships, detects contradictory findings, discovers underexplored connections, generates testable and transparently ranked hypotheses with evidence, and produces visual research maps and reports. Demonstrate it on at least three unrelated domains.'),
  label('Assumptions made (no clarification was needed to proceed)'),
  bullet('The three demonstration domains are ERP / business-process optimization, reinforcement learning and energy-efficient computing. A fourth bridging cluster, Green BPM, appeared naturally in the search and is reported as its own domain because it is the closest existing literature to the proposed connection.'),
  bullet('The sandbox that built the prototype had no outbound network access. Literature was retrieved with web search, and the evidence is stored as short paraphrased notes in data/corpus.json with a source URL per paper. Full-text PDF parsing is therefore not part of this version.'),
  bullet('Hypotheses are phrased as falsifiable statements with a minimal test protocol. They are leads for a researcher, not conclusions.'),
  bullet('Branding follows the Cloud Dynasty Celestial Sovereignty Palette. The brand typefaces (Cormorant Garamond, Manrope, IBM Plex Mono) were not installable offline, so Georgia, Arial and Courier New stand in. Swap them in the DOCX styles if the fonts are available on your machine.'),
];

const team = [
  ['Data Scientist', 'Gap-detection logic, hypothesis scoring design, sensitivity analysis', 'Core'],
  ['Statistician', 'Bootstrap confidence intervals, weight-perturbation stability, expected-versus-observed co-occurrence test', 'Core / Review'],
  ['NLP Engineer', 'Concept lexicon, numeric-claim extraction, polarity cues', 'Core'],
  ['RAG Engineer', 'Chunking, TF-IDF / BM25 / LSA / hybrid retrieval, evaluation harness', 'Core'],
  ['ML Engineer', 'Latent semantic analysis, context-similarity bridging', 'Supporting'],
  ['AI Agent Developer', 'Pipeline orchestration and human-review gate design', 'Supporting'],
  ['Python Developer', 'Package structure, CLI run script, unit tests', 'Core'],
  ['Data Integration Engineer', 'Corpus schema, citation CSV hook, GraphML / CSV / JSON exports', 'Supporting'],
  ['Data Visualization / BI Developer', 'Seven branded figures: architecture, graph, heat map, ranking, retrieval, gap map, effect sizes', 'Core'],
  ['Technical Documentation Writer', 'This report, reproduction guide, limitations register', 'Core / Review'],
];
const s2 = [
  h1('2  Professional team formation'),
  p('All ten supplied professions were activated because each maps to a distinct pipeline stage. Collaboration is prompt-level orchestration inside one model: the roles are analysis perspectives with explicit hand-offs, not parallel independent agents.'),
  table(['Profession', 'Responsibility in this build', 'Role'], team, [2400, 5326, 1300]),
  spacer(),
  p([b('Cross-professional reviews performed: '), t('the Statistician challenged the first retrieval result (a perfect MRR was a sign the test queries were too easy, which led to adding paraphrased queries); the Data Scientist rejected an early pairwise-only gap method because it could not express a three-way gap, which led to the triadic-closure definition in section 8; the Technical Writer forced every claim of novelty to be scoped to "within this corpus".')]),
  p([b('Missing expertise: '), t('a domain expert in ERP systems (for example an SAP or ERPNext functional consultant) and a sustainability or life-cycle-assessment specialist should review the top hypotheses before any experiment is designed. Neither was in the supplied registry.')]),
];

const s3 = [
  h1('3  Specialized engine architecture'),
  ...img('figures/fig0_architecture.png', 590, 'Figure 0. CDRE pipeline. The human review gate is a design requirement, not an afterthought.'),
  table(['Engine', 'Owner', 'What it does (module / function)'], [
    ['Ingestion', 'Data Integration', 'Loads corpus.json into papers and evidence chunks (engine.load_corpus)'],
    ['Concept and claim extraction', 'NLP Engineer', '23-concept typed lexicon (Method, Problem, Objective, System, Tool, Data, Resource); numeric claims including word numbers (extract_concepts, extract_numeric_claims)'],
    ['Knowledge graph', 'Data Scientist', 'Paper and concept nodes; MENTIONS, CO_OCCURS and CITES edges; GraphML export (build_graph)'],
    ['Retrieval', 'RAG Engineer', 'TF-IDF, own BM25, LSA, reciprocal-rank-fusion hybrid; paper-level aggregation (Retriever)'],
    ['Bridge finder', 'ML Engineer', 'Concepts present in 2+ domains; context-similarity matrix (bridges, context_vectors)'],
    ['Gap finder', 'Statistician', 'Pairwise zero-co-occurrence gaps and triadic-closure gaps, each with an expected-count baseline (gap_candidates, triadic_gaps)'],
    ['Tension detector', 'NLP Engineer', 'Polarity screen, explicit claim-tension rule, magnitude-spread check (detect_tensions)'],
    ['Hypothesis ranker', 'Data Scientist', 'Five weighted criteria, Dirichlet weight-perturbation stability (make_hypotheses, rank_stability)'],
    ['Reporting', 'Visualization / Writer', 'viz.py figures; this DOCX and its PDF'],
  ], [1900, 1700, 5426]),
];

// ----------------------------------------------------------------- 4 corpus
const dshort = { 'ERP/BPO': 'ERP / BPO', 'Green BPM': 'Green BPM', 'Energy-efficient computing': 'Energy computing' };
const s4 = [
  h1('4  Corpus and ingestion'),
  p('Seventeen papers were collected by web search across the three areas. For each, the engine stores one to four short evidence notes that paraphrase the abstract or introduction excerpts the search returned. The notes are not full-text readings and are not quotations. Authors are listed as they appeared in the retrieved text; one record (P17) did not expose author names.'),
  table(['ID', 'Domain', 'Year', 'Paper', 'Source'], papers.map(q => [q.id, dshort[q.domain], String(q.year), q.title + ' (' + q.authors + ')', q.url.replace('https://', '')]), [560, 1250, 600, 4116, 2500], { size: 15 }),
  spacer(),
  p([b('Counts: '), t(`${R.corpus.chunks} evidence notes; domain split 4 ERP / BPO, 5 Green BPM, 8 energy-efficient computing. The imbalance matters: energy-computing concepts have more support, which inflates their support counts in the scoring.`)]),
];

// ----------------------------------------------------------------- 5 KG
const br = R.bridges.map(x => [x.concept, x.domains.map(d => dshort[d]).join(', '), String(x.papers)]);
const s5 = [
  h1('5  Knowledge graph and cross-domain bridges'),
  ...img('figures/fig1_knowledge_graph.png', 560, 'Figure 1. Knowledge graph. Papers sit on three domain arcs; concepts sit between the domains that mention them.'),
  table(['Graph statistic', 'Value'], [
    ['Nodes', `${R.corpus.graph_nodes} (17 papers, 23 concepts)`], ['MENTIONS edges (paper to concept)', String(R.corpus.edges_by_rel.MENTIONS)],
    ['CO_OCCURS edges (concept to concept, paper level)', String(R.corpus.edges_by_rel.CO_OCCURS)], ['CITES edges (verified, in-corpus)', '0'],
  ], [5600, 3426]),
  spacer(),
  p([b('About citations. '), t('The retrieved excerpts did not show any in-corpus citation between the 17 papers, and an edge was only allowed if the text supported it. The engine reads verified edges from data/citations.csv and adds them as CITES edges; the file is empty in this run. Concept co-occurrence is used as the connecting structure instead. A production run needs full-text reference parsing (for example GROBID plus a DOI resolver) to fill the citation layer.')]),
  ...img('figures/fig2_coverage.png', 430, 'Figure 2. Number of papers mentioning each concept, by domain.'),
  h2('Bridging concepts'),
  p('A bridging concept appears in at least two domains. These are the places where cross-domain reading is most likely to be productive.'),
  table(['Concept', 'Domains', 'Papers'], br, [3000, 4826, 1200]),
  new Paragraph({ children: [new PageBreak()] }),
];

// ----------------------------------------------------------------- 6 retrieval
const rows6 = Object.keys(ret).map(m => [methodsName[m], ci(ret[m].lexical, 'nDCG@5'), ci(ret[m].paraphrase, 'nDCG@5'), ci(ret[m].all, 'MRR'), ci(ret[m].all, 'Recall@5')]);
const s6 = [
  h1('6  Retrieval evaluation'),
  p('Twenty-six queries with hand-assigned relevant papers: 18 lexical queries that reuse terms from the notes and 8 paraphrased queries that avoid them. Metrics are paper-level (a paper counts once, at its best-ranked note): P@1, Recall@5, MRR and nDCG@5, with 95% bootstrap confidence intervals over queries.'),
  ...img('figures/fig4_retrieval.png', 590, 'Figure 4. Retrieval metrics by method and query type.'),
  table(['Method', 'nDCG@5 lexical (n=18)', 'nDCG@5 paraphrase (n=8)', 'MRR all (n=26)', 'Recall@5 all (n=26)'], rows6, [2200, 1900, 1900, 1513, 1513], { size: 16 }),
  spacer(),
  h2('How to read this'),
  bullet('Lexical queries are close to saturated, so they cannot separate the methods. They show only that the pipeline is wired correctly.'),
  bullet(`Paraphrase queries are the realistic test. Every method scores low (nDCG@5 between ${f2(Math.min(...paraVals))} and ${f2(Math.max(...paraVals))}), the intervals overlap heavily, and no method can be declared better. The hybrid did not beat plain BM25.`),
  bullet('The relevance labels were written by the system builders, and the corpus is tiny (33 notes). These numbers are a smoke test, not a benchmark. An independent labeler and a few hundred documents are needed before reporting retrieval quality externally.'),
  bullet('Practical implication: lexical methods alone will miss conceptually related papers that use different vocabulary, which is the exact case cross-domain discovery cares about. A dense embedding model (such as a scientific-text encoder) is the first upgrade to test, and could not be run offline here.'),
];

// ----------------------------------------------------------------- 7 tensions
const tn = R.tensions;
const s7 = [
  h1('7  Contradiction and tension detection'),
  p('Three detectors run: a polarity screen (same concept, opposite wording cues, different papers and domains, at least two shared concepts), one explicit auditable rule for PPO claims, and a magnitude check on reported percentage reductions. Output is a review queue. Whether two claims truly contradict depends on the setting, baseline and metric, which keyword rules cannot judge.'),
  table(['Type', 'Concept', 'Claim A', 'Claim B', 'Assessment'], tn.map(x => [x.type, x.concept, `${x.a}: ${x.a_text}`, `${x.b}: ${x.b_text}`,
    x.type === 'claim-tension' ? 'Real tension in framing, not a contradiction: different comparisons (PPO against a rollout method versus PPO against A2C). Worth testing PPO on process workloads.' : 'Weak candidate. Wording differs but the claims concern different tasks. Needs human review.']), [900, 1300, 2600, 2600, 1626], { size: 14 }),
  spacer(),
  ...img('figures/fig6_spread.png', 480, 'Figure 6. Reported reductions as stated by each paper.'),
  p([b('Magnitude spread. '), t('Reported reductions run from 4% (a related-work figure for carbon-aware load shifting quoted in P10) through 13% (multi-agent RL carbon reduction, P13) to 28% (process-simulation energy reduction, P07). They use different baselines, systems and metrics, so the spread is not a contradiction. It does show that no common yardstick exists across these domains, which itself motivates a shared benchmark.')]),
];

// ----------------------------------------------------------------- 8 gaps
const gaps = R.pair_gaps.length;
const s8 = [
  h1('8  Research gaps'),
  p([b('Definition. '), t('A triadic-closure gap is a triple of concepts where every pair co-occurs in at least one paper but no paper contains all three. The engine also reports the expected count if the three were independent, so that an absence between rare concepts is not mistaken for a finding.')]),
  ...img('figures/fig5_gap_map.png', 400, 'Figure 5. The top triadic gap: reinforcement learning, process optimization and carbon footprint.'),
  table(['Pair', 'Papers containing the pair'], Object.entries(hyps[0].gap.pair_counts).map(([k, v]) => [k.replace('|', '  +  '), String(v)]).concat([['all three', '0   (expected if independent: ' + hyps[0].gap.expected + ')']]), [6000, 3026]),
  spacer(),
  p('Interpretation: the reinforcement-learning-for-process-optimization papers do not optimize carbon, the Green BPM papers do not use reinforcement learning, and the data-center papers do not treat business processes. The closest neighbor in the corpus is carbon-aware process execution (P08), which shifts work using forecasts rather than learning a policy.'),
  p([b('Scope warning. '), t(`Only four triadic gaps survived the filters, and ${gaps} pairwise gaps were found. The gap is an observation about 17 papers. Before treating it as a research opportunity, run a systematic search in Scopus, Web of Science or Semantic Scholar for work combining all three, including 2025–2026 preprints, which this search may have missed.`)]),
  new Paragraph({ children: [new PageBreak()] }),
];

// ----------------------------------------------------------------- 9 hypotheses
const W_ = R.weights;
const s9 = [
  h1('9  Ranked candidate hypotheses'),
  p('Each hypothesis is generated from a gap and scored on five criteria with fixed, published weights. The score is a triage aid, not a probability of being true.'),
  table(['Criterion', 'Weight', 'How it is computed'], [
    ['Evidence support', f2(W_.evidence), 'Smallest pair-level paper count behind the concepts, scaled'],
    ['Bridge strength', f2(W_.bridge), 'Similarity of the contexts in which the concepts appear'],
    ['Novelty (in corpus)', f2(W_.novelty), 'How surprising the observed absence is given each concept\'s frequency'],
    ['Testability', f2(W_.testability), 'A measurable objective is present and a simulator exists for the concepts'],
    ['Feasibility', f2(W_.feasibility), 'Offline data, event logs or simulators plus an existing quantitative result'],
  ], [2300, 900, 5826]),
  spacer(),
  ...img('figures/fig3_hypotheses.png', 560, 'Figure 3. Top eight hypotheses, stacked by weighted criterion.'),
  table(['ID', 'Candidate hypothesis (template-generated)', 'Score', 'Top-3 freq.'], hyps.slice(0, 8).map(h => [h.id, h.statement, f2(h.score), Math.round(h.stability.top3_freq * 100) + '%']), [600, 6226, 800, 1400], { size: 15 }),
  spacer(),
  p([b('Stability. '), t('Weights were resampled 500 times around the published values. H1, H2 and H3 almost never leave the top three; everything below is sensitive to the weights. H1 scoring exactly 1.00 means it saturates every criterion in a small corpus, so treat it as "clearly first", not "perfect".')]),
  p([b('Quality caveat on pair-level hypotheses. '), t('The triadic hypotheses (H1, H2 and the offline-learning variant) are the demonstration\'s headline. The pairwise ones (for example H3 and H4) use generic sentence templates and read awkwardly; they flag where to look and are not polished research questions.')]),
];
for (const h of hyps.slice(0, 5)) {
  const seen = new Set(); const ev = h.evidence.filter(e => { const k = e.pid + e.cid; if (seen.has(k)) return false; seen.add(k); return true; });
  s9.push(h2(`${h.id}  ·  score ${f2(h.score)}  ·  ${h.order === 3 ? 'triadic gap' : 'pairwise gap'}`));
  s9.push(p([b('Statement. '), t(h.statement)]));
  s9.push(p([b('Gap evidence. '), t(h.order === 3 ? `All three pairs are studied (${Object.values(h.gap.pair_counts).join(', ')} papers), none of the corpus contains the triple.` : `No paper contains both concepts; expected ${h.gap.expected} if independent.`)]));
  for (const e of ev) s9.push(bullet([t(`${e.pid} (${e.side}): `, { bold: true, size: 19 }), t(e.text, { size: 19 })]));
  s9.push(p([b('Minimal test. '), t(`Independent variable: ${h.protocol.independent}. Outcome: ${h.protocol.dependent}. Benchmark: ${h.protocol.benchmark}. Falsified if: ${h.protocol.falsified_if}.`)]));
  s9.push(p([b('Status. '), t('Candidate. Not verified. No experiment has been run.', { color: C.violet })]));
}
s9.push(new Paragraph({ children: [new PageBreak()] }));

// ----------------------------------------------------------------- 10 QA
const s10 = [
  h1('10  Quality assurance and requirements traceability'),
  p('Unit tests (tests/test_engine.py) cover concept extraction, word-number parsing, graph completeness, exact-match retrieval, existence and validity of the triadic gap (no paper contains the triple), score bounds, weight normalization and the PPO tension rule. All 9 passed. The pipeline was executed end to end and all seven figures, the GraphML, CSV and JSON outputs were generated.'),
  table(['#', 'Requirement', 'Implemented by', 'Status'], [
    ['1', 'Ingest papers and technical documents', 'load_corpus (JSON of evidence notes)', 'Partial: no PDF or full-text parser yet'],
    ['2', 'Extract concepts, methods, findings', 'Typed lexicon, numeric claims', 'Partial: lexicon only, no learned extraction'],
    ['3', 'Citation and knowledge graph', 'build_graph, citations.csv hook', 'Partial: graph done, 0 verified citation edges'],
    ['4', 'Cross-domain relationships', 'bridges, context_vectors', 'Done (small scale)'],
    ['5', 'Contradictory findings', 'detect_tensions', 'Partial: precision unmeasured, 1 real tension'],
    ['6', 'Underexplored connections', 'gap_candidates, triadic_gaps', 'Done (within corpus only)'],
    ['7', 'Testable hypotheses', 'make_hypotheses, run.py templates', 'Done (template-generated)'],
    ['8', 'Transparent ranking', 'Five weighted criteria, rank_stability', 'Done'],
    ['9', 'Evidence-backed explanations', 'Evidence notes with paper IDs and URLs', 'Done, but notes are not full-text verified'],
    ['10', 'Visual maps and reports', 'viz.py, this DOCX and PDF', 'Done'],
    ['11', 'Retrieval evaluation', 'evaluate_retrieval, 26 queries', 'Done as smoke test; labels not independent'],
    ['12', 'At least three unrelated domains', 'ERP / BPO, Green BPM, energy computing', 'Done (Green BPM is adjacent to the other two)'],
  ], [450, 2900, 2900, 2776], { size: 16 }),
  spacer(),
  p([b('Validation honesty. '), t('"Done" means implemented and run, not scientifically validated. The only external validation possible in this build was exact-match retrieval and internal consistency checks.')]),
];

// ----------------------------------------------------------------- 11 optimize
const s11 = [
  h1('11  Optimization recommendations and roadmap'),
  table(['Limitation now', 'Proposed improvement', 'Expected benefit', 'How to validate'], [
    ['Lexical concepts miss new terms', 'Scientific-text embeddings plus open-vocabulary phrase extraction', 'Better recall of paraphrased concepts and new fields', 'Re-run section 6 with independent labels'],
    ['Notes are paraphrased excerpts', 'Full-text ingestion with PDF parsing and section-aware chunking', 'Findings and numbers traceable to exact passages', 'Spot-audit 30 notes against full texts'],
    ['No citation layer', 'Reference parsing and DOI matching via open scholarly APIs', 'Citation graph, co-citation and bibliographic coupling', 'Compare against a manual citation list'],
    ['Polarity rules are crude', 'Natural-language-inference model on claim pairs with concept and metric alignment', 'Higher precision tension queue', 'Label 100 pairs, report precision and recall'],
    ['Template hypotheses', 'LLM-assisted drafting from the same evidence, kept behind the scoring and human gate', 'Readable research questions', 'Blind expert rating against templates'],
    ['Tiny corpus', 'Scale to a few thousand papers per domain', 'Gap statistics become meaningful', 'Report gap counts against a null model'],
  ], [2000, 2500, 2300, 2226], { size: 15 }),
  spacer(),
  h2('Roadmap'),
  bullet([b('Phase 1 (weeks 1 to 3): '), t('systematic literature check of H1 and H2; domain-expert review; independent relevance labels.')]),
  bullet([b('Phase 2 (weeks 4 to 8): '), t('full-text ingestion, citation parsing, embedding retrieval, rerun of every figure.')]),
  bullet([b('Phase 3 (weeks 9 to 16): '), t('simulation experiment for H1: reinforcement-learning resource allocation with a carbon-aware reward on archetypal process models, compared with time-shift baselines, over at least 30 seeds.')]),
  bullet([b('Phase 4: '), t('web interface with filtering, evidence drill-down and exportable review packets.')]),
];

// ----------------------------------------------------------------- 12 limits
const s12 = [
  h1('12  Limitations and pending work'),
  bullet('The corpus is 17 papers drawn from search excerpts. Every statement about absence is limited to it.'),
  bullet('Evidence notes paraphrase abstracts or introductions and were not checked against full texts. One figure (4% from load shifting, in P10) is a related-work claim quoted in that paper, not its own result.'),
  bullet('Retrieval labels were assigned by the builders; paraphrase results are weak and the confidence intervals are wide.'),
  bullet('Hypothesis scores rely on corpus statistics and simple criteria, and ranks below the top three are sensitive to the weights.'),
  bullet('No hypothesis has been experimentally tested, and none should be presented as a discovery.'),
  bullet('Brand typefaces were substituted with system fonts; the palette and structure follow the Cloud Dynasty architecture.'),
  bullet('Pending: PDF and full-text ingestion, verified citation edges, embedding retrieval, independent evaluation, expert review.'),
];

// ----------------------------------------------------------------- appendices
const appA = [
  new Paragraph({ children: [new PageBreak()] }),
  h1('A  Reproduction guide'),
  p('The prototype needs Python 3 with numpy, scipy, scikit-learn, networkx and matplotlib. It makes no network calls.'),
  ...['cd cdre', 'python3 run.py                 # outputs/ and figures/', 'python3 tests/test_engine.py   # 9 unit tests', 'node build_report.js           # DOCX (docx npm package)'].map(l =>
    new Paragraph({ spacing: { after: 30 }, shading: { type: ShadingType.CLEAR, fill: C.ivory, color: 'auto' }, children: [new TextRun({ text: '  ' + l, font: MONO, size: 18 })] })),
  spacer(),
  table(['File', 'Purpose'], [
    ['data/corpus.json', 'Papers and evidence notes (edit or extend to add papers)'], ['data/qrels.json', 'Retrieval queries and relevant paper IDs'],
    ['data/citations.csv', 'Verified in-corpus citation pairs (empty)'], ['cdre/engine.py', 'Extraction, graph, retrieval, gaps, tensions, hypotheses'],
    ['cdre/viz.py', 'Cloud Dynasty branded figures'], ['outputs/knowledge_graph.graphml', 'Graph for Gephi, Cytoscape or networkx'],
    ['outputs/hypotheses.csv, results.json', 'All ranked hypotheses and raw results'],
  ], [3300, 5726]),
];
const appB = [
  h1('B  Source list'),
  p('Original sources for the evidence notes. Verify claims against these before citing.'),
  ...papers.map(q => new Paragraph({ spacing: { after: 60, line: 270 }, children: [new TextRun({ text: `${q.id}  `, font: MONO, size: 17, color: C.violet }), t(`${q.authors} (${q.year}). ${q.title}. `, { size: 18 }), new TextRun({ text: q.url, font: MONO, size: 15, color: C.blue })] })),
];

// ----------------------------------------------------------------- doc
const doc = new Document({
  creator: 'Cloud Dynasty', title: 'Cross-Disciplinary Research Discovery Engine', description: 'Prototype report',
  styles: {
    default: { document: { run: { font: BODY, size: 21, color: C.midnight } } },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: HEAD, size: 36, bold: false, color: C.midnight },
        paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0, border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: C.gold, space: 4 } } } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: HEAD, size: 26, italics: true, color: C.blue },
        paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ] },
  numbering: { config: [{ reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } }, run: { color: C.gold } } },
    { level: 1, format: LevelFormat.BULLET, text: '–', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1080, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, right: 1440, bottom: 1200, left: 1440 } }, titlePage: true },
    headers: { default: new Header({ children: [new Paragraph({ border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: C.platinum, space: 4 } }, tabStops: [{ type: TabStopType.RIGHT, position: W }],
      children: [new TextRun({ text: 'CLOUD DYNASTY', font: MONO, size: 15, color: C.gold, characterSpacing: 60 }), new TextRun({ text: '\tCross-Disciplinary Research Discovery Engine', font: HEAD, size: 17, italics: true, color: '5A6678' })] })] }), first: new Header({ children: [new Paragraph({ children: [] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ tabStops: [{ type: TabStopType.RIGHT, position: W }],
      children: [new TextRun({ text: 'Beyond Boundaries. Beyond Time.  ·  Candidate hypotheses are unverified', font: MONO, size: 14, color: C.muted }), new TextRun({ children: ['\tPage ', PageNumber.CURRENT], font: MONO, size: 14, color: C.muted })] })] }), first: new Footer({ children: [new Paragraph({ children: [] })] }) },
    children: [...cover, ...exec, ...s1, ...s2, ...s3, ...s4, ...s5, ...s6, ...s7, ...s8, ...s9, ...s10, ...s11, ...s12, ...appA, ...appB],
  }],
});
Packer.toBuffer(doc).then(buf => { fs.writeFileSync('outputs/CDRE_Report.docx', buf); console.log('docx written', buf.length); });
