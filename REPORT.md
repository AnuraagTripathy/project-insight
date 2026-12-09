# Project INSIGHT: Learning to Retrieve Research Inspiration Beyond Semantic Similarity

**Anuraag Tripathy** · CMSC673 Machine Learning Capstone · Final report, December 2026
Code, results and reproduction steps: <https://github.com/AnuraagTripathy/project-insight>

Every number below is held out (5-fold cross-validation over projects) and comes from a file in `results/`; brackets are
95% paired-bootstrap intervals over the 207 projects. "Core" and "subfield" are ScholarCatalyst's two question types and
are reported separately throughout, as in the benchmark paper.

---

## 1. Background and motivation

### The problem

AI systems are getting good at solving research problems once someone has posed them, but they are still weak at the
step that comes first: noticing which earlier idea a new project needs. Literature search ranks papers by how similar
they are to a question. The papers that actually spark new work are often not the most similar ones. When the lead
authors of 207 recent computer science projects labeled the prior papers that did or could have advanced their work,
49.5% came from outside the project's subject area, and 44% of the credited papers behind the narrower questions were
never cited (Kim et al., 2026). On that benchmark, ScholarCatalyst, the best embedding retriever reaches a Recall@20 of
0.39 on core questions, and an agent that searches repeatedly with the same tool does worse (Kim et al., 2026).

The reason is that the papers authors **rejected** are at least as similar to the question as the papers they credited.
That is also what makes the problem learnable for the first time: a model trained to separate credited from rejected
papers for the same question cannot succeed by measuring similarity, so it is pushed to learn something else.

**Question of this project.** Can a model learn the difference between a paper that inspired a project and one that
only resembles it, using the authors' own judgments as training data, and where does that break down?

- **RQ1. Where does similarity search fail?** Coverage (Recall@100), then recall by retriever rank, in-field vs
  cross-field, and inspiration type. No training.
- **RQ2. Can a reranker learn what makes a paper inspiring?** Train a cross-encoder on credited vs rejected pairs and
  compare it with the same model untrained (the main planned comparison).
- **RQ3. Can training the first-stage retriever widen coverage?** Contrastively fine-tune an embedding model and check
  whether more credited papers reach the top 100.

### Related work

- **Inspiration and literature-based discovery.** The idea that discoveries hide in connections between papers that
  never cite each other goes back to Swanson's "undiscovered public knowledge" (Swanson, 1986). LLM systems now
  retrieve prior work as raw material for new ideas: SciMON (Wang et al., 2024) and MOOSE-Chem (Yang et al., 2025)
  generate hypotheses from retrieved inspirations, and ResearchBench benchmarks inspiration retrieval as one stage of
  discovery (Liu et al., 2026). MIR trains dense retrievers for methodology inspiration from citation relationships
  (Garikaparthi et al., 2025), HyBIRD adds hyperbolic bridges on top of a frozen MIR retriever (Yang et al., 2026), and
  RATIO mines about 3M query-paper pairs for typed ideation moves as distant supervision (Sharon & Hope, 2026). In all
  of these, which paper inspired which is inferred from text or citations.
- **ScholarCatalyst** (Kim et al., 2026) is built on authors' firsthand accounts instead: 184 authors judged candidate
  papers for 894 questions and wrote rationales. It shows that citation intent is a weak proxy and that LLM query
  rewriting, including HyDE (Gao et al., 2023), does not reliably help. It reports only off-the-shelf baselines; as of
  October 2026 we found no published model trained on its labels.
- **Scientific literature retrieval.** Citation-trained embeddings such as SPECTER (Cohan et al., 2020) and the
  SciRepEval suite (Singh et al., 2023) model topical relatedness. LitSearch (Ajith et al., 2024), CiteME (Press et al.,
  2024) and PaSa (He et al., 2025) target papers whose relevance is stated in the text; BRIGHT shows that relevance
  requiring reasoning defeats standard retrievers (Su et al., 2025). In ScholarCatalyst the relevance is latent and
  judged by the authors.
- **Learned retrieval and reranking.** BM25 remains a strong lexical baseline (Robertson & Zaragoza, 2009; Thakur et
  al., 2021). Dense bi-encoders are trained contrastively with in-batch and hard negatives (Karpukhin et al., 2020; van
  den Oord et al., 2018). Cross-encoders read the query and document together and reorder a short list (Nogueira & Cho,
  2019). Qwen3-Embedding and Qwen3-Reranker (Zhang et al., 2025) are strong open models small enough to fine-tune,
  especially with low-rank adapters (Hu et al., 2022). Mined "negatives" are often unlabeled positives, a failure mode
  handled by denoising (Qu et al., 2021) and studied as positive-unlabeled learning (Elkan & Noto, 2008).
- **Research judgment.** TASTE measures model agreement with AI safety researchers on pairs of proposals (Baig et al.,
  2026), and Si, Yang & Hashimoto (2025) compare LLM and expert research ideas. Both evaluate ideas that already exist,
  not the search that surfaces them.

**Gap.** No work had tested whether a model trained on author-judged inspiration labels beats similarity search on
held-out projects, or separated how much of the failure is ranking (the paper is retrieved but ranked too low) versus
coverage (it is never retrieved).

---

## 2. Methods and accomplishments

### 2.1 Data

ScholarCatalyst (CC BY-NC 4.0; downloaded by `scripts/download_data.py`, never committed) has a corpus of 190,896 papers
(title, abstract, date, category) and 894 questions from 207 projects: 207 core questions (one per project; on average
3.19 credited and 10.01 rejected papers) and 687 subfield questions (6.09 credited, 6.88 rejected). There is only a test
split. Data quirks that shaped the code (`notebooks/01_explore_dataset.ipynb`): four date formats, categories that mix
arXiv codes with Semantic Scholar and OpenAlex labels, 905 papers credited for one question and rejected for another
(rejection is question-specific), and 27 credited pairs dated after their source paper.

### 2.2 Evaluation protocol (fixed before any training)

1. **Date filter.** A question's candidates are papers published no later than its source paper; labeled papers are
   always kept (otherwise the 27 late credited pairs would be unreachable). A strict version is reported as a check.
2. **Project-level folds.** The 207 projects are split into 5 folds; all questions of a project share a fold (they share
   credited papers). Each model trains on 4 folds, with about 20% of the training projects held out for early stopping,
   and is tested on the 5th, so every question gets exactly one held-out score (`results/folds.csv`).
3. **Unlabeled is not negative.** Only author-rejected papers are true negatives.
4. **Metrics** (`src/insight/metrics.py`). Recall@K is the share of a question's credited papers in the top K, averaged
   over questions; nDCG@20 also rewards ranking them higher; **pairwise accuracy** is the share of (credited, rejected)
   pairs of the same question where the credited paper scores higher (0.5 is chance).
5. **Statistics** (`src/insight/stats.py`). Paired bootstrap over projects (10,000 resamples), because 207 projects, not
   894 questions, is the true sample size. The p values of all 108 comparisons in the results table, planned and second
   round, are corrected together with Holm's method (`results/stats_comparisons.csv`, column `p_holm`).
6. **Reproduction gate.** BM25 and frozen-embedding core Recall@20 must be within 0.03 of the published values before any
   training.

### 2.3 The pipeline and the conditions

```
question --> retriever (bi-encoder, all 190,896 papers) --> top 100 "shortlist" --> reranker (cross-encoder) --> top 20
```

A **bi-encoder** embeds the question and each paper separately and ranks by inner product, so the corpus is encoded once.
A **cross-encoder** reads the question and one paper together, which is slower but can compare them in detail, so it only
rescores the shortlist. The reranker cannot recover a paper the retriever missed:
$\text{Recall@20}_{\text{final}} \le \text{Recall@100}_{\text{retriever}}$.

| Condition | What it is | Trained on author labels? |
|---|---|---|
| A | BM25 over the full corpus (`bm25s`, Lucene scoring, no stemming) | No |
| B | Frozen Qwen3-Embedding-4B, exact inner-product search (FAISS); its top 100 is the shortlist C to E rescore | No |
| B06 | Frozen Qwen3-Embedding-0.6B (control for RQ3) | No |
| C | Qwen3-Reranker-0.6B on B's shortlist, with an instruction rewritten to ask about inspiration | No |
| D | C plus LoRA adapters trained on (question, credited, rejected) pairs | Yes |
| E | D plus mined negatives: unlabeled shortlist papers at ranks 30 to 100 as weak "no"s | Yes |
| D_core | D trained on core questions only (ablation) | Yes |
| RQ3 | Qwen3-Embedding-0.6B fully fine-tuned with InfoNCE, one model per fold | Yes |
| *Second round* | C4B (Qwen3-Reranker-4B, untrained), RQ3_4B (LoRA on Qwen3-Embedding-4B), score fusion, a reasoning check | partly |

Neighbouring conditions differ in one thing, so each comparison answers one question; the key one is **C vs D** (same
model, prompt and shortlist; only training differs).

**Reranker score** (`src/insight/rerank.py`). Qwen3-Reranker is a decoder-only LLM prompted with an instruction, the
question and the paper, and asked to answer "yes" or "no". With $z_{\text{yes}}$ and $z_{\text{no}}$ the next-token
logits, the score is $s(q,d) = z_{\text{yes}} - z_{\text{no}}$, the log-odds of "yes". The instruction asks whether the
paper "could inspire the research: its scientific contribution would meaningfully inform how a researcher thinks about
or approaches the question, rather than being merely topically related" (`configs/C.yaml`). The scorer reproduces the
model card's reference scores (unit test).

**Training the reranker (D, E)** (`src/insight/train_reranker.py`). With $p^+$ a credited and $p^-$ a rejected paper for
the same question, the pairwise logistic (RankNet) loss is
$\mathcal{L} = -\log \sigma\big(s(q,p^+) - s(q,p^-)\big)$: it is $\ln 2$ when the two scores are equal and falls toward 0
as the credited paper is scored higher. Only LoRA adapters are trained: the frozen weight $W_0$ gets a low-rank update,
$W = W_0 + BA$ with rank $r = 16$, on the attention projections. Each fold has 17,333 to 18,010 author pairs; learning
rate 1e-4, up to 3 epochs, 32 pairs per optimizer step, early stopping on validation pairwise accuracy. E adds up to 10
mined papers per training question (skipping any paper credited for a question of the same project), each paired with
every credited paper at weight 0.3.

**Training the retriever (RQ3)** (`src/insight/train_retriever.py`). InfoNCE over a batch of 32 questions:
$\mathcal{L} = -\log \frac{e^{s(q,p^+)/\tau}}{e^{s(q,p^+)/\tau} + \sum_j e^{s(q,p_j^-)/\tau}}$ with temperature
$\tau = 0.05$, where the negatives are the other questions' papers in the batch plus 3 author-rejected papers per
question. Papers credited for any question of the same project are masked out of the negatives (false-negative masking).
Gradient caching makes the full batch fit on a 24 GB GPU with the same gradients. Each fold's model re-encodes the whole
corpus, and its top 100 for that fold's test questions is the new shortlist.

**Score fusion** (`src/insight/fusion.py`). Per question, both scores are standardized over the shortlist and combined,
$\text{fused} = (1-w)\,z(s_{\text{retriever}}) + w\,z(s_{\text{reranker}})$, with one weight $w$ chosen for each test
fold on the other four folds only.

**RQ1 tools** (`src/insight/diagnose.py`, `inspiration_types.py`). Each credited paper is binned by its rank under B (1
to 20 found; 21 to 100 on the shortlist but too low, which a reranker can fix; beyond 100, which only retrieval can fix),
marked cross-field when its arXiv primary category differs from the source paper's, and its author rationale is labeled
with the benchmark's inspiration types (eight defined types plus "other") by Claude Opus 5.5 with a fixed prompt and
strict JSON parsing; 100 units were labeled a second time to measure consistency, and 50 were checked blind
(Section 3.3).

### 2.4 What was accomplished

- A tested pipeline in `src/insight/` (12 modules) with one script per experiment in `scripts/` and one config per
  condition in `configs/`.
- Conditions A and B reproduced within 0.03 of the paper; every planned condition (A, B, B06, C, D, E, D_core, RQ3) and a
  second round (C4B, RQ3_4B, four fused conditions, the reasoning check, the trained reranker on trained shortlists)
  run on all 894 questions, held out.
- RQ1: coverage, rank bins, the cross-field split and recall by inspiration type, with 1,348 labeled rationales.
- Paired-bootstrap intervals with Holm correction for every comparison; memorization, pre/post model-release,
  strict-date-filter and source-paper sensitivity checks; an error-analysis notebook.
- GPU runs on the UMIACS class cluster (A40, RTX A5000 and A4000 cards); 211 unit tests; ten executed notebooks.

---

## 3. Results and discussion

### 3.1 Reproduction gate

| Core / subfield Recall@20 | Ours | Paper | Gap |
|---|---|---|---|
| A: BM25, core | 0.2406 | 0.23 | +0.0106 |
| A: BM25, subfield | 0.2853 | 0.26 | +0.0253 |
| B: Qwen3-Embedding-4B, core | 0.3785 | 0.39 | -0.0115 |
| B: Qwen3-Embedding-4B, subfield | 0.4489 | 0.44 | +0.0089 |

Both pass (`scripts/run_bm25.py`, `scripts/encode_corpus.py`, checked by `tests/test_scripts.py`). The BM25 subfield
margin is close to the 0.03 limit, and stemming was turned off after the stemmed run missed the gate (Section 4).

### 3.2 Headline table

| Condition | Recall@20 core | Recall@20 subfield | Recall@100 core | Recall@100 subfield | Pairwise acc. core |
|---|---|---|---|---|---|
| A: BM25 | 0.241 [0.203, 0.281] | 0.285 [0.264, 0.307] | 0.417 | 0.488 | |
| B: frozen 4B retriever | 0.379 [0.334, 0.425] | 0.449 [0.424, 0.475] | 0.597 [0.550, 0.644] | 0.697 [0.670, 0.723] | |
| C: B + 0.6B reranker, untrained | 0.344 [0.298, 0.390] | 0.407 [0.382, 0.432] | (as B) | (as B) | 0.495 [0.457, 0.533] |
| D: C trained on author pairs | 0.236 [0.199, 0.273] | 0.279 [0.260, 0.297] | (as B) | (as B) | 0.647 [0.617, 0.677] |
| E: D + mined negatives | 0.308 [0.267, 0.350] | 0.378 [0.354, 0.401] | (as B) | (as B) | 0.642 [0.610, 0.674] |
| C4B: B + 4B reranker, untrained | 0.432 [0.385, 0.480] | 0.481 [0.456, 0.506] | (as B) | (as B) | 0.553 [0.516, 0.590] |
| B + C4B, fused | 0.438 [0.391, 0.486] | 0.513 [0.487, 0.539] | (as B) | (as B) | |
| RQ3: trained 0.6B retriever | 0.340 [0.295, 0.387] | 0.391 [0.366, 0.417] | 0.542 [0.493, 0.590] | 0.625 [0.598, 0.650] | |
| RQ3_4B: trained 4B retriever | 0.439 [0.393, 0.484] | 0.496 [0.471, 0.522] | 0.652 [0.606, 0.697] | 0.734 [0.709, 0.759] | |
| **Pipeline: RQ3_4B + C4B, fused** | **0.484 [0.436, 0.531]** | **0.554 [0.529, 0.579]** | 0.652 | 0.734 | |

![Recall@20 of every condition](results/figures/headline_recall20.png)

### 3.3 RQ1: where similarity search fails

- **Coverage is the first limit.** B's top 100 holds on average 59.7% of a core question's credited papers and 69.7% of
  a subfield question's. No reranker on that shortlist can do better.
- **Most misses are out of a reranker's reach.** Pooled over credited pairs, 41.6% (core) and 28.2% (subfield) are
  beyond B's rank 100, and 22.1% and 26.8% sit at ranks 21 to 100. For core questions, retrieval is the larger
  bottleneck; for subfield questions the two are about even. Under BM25, 60.4% and 51.5% were beyond rank 100.
- **Cross-field papers are missed more.** With the arXiv primary category as the field, 47.0% of core credited pairs are
  cross-field (the paper reports 49.5%). Within questions that have both kinds, cross-field minus in-field Recall@100 is
  -0.1328 [-0.2486, -0.0163] (core) and -0.0795 [-0.1238, -0.0359] (subfield). Caveat: "cross-field" mostly means a
  neighbouring arXiv category; with all of computer science as one field, only 5.6% of core credited pairs are
  cross-field.
- **By inspiration type,** B reaches papers credited for a borrowed *method* least often (core Recall@100 0.455, the
  lowest type) and papers whose *limitation* the project addresses most often (0.766): a paper whose limitation a project
  fixes usually works on the same problem, so it reads as similar, while a paper that lends a method is often about
  something else. The second labeling agreed with the first on the first-listed type for 81% of 100 units (Cohen's kappa
  0.64 to 0.86 per type); this measures consistency, not correctness. In a blind check of 50 units (labeled without
  seeing the LLM's labels, then compared), the LLM's label set was acceptable as is for 45, partly right for 3 and wrong
  for 2, with the same first type for 88%. The repeated error is a missing *evidence* type when the author explains why
  they expected the idea to work, so evidence may be undercounted somewhat. The author delegated this check to Claude
  Opus 5.5, the labeler's own model family, so it is not a human check (Section 4).

![Credited papers by rank bin under B and the pipeline](results/figures/coverage_bins.png)

### 3.4 RQ2: can a reranker learn what makes a paper inspiring?

- **Training teaches the distinction.** C to D raises pairwise accuracy by +0.1523 [+0.1096, +0.1941] (core, from chance
  0.495 to 0.647) and +0.0688 [+0.0419, +0.0962] (subfield). The gain holds on credited papers that were never labeled in
  any training question (core +0.1368 [+0.0905, +0.1818]), so it is not memorization of popular papers.
- **But it ranks the shortlist worse.** C to D Recall@20: -0.1081 [-0.1558, -0.0617] (core), -0.1285 [-0.1532, -0.1049]
  (subfield). Every trained 0.6B reranker ends below B.
- **Why (the main finding of RQ2).** Inside a shortlist, a credited paper competes with about 6.9 rejected papers (core)
  and about 91.2 unlabeled ones. Measured as AUCs (the chance that a credited paper outscores a rejected, or an unlabeled,
  one), training raises credited-above-rejected (C to D +0.0568 [+0.0046, +0.1092] core) but lowers
  credited-above-unlabeled (0.7689 to 0.6737, -0.0952 [-0.1329, -0.0592]). Because unlabeled papers outnumber rejected
  ones about 13 to 1, the second effect decides the ranking: 85.1% of D's top-5 papers are unlabeled, against 61.7% for B.
  One reading (not tested further): rejected papers were the ones similar enough to be shown to the authors, so learning
  "not like the rejected ones" partly works against similarity, which is what keeps off-topic papers low. The training
  loss falls to about 0.001 to 0.003 while validation pairwise accuracy stays at 0.63 to 0.67, so the adapters also fit
  the training pairs far more closely than they generalize.
- **Mined negatives repair part of it.** E's unlabeled "no"s raise credited-above-unlabeled again (D to E +0.0598
  [+0.0271, +0.0923] core) without losing pairwise accuracy, and recover Recall@20 (+0.0722 [+0.0306, +0.1141]), but E
  stays below B.
- **Training on subfield questions too helps** (D_core to D: subfield Recall@20 +0.0530 [+0.0329, +0.0726]); this also
  quadruples the training pairs, so it is not a pure question-type effect.
- **An untrained 4B reranker helps** (second round): C4B is the only single reranker above B, +0.0536 [+0.0217, +0.0870]
  core Recall@20, and it raises both AUCs. Fused with B's score it gives +0.0592 [+0.0319, +0.0898] over B (core); no
  paired test compares the fused and unfused versions directly.
- **Reasoning first does not help** (second round): on B's top 30, Qwen3-4B writing a reasoning trace before its yes/no
  answer is not better than the same model answering directly (core Recall@20 -0.0315 [-0.0584, -0.0063], subfield +0.0012), and
  neither beats B's own order.

![Why trained rerankers rank worse: the two AUCs](results/figures/auc_mechanism.png)

### 3.5 RQ3: can training the retriever widen coverage?

- **The 0.6B retriever improves a little and stays below the frozen 4B.** B06 to RQ3 Recall@100 +0.0132 [-0.0252,
  +0.0499] (core), +0.0275 [+0.0044, +0.0509] (subfield); RQ3 vs B -0.0550 and -0.0721. Its gain appears only on
  credited papers that training questions had seen (core "never labeled": -0.0104 [-0.0538, +0.0326]), so it does not
  count as wider coverage.
- **The 4B retriever with LoRA widens coverage** (second round): B to RQ3_4B Recall@100 0.5971 to 0.6518, +0.0547
  [+0.0220, +0.0888] (core), and 0.6967 to 0.7340, +0.0373 [+0.0191, +0.0556] (subfield); both survive the Holm
  correction. The gain holds on never-labeled credited papers (core +0.0522 [+0.0150, +0.0895]) and comes mostly from
  cross-field papers (pipeline Recall@100 rises by +0.0640 [+0.0141, +0.1166] for cross-field and +0.0180 [-0.0300,
  +0.0664] for in-field core papers). Its Recall@20 gain alone (+0.0600 core) does not survive the Holm correction
  (adjusted p 0.059).
- **The full pipeline** (RQ3_4B's shortlist, its score fused with C4B's) is the best system: Recall@20 0.4837 vs B's
  0.3785, **+0.1052 [+0.0701, +0.1412] core** and +0.1052 [+0.0851, +0.1253] subfield; nDCG@20 +0.0824 and +0.0931. The
  fusion weight is not what produces the gain: an untuned $w = 0.5$ gives 0.4796 / 0.5516, close to the tuned 0.4837 /
  0.5541.
- **A trained reranker on a trained shortlist does not help.** E on RQ3_4B's shortlist: Recall@20 -0.1591 [-0.2039,
  -0.1148] core. The author labels paid off when they trained the retriever, not the reranker.

### 3.6 Can the results be trusted?

- **Leakage.** Unit tests check that no project is in two folds, no question is split from its project, the date filter
  never drops a labeled paper, and training reads no test-fold label. Three independent reviews of the protocol, the
  scoring and training code, and the notebooks (Nov 28) found no leakage path, and every metric file recomputes exactly
  from its run.
- **Memorization.** The headline gains hold on credited papers never labeled in training (pipeline core Recall@20
  +0.0914 [+0.0558, +0.1294]).
- **Pretraining exposure.** Source papers before vs after the Qwen3 release (58 vs 149 core questions) show gains of about
  the same size; neither group's gain is clearly larger, and this only tests the source papers' dates.
- **Sensitivity.** A strict date filter and removing each question's own source paper from the candidates move every
  headline comparison by at most 0.005 (`notebooks/08_results_tables.ipynb`).
- **Consistency across folds and projects** (`scripts/robustness_checks.py`). The pipeline beats B on Recall@20 in all 5
  test folds for both question types (core fold gains +0.089 to +0.128). It is better on 64 projects' core questions and
  worse on 13 (130 tied), and better on 155 projects' subfield questions and worse on 36 (exact sign test, both
  p < 0.001). C to D pairwise accuracy rises, and C to D Recall@20 falls, in all 5 folds. The weakest of these is the
  trained 4B retriever's subfield Recall@100 gain, positive in 4 of 5 folds (one fold -0.0003).
- **Selection.** The pipeline was picked after its results were seen. In 2,000 random half splits of the projects, the
  condition with the best core Recall@20 on one half (out of all 17 non-baseline conditions) was the pipeline in 92.8%
  of splits, and its gain over B on the other half, which played no part in the choice, averaged +0.101 (2.5th to 97.5th
  percentile of splits +0.061 to +0.138), against +0.106 on the half that chose it. Choosing after seeing the results
  inflates the gain by about 0.005, so it is not what produces the result. The splits reuse the same 207 projects, so
  this does not replace a fresh benchmark.

### 3.7 Error analysis and failure cases (`notebooks/09_error_analysis.ipynb`)

- Relative to B, the pipeline newly finds 90 core and 683 subfield credited pairs (30 and 167 rescued from beyond B's
  top 100) and loses 20 and 337. 36.0% of core and 24.2% of subfield credited pairs are still beyond the pipeline's top
  100. Rescued pairs are more often cross-field (60.4% vs 41.9% of pairs found by both).
- **The paper's running example.** For the core spiking-network RL question, the credited *Jump-Start Reinforcement
  Learning* is beyond the top 100 of every system, while the rejected *Deep Reinforcement Learning with Spiking
  Q-learning* sits at rank 17. For the narrower subfield question about bootstrapping early training with prior
  policies, the same credited paper is at B rank 18 and pipeline rank 1: the connection is findable when the question
  names the mechanism, not when it names the field.
- **What kind of misses remain.** 40 seeded credited pairs, 8 per group (`results/error_analysis_sample.csv`), were
  judged from the question, the abstract and the rationale: 33 are model errors (the link is visible in the text), 7
  ambiguous labels (real but not visible) and none hindsight. The ambiguous ones are concentrated beyond the pipeline's
  top 100 (6 of 8 there, 1 of the 32 in the other groups): those credits rest on thin overlaps, such as a shared theory
  of maximum likelihood or knowing which paper introduced a toy task, so part of what is left may be out of reach for
  any retriever that reads only the text. The 8 pairs the pipeline lost are visible links B had found, so they are real
  pipeline errors. The judgments were delegated to Claude Opus 5.5, and 8 pairs per group give directions, not
  estimates.

### 3.8 Takeaways

1. Similarity search fails first on **coverage**: for core questions, more credited papers never reach the top 100 than
   reach it but rank too low, and cross-field papers (by arXiv category) are missed more often.
2. A reranker **can learn** the authors' distinction between credited and rejected papers, but that skill does not
   transfer to ranking a shortlist, where unlabeled papers outnumber rejected ones about 13 to 1 (core) and 19 to 1
   (subfield) and training makes credited papers lose to them.
3. The labels are most useful for training the **retriever**: the trained 4B retriever widens coverage, mostly for
   cross-field papers, and with an untrained 4B reranker fused on top it gives the best result, +0.105 Recall@20 over B
   on both question types. These conditions were added after the planned ones stayed below B, so this result is
   exploratory and needs a fresh benchmark to confirm.
4. What is left beyond the top 100 is partly not findable from the text: in a small judged sample, most such credits
   rest on links the question and abstract do not show, while the pairs a system found or dropped had visible links.
5. The labels are authors' hindsight, so the most these results show is agreement with authors, not a model that
   predicts which ideas will matter.

---

## 4. Changes to goals

- **RQ3 became required** (it was "first to drop" in the proposal) and was completed.
- **Compute.** The planned H100 was replaced by the UMIACS class cluster (A40 48 GB, RTX A5000 24 GB, A4000 16 GB). On
  24 GB cards the reranker ran at 4 pairs x 8 accumulation steps with gradient checkpointing (the same 32 pairs per
  step), and RQ3 folds 2 to 4 used gradient caching; the configs now record these settings.
- **A second round, chosen after the first results.** C4B, RQ3_4B, score fusion and the reasoning check were added after
  C, D and E stayed below B. They are reported as exploratory, not pre-registered. The planned final pipeline ("RQ3's
  shortlist with the best of D or E") is reported too: E on RQ3's shortlist reaches Recall@20 0.2608 (core), below RQ3
  alone (0.3400).
- **Condition E as trained** differs from its config: a loss-normalization bug (fixed Nov 28) gave mined pairs an
  effective weight of about 0.43 of an author pair instead of 0.3. E was not retrained (about 15 GPU-hours, and it stays
  below B either way), so current code does not reproduce E exactly.
- **BM25 settings.** Stemming was turned off after the stemmed run missed the reproduction gate (core Recall@20 0.2743,
  outside the band), a mild tuning toward the target.
- **Reranker hyperparameters** were the planned defaults, never tuned.
- **Inspiration-type labels** were made by Claude Opus 5.5 run through Claude Code subagents rather than the API (no API
  key was available); the prompt and parser are the ones in `src/insight/inspiration_types.py`. The proposal's "nine
  types" are eight defined types plus our "other".
- **Label checks done by Claude, not by hand.** The plan had the author hand-check 50 type labels and judge the
  error-analysis sample. The author delegated both to Claude Opus 5.5 (a blind relabeling compared with the LLM's
  labels, and one judgment per pair with a confidence and a note); the files say who checked, and both stay open for
  the author's review.
- **Adapters released privately.** The 20 LoRA adapters are on the Hugging Face Hub as private repositories (one per
  condition and fold, with model cards, uploaded by `scripts/release_adapters.py`); they can be made public with the
  script's `--public` flag.
- **Not done:** the stretch goals (pretraining on RATIO, a TASTE transfer test, full fine-tuning of the 0.6B reranker,
  LoRA on the 4B reranker).

---

## 5. Project structure

The README (`README.md`) has setup, the command for every result and a file-by-file description. In short:

```
src/insight/   reusable code: data, folds, metrics, retrieve_bm25, retrieve_dense, rerank, train_reranker,
               train_retriever, fusion, stats, diagnose, inspiration_types
scripts/       one entry point per experiment (download, folds, A, B, C, D/E, RQ3, fusion, labeling, release)
configs/       one YAML per condition (A, B, C, D, E, D_core, rq3, rq3_4b, ...) plus data, folds and stats
notebooks/     01 to 10, executed with outputs: exploration, baselines, RQ1, RQ2, RQ3, tables, errors, figures
tests/         pytest unit tests, one file per module plus test_scripts.py; shared helpers in conftest.py
results/       committed outputs: runs, shortlists, per-question metrics, statistics, labels, figures
data/, outputs/  gitignored: the dataset and large artifacts (vectors, adapters, logs)
```

---

## 6. Deliverables

- **Pipeline code** (`src/insight/`, `scripts/`, `configs/`) with unit tests and GitHub Actions CI.
- **Per-question ranked outputs and metric tables** for every condition (`results/run_*.parquet`,
  `results/shortlist_*.parquet`, `results/metrics_*.csv`).
- **Statistics tables** with paired-bootstrap intervals and Holm-corrected p values (`results/stats_*.csv`).
- **RQ1 diagnostic data:** credited-paper ranks with bins and fields (`results/rq1_credited_ranks_*.csv`), 1,348
  inspiration-type labels and their reliability (`results/inspiration_types*.csv`), recall by type
  (`results/rq1_recall_by_type.csv`), the 50-unit label check (`results/handcheck_50.csv`) and the judged
  error-analysis sample (`results/error_analysis_sample.csv`).
- **Trained models:** LoRA adapters for D, E, D_core and RQ3_4B per fold, uploaded with model cards to private Hugging
  Face Hub repositories by `scripts/release_adapters.py`.
- **Analysis notebooks** 01 to 10 and the final figures (`results/figures/`).
- **Documentation:** README with full reproduction steps, `ROADMAP.md` with the dated decision log, and this report.

---

## 7. Testing and validation

- **Unit tests.** 211 tests in 13 files (`uv run pytest`): one file per module in `src/insight/` and
  `tests/test_scripts.py` for the scripts. They use toy data and fakes, so the suite runs on a laptop in about a minute;
  tests that need the full dataset or model weights skip themselves when those are absent (as in CI). Highlights:
  - metrics match hand-computed cases and the `ranx` library to 1e-6, including ties and questions with no credited
    paper in the top K;
  - no leakage: no project in two folds, no question split from its project, no unlabeled candidate newer than its
    source paper, training never reads test-fold labels, fused weights are chosen without the test fold;
  - data loading: subset sizes and per-question label counts, every labeled id resolves, the date filter never drops a
    labeled paper;
  - the scorer reproduces the Qwen3 model cards' reference scores and is deterministic and batch-independent;
  - training: the pairwise loss equals $\ln 2$ at margin 0 and decreases with the margin, one LoRA step changes only
    adapter weights, a 20-pair overfit reaches pairwise accuracy 1.0, InfoNCE matches a hand computation, gradient
    caching gives the full-batch gradients;
  - statistics: the bootstrap recovers a known synthetic effect and resamples whole projects;
  - scripts: every command-line parser, shard merging, model cards, and the guards that stop a run from overwriting
    another condition's results.
- **Continuous integration.** GitHub Actions runs the suite on every push.
- **Reproduction gate.** A and B are within 0.03 of the published Recall@20, checked on the committed metrics by a test.
- **Validation of results.** Every metric file recomputes exactly from its run; every shortlist respects the date
  filter; each trained retriever's shortlist comes from its own fold's model; three independent reviews found no
  leakage path; the strict-date-filter and source-paper checks move every comparison by at most 0.005; memorization and
  pre/post-release checks (Section 3.6).
- **Label validation.** A second, independent labeling of 100 rationales measures consistency (81% agreement on the first
  type). A blind check of 50 units accepted 45 label sets as they stand, 3 in part and rejected 2 (Section 3.3). Both passes
  are by the labeler's own model family, so a human check of correctness is still the open item.

---

## References

Ajith, A., et al. (2024). LitSearch: A retrieval benchmark for scientific literature search. EMNLP 2024.
Baig, H., Joren, H., & Benton, J. (2026). TASTE: Can AI models judge AI safety research proposals? Anthropic Alignment Science Blog.
Burges, C., et al. (2005). Learning to rank using gradient descent. ICML 2005.
Cohan, A., et al. (2020). SPECTER: Document-level representation learning using citation-informed transformers. ACL 2020.
Elkan, C., & Noto, K. (2008). Learning classifiers from only positive and unlabeled data. KDD 2008.
Gao, L., Ma, X., Lin, J., & Callan, J. (2023). Precise zero-shot dense retrieval without relevance labels. ACL 2023.
Garikaparthi, A., et al. (2025). MIR: Methodology inspiration retrieval for scientific research problems. ACL 2025.
He, Y., et al. (2025). PaSa: An LLM agent for comprehensive academic paper search. ACL 2025.
Hu, E. J., et al. (2022). LoRA: Low-rank adaptation of large language models. ICLR 2022.
Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. ACM TOIS, 20(4).
Karpukhin, V., et al. (2020). Dense passage retrieval for open-domain question answering. EMNLP 2020.
Kim, S., et al. (2026). ScholarCatalyst: A benchmark for retrieving papers that inspire new research. arXiv:2610.02202.
Koehn, P. (2004). Statistical significance tests for machine translation evaluation. EMNLP 2004.
Liu, Y., et al. (2026). ResearchBench: Benchmarking LLMs in scientific discovery via inspiration-based task decomposition. Findings of ACL 2026.
Nogueira, R., & Cho, K. (2019). Passage re-ranking with BERT. arXiv:1901.04085.
Press, O., et al. (2024). CiteME: Can language models accurately cite scientific claims? NeurIPS 2024 Datasets and Benchmarks.
Qu, Y., et al. (2021). RocketQA: An optimized training approach to dense passage retrieval for open-domain question answering. NAACL 2021.
Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. Foundations and Trends in IR, 3(4).
Sharon, M., & Hope, T. (2026). RATIO: A benchmark for retrieval across typed ideation operations in scientific literature. arXiv:2608.27394.
Si, C., Yang, D., & Hashimoto, T. (2025). Can LLMs generate novel research ideas? ICLR 2025.
Singh, A., et al. (2023). SciRepEval: A multi-format benchmark for scientific document representations. EMNLP 2023.
Su, H., et al. (2025). BRIGHT: A realistic and challenging benchmark for reasoning-intensive retrieval. ICLR 2025.
Swanson, D. R. (1986). Undiscovered public knowledge. The Library Quarterly, 56(2).
Thakur, N., et al. (2021). BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval models. NeurIPS 2021 Datasets and Benchmarks.
van den Oord, A., Li, Y., & Vinyals, O. (2018). Representation learning with contrastive predictive coding. arXiv:1807.03748.
Wang, Q., Downey, D., Ji, H., & Hope, T. (2024). SciMON: Scientific inspiration machines optimized for novelty. ACL 2024.
Yang, Y., et al. (2026). HyBIRD: Hyperbolic bridge retrieval and diagnosis for methodology inspiration retrieval. arXiv:2606.28336.
Yang, Z., et al. (2025). MOOSE-Chem: Large language models for rediscovering unseen chemistry scientific hypotheses. ICLR 2025.
Zhang, Y., et al. (2025). Qwen3 Embedding: Advancing text embedding and reranking through foundation models. arXiv:2506.05176.
