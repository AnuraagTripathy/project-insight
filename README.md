# Project INSIGHT

Learning to retrieve research inspiration beyond semantic similarity (CMSC473 capstone).
Uses the author labels in [ScholarCatalyst](https://huggingface.co/datasets/ScholarCatalyst/ScholarCatalyst)
(Kim et al., 2026: 894 research questions from 207 projects, the papers their authors credited as inspirations and
the similar-looking papers they rejected) to ask three questions:

- **RQ1.** Where does similarity search miss the papers authors credit?
- **RQ2.** Can a reranker trained on the authors' labels learn what makes a paper inspiring?
- **RQ3.** Can training the first-stage retriever on those labels widen coverage?

Every number is held out: 5-fold cross-validation over projects, so no model is evaluated on a project it trained on.
Intervals are 95% paired bootstraps over the 207 projects (`src/insight/stats.py`).
The final report, with methods, discussion and changes to the plan, is [`report/report.pdf`](report/report.pdf)
(LaTeX source `report/report.tex`).

## Results

Recall@20 / Recall@100 is the share of a question's credited papers in the top 20 / 100, averaged over questions;
pairwise accuracy is how often a credited paper scores above an author-rejected one for the same question.
Core questions (207) and subfield questions (687) are reported separately, as in the paper.

| Condition | Recall@20 core | Recall@20 subfield | Recall@100 core | Recall@100 subfield | Pairwise acc. core |
|---|---|---|---|---|---|
| A: BM25 | 0.241 [0.203, 0.281] | 0.285 [0.264, 0.307] | 0.417 | 0.488 | |
| B: frozen Qwen3-Embedding-4B | 0.379 [0.334, 0.425] | 0.449 [0.424, 0.475] | 0.597 [0.550, 0.644] | 0.697 [0.670, 0.723] | |
| C: B + Qwen3-Reranker-0.6B, untrained | 0.344 [0.298, 0.390] | 0.407 [0.382, 0.432] | (as B) | (as B) | 0.495 [0.457, 0.533] |
| D: C trained on author pairs (LoRA) | 0.236 [0.199, 0.273] | 0.279 [0.260, 0.297] | (as B) | (as B) | 0.647 [0.617, 0.677] |
| E: D + mined negatives | 0.308 [0.267, 0.350] | 0.378 [0.354, 0.401] | (as B) | (as B) | 0.642 [0.610, 0.674] |
| C4B: B + Qwen3-Reranker-4B, untrained | 0.432 [0.385, 0.480] | 0.481 [0.456, 0.506] | (as B) | (as B) | 0.553 [0.516, 0.590] |
| B + C4B, scores fused | 0.438 [0.391, 0.486] | 0.513 [0.487, 0.539] | (as B) | (as B) | |
| RQ3: trained Qwen3-Embedding-0.6B | 0.340 [0.295, 0.387] | 0.391 [0.366, 0.417] | 0.542 [0.493, 0.590] | 0.625 [0.598, 0.650] | |
| RQ3_4B: trained Qwen3-Embedding-4B (LoRA) | 0.439 [0.393, 0.484] | 0.496 [0.471, 0.522] | 0.652 [0.606, 0.697] | 0.734 [0.709, 0.759] | |
| **Pipeline: RQ3_4B + C4B, scores fused** | **0.484 [0.436, 0.531]** | **0.554 [0.529, 0.579]** | 0.652 | 0.734 | |

E's mined negatives were configured at weight 0.3 but, because of a loss-normalization bug fixed on Nov 28, weighed
about 0.43 of an author pair as trained (`notebooks/06_rq2_results.ipynb`, section 3; decision log). Sensitivity checks
(strict date filter; removing each question's own source paper from the candidates) move every comparison by at most
0.005 (`notebooks/08_results_tables.ipynb`, section 5).

What the intervals say (details and every comparison in `notebooks/08_results_tables.ipynb`):

- **RQ1.** On average B's top 100 misses 40.3% of a core question's credited papers and 30.3% of a subfield
  question's (1 minus Recall@100), and it misses papers from another arXiv category more often than in-field ones
  (`notebooks/04_rq1_coverage.ipynb`). By the authors' reason for crediting a paper, it misses papers that lend a
  method most (core Recall@100 0.455) and finds papers whose limitation the project addresses most often (0.766)
  (`notebooks/05_rq1_types.ipynb`).
- **RQ2.** Training on author pairs teaches the distinction (pairwise accuracy +0.152 core, also on papers never seen
  in training) but ranks the shortlist worse than B, because it lowers how often credited papers outrank the unlabeled
  papers that fill the shortlist (`notebooks/06_rq2_results.ipynb`, section 4). An untrained 4B reranker helps, most when its
  score is added to the retriever's. Reasoning before answering does not help.
- **RQ3.** Training the 4B retriever raises Recall@100 by +0.055 [+0.022, +0.089] (core) and +0.037 [+0.019, +0.056]
  (subfield), also on credited papers no training question credited, and mostly for cross-field papers
  (`notebooks/07_rq3_results.ipynb`). The full pipeline improves Recall@20 over B by +0.105 on both question types.

`results/figures/headline_recall20.png`, `auc_mechanism.png` and `coverage_bins.png` summarize these
(`notebooks/10_final_figures.ipynb`).

## Setup

```
uv sync
uv run python scripts/download_data.py   # writes data/*.parquet (CC BY-NC 4.0, not committed)
uv run pytest                            # tests that need data/ or model weights skip themselves
```

Python 3.12, managed by uv. GPU runs used one NVIDIA GPU per job (A40 48 GB for B, C, B06 and RQ3 folds 0 to 1;
RTX A5000 24 GB or A4000 16 GB for the rest; settings for 24 GB cards are given below).

## Reproducing every result

Each step writes its outputs to `results/` (committed; small) and `outputs/` (gitignored; vectors, adapters, logs).
Steps marked GPU need one; everything else runs on a laptop. Splits are fixed in `results/folds.csv`
(`uv run python scripts/make_folds.py` regenerates them, settings in `configs/folds.yaml`).

| Step | Command | Writes |
|---|---|---|
| A: BM25 | `uv run python scripts/run_bm25.py` | `run_A`, `metrics_A` |
| B: frozen 4B retriever (GPU) | `uv run python scripts/encode_corpus.py` | `shortlist_B`, `metrics_B` |
| B06: frozen 0.6B control (GPU) | `uv run python scripts/encode_corpus.py --model Qwen/Qwen3-Embedding-0.6B --tag B06` | `shortlist_B06`, `metrics_B06` |
| C (GPU) | `uv run python scripts/run_rerank.py` | `run_C`, `pairs_C`, `metrics_C` |
| C4B (GPU) | `uv run python scripts/run_rerank.py --model Qwen/Qwen3-Reranker-4B --tag C4B` | `run_C4B`, `pairs_C4B`, `metrics_C4B` |
| D, E, D_core (GPU, 5 folds each) | `uv run python scripts/train_rerankers.py --config configs/D.yaml` (and `E.yaml`, `D_core.yaml`); the configs hold the 24 GB settings every fold used (4 pairs x 8 accumulation steps, gradient checkpointing) | `run_*`, `pairs_*`, `metrics_*`, `train_history_*`; adapters in `outputs/<tag>/fold*/adapter` |
| RQ3 (GPU) | `uv run python scripts/train_retrievers.py --config configs/rq3.yaml --gradient-checkpointing` (24 GB cards: add `--grad-cache-chunk 32 --eval-batch-size 16`); `--folds k --resume` runs one fold | `shortlist_rq3*`, `metrics_rq3`, `train_history_rq3` |
| RQ3_4B (GPU) | `uv run python scripts/train_retrievers.py --config configs/rq3_4b.yaml` (`--folds k --resume` per fold) | `shortlist_rq3_4b*`, `metrics_rq3_4b`, `train_history_rq3_4b` |
| Rerankers on trained shortlists (GPU) | `uv run python scripts/run_rerank.py --shortlist results/shortlist_rq3.parquet --tag C_rq3 --no-pairs`; `uv run python scripts/train_rerankers.py --config configs/E_rq3.yaml` (score only, E's saved adapters); the same two with `--shortlist results/shortlist_rq3_4b.parquet` and tags `C4B_rq3_4b` (with `--model Qwen/Qwen3-Reranker-4B`) and `E_rq3_4b` (with `--work-dir outputs/E_rq3_4b`) | `run_*`, `metrics_*` |
| Reasoning check (GPU) | `uv run python scripts/run_rerank.py --model Qwen/Qwen3-4B --depth 30 --no-pairs --tag Q4B_30`; with thinking, split over 4 GPUs: `... --think --shard k/4 --tag Q4B_think30` for k = 0..3, then `uv run python scripts/run_rerank.py --tag Q4B_think30 --combine 4` | `run_Q4B_*`, `metrics_Q4B_*` |
| Tie rule for runs written before Nov 28 | `uv run python scripts/retie_runs.py` (no-op on new runs) | rewrites `run_*`, `metrics_*` |
| Fused conditions | `uv run python scripts/fuse_runs.py` | `run_Fuse_*`, `metrics_Fuse_*`, `fusion_weights.csv` |
| Robustness checks (per fold, per project, split-half selection) | `uv run python scripts/robustness_checks.py` | `stats_robustness_*.csv` |
| RQ1 inspiration types (LLM labels) | with an API key: `uv sync --group llm && uv run python scripts/label_inspiration_types.py`; without one (how the committed labels were made): `--export-batches 8`, label the batches with an external model, then `--import-replies` | `inspiration_types.csv` |
| Analysis | execute the notebooks in order (below), e.g. `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/08_results_tables.ipynb` | `stats_*.csv`, figures |
| Final report | `uv run python report/figures.py` (redraws its figures from `results/`), then `latexmk -pdf report.tex` in `report/` | `report/figures/*.pdf`, `report/report.pdf` |
| Release adapters | `uv run python scripts/release_adapters.py` stages 20 repos in `outputs/release/`; add `--push --namespace <hf-user>` (needs `HF_TOKEN`; private unless `--public`) | Hugging Face Hub |

Every GPU script has a CPU smoke-test form in its docstring (tiny model slice, a few questions).

## Code

- `src/insight/data.py`: loaders, mixed date formats, the per-question date filter (`configs/data.yaml`).
- `src/insight/folds.py`: 5 project-level folds with an inner validation split.
- `src/insight/metrics.py`: Recall@K, nDCG@K, MRR, pairwise accuracy (checked against `ranx`).
- `src/insight/retrieve_bm25.py`, `retrieve_dense.py`: BM25 and the Qwen3-Embedding bi-encoder with FAISS exact search.
- `src/insight/rerank.py`: the Qwen3-Reranker yes/no scorer ($s = z_{yes} - z_{no}$), the reasoning variant, and reranking with ties kept in shortlist order.
- `src/insight/train_reranker.py`: LoRA reranker training with the pairwise loss, mined negatives, per-fold scoring.
- `src/insight/train_retriever.py`: InfoNCE retriever training with false-negative masking and gradient caching.
- `src/insight/fusion.py`: per-question z-score fusion with the weight chosen on the other folds.
- `src/insight/stats.py`: paired bootstrap over projects, Holm correction, memorization flags.
- `src/insight/diagnose.py`, `inspiration_types.py`: RQ1 rank bins, field split, inspiration-type labeling.
- `scripts/`: one entry point per experiment (the table above); each file starts with what it writes and how to run it.
- `configs/`: one YAML per condition, plus `data.yaml` (date filter), `folds.yaml` and `stats.yaml`.
- `report/`: the final report (`report.tex`, `report.pdf`) and `figures.py`, which draws its figures from `results/`.

## Notebooks

- `01_explore_dataset`: schema, label counts, date and category quirks.
- `02_bm25_baseline`, `03_dense_baseline`: conditions A and B against the paper (reproduction gate: within 0.03).
- `04_rq1_coverage`: RQ1 rank bins and the cross-field gap, under B and under the pipeline.
- `05_rq1_types`: RQ1 by inspiration type, label reliability, and the 50-unit label check.
- `06_rq2_results`: RQ2, conditions A to E, C4B, fusion, why trained rerankers lose, the reasoning check.
- `07_rq3_results`: RQ3, both trained retrievers and the full pipeline.
- `08_results_tables`: every condition and comparison with intervals; memorization, pre/post-release and date-filter checks.
- `09_error_analysis`: what the pipeline finds, loses and misses, with rationales; a sample to judge.
- `10_final_figures`: the three summary figures.

## Tests

`uv run pytest` runs the unit tests: one file per module (`tests/test_<module>.py`), `tests/test_scripts.py` for the
entry points (including the A and B reproduction gate on the committed metrics), `tests/test_report_figures.py` for
the report's figures, and shared helpers in
`tests/conftest.py`. They use toy data and fakes; tests that need `data/` or model weights skip themselves when those
are missing, and GitHub Actions runs the rest on every push.

## Data license

ScholarCatalyst is CC BY-NC 4.0: it is downloaded by the script and never committed, and the adapters trained on
it are available on request (CC BY-NC 4.0). The code is under the MIT license (`LICENSE`).
