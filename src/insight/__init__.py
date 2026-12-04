"""Project INSIGHT: retrieve the papers that inspired a research project, not only the similar ones.

The package works on the ScholarCatalyst benchmark (Kim et al., 2026, arXiv:2610.02202), where
authors named the papers that inspired each of their projects and the similar-looking papers they
rejected. For every research question it retrieves candidates from the whole corpus with BM25
(condition A) or a frozen Qwen3-Embedding bi-encoder searched with FAISS (condition B), then
rescores the top 100 with a Qwen3-Reranker cross-encoder, either off the shelf (C) or with LoRA
adapters trained to score credited papers above rejected ones (D, and E with mined negatives).
For RQ3 it fine-tunes the retriever itself with a contrastive (InfoNCE) loss so that more credited
papers reach the top 100. Every trained model is evaluated with project-level 5-fold
cross-validation, so a question is only ever scored by models that never saw its project, and
conditions are compared with a paired bootstrap over projects. The entry points are in scripts/
and their settings in configs/.

Modules, in pipeline order:

- data: load the dataset, parse dates, the per-question candidate date filter, paper text.
- folds: project-level 5-fold splits with an inner validation set.
- retrieve_bm25: BM25 retrieval over the full corpus (condition A).
- retrieve_dense: Qwen3-Embedding encoder and exact FAISS search (condition B).
- rerank: Qwen3-Reranker yes/no scorer, its thinking variant, reranking a shortlist (condition C).
- train_reranker: pairwise-loss LoRA training of the reranker, per fold (conditions D and E).
- train_retriever: InfoNCE fine-tuning of the retriever and per-fold retrieval (RQ3).
- fusion: weighted sum of standardized retriever and reranker scores, weight chosen across folds.
- metrics: Recall@K, nDCG@K, MRR and pairwise accuracy.
- stats: paired bootstrap over projects, Holm correction, memorization-check flags.
- diagnose: RQ1 coverage diagnosis by rank bin and in-field vs cross-field.
- inspiration_types: RQ1 inspiration-type labels of author rationales (taxonomy, prompts, parsing).
"""
