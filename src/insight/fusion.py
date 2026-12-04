"""Score fusion: rank a shortlist by a weighted sum of the retriever's and a reranker's scores.

The two scores live on different scales (cosine similarity vs a yes/no log-odds), so each is
standardized within the question first: over the question's shortlisted papers,

    z(s) = (s - mean(s)) / sd(s),        fused = (1 - w) * z(s_retriever) + w * z(s_reranker).

w = 0 is the retriever's order, w = 1 the reranker's. w is a single number for all questions, and
for each test fold it is chosen on the other four folds' held-out questions only (nested over the
same project-level folds), so a fold's own labels never pick its weight (decision log, Nov 28).

Usage (scripts/fuse_runs.py does this and writes the fused run and its metrics):

    run, weights, per_w = nested_fuse(shortlist, reranked, table, fold_of)
"""

import numpy as np
import pandas as pd

from insight import rerank as R

# Candidate weights w: 0, 0.05, ..., 1.
GRID = tuple(np.round(np.linspace(0, 1, 21), 2))


def _z(s: pd.Series) -> pd.Series:
    """One question's scores standardized to mean 0 and population sd 1. Scores that are all equal
    become 0, so that side adds nothing to the fused order instead of dividing by zero."""
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd > 0 else s * 0.0


def zscore_fuse(first: pd.DataFrame, second: pd.DataFrame, w: float) -> pd.DataFrame:
    """first: a shortlist (query_id, doc_id, score, rank); second: a reranker's run over exactly the
    same (question, paper) rows. Returns a run (query_id, rank, doc_id, score, first_rank) sorted by
    the fused score; equal fused scores keep the shortlist order."""
    m = first[["query_id", "doc_id", "score", "rank"]].merge(
        second[["query_id", "doc_id", "score"]], on=["query_id", "doc_id"], suffixes=("_1", "_2"),
        validate="one_to_one")
    if len(m) != len(first) or len(m) != len(second):
        raise ValueError("first and second must cover the same (question, paper) rows")
    z1 = m.groupby("query_id").score_1.transform(_z)
    z2 = m.groupby("query_id").score_2.transform(_z)
    # Rounded so that float noise (1e-16) cannot break a tie that is exact in real arithmetic.
    out = pd.DataFrame({"query_id": m.query_id, "doc_id": m.doc_id,
                        "score": ((1 - w) * z1 + w * z2).round(12), "first_rank": m["rank"]})
    return R.sort_run(out)[["query_id", "rank", "doc_id", "score", "first_rank"]]


def pick_weights(per_w: pd.DataFrame, fold_of: pd.Series) -> dict[int, float]:
    """per_w: one row per question (index query_id), one column per weight, values a per-question
    metric. For each fold k, the weight with the highest mean over the questions NOT in fold k
    (the smallest such weight on a tie)."""
    folds = fold_of.reindex(per_w.index)
    cols = sorted(per_w.columns)
    return {int(k): float(per_w.loc[folds != k, cols].mean().idxmax()) for k in sorted(folds.unique())}


def nested_fuse(first: pd.DataFrame, second: pd.DataFrame, table: pd.DataFrame, fold_of: pd.Series,
                grid=GRID, metric: str = "recall@20"):
    """Fuse with a weight picked per test fold by pick_weights on `metric`.

    Returns (run with a `fold` column, {fold: weight}, {weight: per-question metric table}).
    """
    qids = list(first.query_id.unique())
    empty = pd.DataFrame(columns=["query_id", "doc_id", "label", "score"])
    runs = {w: zscore_fuse(first, second, w) for w in grid}
    per = {w: R.per_question(r, empty, table, qids) for w, r in runs.items()}
    weights = pick_weights(pd.DataFrame({w: p[metric] for w, p in per.items()}), fold_of)
    # Each test fold's questions are taken from the run fused with that fold's chosen weight.
    run = pd.concat([runs[w][runs[w].query_id.map(fold_of) == k] for k, w in weights.items()],
                    ignore_index=True)
    return run.assign(fold=run.query_id.map(fold_of).astype(int)), weights, per
