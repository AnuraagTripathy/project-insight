"""Fused conditions: retriever score + reranker score, weight picked per fold (insight.fusion).

Writes, for each fused condition, results/run_<tag>.parquet and results/metrics_<tag>.csv in the
same format as the other conditions, plus results/fusion_weights.csv (the weight each test fold
used, and the mean Recall@20 of the fixed equal-weight fusion w = 0.5 as a no-tuning check).
No model is run: both inputs are result files already in results/.

    uv run python scripts/fuse_runs.py
"""

import pandas as pd

from insight import data, fusion as F, rerank as R

# tag: (first-stage shortlist, reranker run over that shortlist's top 100)
FUSED = {
    "Fuse_B_C4B": ("shortlist_B", "run_C4B"),
    "Fuse_B_E": ("shortlist_B", "run_E"),
    "Fuse_rq3_4b_C4B": ("shortlist_rq3_4b", "run_C4B_rq3_4b"),
    "Fuse_rq3_4b_E": ("shortlist_rq3_4b", "run_E_rq3_4b"),
}


def main():
    """Fuse every pair in FUSED with per-fold weights and write its run, metrics and the chosen weights."""
    res = data.ROOT / "results"
    table = data.load_labels().set_index("query_id")
    folds = pd.read_csv(res / "folds.csv")
    fold_of = folds[folds.role == "test"].set_index("query_id").fold
    empty = pd.DataFrame(columns=["query_id", "doc_id", "label", "score"])
    rows = []
    for tag, (sl, rr) in FUSED.items():
        first = pd.read_parquet(res / f"{sl}.parquet")
        second = pd.read_parquet(res / f"{rr}.parquet")
        run, weights, per = F.nested_fuse(first, second, table, fold_of)
        assert len(run) == len(first) and run.query_id.nunique() == table.shape[0]
        run.to_parquet(res / f"run_{tag}.parquet", index=False)
        per_q = R.per_question(run, empty, table, list(first.query_id.unique())).drop(columns="pairwise_acc")
        per_q.insert(1, "fold", per_q.index.map(fold_of))
        per_q.to_csv(res / f"metrics_{tag}.csv")
        half = per[0.5].groupby("kind")["recall@20"].mean()
        means = per_q.groupby("kind")[["recall@20", "ndcg@20"]].mean()
        for k, w in weights.items():
            rows.append({"tag": tag, "fold": k, "weight": w})
        print(f"{tag:16s} weights {list(weights.values())}  Recall@20 core {means.loc['core', 'recall@20']:.4f} "
              f"subfield {means.loc['subfield', 'recall@20']:.4f} | fixed w=0.5: core {half['core']:.4f} "
              f"subfield {half['subfield']:.4f}")
        rows.append({"tag": tag, "fold": "w=0.5 core R@20", "weight": round(half["core"], 6)})
        rows.append({"tag": tag, "fold": "w=0.5 subfield R@20", "weight": round(half["subfield"], 6)})
    pd.DataFrame(rows).to_csv(res / "fusion_weights.csv", index=False)


if __name__ == "__main__":
    main()
