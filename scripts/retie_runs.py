"""Re-sort reranked runs so equal scores keep the shortlist order, then recompute their metrics.

Runs written before Nov 28 ordered equal reranker scores by paper id (decision log, Nov 28).
The scores themselves are unchanged and stored in each run, so no model is needed: this applies
insight.rerank.sort_run to every results/run_*.parquet that has a first_rank column and rewrites
the ranking columns of the matching results/metrics_*.csv (pairwise_acc and fold depend only on
pair scores and the split, so they are kept). Running it twice changes nothing.

    uv run python scripts/retie_runs.py
"""

import pandas as pd

from insight import data, rerank as R

RANK_COLS = ["recall@5", "recall@20", "recall@100", "ndcg@20", "mrr"]


def main():
    """Re-sort every reranked run in results/ by (score, shortlist rank) and refresh its ranking metrics."""
    table = data.load_labels().set_index("query_id")
    res = data.ROOT / "results"
    for path in sorted(res.glob("run_*.parquet")):
        tag = path.stem[len("run_"):]
        run = pd.read_parquet(path)
        if "first_rank" not in run:
            continue
        new = R.sort_run(run)[run.columns]
        before = run.set_index(["query_id", "doc_id"])["rank"]
        moved = (new.set_index(["query_id", "doc_id"])["rank"].reindex(before.index) != before).sum()
        new.to_parquet(path, index=False)

        mpath = res / f"metrics_{tag}.csv"
        old = pd.read_csv(mpath, index_col=0)
        empty = pd.DataFrame(columns=["query_id", "doc_id", "label", "score"])
        fresh = R.per_question(new, empty, table, old.index)
        assert (fresh.kind == old.kind).all()
        out = old.copy()
        out[RANK_COLS] = fresh[RANK_COLS].where(old[RANK_COLS].notna())  # keep blanked depth-30 columns
        out.to_csv(mpath)
        diff = (out[RANK_COLS] - old[RANK_COLS]).groupby(old.kind)[["recall@20", "ndcg@20"]].mean()
        print(f"{tag:12s} {moved:6d} rows moved; recall@20 change core {diff.loc['core', 'recall@20']:+.4f} "
              f"subfield {diff.loc['subfield', 'recall@20']:+.4f}; nDCG@20 core "
              f"{diff.loc['core', 'ndcg@20']:+.4f} subfield {diff.loc['subfield', 'ndcg@20']:+.4f}")


if __name__ == "__main__":
    main()
