"""Robustness checks for the headline comparisons, from committed result files only (no model is run).

Three checks over the held-out per-question metrics in results/metrics_<tag>.csv:

1. Per fold. The difference (second condition minus first) inside each of the 5 test folds, and in
   how many folds it has the same sign as the pooled difference. A gain carried by one lucky fold
   shows up here.
2. Per project. On how many projects the second condition is better, worse or tied (core: the
   project's one core question; subfield: the mean over its subfield questions), with an exact
   two-sided sign test that ignores ties.
3. Selection. The best system (Fuse_rq3_4b_C4B) was chosen after its results were seen, so its gain
   may be inflated by the choice. Split the 207 projects in half at random, pick the condition with
   the best core Recall@20 on one half, and measure that condition's gain over B on the other half;
   repeat. The other half played no part in the choice, so its gain is free of that selection bias.

Writes results/stats_robustness_folds.csv, results/stats_robustness_projects.csv and
results/stats_robustness_selection.csv (one row per random split), and prints a summary.

    uv run python scripts/robustness_checks.py
"""

from math import comb

import numpy as np
import pandas as pd

from insight import data

RES = data.ROOT / "results"
# condition name: metrics file tag (the same names as notebooks/08_results_tables.ipynb)
FILES = {"A": "A", "B": "B", "B06": "B06", "C": "C", "D": "D", "E": "E", "D_core": "D_core",
         "C4B": "C4B", "Fuse_B_E": "Fuse_B_E", "Fuse_B_C4B": "Fuse_B_C4B",
         "RQ3": "rq3", "C_rq3": "C_rq3", "E_rq3": "E_rq3",
         "RQ3_4B": "rq3_4b", "E_rq3_4b": "E_rq3_4b", "C4B_rq3_4b": "C4B_rq3_4b",
         "Fuse_rq3_4b_E": "Fuse_rq3_4b_E", "Fuse_rq3_4b_C4B": "Fuse_rq3_4b_C4B",
         "Q4B_30": "Q4B_30", "Q4B_think30": "Q4B_think30"}
# (first, second, metric): the comparisons the report and slides lean on
COMPARISONS = [("B", "Fuse_rq3_4b_C4B", "recall@20"), ("B", "RQ3_4B", "recall@100"),
               ("B", "C4B", "recall@20"), ("C", "D", "pairwise_acc"), ("C", "D", "recall@20"),
               ("D", "E", "recall@20")]
# Systems someone could have presented as "the" result: every condition except the three baselines.
CANDIDATES = [k for k in FILES if k not in ("A", "B", "B06")]
N_SPLITS, SEED = 2000, 0


def per_fold(a: pd.Series, b: pd.Series, fold_of: pd.Series) -> pd.Series:
    """Mean of b - a inside each fold; questions where either side is NaN are dropped."""
    d = (b - a).dropna()
    return d.groupby(fold_of.loc[d.index]).mean()


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided sign test p value for `wins` vs `losses` (ties left out), capped at 1."""
    n, k = wins + losses, min(wins, losses)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def per_project(a: pd.Series, b: pd.Series, project_of: pd.Series) -> dict:
    """Projects where b beats a, loses to it, or ties (mean of the project's questions), and the sign test."""
    d = (b - a).dropna()
    m = d.groupby(project_of.loc[d.index]).mean()
    wins, losses = int((m > 1e-12).sum()), int((m < -1e-12).sum())
    return {"better": wins, "worse": losses, "tied": len(m) - wins - losses, "p_sign": sign_test(wins, losses)}


def split_half_selection(scores: pd.DataFrame, baseline: str, candidates, select_on: pd.Series,
                         project_of: pd.Series, n_splits: int = N_SPLITS, seed: int = SEED) -> pd.DataFrame:
    """Pick the best candidate on half of the projects, measure its gain over `baseline` on the other half.

    scores: one column per condition, one row per question (a single metric). Selection uses the
    question mean over the rows where `select_on` is True (core questions), on the selection half's
    projects. The gain is reported on the other half, for the `select_on` rows and for the rest.
    Returns one row per split: chosen, gain on the selection half (in-sample), and the held-out gains.
    """
    projects = np.array(sorted(project_of.unique()))
    pos = pd.Series(np.arange(len(projects)), index=projects)
    p = pos[project_of.loc[scores.index]].to_numpy()
    sel_rows = select_on.loc[scores.index].to_numpy()
    diff = scores[candidates].to_numpy() - scores[[baseline]].to_numpy()  # gain over the baseline
    rng = np.random.default_rng(seed)
    out = []
    for s in range(n_splits):
        in_a = np.zeros(len(projects), bool)
        in_a[rng.permutation(len(projects))[: len(projects) // 2]] = True
        a = in_a[p]
        gain_a = diff[a & sel_rows].mean(axis=0)
        j = int(np.argmax(gain_a))  # best candidate on half A (same argmax as best raw score)
        out.append({"split": s, "chosen": candidates[j], "gain_selection_half": gain_a[j],
                    "gain_other_half": diff[~a & sel_rows, j].mean(),
                    "gain_other_half_rest": diff[~a & ~sel_rows, j].mean()})
    return pd.DataFrame(out)


def main():
    """Run the three checks on the committed metrics and write their tables."""
    folds = pd.read_csv(RES / "folds.csv")
    test = folds[folds.role == "test"].set_index("query_id")
    fold_of, project_of = test.fold, test.paper_id
    per_q = {k: pd.read_csv(RES / f"metrics_{v}.csv", index_col="query_id") for k, v in FILES.items()}
    kind = per_q["B"].kind

    fold_rows, proj_rows = [], []
    for a, b, m in COMPARISONS:
        for k in ["core", "subfield"]:
            q = kind.index[kind == k]
            f = per_fold(per_q[a].loc[q, m], per_q[b].loc[q, m], fold_of)
            pooled = (per_q[b].loc[q, m] - per_q[a].loc[q, m]).mean()
            same = int((np.sign(f) == np.sign(pooled)).sum())
            fold_rows.append({"a": a, "b": b, "metric": m, "kind": k, "pooled_diff": pooled,
                              **{f"fold{i}": f.get(i, np.nan) for i in range(5)},
                              "folds_same_sign": same, "n_folds": len(f)})
            proj_rows.append({"a": a, "b": b, "metric": m, "kind": k,
                              **per_project(per_q[a].loc[q, m], per_q[b].loc[q, m], project_of)})
    folds_t, proj_t = pd.DataFrame(fold_rows), pd.DataFrame(proj_rows)

    r20 = pd.DataFrame({k: v["recall@20"] for k, v in per_q.items()})
    sel = split_half_selection(r20, "B", CANDIDATES, kind == "core", project_of)

    folds_t.to_csv(RES / "stats_robustness_folds.csv", index=False)
    proj_t.to_csv(RES / "stats_robustness_projects.csv", index=False)
    sel.to_csv(RES / "stats_robustness_selection.csv", index=False)

    pd.set_option("display.width", 200)
    print(folds_t.round(4).to_string(index=False), "\n")
    print(proj_t.round(4).to_string(index=False), "\n")
    print("chosen on the selection half:", sel.chosen.value_counts(normalize=True).round(3).to_dict())
    for col in ["gain_selection_half", "gain_other_half", "gain_other_half_rest"]:
        g = sel[col]
        print(f"{col}: mean {g.mean():+.4f}, 2.5-97.5% of splits [{g.quantile(.025):+.4f}, "
              f"{g.quantile(.975):+.4f}], share > 0 {np.mean(g > 0):.3f}")


if __name__ == "__main__":
    main()
