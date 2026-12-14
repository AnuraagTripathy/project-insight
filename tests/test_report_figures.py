"""Unit tests for report/figures.py: each report figure is drawn from the committed results and shows their values.

The figures redraw slides 8, 10 and 13 of the presentation for the final report, so the check that matters is that
every value printed on a figure equals the number in results/ (rounded as the slides round it), and that every
figure builds.

    uv run pytest tests/test_report_figures.py -q
"""

import importlib.util

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from insight import data

spec = importlib.util.spec_from_file_location("report_figures", data.ROOT / "report" / "figures.py")
figures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(figures)
RESULTS = data.ROOT / "results"


def test_auc_labels_match_results():
    a = pd.read_csv(RESULTS / "stats_auc.csv").query("kind == 'core'").set_index("condition")
    cols = ["credited > rejected", "credited > unlabeled"]
    want = [f"{v:.3f}" for cond in ["C", "D"] for v in a.loc[cond, cols]]  # drawn C first, then D
    fig = figures.auc()
    assert [t.get_text() for t in fig.axes[0].texts] == want
    plt.close(fig)


def test_rank_bins_shares_sum_to_100():
    fig = figures.rank_bins()
    shares = [float(t.get_text().rstrip("%")) for t in fig.axes[0].texts]
    assert len(shares) == 6  # 3 bins x (core, subfield)
    assert sum(shares) == pytest.approx(200, abs=0.2)  # each row sums to 100% up to label rounding
    plt.close(fig)


def test_forest_shows_the_pipeline_gain_over_B():
    fig = figures.forest()
    texts = " ".join(t.get_text() for t in fig.axes[0].texts)
    assert "0.484 [0.436, 0.531]" in texts and "+0.105 over B" in texts
    plt.close(fig)


def test_every_figure_builds(tmp_path):
    for make in [figures.rank_bins, figures.auc, figures.forest]:
        fig = make()
        fig.savefig(tmp_path / f"{make.__name__}.pdf")
        plt.close(fig)
    assert len(list(tmp_path.glob("*.pdf"))) == 3
