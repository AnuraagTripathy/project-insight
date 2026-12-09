"""Unit tests for the entry points in scripts/, one test class per script.

The scripts are thin command-line wrappers: the logic they call (retrieval, scoring, training,
metrics) is tested in the matching tests/test_<module>.py. Here each script is imported as a
module without running main(), and its own pieces are checked:
- its header states how to run it, and its argument parser answers --help without loading data;
- its helpers (summaries, shard merging, model cards, staging, cost estimate) on toy inputs in a
  temporary folder, with the network and models replaced by fakes;
- the files it committed to results/: the reproduction gate for conditions A and B, reranked runs
  already in shortlist tie order, fused runs built from matching inputs, the fold table.
Tests that need the full dataset in data/ are skipped when it is not downloaded.

    uv run pytest tests/test_scripts.py -q
"""

import importlib.util
import json
import sys
from functools import cache

import pandas as pd
import pytest

from conftest import needs_data
from insight import data, folds, rerank

SCRIPTS_DIR = data.ROOT / "scripts"
RESULTS = data.ROOT / "results"
SCRIPTS = sorted(p.stem for p in SCRIPTS_DIR.glob("*.py"))
# Scripts with an argument parser. The other four take no arguments and write results/ or data/
# as soon as main() runs, so they are not called here.
CLI_SCRIPTS = ["encode_corpus", "label_inspiration_types", "make_folds", "release_adapters", "run_bm25",
               "run_rerank", "train_rerankers", "train_retrievers"]


@cache
def load(name: str):
    """Import scripts/<name>.py as a module (scripts/ is not a package); main() is not run."""
    spec = importlib.util.spec_from_file_location(f"script_{name}", SCRIPTS_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_main(mod, monkeypatch, *argv):
    """Call mod.main() as if run from the command line with `argv`."""
    monkeypatch.setattr(sys, "argv", [mod.__name__, *argv])
    return mod.main()


def toy_per_q() -> pd.DataFrame:
    """Three questions' metrics: two core, one subfield."""
    return pd.DataFrame({"kind": ["core", "core", "subfield"], "recall@20": [0.2, 0.4, 1.0],
                         "ndcg@20": [0.1, 0.3, 0.5]}, index=["q1", "q2", "q3"])


def committed(name: str):
    """Path of a committed result file; skips the test if it is missing."""
    path = RESULTS / name
    if not path.exists():
        pytest.skip(f"{path} not committed")
    return path


# ---------- every script ----------

def test_every_script_is_covered():
    assert set(SCRIPTS) == set(CLI_SCRIPTS) | {"download_data", "fuse_runs", "retie_runs", "robustness_checks"}


@pytest.mark.parametrize("name", SCRIPTS)
def test_header_says_what_and_how_to_run(name):
    doc = load(name).__doc__
    assert doc and len(doc.splitlines()) >= 3
    assert f"python scripts/{name}.py" in doc


@pytest.mark.parametrize("name", CLI_SCRIPTS)
def test_help_parses_without_loading_anything(name, monkeypatch, capsys):
    with pytest.raises(SystemExit) as e:
        run_main(load(name), monkeypatch, "--help")
    assert e.value.code == 0
    assert capsys.readouterr().out.startswith("usage:")


# ---------- download_data.py ----------

class TestDownloadData:
    """scripts/download_data.py: fetch the four subsets into data/."""

    def test_writes_one_parquet_per_subset(self, tmp_path, monkeypatch):
        mod = load("download_data")
        calls = []

        class FakeSplit:
            """Stands in for a datasets split: a length and to_parquet."""
            def __len__(self):
                return 3

            def to_parquet(self, path):
                path.write_text("x")

        def fake_load_dataset(repo, name, split):
            """Records the call instead of downloading."""
            calls.append((repo, name, split))
            return FakeSplit()

        monkeypatch.setattr(mod, "load_dataset", fake_load_dataset)
        monkeypatch.setattr(mod, "OUT", tmp_path / "data")
        mod.main()
        assert calls == [(mod.REPO, name, "test") for name in mod.SUBSETS]
        assert sorted(p.name for p in (tmp_path / "data").iterdir()) == sorted(f"{n}.parquet" for n in mod.SUBSETS)

    def test_subsets_are_the_files_insight_data_reads(self):
        mod = load("download_data")
        assert set(mod.SUBSETS) == {"corpus", "queries", "core_query", "subfield_query"}
        assert mod.OUT == data.DATA_DIR


# ---------- make_folds.py ----------

class TestMakeFolds:
    """scripts/make_folds.py: the committed results/folds.csv."""

    def test_committed_fold_table_holds_out_each_question_once(self):
        t = pd.read_csv(committed("folds.csv"))
        test = t[t.role == "test"]
        assert test.query_id.is_unique and len(test) == 894
        assert test.paper_id.nunique() == 207
        assert test.groupby("paper_id").fold.nunique().max() == 1  # a project is tested in one fold
        assert sorted(t.fold.unique()) == [0, 1, 2, 3, 4]
        # In every fold each question has exactly one role.
        assert not t.duplicated(["fold", "query_id"]).any()
        assert (t.groupby("fold").query_id.nunique() == 894).all()

    @needs_data
    def test_committed_fold_table_matches_a_fresh_run(self):
        cfg = folds.FoldConfig.from_yaml(data.ROOT / "configs" / "folds.yaml")
        fresh = folds.fold_table(data.load().queries, cfg)
        saved = pd.read_csv(committed("folds.csv"))
        key = ["fold", "query_id"]
        pd.testing.assert_frame_equal(fresh.sort_values(key).reset_index(drop=True)[saved.columns],
                                      saved.sort_values(key).reset_index(drop=True), check_dtype=False)


# ---------- run_bm25.py (condition A) ----------

class TestRunBm25:
    """scripts/run_bm25.py: condition A's summary and reproduction gate."""

    def test_summarize_means_per_kind(self):
        per_q = toy_per_q()
        s = load("run_bm25").summarize(per_q.drop(columns="kind").assign(**{"recall@5": 0.0, "recall@100": 1.0,
                                                                           "mrr": 0.5}), per_q.kind)
        assert s.loc["core", "n"] == 2 and s.loc["subfield", "n"] == 1
        assert s.loc["core", "recall@20"] == pytest.approx(0.3)
        assert s.loc["subfield", "ndcg@20"] == pytest.approx(0.5)

    @pytest.mark.parametrize("kind", ["core", "subfield"])
    def test_reproduction_gate_passes_on_committed_metrics(self, kind):
        mod = load("run_bm25")
        ours = pd.read_csv(committed("metrics_A.csv"), index_col=0).groupby("kind")["recall@20"].mean()[kind]
        assert abs(ours - mod.PAPER[kind]["recall@20"]) <= mod.GATE_TOL


# ---------- encode_corpus.py (condition B) ----------

class TestEncodeCorpus:
    """scripts/encode_corpus.py: condition B's reproduction gate and shortlist."""

    @pytest.mark.parametrize("kind", ["core", "subfield"])
    def test_reproduction_gate_passes_on_committed_metrics(self, kind):
        mod = load("encode_corpus")
        ours = pd.read_csv(committed("metrics_B.csv"), index_col=0).groupby("kind")["recall@20"].mean()[kind]
        assert abs(ours - mod.PAPER[kind]["recall@20"]) <= mod.GATE_TOL

    def test_committed_shortlist_is_a_top_100_for_every_question(self):
        sl = pd.read_parquet(committed("shortlist_B.parquet"))
        assert sl.query_id.nunique() == 894
        assert (sl.groupby("query_id").size() == 100).all()
        assert (sl.groupby("query_id")["rank"].apply(lambda r: sorted(r) == list(range(1, 101)))).all()
        # Scores never increase down the list.
        assert (sl.sort_values(["query_id", "rank"]).groupby("query_id").score.diff().dropna() <= 1e-6).all()


# ---------- run_rerank.py (condition C) ----------

class TestRunRerank:
    """scripts/run_rerank.py: merging the outputs of --shard jobs."""

    @staticmethod
    def _write_shards(out, tag, metrics_index):
        """Shard files as one --shard K/N job each writes: run, pairs, metrics."""
        for k, qs in enumerate(metrics_index):
            run = pd.DataFrame({"query_id": qs, "rank": 1, "doc_id": [f"d_{q}" for q in qs], "score": 0.5,
                                "first_rank": 1})
            run.to_parquet(out / f"run_{tag}_s{k}.parquet", index=False)
            run[["query_id", "doc_id"]].assign(label=1, score=0.5).to_parquet(out / f"pairs_{tag}_s{k}.parquet",
                                                                              index=False)
            pd.DataFrame({"kind": "core", "recall@20": 1.0}, index=pd.Index(qs, name="query_id")).to_csv(
                out / f"metrics_{tag}_s{k}.csv")

    def test_combine_concatenates_every_shard(self, tmp_path, capsys):
        self._write_shards(tmp_path, "x", [["q0", "q2"], ["q1"]])
        load("run_rerank").combine("x", 2, tmp_path, tmp_path)
        assert sorted(pd.read_parquet(tmp_path / "run_x.parquet").query_id) == ["q0", "q1", "q2"]
        assert len(pd.read_parquet(tmp_path / "pairs_x.parquet")) == 3
        assert sorted(pd.read_csv(tmp_path / "metrics_x.csv", index_col=0).index) == ["q0", "q1", "q2"]
        assert not (tmp_path / "thoughts_x.parquet").exists()  # no --think shards, so nothing to merge
        assert "wrote" in capsys.readouterr().out

    def test_combine_stops_when_a_shard_is_missing(self, tmp_path):
        self._write_shards(tmp_path, "x", [["q0"]])
        with pytest.raises(SystemExit, match="missing shard outputs"):
            load("run_rerank").combine("x", 2, tmp_path, tmp_path)

    def test_combine_refuses_a_question_in_two_shards(self, tmp_path):
        self._write_shards(tmp_path, "x", [["q0"], ["q0"]])
        with pytest.raises(AssertionError, match="two shards"):
            load("run_rerank").combine("x", 2, tmp_path, tmp_path)


# ---------- retie_runs.py ----------

class TestRetieRuns:
    """scripts/retie_runs.py: the shortlist tie rule on committed runs."""

    def test_committed_reranked_runs_are_already_in_shortlist_tie_order(self):
        """retie_runs.py has been applied: running it again would move no row."""
        runs = {p.name: pd.read_parquet(p) for p in sorted(RESULTS.glob("run_*.parquet"))}
        runs = {name: run for name, run in runs.items() if "first_rank" in run}
        if not runs:
            pytest.skip("no reranked runs committed")
        for name, run in runs.items():
            again = rerank.sort_run(run).set_index(["query_id", "doc_id"])["rank"]
            assert again.reindex(run.set_index(["query_id", "doc_id"]).index).tolist() == run["rank"].tolist(), name

    def test_rank_columns_exist_in_the_metric_files(self):
        cols = pd.read_csv(committed("metrics_C.csv"), index_col=0, nrows=1).columns
        assert set(load("retie_runs").RANK_COLS) <= set(cols)


# ---------- fuse_runs.py ----------

class TestFuseRuns:
    """scripts/fuse_runs.py: fused runs and their per-fold weights."""

    @pytest.mark.parametrize("tag", list(load("fuse_runs").FUSED))
    def test_each_fused_run_reranks_its_own_shortlist(self, tag):
        first_name, second_name = load("fuse_runs").FUSED[tag]
        first = pd.read_parquet(committed(f"{first_name}.parquet"))
        second = pd.read_parquet(committed(f"{second_name}.parquet"))
        key = ["query_id", "doc_id"]
        # The reranker scored exactly the shortlist's top 100, so the two scores can be fused.
        top = first[first["rank"] <= 100][key]
        assert set(map(tuple, second[key].to_numpy())) == set(map(tuple, top.to_numpy()))
        fused = pd.read_parquet(committed(f"run_{tag}.parquet"))
        assert len(fused) == len(top) and fused.query_id.nunique() == 894

    def test_weights_file_has_one_weight_per_fold_and_tag(self):
        w = pd.read_csv(committed("fusion_weights.csv"))
        per_fold = w[w.fold.astype(str).isin([str(k) for k in range(5)])]
        assert sorted(per_fold.tag.unique()) == sorted(load("fuse_runs").FUSED)
        assert (per_fold.groupby("tag").size() == 5).all()
        assert per_fold.weight.astype(float).between(0, 1).all()


# ---------- robustness_checks.py ----------

class TestRobustnessChecks:
    """scripts/robustness_checks.py: per-fold and per-project consistency, split-half selection check."""

    def test_per_fold_means_and_drops_nan(self):
        rc = load("robustness_checks")
        a = pd.Series([0.0, 0.5, 0.2, float("nan")], index=list("wxyz"))
        b = pd.Series([1.0, 0.5, 0.0, 1.0], index=list("wxyz"))
        fold_of = pd.Series([0, 0, 1, 1], index=list("wxyz"))
        f = rc.per_fold(a, b, fold_of)
        assert f.loc[0] == pytest.approx(0.5) and f.loc[1] == pytest.approx(-0.2)  # z is NaN, dropped

    def test_sign_test_matches_hand_computation(self):
        rc = load("robustness_checks")
        assert rc.sign_test(9, 1) == pytest.approx(2 * (1 + 10) / 1024)  # P(X <= 1), X ~ Bin(10, 1/2), doubled
        assert rc.sign_test(5, 5) == 1.0 and rc.sign_test(0, 0) == 1.0

    def test_per_project_averages_questions_of_a_project(self):
        rc = load("robustness_checks")
        a = pd.Series([0.0, 0.0, 0.5, 0.3], index=list("wxyz"))
        b = pd.Series([1.0, -0.5, 0.5, 0.1], index=list("wxyz"))  # p1: mean +0.25, p2: tie, p3: worse
        proj = pd.Series(["p1", "p1", "p2", "p3"], index=list("wxyz"))
        assert rc.per_project(a, b, proj) == {"better": 1, "worse": 1, "tied": 1, "p_sign": 1.0}

    def test_split_half_picks_the_clearly_best_candidate_and_keeps_its_gain(self):
        rc = load("robustness_checks")
        rng = __import__("numpy").random.default_rng(1)
        n = 60  # one core question per project
        idx = [f"q{i}" for i in range(n)]
        base = rng.uniform(0, 0.5, n)
        scores = pd.DataFrame({"B": base, "good": base + 0.3, "noise": base + rng.normal(0, 0.05, n)}, index=idx)
        core = pd.Series(True, index=idx)
        proj = pd.Series([f"p{i}" for i in range(n)], index=idx)
        sel = rc.split_half_selection(scores, "B", ["good", "noise"], core, proj, n_splits=50)
        assert (sel.chosen == "good").all()
        assert sel.gain_other_half.to_numpy() == pytest.approx(0.3)

    def test_committed_tables_agree_with_the_comparisons_file(self):
        comp = pd.read_csv(committed("stats_comparisons.csv"))
        folds_t = pd.read_csv(committed("stats_robustness_folds.csv"))
        for r in folds_t.itertuples():
            c = comp[(comp.a == r.a) & (comp.b == r.b) & (comp.metric == r.metric) & (comp.kind == r.kind)]
            assert len(c) == 1 and c["diff"].iloc[0] == pytest.approx(r.pooled_diff, abs=1e-9)


# ---------- train_rerankers.py (conditions D, E, D_core) ----------

class TestTrainRerankers:
    """scripts/train_rerankers.py: summary and the guard against overwriting a condition."""

    def test_summarize_uses_only_metric_columns_present(self):
        s = load("train_rerankers").summarize(toy_per_q())
        assert list(s.columns) == ["n"] + [c for c in rerank.METRIC_COLS if c in toy_per_q()]
        assert s.loc["core", "recall@20"] == pytest.approx(0.3)

    def test_refuses_to_score_into_the_adapters_own_folder(self, monkeypatch):
        """--adapters-from equal to the work dir would overwrite that condition's held-out runs."""
        with pytest.raises(SystemExit, match="is the work dir"):
            run_main(load("train_rerankers"), monkeypatch, "--config", str(data.ROOT / "configs" / "D.yaml"),
                     "--adapters-from", "outputs/D")


# ---------- train_retrievers.py (RQ3) ----------

class TestTrainRetrievers:
    """scripts/train_retrievers.py: summary, the keep_model guard, memory cleanup."""

    def test_summarize_means_per_kind(self):
        s = load("train_retrievers").summarize(toy_per_q())
        assert s.loc["core", "n"] == 2
        assert s.loc["subfield", "ndcg@20"] == pytest.approx(0.5)

    def test_keep_model_false_needs_lora(self, tmp_path, monkeypatch):
        """Without LoRA there is no adapter to save, so dropping the merged model would lose the run."""
        cfg = tmp_path / "rq3_no_model.yaml"
        base = (data.ROOT / "configs" / "rq3.yaml").read_text(encoding="utf-8")
        cfg.write_text(base + "\nkeep_model: false\n", encoding="utf-8")
        with pytest.raises(SystemExit, match="needs LoRA"):
            run_main(load("train_retrievers"), monkeypatch, "--config", str(cfg))

    def test_free_memory_runs_without_a_gpu(self):
        load("train_retrievers").free_memory()


# ---------- release_adapters.py ----------

class TestReleaseAdapters:
    """scripts/release_adapters.py: fold metrics, model cards, staging, --push guard."""

    @staticmethod
    def _toy_results(root):
        """A results/metrics_D.csv with two folds, as train_rerankers.py writes it."""
        (root / "results").mkdir()
        pd.DataFrame({"kind": ["core", "subfield", "core"], "fold": [0, 0, 1], "recall@20": [0.2, 0.6, 0.9],
                      "recall@100": [0.5, 0.7, 1.0], "ndcg@20": [0.1, 0.4, 0.8], "pairwise_acc": [0.5, 1.0, 0.0]},
                     index=pd.Index(["q1", "q2", "q3"], name="query_id")).to_csv(root / "results" / "metrics_D.csv")

    def test_fold_metrics_reads_only_that_fold(self, tmp_path, monkeypatch):
        mod = load("release_adapters")
        self._toy_results(tmp_path)
        monkeypatch.setattr(mod.data, "ROOT", tmp_path)
        m = mod.fold_metrics("D", 0)
        assert m.loc["core", "recall@20"] == pytest.approx(0.2)
        assert m.loc["subfield", "questions"] == 1 and "core" in m.index and len(m) == 2

    def test_model_card_states_license_base_model_metrics_and_settings(self, tmp_path, monkeypatch):
        mod = load("release_adapters")
        self._toy_results(tmp_path)
        monkeypatch.setattr(mod.data, "ROOT", tmp_path)
        card = mod.model_card("D", 0, "me/insight-d-fold0", {"train_config": {"lora_r": 16, "lr": 1e-4}})
        assert "license: cc-by-nc-4.0" in card
        assert "base_model: Qwen/Qwen3-Reranker-0.6B" in card
        assert "| core | 1 | 0.2000 |" in card
        assert "- `lora_r`: 16" in card and "Fold 0 of 5" in card

    def test_stage_copies_the_adapter_and_writes_a_card(self, tmp_path, monkeypatch):
        mod = load("release_adapters")
        self._toy_results(tmp_path)
        monkeypatch.setattr(mod.data, "ROOT", tmp_path)
        src = tmp_path / "outputs" / "D" / "fold0"
        (src / "adapter").mkdir(parents=True)
        (src / "adapter" / "adapter_config.json").write_text("{}")
        (src / "summary.json").write_text(json.dumps({"best_step": 7}))
        for _ in range(2):  # staging twice replaces the folder instead of failing
            dst = mod.stage("D", 0, src, tmp_path / "release", "me/insight-d-fold0")
        assert dst == tmp_path / "release" / "insight-d-fold0"
        assert sorted(p.name for p in dst.iterdir()) == ["README.md", "adapter_config.json", "training_summary.json"]
        assert json.loads((dst / "training_summary.json").read_text()) == {"best_step": 7}

    def test_push_needs_a_namespace(self, monkeypatch):
        with pytest.raises(SystemExit, match="needs --namespace"):
            run_main(load("release_adapters"), monkeypatch, "--push")

    def test_dry_run_skips_folds_without_an_adapter(self, tmp_path, monkeypatch, capsys):
        mod = load("release_adapters")
        monkeypatch.setattr(mod.data, "ROOT", tmp_path)
        run_main(mod, monkeypatch, "--only", "D", "--out", str(tmp_path / "release"))
        out = capsys.readouterr().out
        assert out.count("skipped") == 5 and "pushed" not in out


# ---------- label_inspiration_types.py (RQ1 types) ----------

class TestLabelInspirationTypes:
    """call_model against a mock server and the real unit counts are in tests/test_inspiration_types.py."""

    def test_estimate_counts_the_system_prompt_once_per_unit(self, monkeypatch):
        mod = load("label_inspiration_types")
        monkeypatch.setattr(mod.T, "system_prompt", lambda cfg: "s" * 100)
        monkeypatch.setattr(mod.T, "user_prompt", lambda u, cfg: "u" * u["n"])
        units = pd.DataFrame({"n": [10, 30]})
        cfg = type("Cfg", (), {"chars_per_token": 4.0})()
        sys_chars, user_chars, tok_in = mod.estimate(units, cfg)
        assert sys_chars == 100 and user_chars == [10, 30]
        assert tok_in == pytest.approx((100 * 2 + 40) / 4.0)
