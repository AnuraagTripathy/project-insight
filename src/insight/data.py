"""Load ScholarCatalyst and apply the candidate date filter.

The four parquet files written by scripts/download_data.py are turned into three tables:

- corpus: one row per paper, with a parsed publication date `pub`.
- queries: one row per question, with the parsed source paper date `src_pub` and a short
  `kind` ("core" or "subfield").
- labels: one row per question with its credited ids (`positives`), author-rejected ids
  (`negatives`) and rationales, in the same shape for core and subfield questions.

Date filter: a question may only retrieve papers published no later than its source paper,
except that papers labeled for that question (credited or rejected) are always kept when
`exempt_labeled` is true (decision log, Oct 23).

`doc_texts` turns corpus rows into the paper text the dense retriever and the rerankers read.

Usage:

    from insight import data
    ds = data.load(data.DataConfig.from_yaml(data.ROOT / "configs" / "data.yaml"))
    table = ds.table                                    # questions joined with their labels
    mask_of = data.mask_fn(ds.corpus, table, ds.config)  # query id -> candidate mask
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

# The corpus uses 1899-12-30 (the spreadsheet epoch) for one paper with no date.
PLACEHOLDER_DATES = {"1899-12-30"}


@dataclass
class DataConfig:
    """Data settings, filled from configs/data.yaml (each condition config names that file in its
    `data_config` key, and the scripts read it from there).

    Fields:
    - data_dir: folder holding the four parquet files of scripts/download_data.py. A relative
      path in the YAML is taken from the repo root.
    - date_filter: apply the candidate date filter (True) or let every question retrieve the
      whole corpus (False).
    - date_filter_exempt_labeled: always keep a question's credited and rejected papers, even
      when they are dated after its source paper (decision log, Oct 23). False gives the strict
      filter.
    - keep_undated: keep papers with no usable date as candidates (True) or drop them (False).
    """

    data_dir: Path = DATA_DIR
    date_filter: bool = True
    date_filter_exempt_labeled: bool = True
    # Papers with no usable date: keep them as candidates (True) or drop them (False).
    keep_undated: bool = True

    @classmethod
    def from_yaml(cls, path):
        """Read a flat YAML file (configs/data.yaml); an empty file gives the defaults."""
        raw = yaml.safe_load(Path(path).read_text()) or {}
        if "data_dir" in raw:
            p = Path(raw["data_dir"])
            raw["data_dir"] = p if p.is_absolute() else ROOT / p
        return cls(**raw)


def parse_dates(s: pd.Series) -> pd.Series:
    """Parse the mixed ISO 8601 date strings to day precision.

    Handles `YYYY-MM-DD HH:MM:SS`, `YYYY-MM-DD`, `YYYY-MM` and `YYYY`. Partial dates map to the
    first day of the period. Placeholder and empty dates become NaT. The time of day is dropped
    so that "no later than" compares calendar days.
    """
    s = s.where(~s.isin(PLACEHOLDER_DATES) & (s.str.strip() != ""))
    return pd.to_datetime(s, format="ISO8601").dt.normalize()


def load_corpus(data_dir=DATA_DIR) -> pd.DataFrame:
    """The corpus table, one row per paper, plus its parsed publication date `pub` (NaT if unknown)."""
    corpus = pd.read_parquet(Path(data_dir) / "corpus.parquet")
    corpus["pub"] = parse_dates(corpus.published)
    return corpus


def load_queries(data_dir=DATA_DIR) -> pd.DataFrame:
    """The question table, one row per question, plus two columns.

    src_pub: the parsed date of the question's source paper (the project's own paper).
    kind: "core" or "subfield", the `type` column without its "_query" suffix.
    """
    queries = pd.read_parquet(Path(data_dir) / "queries.parquet")
    queries["src_pub"] = parse_dates(queries.paper_published)
    queries["kind"] = queries.type.str.removesuffix("_query")
    return queries


def load_labels(data_dir=DATA_DIR) -> pd.DataFrame:
    """One row per question: query_id, kind, positives, negatives, rationales.

    `rationales` is a dict {credited id: rationale} for core questions. Subfield questions have
    a single rationale describing all their credited papers together, stored under the key None.
    """
    d = Path(data_dir)
    core = pd.read_parquet(d / "core_query.parquet")
    sub = pd.read_parquet(d / "subfield_query.parquet")
    core_rows = pd.DataFrame({
        "query_id": core.query_id,
        "kind": "core",
        "positives": core.positive_docs.map(lambda xs: [x["id"] for x in xs]),
        "negatives": core.hard_negatives.map(list),
        "rationales": core.positive_docs.map(lambda xs: {x["id"]: x["author_rationale"] for x in xs}),
    })
    sub_rows = pd.DataFrame({
        "query_id": sub.query_id,
        "kind": "subfield",
        "positives": sub.positive_docs.map(list),
        "negatives": sub.hard_negatives.map(list),
        "rationales": sub.author_rationale.map(lambda r: {None: r}),
    })
    return pd.concat([core_rows, sub_rows], ignore_index=True)


@dataclass
class Dataset:
    """The three tables of the module docstring (corpus, queries, labels) and the DataConfig they
    were loaded with. No date filter is applied here: candidate_masks and mask_fn apply it per
    question."""

    corpus: pd.DataFrame
    queries: pd.DataFrame
    labels: pd.DataFrame
    config: DataConfig

    @property
    def table(self) -> pd.DataFrame:
        """Queries joined with their labels, indexed by query id."""
        labels = self.labels.drop(columns="kind")
        return self.queries.merge(labels, left_on="id", right_on="query_id").set_index("id")


def load(config: DataConfig | None = None) -> Dataset:
    """Load corpus, queries and labels from config.data_dir (DataConfig() if None) into a Dataset."""
    config = config or DataConfig()
    return Dataset(
        corpus=load_corpus(config.data_dir),
        queries=load_queries(config.data_dir),
        labels=load_labels(config.data_dir),
        config=config,
    )


def doc_texts(corpus: pd.DataFrame, fields=("title", "text"), sep="\n") -> list[str]:
    """One string per paper: the chosen fields joined by `sep`, empty fields left out.

    This is the paper text of the dense retrievers (condition B, RQ3) and the rerankers (C, D, E):
    title and abstract joined by a newline (decision log, Nov 2). insight.rerank and
    insight.retrieve_dense re-export it, so `rerank.doc_texts` and `retrieve_dense.doc_texts`
    are this function. BM25 keeps its own version (insight.retrieve_bm25.doc_texts).
    """
    cols = corpus[list(fields)].fillna("").astype(str)
    return [sep.join(v.strip() for v in row if v.strip()) for row in cols.itertuples(index=False)]


def candidate_mask(pub, src_pub, labeled_idx=(), *, exempt_labeled=True, keep_undated=True) -> np.ndarray:
    """Boolean mask over the corpus: which papers one question may retrieve.

    pub: publication dates of all corpus papers (datetime64 array or Series, NaT if unknown).
    src_pub: the question's source paper date.
    labeled_idx: corpus row positions of the papers labeled (credited or rejected) for this
        question. They are always allowed when exempt_labeled is true.
    """
    pub = pd.to_datetime(pd.Series(pub)).to_numpy()
    undated = np.isnat(pub)
    # A NaT date compares False here; undated papers are then set from keep_undated.
    with np.errstate(invalid="ignore"):
        mask = pub <= np.datetime64(pd.Timestamp(src_pub).normalize())
    mask[undated] = keep_undated
    if exempt_labeled:
        mask[np.asarray(labeled_idx, dtype=int)] = True
    return mask


def candidate_masks(ds: Dataset) -> dict[str, np.ndarray]:
    """candidate_mask for every question, keyed by query id (894 x 190,896 booleans)."""
    cfg = ds.config
    pos_of = pd.Series(np.arange(len(ds.corpus)), index=ds.corpus.id)
    pub = ds.corpus.pub.to_numpy()
    masks = {}
    for qid, row in ds.table.iterrows():
        if not cfg.date_filter:
            masks[qid] = np.ones(len(pub), dtype=bool)
            continue
        labeled = pos_of[list(row.positives) + list(row.negatives)].to_numpy()
        masks[qid] = candidate_mask(pub, row.src_pub, labeled,
                                    exempt_labeled=cfg.date_filter_exempt_labeled,
                                    keep_undated=cfg.keep_undated)
    return masks


def mask_fn(corpus: pd.DataFrame, table: pd.DataFrame, cfg: DataConfig):
    """A function query id -> candidate_mask over `corpus` (None when the date filter is off).

    Computes one mask at a time, so it suits searches that visit questions one by one (894
    full masks at once take about 170 MB). Labeled papers missing from `corpus` (a smoke-test
    subset) are skipped.
    """
    pos_of = pd.Series(np.arange(len(corpus)), index=corpus.id)
    pub = corpus.pub.to_numpy()

    def fn(qid):
        """candidate_mask of question `qid`, or None when the date filter is off."""
        if not cfg.date_filter:
            return None
        row = table.loc[qid]
        labeled = pos_of.reindex(list(row.positives) + list(row.negatives)).dropna().astype(int)
        return candidate_mask(pub, row.src_pub, labeled.to_numpy(),
                              exempt_labeled=cfg.date_filter_exempt_labeled,
                              keep_undated=cfg.keep_undated)

    return fn
