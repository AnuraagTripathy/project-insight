"""Shared test helpers for the INSIGHT test suite.

Holds what several test files need, so it is defined once:
  model_cached(model_id)  True if a model's weights are in the local Hugging Face cache.
  needs_data              skip marker for tests that need the full dataset in data/.

Test files import them with `from conftest import model_cached, needs_data` (pytest puts tests/
on sys.path). Nothing here downloads a model or the data: tests that need them are skipped.
Get the data with `uv run python scripts/download_data.py`; run the suite with `uv run pytest -q`.
"""

import pytest

from insight import data


def model_cached(model_id: str) -> bool:
    """True if the model's weights are already in the local Hugging Face cache."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    # Small checkpoints ship one safetensors file, larger ones a sharded index.
    return any(isinstance(try_to_load_from_cache(model_id, f), str)
               for f in ("model.safetensors", "model.safetensors.index.json"))


needs_data = pytest.mark.skipif(
    not (data.DATA_DIR / "corpus.parquet").exists(),
    reason="full dataset not downloaded to data/ (run scripts/download_data.py)",
)
