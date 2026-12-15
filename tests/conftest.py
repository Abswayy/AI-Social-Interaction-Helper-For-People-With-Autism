import pytest

from server import config


@pytest.fixture(autouse=True)
def _keep_debug_log_out_of_data(tmp_path, monkeypatch):
    """Tests must never write into the real data/hallucinations.jsonl."""
    monkeypatch.setattr(config, "HALLUCINATION_LOG", tmp_path / "hallucinations.jsonl")
