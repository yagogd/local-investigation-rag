"""End-to-end test of the sync pipeline using the in-memory FakeBackend."""

from research_rag.config import Config
from research_rag.state import State
from research_rag.sync import run_sync


def test_run_sync_end_to_end(tmp_path, code_repo, fake_backend):
    config = Config(project_name="test", code_path=code_repo, workspace="tfg")
    with State(tmp_path / "state.db") as state:
        result = run_sync(config, fake_backend, state)
        assert result.added == 4
        assert len(fake_backend.docs) == 4

        # Second run: everything unchanged -> all skipped.
        result = run_sync(config, fake_backend, state)
        assert result.skipped == 4
        assert result.added == 0
        assert len(fake_backend.docs) == 4
