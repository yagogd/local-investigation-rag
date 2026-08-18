"""Tests for the code source scanner."""

from research_rag.sources.code import scan_code


def test_scan_code_applies_filters(code_repo):
    docs = scan_code(code_repo, max_size=1_000_000, project="test")

    keys = {d.source_key for d in docs}
    assert keys == {"a.py", "src/sub/b.py", "readme.md", "notebook.ipynb"}

    # node_modules, gitignored, binary, and oversized files are excluded.
    assert "node_modules/dep.js" not in keys
    assert "ignored/c.py" not in keys
    assert "bin.dat" not in keys
    assert "big.py" not in keys


def test_scan_code_metadata_and_source_type(code_repo):
    docs = scan_code(code_repo, max_size=1_000_000, project="test")
    by_key = {d.source_key: d for d in docs}

    assert by_key["a.py"].source_type.value == "code"
    assert by_key["a.py"].metadata["extension"] == ".py"
    assert by_key["a.py"].title == "a.py"
    # Provenance is embedded in content so the LLM can cite it.
    assert "[source_type: code]" in by_key["a.py"].content
    assert "[path: a.py]" in by_key["a.py"].content


def test_notebook_flattened_to_text(code_repo):
    docs = scan_code(code_repo, max_size=1_000_000, project="test")
    notebook = next(d for d in docs if d.source_key == "notebook.ipynb")
    assert "```python" in notebook.content
    assert "import numpy" in notebook.content
