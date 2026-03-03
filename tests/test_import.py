"""Smoke test: verify the package is importable."""


def test_import():
    from langchain_marcopolo import MarcopoloSandbox

    assert MarcopoloSandbox is not None
