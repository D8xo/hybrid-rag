"""Smoke test for the installed package."""

from importlib import import_module
from importlib.metadata import version


def test_installed_package_imports() -> None:
    import_module("hybrid_rag")
    assert version("hybrid-rag")
