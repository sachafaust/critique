"""Shared fixtures for the decision-flow framework tests."""

import os

import pytest


@pytest.fixture(autouse=True)
def _restore_environment():
    """Put the process environment back after each test.

    Commands such as `doctor` and `run` load API keys from keys files into os.environ, and
    monkeypatch only undoes what it set itself. Without this, a key loaded in one test leaks
    into later tests, including the original critique tests that decide which models are
    available from the environment.
    """
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)
