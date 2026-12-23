"""Test setup shared by every test file."""

from pathlib import Path


def pytest_configure(config):
    # pytest's --basetemp points into the project scratch folder, which a fresh
    # checkout does not have yet.
    Path("scratch").mkdir(exist_ok=True)
