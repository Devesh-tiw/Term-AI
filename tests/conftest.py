"""
Shared pytest fixtures: reset module-level singletons between tests so
state never leaks from one test into the next.
"""
import pytest


@pytest.fixture(autouse=True)
def _reset_singletons():
    import ai_terminal.config as config_mod
    config_mod._config = None          # fresh Config per test
    yield
    config_mod._config = None
