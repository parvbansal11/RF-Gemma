# pytest config marker
import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: tests that download tiny models / train LoRA")
