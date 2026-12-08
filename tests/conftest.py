from pathlib import Path

import pytest

from oppaths.models import load_model

MODELS = Path(__file__).resolve().parents[1] / "models"


@pytest.fixture(scope="session")
def model_I():
    return load_model("I", MODELS)


@pytest.fixture(scope="session")
def model_II():
    return load_model("II", MODELS)


@pytest.fixture(scope="session")
def model_III():
    return load_model("III", MODELS)
