import sys

import pytest

from runready.config import SPLIT_CONFIG
from runready.models.registry import get_model


def test_catboost_configuration_uses_quiet_output_and_shared_seed():
    model = get_model("CatBoost")

    params = model.get_params()
    assert params["verbose"] == 0
    assert params["random_state"] == SPLIT_CONFIG.random_seed
    assert params["allow_writing_files"] is False


def test_catboost_missing_dependency_has_install_instructions(monkeypatch):
    monkeypatch.setitem(sys.modules, "catboost", None)

    with pytest.raises(ImportError, match="pip install catboost"):
        get_model("CatBoost")


def test_other_models_remain_available_without_catboost(monkeypatch):
    monkeypatch.setitem(sys.modules, "catboost", None)

    assert get_model("LinReg") is not None
    assert get_model("RF").random_state == SPLIT_CONFIG.random_seed
    assert get_model("XGB").random_state == SPLIT_CONFIG.random_seed
    assert get_model("XGBoost").random_state == SPLIT_CONFIG.random_seed
