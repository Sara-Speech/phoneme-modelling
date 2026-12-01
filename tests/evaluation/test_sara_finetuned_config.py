import pytest
from pydantic import ValidationError

from phoneme_modelling.schema.sara_model_evaluator_config import (
    SaraFinetunedEvaluatorConfig,
    SaraModelEvaluatorConfig,
)


def test_the_finetuned_model_needs_its_own_path() -> None:
    with pytest.raises(ValidationError):
        SaraFinetunedEvaluatorConfig()


def test_the_original_model_can_be_local_only() -> None:
    assert SaraModelEvaluatorConfig().remote_path is None
    assert SaraFinetunedEvaluatorConfig(local_path="models/run/final-model").prep == "raw"
