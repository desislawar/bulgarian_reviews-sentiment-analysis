import numpy as np
import pytest

from src.calibration import apply_temperature_scaling


def test_probabilities_sum_to_one():

    logits = np.array([
    [2.0, 4.0],
    [6.6, 1.0],
    [-1.0, 3.0]])

    result = apply_temperature_scaling(
        logits,
        temperature=2.0
    )

    assert np.allclose(result.sum(axis=1), 1.0)

def test_temperature_preserves_predicted_class():

    logits = np.array([
    [2.0, 4.0],
    [6.6, 1.0],
    [-1.0, 3.0]])


    original_class = np.argmax(logits, axis = 1)

    result = apply_temperature_scaling(
        logits,
        temperature=3.0
    )

    calibrated_class = np.argmax(result, axis = 1)

    assert np.array_equal(original_class, calibrated_class)

def test_invalid_temperature():

    logits = np.array([
    [2.0, 4.0],
    [6.6, 1.0],
    [-1.0, 3.0]])

    with pytest.raises(ValueError):
        apply_temperature_scaling(
            logits,
            temperature=0
        )