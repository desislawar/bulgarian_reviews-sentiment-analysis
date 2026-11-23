import numpy as np
from scipy.special import softmax


def apply_temperature_scaling(logits, temperature:float):
    """Convert classification logits into temperature-scaled probabilities
    Args: 
        logits: Array of logits produced by the classification model 
        temperature: Positive scaling factor
    Returns:
        Array of temperature-scaled class probabilities
    Raises: 
        ValueError: If temperature is not strictly positive

    """
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be strictly positive.")
    logits = np.asarray(logits)

    return softmax(logits / temperature,
                    axis = -1)