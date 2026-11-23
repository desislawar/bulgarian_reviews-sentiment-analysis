import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)


def evaluate_classification(y_true, y_pred):
    """Evaluate binary sentiment classification predictions.
    Args:
        y_true: True sentiment lables (0 or 1)
        y_pred: Predicted sentiment lables (0 or 1)

    Returns:
        dict: 
        accuracy, macro-F1 classification report and 
        confusion matrix    
    """
    return { 
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro"
        ),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels = [0, 1],
            output_dict = True,
            zero_division = 0
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels = [0, 1]
        ).tolist()
    
    }

def evaluate_probabilities(y_true, probabilities):
    """Evaluate predicted probabilities for binary classification.

    Args:
    y_true: True binary labels.
    probabilities: Array, contaning the class probabilities with (n, 2) shape.

    Returns:
     dict:
        brier_score, log_loss
    """
    return{
        "brier_score": brier_score_loss(
            y_true, probabilities[:, 1]
        ),
        "log_loss": log_loss(
            y_true,
            probabilities, 
            labels = [0, 1]
        )
    }

def expected_calibration_error(
    confidence, correct, n_bins=10
):
    """Calculate the expected calibration error(ECE) for the mDeBERTa model.
    
    Args: 
    confidence: 1D array of shape (N,) containing the model's predicted confidence scores
    correct: 1D array of shape(N,) with binary values (0, 1) identicating where the assigned
    label matched the ground-truth label
    n_bins: Number of probability bins. Default is 10.
    """
    edges = np.linspace(0, 1, n_bins + 1)
    bin_id = np.searchsorted(
        edges[1:-1], confidence, side="right"
    )

    ece = 0.0
    n = len(confidence)

    for b in range(n_bins):
        mask = bin_id == b
        count = mask.sum()

        if count == 0:
            continue

        accuracy = correct[mask].mean()
        avg_confidence = confidence[mask].mean()

        ece += (count / n) * abs(
            accuracy - avg_confidence
        )

    return ece