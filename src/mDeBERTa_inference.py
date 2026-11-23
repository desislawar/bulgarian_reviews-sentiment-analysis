import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from src.calibration import apply_temperature_scaling


def load_model(model_path):
    """Load fine-tuned mDeBERTa model and its tokenizer
    Args:
        model_path: *model_path* 
    Returns: 
        tuple:
            tokenizer: Tokenizer associated with the model
            model: mDeBERTa model in evaluation

    """

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)

    model.eval()
    return tokenizer, model

def predict_sentiment(text, tokenizer, model, temperature = 1.0):
    """Predict sentiment probabilities for movie reviews 
    Args: 
        text: Input text string to classify
        tokenizer:Tokenizer associated with the model
        model: mDeBERTa transformer model in evaluation mode
        temperature: Strictly positibe scaling factor. Default is 1.0(no scaling)
    Returns:
        dict:
            label (int): Assigned index class by the model(0/1)
            sentiment (str): predicted sentiment category(postive/negative)
            confidence (float): Calibrated probability score for the predicted class. 
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Review text must be a non-empty string.")
    device = next(model.parameters()).device

    inputs = tokenizer(
        text, 
        return_tensors = "pt",
        truncation = True,
        max_length = 512
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        logits = model(**inputs).logits

    probs = apply_temperature_scaling(
        logits.cpu().numpy(),
        temperature
    )[0]

    predicted_class = int(probs.argmax())

    labels = {
        0: "negative",
        1: "positive"
    }

    return {
        "label": predicted_class,
        "sentiment": labels[predicted_class],
        "confidence": float(probs[predicted_class])
     }