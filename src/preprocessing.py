import re


def normalise_bg(text: str) -> str:
    """Normalize text for classical ML inference.
    """
    text = str(text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text