import joblib

from src.preprocessing import normalise_bg


def baseline_load_model(model_path):
    """Load baseline model.
    Args: 
        model_path: path to the baseline model in joblib format(logreg or svm)
    Returns:
        model: baseline model
    """
    model = joblib.load(model_path)
    return model

def baseline_predict_sentiment(model_type, model, text, threshold):
    """ Predict movie review sentiment using a fitted classical ML pipeline.
    Args: 
        model_type (str): Baseline model in evaluation mode. Could be "logreg"(Logistic Regression)
        or "lsvm"(Linear SVM)
        model: Selected baseline model
        text (str): String containing the movie review to be classified
        threshold: OOF threshold for the baseline models(predefines in model_config)
    Return: 
         label (int): Assigned index class by the model(0/1)
         sentiment (str): Predicted sentiment category(postive/negative)
         threshold (float): Decision threshold selected during OOF optimization
    """
    if not isinstance(text, str) or not text.strip():
            raise ValueError("Review text must be a non-empty string")
    if model_type not in("lsvm", "logreg"):
         raise ValueError("Baseline model choice could be either lsvm or logreg")
    text = normalise_bg(text)

    if model_type == "lsvm": 
        test_pred = model.decision_function([text])
        choice = (test_pred >= threshold).astype(int)
             
    else: 
        test_probs = model.predict_proba([text])[:, 1]
        choice = (test_probs >= threshold).astype(int)

    choice = choice[0]
    predicted_class = int(choice)

    labels = {
            0: "negative",
            1: "positive"
        }

    return {
        "label": predicted_class,
        "sentiment": labels[predicted_class],
        "threshold": threshold
     }