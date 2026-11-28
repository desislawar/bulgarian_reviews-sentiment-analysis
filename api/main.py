import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.baseline_inference import baseline_load_model, baseline_predict_sentiment
from src.mDeBERTa_inference import load_model, predict_sentiment

SupportedModels = Literal["mdeberta", "logistic_regression", "linear_svm"]

PROJECT_ROOT=Path(__file__).resolve().parents[1]
CONFIG_PATH=PROJECT_ROOT / "configs" / "model_config.json"

def load_config():
    with open(CONFIG_PATH, encoding = "utf-8") as file: 
        config = json.load(file)
    return(config)

@asynccontextmanager
async def lifespan(app: FastAPI):
    config = load_config()
    
    mdeberta_config = config["mdeberta"]

    repo_id = mdeberta_config["model_path"]
    
    tokenizer,mdeberta_model = load_model(repo_id)

    app.state.tokenizer=tokenizer
    app.state.mdeberta_model=mdeberta_model
    app.state.temperature=float(mdeberta_config["temperature"]) 
    
    ## Logistic regresison
    lr_config = config["logistic_regression"]
    lr_path = Path(
        lr_config["model_path"]
            ).expanduser()
    if not lr_path.is_absolute():
        lr_path = PROJECT_ROOT / lr_path
    
    lr_model = baseline_load_model(lr_path)
    
    app.state.lr_model = lr_model
    app.state.lr_threshold = float(lr_config["threshold"])

    ## Linear SVM
    svm_config = config["linear_svm"]
    svm_path = Path(
        svm_config["model_path"]
                ).expanduser()
    if not svm_path.is_absolute():
        svm_path = PROJECT_ROOT / svm_path
    
    svm_model = baseline_load_model(svm_path)
        
    app.state.svm_model = svm_model
    app.state.svm_threshold = float(svm_config["threshold"])
    
    yield
        
    del app.state.tokenizer
    del app.state.mdeberta_model 

    del app.state.lr_model
    del app.state.lr_threshold

    del app.state.svm_model
    del app.state.svm_threshold
    
app = FastAPI(
    title="Bulgarian Sentiment Analysis API",
    description="Sentiment classification using three ML models",
    version="1.0.0", 
    lifespan=lifespan,
    swagger_ui_parameters={
        "docExpansion": "none",
        "filter": True,
        "displayRequestDuration": True
    }
)

class ReviewRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    model: SupportedModels = "mdeberta"

class PredictionResponse(BaseModel):
    label: int
    sentiment: str
    confidence: float | None = None
    threshold: float | None = None

@app.get("/health")
def health():
    return {"status": "ok", "models": [
        "mdeberta",
        "logistic_regression",
        "linear_svm"
        ]
        }

@app.post("/predict", 
          response_model=PredictionResponse,
          tags= ["Sentiment Analysis"],
          summary="Analyze a Bulgarian review",
          description="Select one of three classifiers and submit Bulgarian text.")

def predict_result(request: ReviewRequest):
    text = request.text.strip()
    model_choice = request.model 

    if not text:
        raise HTTPException(
            status_code=422,
            detail="Review text must not be empty."
        )
   
    if model_choice == "mdeberta":

        result = predict_sentiment(
            text = text, 
            tokenizer = app.state.tokenizer,
            model = app.state.mdeberta_model,
            temperature=app.state.temperature
        )
    
    elif model_choice == "logistic_regression": 

        result = baseline_predict_sentiment( 
            model_type = "logreg",
            text = text,
            model = app.state.lr_model,
            threshold=app.state.lr_threshold
        )

    elif model_choice == "linear_svm":

        result = baseline_predict_sentiment(
            model_type = "lsvm",
            text = text,
            model = app.state.svm_model,
            threshold=app.state.svm_threshold
        )

    return result