from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import os
import re
import json
from typing import Any, Optional, Dict

from dotenv import load_dotenv

import google.generativeai as genai

# -----------------------------
# Load Gemini env at startup
# -----------------------------
# backend/app.py is inside backend/, so load .env from the backend/ folder.
ENV_PATH = ".env"
print("Current working directory:", os.getcwd())
load_dotenv(ENV_PATH)

print(f"Loading .env from: {ENV_PATH}")
print("GEMINI_API_KEY loaded:", bool(os.getenv("GEMINI_API_KEY")))

app = FastAPI(title="Customer Churn Prediction API")

# CORS (so the Vite React dev server can call the API from the browser)
# Allow both localhost and 127.0.0.1 for Vite.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load files (resolve paths relative to this file so imports work from any CWD)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "models"))

model_path = os.path.join(MODELS_DIR, "best_churn_model.pkl")
feature_columns_path = os.path.join(MODELS_DIR, "feature_columns.pkl")
scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")

model = joblib.load(model_path)
feature_columns = joblib.load(feature_columns_path)

# scaler.pkl is loaded to satisfy the project requirement.
# This API builds one-hot encoded rows already aligned to feature_columns.pkl.
# If your training pipeline requires scaling, scaler can be applied here safely.
scaler = None
try:
    scaler = joblib.load(scaler_path)
except Exception:
    scaler = None


class CustomerData(BaseModel):
    # Categorical inputs
    gender: str
    SeniorCitizen: str
    Partner: str
    Dependents: str
    PhoneService: str
    InternetService: str
    Contract: str
    PaymentMethod: str
    PaperlessBilling: str

    # Numeric inputs
    tenure: float
    MonthlyCharges: float
    TotalCharges: float


def _set_one_hot_by_pattern(input_data: pd.DataFrame, feature_name_substrings: list[str], active_value: str) -> None:
    """
    Dynamically set the correct one-hot column to 1 based on fuzzy/substring matching
    against the actual column names stored in feature_columns.pkl.

    Rules:
    - Do not hardcode exact encoded column names.
    - Only set columns that match both:
        1) the feature group substrings (e.g., ["gender"])
        2) the selected value token (e.g., "male" or "female")

    If no column matches, nothing is set (row remains zeros for that categorical group).
    """
    if not active_value:
        return

    # Normalize for matching across potential naming differences
    value_norm = str(active_value).strip().lower()

    for col in input_data.columns:
        col_norm = str(col).strip().lower()

        group_match = all(substr.lower() in col_norm for substr in feature_name_substrings)
        value_match = value_norm in col_norm

        if group_match and value_match:
            input_data.at[0, col] = 1
            # Do not break: in case multiple columns match (unlikely), keep consistent max=1
            # input_data.at[0, col] = 1


def _risk_level_from_probability(p: float) -> str:
    if p < 0.30:
        return "Low Risk"
    if p <= 0.70:
        return "Medium Risk"
    return "High Risk"


@app.get("/")
def home():
    return {"message": "Customer Churn Prediction API Running"}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "features": len(feature_columns),
    }

@app.options("/predict")
async def options_predict():
    return {"message": "OPTIONS OK"}

@app.post("/predict")
def predict(data: CustomerData):
    # Create empty row with all training columns (preserves exact feature order)
    input_data = pd.DataFrame(0, index=[0], columns=feature_columns)

    # Numeric values
    if "tenure" in input_data.columns:
        input_data["tenure"] = float(data.tenure)
    if "MonthlyCharges" in input_data.columns:
        input_data["MonthlyCharges"] = float(data.MonthlyCharges)
    if "TotalCharges" in input_data.columns:
        input_data["TotalCharges"] = float(data.TotalCharges)

    # Categorical one-hot mapping (dynamic, based on feature_columns.pkl actual names)
    # The feature_name_substrings list selects the "group" of columns for that variable.
    # The active_value is selected from the frontend dropdowns.
    #
    # Notes:
    # - We intentionally do NOT hardcode encoded column names.
    # - These substring patterns are designed to match common Telco one-hot naming,
    #   but will only activate if a matching column exists in feature_columns.
    _set_one_hot_by_pattern(input_data, ["gender"], data.gender)
    _set_one_hot_by_pattern(input_data, ["seniorcitizen"], data.SeniorCitizen)
    _set_one_hot_by_pattern(input_data, ["partner"], data.Partner)
    _set_one_hot_by_pattern(input_data, ["dependents"], data.Dependents)

    _set_one_hot_by_pattern(input_data, ["phoneservice"], data.PhoneService)
    _set_one_hot_by_pattern(input_data, ["internetservice"], data.InternetService)

    _set_one_hot_by_pattern(input_data, ["contract"], data.Contract)
    _set_one_hot_by_pattern(input_data, ["paymentmethod"], data.PaymentMethod)
    _set_one_hot_by_pattern(input_data, ["paperlessbilling"], data.PaperlessBilling)

    # Optional scaling (best-effort, only if scaler is compatible)
    if scaler is not None:
        try:
            # If scaler expects numpy array in the exact feature order, we apply it.
            # Otherwise, we safely skip to avoid breaking inference.
            X = input_data.values
            X_scaled = scaler.transform(X)
            probability = model.predict_proba(X_scaled)[0][1]
            prediction = model.predict(X_scaled)[0]
        except Exception:
            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0][1]
    else:
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

    probability = float(probability)
    risk_level = _risk_level_from_probability(probability)

    return {
        "prediction": int(prediction),
        "churn_probability": round(probability, 4),
        "churn_probability_percent": round(probability * 100.0, 2),
        "risk_level": risk_level,
    }


# -----------------------------
# Gemini-powered customer chatbot
# -----------------------------

ALLOWED_TOPIC_KEYWORDS = [
    # churn / retention
    "churn",
    "retention",
    "cancel",
    "cancellation",
    "leave",
    "stay",
    "reduce churn",
    "prevent churn",
    # telecom / telco behavior
    "telecom",
    "telco",
    "internet",
    "internet service",
    "phone service",
    "contract",
    "payment",
    "monthly charges",
    "total charges",
    "tenure",
    # churn prediction / analytics
    "prediction",
    "risk level",
    "probability",
    "analytics",
    "customer behavior",
    "model",
]

UNRELATED_KEYWORD_DENYLIST = [
    "politics",
    "election",
    "government",
    "programming",
    "code",
    "joke",
    "knock knock",
    "general knowledge",
    "weather",
    "sports",
    "movie",
]


class ChatRequest(BaseModel):
    question: str
    # Optional context (stateless; provided by frontend)
    prediction: Optional[int] = None
    churn_probability: Optional[float] = None
    risk_level: Optional[str] = None
    customer_data: Optional[Dict[str, Any]] = None
    # Optional conversation history (frontend can pass; not required)
    history: Optional[list[Dict[str, str]]] = None


class ChatResponse(BaseModel):
    answer: str


def _is_domain_allowed(question: str) -> bool:
    q = (question or "").strip().lower()
    if not q:
        return False

    # If it contains obvious unrelated content, block.
    if any(bad in q for bad in UNRELATED_KEYWORD_DENYLIST):
        return False

    # Require at least one allowed keyword.
    return any(good in q for good in ALLOWED_TOPIC_KEYWORDS)


def _safe_format_context(req: ChatRequest) -> str:
    parts: list[str] = []
    if req.prediction is not None:
        parts.append(f"prediction={req.prediction}")
    if req.churn_probability is not None:
        parts.append(f"churn_probability={req.churn_probability}")
    if req.risk_level:
        parts.append(f"risk_level={req.risk_level}")
    if req.customer_data:
        parts.append("customer_data=" + json.dumps(req.customer_data, ensure_ascii=False))
    return "\n".join(parts)


def _build_prompt(req: ChatRequest) -> str:
    base_instructions = (
        "You are a customer churn analytics assistant for a telecom company. "
        "Answer only about customer churn, customer retention, and telecom customer behavior. "
        "If the user asks for unrelated topics, refuse politely with: "
        "\"I can only answer customer churn and retention related questions.\" "
        "Use concise, actionable language."
    )

    context_available = (
        req.prediction is not None
        or req.churn_probability is not None
        or req.risk_level is not None
        or req.customer_data is not None
    )

    if context_available:
        context_blob = _safe_format_context(req)
        return (
            f"{base_instructions}\n\n"
            f"Customer-specific context (provided by the system):\n{context_blob}\n\n"
            f"User question: {req.question}\n\n"
            "If the user asks 'Why did this customer churn?' or similar, "
            "explain the most relevant factors implied by their inputs "
            "(e.g., tenure, contract type, payment method, monthly charges) "
            "and tie them back to churn risk. "
            "When possible, also suggest retention actions."
        )

    return (
        f"{base_instructions}\n\n"
        f"User question: {req.question}\n\n"
        "Answer with general churn/retention guidance for telecom customers. "
        "Do not invent customer-specific details."
    )


def _get_gemini_model():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in environment variables.")

    genai.configure(api_key=api_key)
    return genai.GenerativeModel("gemini-2.5-flash")


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    # Domain restriction
    if not _is_domain_allowed(req.question):
        return ChatResponse(
            answer="I can only answer customer churn and retention related questions."
        )

    print("GEMINI_API_KEY exists:", bool(os.getenv("GEMINI_API_KEY")))
    print("Question:", req.question)

    # Ensure history is stateless: never store server-side
    # (We only include provided req.history into the prompt if present.)
    try:
        model = _get_gemini_model()
        prompt = _build_prompt(req)

        # If client passes history, include it in a lightweight way.
        # (We keep API stateless; history is optional.)
        if req.history:
            # Convert history to a simple transcript inside the prompt.
            transcript_lines = []
            for item in req.history:
                role = item.get("role")
                content = item.get("content")
                if role and content:
                    transcript_lines.append(f"{role}: {content}")
            transcript = "\n".join(transcript_lines)
            prompt = f"{prompt}\n\nConversation so far:\n{transcript}\n\nNow answer the user's latest question."

        print("Sending prompt to Gemini...")
        response = model.generate_content(prompt)
        print("Gemini raw response:", response)

        # Verify response extraction and debugging info
        text = getattr(response, "text", None)
        candidates = getattr(response, "candidates", None)
        finish_reason = getattr(response, "finish_reason", None)

        print("Gemini response.text exists:", text is not None)
        if candidates is not None:
            print("Gemini response.candidates length:", len(candidates))
        if finish_reason is not None:
            print("Gemini response.finish_reason:", finish_reason)

        answer_text = text or str(response)

        # Basic cleanup
        answer_text = re.sub(r"\s+\n", "\n", answer_text).strip()
        return ChatResponse(answer=answer_text if answer_text else "I couldn't generate an answer.")
    except Exception as e:
        import traceback

        traceback.print_exc()
        return ChatResponse(answer=f"DEBUG ERROR: {str(e)}")
