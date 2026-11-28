from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from .model_service import ModelService
from .schemas import ApplicantInput, PredictionResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = ModelService()  # load the model once at startup
    yield


app = FastAPI(
    title="Credit Risk Scoring API",
    description="Scores how likely a credit card applicant is to become a high-risk customer.",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow the frontend (served from another port) to call this API.
# For production, replace "*" with your real frontend URL.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"name": "Credit Risk Scoring API", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info(request: Request):
    return request.app.state.service.metadata


@app.post("/predict", response_model=PredictionResponse)
def predict(applicant: ApplicantInput, request: Request):
    return request.app.state.service.predict(applicant)
