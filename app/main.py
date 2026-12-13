"""FastAPI service for the Talk Like Elon project."""

from contextlib import asynccontextmanager
from time import perf_counter
from typing import Optional
import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

from app.config import (
    HF_REPO_ID,
    GGUF_FILENAME,
    SYSTEM_PROMPT,
    REPEAT_PENALTY,
)

BASE_MODEL = "unsloth/Llama-3.2-3B-Instruct"
QUANTIZATION = "Q4_K_M"


class ChatRequest(BaseModel):
    """Input schema for POST /chat."""

    question: str = Field(..., min_length=1, max_length=2000)
    max_new_tokens: int = Field(default=256, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=1.5)
    seed: Optional[int] = None

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be empty or whitespace only")
        return value


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Download and load the GGUF model once when the API starts."""

    print(f"Downloading model file: {GGUF_FILENAME}")
    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=GGUF_FILENAME,
    )

    print("Loading GGUF model on CPU...")
    app.state.llm = Llama(
        model_path=model_path,
        n_ctx=2048,
        n_threads=max(1, min(4, os.cpu_count() or 1)),
        n_gpu_layers=0,  # CPU only, as required by the project
        verbose=False,
    )
    print("Model loaded successfully.")

    yield

    # Release the reference when the application shuts down.
    app.state.llm = None


app = FastAPI(
    title="Talk Like Elon API",
    description="API for the fine-tuned Talk Like Elon language model.",
    version="1.0.0",
    lifespan=lifespan,
)

# The browser-based UI may run on a different origin/port.
# No cookies or credentialed requests are used by this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    """Return the service and model information."""

    return {
        "status": "ok",
        "model": HF_REPO_ID,
        "base_model": BASE_MODEL,
        "quantization": QUANTIZATION,
    }

@app.post("/chat")
async def chat(payload: ChatRequest, request: Request):
    """
    Receives a question, sends it to the model,
    and returns the generated answer and response time.
    """

    # Get the model that was loaded during application startup.
    llm = getattr(request.app.state, "llm", None)

    # Return an error if the model is not available.
    if llm is None:
        raise HTTPException(
            status_code=503,
            detail="The language model is not loaded yet."
        )

    # Prepare the messages sent to the language model.
    generation_args = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": payload.question},
        ],
        "max_tokens": payload.max_new_tokens,
        "temperature": payload.temperature,
        "repeat_penalty": REPEAT_PENALTY,
    }

    # Use the seed only if the user provided one.
    if payload.seed is not None:
        generation_args["seed"] = payload.seed

    try:
        # Start measuring the generation time.
        start_time = perf_counter()

        # Generate the answer using the loaded model.
        result = llm.create_chat_completion(**generation_args)

        # Calculate response time in milliseconds.
        latency_ms = round((perf_counter() - start_time) * 1000)

        # Extract the generated text.
        answer = result["choices"][0]["message"]["content"] or ""

        # Return the answer and its generation time.
        return {
            "answer": answer.strip(),
            "latency_ms": latency_ms,
        }

    except Exception as exc:
        print(f"Model generation failed: {exc}")

        raise HTTPException(
            status_code=500,
            detail="The model failed to generate an answer."
        ) from exc
