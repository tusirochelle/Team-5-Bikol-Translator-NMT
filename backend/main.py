from pathlib import Path

# Define BACKEND directly inside the cell to make it self-contained
BACKEND = Path("phase3_app/backend")

backend_code = r'''from contextlib import asynccontextmanager
from pathlib import Path
import sqlite3
import time

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel


# ============================================================
# CONFIGURATION
# ============================================================

BASE_MODEL = "facebook/nllb-200-distilled-600M"

SOURCE_TOKEN = "eng_Latn"
TARGET_TOKEN = "tgl_Latn"  # Experimental proxy token used in Phase 2

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Adapter folders created by Phase 2. Resolve paths from the current Colab runtime.
PROJECT_CANDIDATES = [
    Path("/content/phase2_outputs_leakage_free/adapters"),
    Path("phase2_outputs_leakage_free/adapters"),
    Path("/content/drive/MyDrive/Bikol_NMT_Project/phase2_outputs_leakage_free/adapters"),
]
ADAPTER_ROOT = next(
    (p for p in PROJECT_CANDIDATES if p.exists()),
    PROJECT_CANDIDATES[0]
)
ADAPTERS = {
    "Bato": ADAPTER_ROOT / "bato_adapter",
    "Caramoran": ADAPTER_ROOT / "caramoran_adapter",
}

# Project folders
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
DB_PATH = PROJECT_ROOT / "backend" / "feedback.db"

# Create directories if they don't exist
FRONTEND_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


# ============================================================
# GLOBAL VARIABLES
# ============================================================

tokenizer = None
models = {}
adapter_errors = {}


# ============================================================
# DATABASE
# ============================================================

def initialize_database():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_text TEXT NOT NULL,
                translated_text TEXT NOT NULL,
                corrected_translation TEXT DEFAULT '',
                source_lang TEXT,
                target_lang TEXT,
                dialect TEXT,
                feedback_type TEXT DEFAULT 'inaccurate',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()

    print("Feedback database initialized.")


# ============================================================
# MODEL AND ADAPTER LOADING
# ============================================================

def load_models():
    global tokenizer, models, adapter_errors

    models.clear()
    adapter_errors.clear()

    print("=" * 60)
    print("DEVICE:", DEVICE)
    print("Loading tokenizer...")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.src_lang = SOURCE_TOKEN

    for dialect, adapter_path in ADAPTERS.items():

        print(f"\nLoading adapter: {dialect}")
        print("Adapter path:", adapter_path)

        # Verify adapter directory
        if not adapter_path.exists():
            adapter_errors[dialect] = (
                f"Adapter folder not found: {adapter_path}"
            )
            print("ERROR:", adapter_errors[dialect])
            continue

        # Verify adapter configuration file
        config_file = adapter_path / "adapter_config.json"

        if not config_file.exists():
            adapter_errors[dialect] = (
                f"adapter_config.json missing: {adapter_path}"
            )
            print("ERROR:", adapter_errors[dialect])
            continue

        try:
            print("Loading base model...")

            base_model = AutoModelForSeq2SeqLM.from_pretrained(
                BASE_MODEL,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
            )

            print(f"Loading {dialect} PEFT adapter...")

            model = PeftModel.from_pretrained(
                base_model,
                str(adapter_path)
            )

            model.to(DEVICE)
            model.eval()

            models[dialect] = model

            print(f"SUCCESS: {dialect} adapter loaded.")

        except Exception as exc:
            adapter_errors[dialect] = str(exc)
            print(f"FAILED loading {dialect}: {exc}")

    print("\n" + "=" * 60)
    print("LOADED ADAPTERS:", list(models.keys()))
    print("ADAPTER ERRORS:", adapter_errors)
    print("=" * 60)


# ============================================================
# FASTAPI LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    load_models()

    print("\nBackend startup complete.")
    print("Available adapters:", list(models.keys()))

    yield

    print("Backend shutdown.")


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="English to Bikol Translation API",
    description="Bato and Caramoran translation adapters",
    version="2.1",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Serve frontend static assets
app.mount(
    "/static",
    StaticFiles(directory=str(FRONTEND_DIR),
                 check_dir=True),
    name="static"
)


# ============================================================
# REQUEST MODELS
# ============================================================

class TranslateRequest(BaseModel):
    source_text: str = Field(min_length=1, max_length=5000)
    source_lang: str = SOURCE_TOKEN
    target_lang: str = "bcl_North"
    dialect: str = "Bato"


class FeedbackRequest(BaseModel):
    source_text: str
    translated_text: str
    corrected_translation: str = ""
    source_lang: str = SOURCE_TOKEN
    target_lang: str = "bcl_North"
    dialect: str = "Bato"
    feedback_type: str = "inaccurate"


# ============================================================
# ROOT / FRONTEND
# ============================================================

@app.get("/")
def home():
    index_file = FRONTEND_DIR / "index.html"

    if not index_file.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Frontend index.html not found: {index_file}"
        )

    return FileResponse(index_file)


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/api/health")
def health():
    return {
        "status": "running",
        "device": DEVICE,
        "available_adapters": list(models.keys()),
        "adapter_errors": adapter_errors,
        "adapter_paths": {
            name: str(path)
            for name, path in ADAPTERS.items()
        }
    }


# ============================================================
# TRANSLATION
# ============================================================

@app.post("/api/v1/translate")
def translate(req: TranslateRequest):

    if tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="Tokenizer is not loaded."
        )

    dialect_map = {
        "bato": "Bato",
        "caramoran": "Caramoran"
    }

    dialect = dialect_map.get(
        req.dialect.strip().lower()
    )

    if dialect is None:
        raise HTTPException(
            status_code=400,
            detail="Choose Bato or Caramoran."
        )

    if dialect not in models:
        error_message = adapter_errors.get(
            dialect,
            f"{dialect} adapter is unavailable."
        )

        raise HTTPException(
            status_code=503,
            detail=error_message
        )

    if req.source_lang != SOURCE_TOKEN:
        raise HTTPException(
            status_code=400,
            detail=f"Expected source_lang={SOURCE_TOKEN}."
        )

    if not req.source_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter English text."
        )

    model = models[dialect]

    try:
        tokenizer.src_lang = SOURCE_TOKEN

        inputs = tokenizer(
            req.source_text.strip(),
            return_tensors="pt",
            truncation=True,
            max_length=128
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        target_token_id = tokenizer.convert_tokens_to_ids(
            TARGET_TOKEN
        )

        started = time.perf_counter()

        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                forced_bos_token_id=target_token_id,
                max_new_tokens=128,
                num_beams=4
            )

        latency = (
            time.perf_counter() - started
        ) * 1000

        translated_text = tokenizer.decode(
            generated[0],
            skip_special_tokens=True
        ).strip()

        if not translated_text:
            raise HTTPException(
                status_code=500,
                detail="Model returned an empty translation."
            )

        return {
            "status": "success",
            "source_text": req.source_text,
            "translated_text": translated_text,

# ==========================================
# CONFIDENCE ESTIMATE
# ==========================================

confidence = None

try:
    if (
        hasattr(output, "sequences_scores")
        and output.sequences_scores is not None
        and len(output.sequences_scores) > 0
    ):
        import math

        # Beam-search sequence score
        sequence_score = float(
            output.sequences_scores[0].detach().float().cpu().item()
        )

        # Number of generated decoding steps
        generated_length = max(len(output.scores), 1)

        # Approximate average token probability
        length_penalty = 1.0

        average_log_probability = (
            sequence_score *
            (generated_length ** (length_penalty - 1.0))
        )

        confidence = math.exp(
            min(0.0, average_log_probability)
        )

        confidence = round(confidence, 4)

except Exception as e:
    print("Confidence calculation warning:", repr(e))
    confidence = None

            "inference_latency_ms": round(latency, 2),
            "dialect": dialect
        }

    except HTTPException:
        raise

    except Exception as exc:
        print("TRANSLATION ERROR:", repr(exc))

        raise HTTPException(
            status_code=500,
            detail=f"Translation error: {str(exc)}"
        )


# ============================================================
# FEEDBACK
# ============================================================

@app.post("/api/v1/feedback")
def save_feedback(req: FeedbackRequest):

    try:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("""
                INSERT INTO feedback (
                    source_text,
                    translated_text,
                    corrected_translation,
                    source_lang,
                    target_lang,
                    dialect,
                    feedback_type
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                req.source_text,
                req.translated_text,
                req.corrected_translation,
                req.source_lang,
                req.target_lang,
                req.dialect,
                req.feedback_type
            ))

            conn.commit()

        return {
            "status": "success",
            "message": "Feedback saved successfully."
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )


# ============================================================
# FEEDBACK COUNT
# ============================================================

@app.get("/api/v1/feedback/count")
def feedback_count():

    try:
        with sqlite3.connect(DB_PATH) as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM feedback"
            ).fetchone()[0]

        return {
            "status": "success",
            "total_feedback": count
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )
'''

(BACKEND / "main.py").write_text(
    backend_code,
    encoding="utf-8"
)

(BACKEND / "requirements.txt").write_text(
    "fastapi\n"
    "uvicorn\n"
    "transformers\n"
    "peft\n"
    "torch\n"
    "sentencepiece\n",
    encoding="utf-8"
)

print("Corrected backend created:")
print((BACKEND / "main.py").resolve())
