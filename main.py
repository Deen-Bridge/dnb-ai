# ruff: noqa: E402
import asyncio
import copy
import json
import logging
import os
import secrets
import sqlite3
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, TypeVar

from dotenv import load_dotenv

# Must run before any module that reads os.getenv at import time (store,
# config, …) so local development reads .env the same way production reads
# real environment variables.
load_dotenv()

from logging_config import RequestContextMiddleware, configure_logging, prompt_debug_fields

configure_logging()

import google.generativeai as genai
from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, Security, UploadFile, WebSocket
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from google.api_core.exceptions import (
    DeadlineExceeded,
    InvalidArgument,
    ResourceExhausted,
    ServiceUnavailable,
)
from pydantic import BaseModel, Field, field_validator
from slowapi.errors import RateLimitExceeded

import metrics
import telemetry
from adaptive_teaching import (
    get_profile_store as get_learning_profile_store,
    get_teaching_engine,
    router as adaptive_teaching_router,
)
from adhkar import corpus as adhkar_corpus
from answer_depth import (
    DepthLevel,
    build_depth_indicator,
    build_depth_prompt_block,
    get_answer_config,
    get_depth_session_store,
    normalize_depth,
    router as depth_router,
)
from arabic_dialect import router as arabic_dialect_router
from arabic_ocr import router as arabic_ocr_router
from async_runtime import (
    TaskPriority,
    background_tasks,
    chat_locks,
    http_client_pool,
    llm_limiter,
)
from audio_analysis import router as audio_analysis_router
from audio_hadith import router as audio_hadith_router
from calligraphy import router as calligraphy_router
from calligraphy_ocr import (
    CalligraphyAnalysis,
    GeminiCalligraphyEngine,
    StubCalligraphyEngine,
    sniff_image_mime,
)
from citations import (
    CITATION_BLOCK_CONTEXT,
    Citation,
    CitationExtraction,
    CitationStreamFilter,
    extract_citations,
)
from concordance import router as concordance_router
from confidence import (
    ConfidenceAssessment,
    ConfidenceBand,
    apply_policy,
    assess,
    build_signals,
    thresholds as confidence_thresholds,
)
from config import get_settings
from consistency import consistency_router, get_consistency_enforcer
from context_manager import router as context_router
from crosslingual import CrosslingualSearchRequest, CrosslingualSearchResponse, crosslingual_search
from errors import APIException, error_payload
from experiments import ExperimentDecision, ExperimentManager, GenerationOverrides, RollbackPolicy
from faraid import router as faraid_router
from feedback import (
    COMMENT_MAX_CHARS,
    FEEDBACK_TAXONOMY,
    FeedbackRecord,
    env_int,
    rate_limiter,
    store as feedback_store,
)
from fiqh import (
    FIQH_IKHTILAF_CONTEXT,
    MADHHAB_LEAD_INSTRUCTION,
    FiqhInfo,
    classify_fiqh,
    normalize_madhhab,
)
from hadith import HADITH_ADAB_CONTEXT, HadithReference, annotate as annotate_hadith, build_caution_note
from hadith_context import router as hadith_context_router
from hadith_search import router as hadith_search_router
from history import router as history_router
from hybrid_search import HybridSearchRequest, HybridSearchResponse, handle_hybrid_search
from image_analysis import router as image_analysis_router
from learning import router as learning_router
from learning_goals import router as learning_goals_router
from manuscript_ocr import (
    ManuscriptAnalysis,
    PoorQualityError,
    UnsupportedFormatError,
    UploadTooLargeError,
    analyze_manuscript_bytes,
    manuscript_rate_limiter,
)
from memory import (
    ChatSummary,
    PersonalContext,
    UserProfile,
    build_personal_context,
    create_memory_store,
    render_user_context,
)
from memory.extraction import (
    MEMORY_EXTRACTION_ENABLED,
    apply_updates,
    extract_updates,
    merge_summaries,
    summarize_conversation_turns,
)
from misinformation_api import router as misinformation_router
from model_router import router as model_routing_router
from orchestration import router as orchestration_router
from page_analysis import router as page_analysis_router
from phoneme_alignment import alignment_stream, router as alignment_router
from prompts import (
    ExperimentConfig,
    Variant,
    get_registry,
    register_defaults,
)
from query_optimizer import router as query_optimizer_router
from rate_limit import (
    RATE_LIMIT_ENABLED,
    TRUST_PROXY_HEADERS,
    analysis_rate_limit,
    client_key,
    limiter,
)
from reasoning_chains import router as reasoning_router
from recitation_quality import router as recitation_router
from reformulation import router as reformulation_router
from review import enqueue_for_review, router as review_router
from review_store import get_review_store
from safety import InputGate, OutputCheck, SafetyPipeline, load_policy
from scholarly_attribution_api import router as scholarly_attribution_router
from semantic_cache import (
    CHAT_CONTEXT_MAX_LENGTH,
    CHAT_PROMPT_MAX_LENGTH,
    CHAT_RATE_LIMIT_MAX,
    CHAT_RATE_LIMIT_WINDOW_SECONDS,
    SEMANTIC_CACHE_ENABLED,
    embed_text,
    get_cache,
    get_chat_exact_cache,
    get_token_quota_tracker,
    normalize_text,
)
from sentiment import router as sentiment_router
from spaced_repetition import router as repetition_router
from stellar import (
    PurchaseContext,
    PurchaseInfo,
    PurchaseTransaction,
    SorobanAuthContext,
    SorobanAuthInfo,
    ZakatContext,
    ZakatInfo,
    build_chat_purchase_context,
    build_chat_soroban_auth_context,
    build_chat_zakat_context,
    redact_secret_keys,
    router as stellar_router,
)
from store import create_session_store, dicts_to_contents, history_to_dicts
from study import router as study_router
from swahili import (
    router as swahili_router,
)
from tafsir import (
    TafsirContext,
    TafsirInfo,
    build_chat_tafsir_context,
    router as tafsir_router,
    summarize_tafsir_context,
    tafsir_system_context,
)
from tool_reliability import router as tool_reliability_router
from video_analysis import router as video_analysis_router
from worship import router as worship_router

logger = logging.getLogger(__name__)

settings = get_settings()

GEMINI_API_KEY = settings.gemini_api_key

genai.configure(api_key=GEMINI_API_KEY)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    """Own shared async resources and cancel unfinished work on shutdown."""
    await background_tasks.start()
    try:
        yield
    finally:
        await background_tasks.stop()
        await http_client_pool.aclose()


app = FastAPI(title="DeenBridge AI API", lifespan=lifespan)

metrics.setup_metrics(app)

prompt_registry = get_registry()
register_defaults()

# --- Service API-key authentication ---
# A shared secret between the DeenBridge backend/frontend and this service.
# In production the key MUST be set; set AUTH_DISABLED=true to opt out locally.
SERVICE_API_KEY = os.getenv("SERVICE_API_KEY", "")
AUTH_DISABLED = os.getenv("AUTH_DISABLED", "false").lower() in {"1", "true", "yes"}

if not AUTH_DISABLED and not SERVICE_API_KEY:
    if os.getenv("ENVIRONMENT", "").lower() == "production":
        raise RuntimeError(
            "SERVICE_API_KEY must be set in production. Set AUTH_DISABLED=true to run without authentication locally."
        )
    logger.warning("SERVICE_API_KEY is not set; authenticated endpoints will reject all requests.")

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(
    request: Request,
    api_key: str | None = Security(api_key_header),
) -> str:
    """Dependency that enforces X-API-Key on protected routes.

    Returns the validated key on success, or raises 401.
    """
    if AUTH_DISABLED:
        return ""
    if not api_key or not secrets.compare_digest(api_key, SERVICE_API_KEY):
        raise APIException(
            status_code=401,
            detail="Missing or invalid X-API-Key",
            hint=(
                "Provide a valid service API key in the 'X-API-Key' header (e.g., 'X-API-Key: <your-key>'). "
                "For local testing without authentication, set environment variable AUTH_DISABLED=true."
            ),
        )
    return api_key


# --- Per-client rate limiting ---
# The shared limiter and key function live in rate_limit.py so router modules
# can import them without a circular dependency on this module.
# NOTE: in-memory storage is fine for a single instance. A shared Redis backend
# is needed if multi-instance support is added (see session-persistence issue).
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    retry_after = getattr(exc, "retry_after", 60)
    return JSONResponse(
        status_code=429,
        content=error_payload(
            f"Rate limit exceeded: {exc.detail}",
            code="rate_limit_exceeded",
            hint=f"Too many requests sent. Please wait {retry_after} seconds before retrying.",
        ),
        headers={"Retry-After": str(retry_after)},
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    headers = getattr(exc, "headers", None) or {}
    hint = getattr(exc, "hint", None)
    detail = exc.detail.get("detail", exc.detail) if isinstance(exc.detail, dict) else exc.detail
    if isinstance(exc.detail, dict):
        hint = hint or exc.detail.get("hint")
    content = error_payload(
        detail,
        code=getattr(exc, "code", "http_error"),
        hint=hint,
    )
    return JSONResponse(status_code=exc.status_code, content=jsonable_encoder(content), headers=headers)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    errors = []
    for err in exc.errors():
        err_dict = dict(err)
        if isinstance(err_dict.get("input"), bytes):
            err_dict["input"] = err_dict["input"].decode("utf-8", errors="replace")
        errors.append(err_dict)
    hints = []
    for err in errors:
        loc = " -> ".join(str(part) for part in err.get("loc", []) if part != "body")
        msg = err.get("msg", "Invalid value")
        if loc:
            hints.append(f"Field '{loc}': {msg}")
        else:
            hints.append(msg)
    hint_str = "; ".join(hints) if hints else "Please check request parameters and schema."
    content = error_payload(
        errors,
        code="validation_error",
        hint=f"Validation failed ({hint_str}). Please provide valid input according to the API schema.",
    )
    return JSONResponse(
        status_code=422,
        content=jsonable_encoder(content),
    )


# Stellar integration: read-only zakat/balance features on the network
# the rest of the Deen Bridge platform settles on
app.include_router(stellar_router)
app.include_router(faraid_router)
app.include_router(learning_router)
app.include_router(worship_router)
# Quranic concordance: topic-based ayat discovery with hierarchical navigation,
# multi-topic AND/OR queries, and per-surah frequency statistics (#125)
app.include_router(concordance_router)
# Research agent orchestration: multi-agent query decomposition, DAG execution,
# synthesis and observability (#126)
app.include_router(orchestration_router)

app.include_router(reasoning_router)
app.include_router(study_router)
app.include_router(repetition_router, dependencies=[Depends(verify_api_key)])
# Religious sentiment analysis: reads the emotional/spiritual tone of a question
app.include_router(sentiment_router)
# Tafsir: grounded, attributed ayah explanations from named classical works
app.include_router(tafsir_router)
# Page analysis: layout understanding of scanned Islamic book pages
app.include_router(page_analysis_router)
# Calligraphy: deterministic style estimation for Arabic calligraphic hands
app.include_router(calligraphy_router)
# Scholar review: the human end of the abstention loop
app.include_router(review_router)
# Question reformulation: deterministic quality assessment + rewrite suggestions
app.include_router(reformulation_router)
# Answer depth: five-level response controls with Explain Simpler / Go Deeper (#263)
app.include_router(depth_router)
# Adaptive teaching: comprehension monitoring and per-learner pacing (#251)
app.include_router(adaptive_teaching_router)
# Hadith search: topic and keyword search with authenticity grading
app.include_router(hadith_search_router)
# Contextual hadith interpretation: sharh, asbab al-wurud, and synthesis
app.include_router(hadith_context_router)
# Audio Hadith: verify transcribed narrations against an authenticated corpus
app.include_router(audio_hadith_router)
# Audio analysis: voice-note transcription, recitation detection and terminology
app.include_router(audio_analysis_router)
# Database query optimization: static anti-pattern analysis + runtime profiling
app.include_router(query_optimizer_router)
# Historical context: asbab al-nuzul, hadith circumstances, and fiqh development
app.include_router(history_router)
# Learning goals: goal setting, progress tracking, milestones and pace-adjusted recommendations
app.include_router(learning_goals_router)
# Model routing: pick the optimal model per query by complexity, latency and cost
app.include_router(model_routing_router)
# Arabic OCR: manuscript digitization with calligraphy detection and diacritic preservation
app.include_router(arabic_ocr_router)
# Image content analysis: canonical verse extraction, hadith detection, translation,
# structured metadata and batch processing for scanned Islamic content (#135)
app.include_router(image_analysis_router)
# Context manager: session-based user preferences, topic continuity, and follow-up detection
app.include_router(context_router)
# Swahili: language processing and response enhancement
app.include_router(swahili_router)
app.include_router(video_analysis_router)
app.include_router(tool_reliability_router)
# Arabic dialect support: Egyptian/Gulf/Levantine identification, MSA
# normalization and dialectal terminology lexicon (#136)
app.include_router(arabic_dialect_router)
# Religious misinformation flagging: detection, correction, and blocking of misinformation
app.include_router(misinformation_router)
# Factual consistency: cross-session contradiction prevention and reconciliation
app.include_router(consistency_router)
# Recitation quality: pronunciation, tajweed, rhythm analysis and feedback
app.include_router(recitation_router)
app.include_router(alignment_router, dependencies=[Depends(verify_api_key)])


@app.websocket("/quran/alignment/stream")
async def stream_phoneme_alignment(socket: WebSocket) -> None:
    key = socket.headers.get("X-API-Key", "")
    if not AUTH_DISABLED and (not SERVICE_API_KEY or not secrets.compare_digest(key, SERVICE_API_KEY)):
        await socket.close(code=1008)
        return
    await alignment_stream(socket)


# Scholarly attribution validation: prevent fabricated/misattributed scholarly opinions
app.include_router(scholarly_attribution_router)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Added last, so it is the outermost layer: every response — including CORS
# preflights and anything an exception handler produces — leaves with an
# X-Request-ID, and every log record emitted while serving it carries the same
# id. Must stay outside CORSMiddleware for that to hold.
app.add_middleware(RequestContextMiddleware)


# Response Models
class CitationVerificationResult(BaseModel):
    source: str  # "quran" | "hadith"
    surah: int | None = None
    ayah: int | None = None
    collection: str | None = None
    number: str | None = None
    status: str  # "verified" | "mismatch" | "unverified" | "not_quoted"
    reason: str | None = None


class ChatRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=CHAT_PROMPT_MAX_LENGTH,
        description="User question after leading and trailing whitespace is removed.",
        examples=["What are the five pillars of Islam?"],
    )
    chat_id: uuid.UUID | None = Field(
        default=None,
        description="Existing chat session UUID. Omit it to start a new session.",
        examples=["550e8400-e29b-41d4-a716-446655440000"],
    )
    context: str | None = Field(
        default=None,
        max_length=CHAT_CONTEXT_MAX_LENGTH,
        description="Optional supporting context appended to the model prompt.",
        examples=["The user is asking about a general educational scenario."],
    )
    madhhab: str | None = None  # User's madhhab: hanafi, maliki, shafii, hanbali
    language: str | None = None  # BCP-47 response language (ar, en, ur, etc.); auto-detect when omitted
    user_id: str | None = Field(default=None, max_length=128)  # Opaque user identifier for personalization
    remember: bool = True  # When False, existing memory is read but no new data persisted
    # Optional authenticated purchase context for Stellar payment questions.
    # Prefer a short structured summary from the signed-in frontend; otherwise
    # pass the user's JWT so this service can fetch history from dnb-backend.
    transactions: list[PurchaseTransaction] | None = None
    auth_token: str | None = None
    # Response depth (#263): eli5, beginner, intermediate, advanced, scholarly.
    # Omitted, the user's stored preference applies, then the system default.
    depth: str | None = Field(
        default=None,
        max_length=32,
        description="Answer depth: eli5, beginner, intermediate, advanced, or scholarly.",
        examples=["beginner"],
    )
    # Use the stored learning profile to pick depth, style, and pacing (#251).
    # Ignored when ``depth`` is given explicitly.
    adaptive: bool = False
    # Optional Soroban authorization entry (base64 XDR or JSON) for smart contract safety explanation.
    soroban_auth_entry: str | None = None
    # Explicit Stellar network context (#861): 'testnet' or 'public'.
    stellar_network: str | None = Field(default=None, max_length=32)

    @field_validator("prompt", mode="before")
    @classmethod
    def strip_prompt_whitespace(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value


class Message(BaseModel):
    role: str
    content: str
    message_id: str | None = None  # present on model turns, for feedback


class Moderation(BaseModel):
    category_id: str | None = None
    action: str


class ChatResponse(BaseModel):
    response: str | None = None
    text: str | None = None
    chat_id: str
    message_id: str | None = None  # stable id of the answer just returned
    history: list[Message] = []
    moderation: Moderation | None = None
    fiqh: FiqhInfo | None = None
    hadith_references: list[HadithReference] | None = None
    tafsir: TafsirInfo | None = None
    confidence: ConfidenceAssessment | None = None
    zakat: ZakatInfo | None = None
    purchases: PurchaseInfo | None = None
    soroban_auth: SorobanAuthInfo | None = None
    language: str | None = None
    # Structured references parsed out of the answer (#15). Empty when the
    # answer cited nothing, or when nothing it cited could be validated.
    citations: list[Citation] = []
    # Current answer depth and the controls available for it (#263). Includes
    # the badge/icon/colour for the visual indicator and whether
    # Explain Simpler / Go Deeper are available.
    depth: dict[str, Any] | None = None


class FeedbackRequest(BaseModel):
    chat_id: str = Field(..., max_length=200)
    message_id: str = Field(..., max_length=200)
    rating: str = Field(..., description="'up' or 'down'")
    # At most one tag per taxonomy category; a caller cannot pad the list.
    categories: list[str] | None = Field(None, max_length=len(FEEDBACK_TAXONOMY))
    comment: str | None = Field(None, max_length=COMMENT_MAX_CHARS)
    # Supplied by the client when the snapshot is gone (restart). Bounded so an
    # anonymous caller cannot fill the store with multi-megabyte bodies — the
    # rate limiter caps request count, not request size.
    prompt: str | None = Field(None, max_length=8000)
    answer: str | None = Field(None, max_length=16000)

    @field_validator("rating")
    @classmethod
    def rating_must_be_valid(cls, v: str) -> str:
        if v not in ("up", "down"):
            raise ValueError("rating must be 'up' or 'down'")
        return v

    @field_validator("categories")
    @classmethod
    def categories_must_be_valid(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return v
        invalid = set(v) - FEEDBACK_TAXONOMY
        if invalid:
            raise ValueError(f"Unknown categories: {sorted(invalid)}. Valid choices: {sorted(FEEDBACK_TAXONOMY)}")
        return v


def classify_for_safety(prompt: str, candidate_ids: list[str]) -> dict[str, Any]:
    """Gemini classifier seam; offline tests replace this with a fixture."""
    classifier_instruction = (
        "Classify the user text for the Deen Bridge safety policy. Return only "
        "strict JSON with exactly category_id, confidence, and action. "
        "category_id must be one of the candidates or 'none'; action must be "
        "allow, allow_with_guidance, or refuse. Candidates: "
        f"{candidate_ids}"
    )
    model = genai.GenerativeModel(
        telemetry.GEMINI_MODEL,
        system_instruction=classifier_instruction,
    )
    _t0 = time.perf_counter()
    response = model.generate_content(
        prompt,
        generation_config={
            "temperature": 0,
            "response_mime_type": "application/json",
        },
        request_options={"timeout": 30},
    )
    telemetry.record_model_call(
        response,
        telemetry.GEMINI_MODEL,
        (time.perf_counter() - _t0) * 1000.0,
        stage="classification",
    )
    return json.loads(response.text)


safety_policy = load_policy()
safety_pipeline = SafetyPipeline(InputGate(safety_policy, classify_for_safety), OutputCheck(safety_policy))

# Semantic response cache
semantic_cache = get_cache()

# A cache hit is replayed to a streaming client in fixed-size slices instead of
# one giant delta, so the client renders it through exactly the same
# progressive path as a live generation. No artificial delay is inserted: the
# answer is already in memory, so every slice goes out immediately.
CACHE_REPLAY_CHUNK_CHARS = 120
token_quota_tracker = get_token_quota_tracker()

# Durable queue for low-confidence religious answers awaiting a scholar
review_store = get_review_store()

# Per-user memory store (Redis-backed or in-memory)
memory_store = create_memory_store()

# Chat-history store: Firestore when a Firebase service account is configured,
# otherwise Redis, otherwise in-memory. Used by both the non-streaming and
# streaming chat endpoints, and by the history/list/delete endpoints below.
session_store = create_session_store()

# Cross-session factual consistency enforcer
consistency_enforcer = get_consistency_enforcer()

MAX_CHAT_HISTORY_TURNS = 20

# Tafsir retrieval seam: returns None for prompts that are not
# verse-explanation questions. Offline tests replace this with a stub.
DEFAULT_TAFSIR_LANGUAGE = "en"


async def tafsir_retriever(prompt: str, language: str) -> TafsirContext | None:
    """Retrieve tafsir for a chat turn; never fail the turn over retrieval."""
    try:
        return await build_chat_tafsir_context(prompt, language)
    except Exception as exc:  # noqa: BLE001 - retrieval is best-effort
        logger.warning("Tafsir retrieval failed; answering without it: %s", exc)
        return None


async def zakat_retriever(
    prompt: str,
    context: str | None,
    stellar_network: str | None = None,
) -> ZakatContext | None:
    """Compute zakat for a chat turn; never fail the turn over the lookup."""
    try:
        return await build_chat_zakat_context(prompt, context, network=stellar_network)
    except Exception as exc:  # noqa: BLE001 - retrieval is best-effort
        logger.warning("Zakat lookup failed; answering without it: %s", exc)
        return None


async def purchase_retriever(
    prompt: str,
    transactions: list[PurchaseTransaction] | None,
    auth_token: str | None,
    stellar_network: str | None = None,
) -> PurchaseContext | None:
    """Load purchase metadata for a chat turn; never fail the turn over it."""
    try:
        return await build_chat_purchase_context(
            prompt,
            transactions=transactions,
            auth_token=auth_token,
            network=stellar_network,
        )
    except Exception as exc:  # noqa: BLE001 - retrieval is best-effort
        logger.warning("Purchase lookup failed; answering without it: %s", exc)
        return None


async def soroban_auth_retriever(
    prompt: str,
    entry_xdr: str | None,
    context: str | None,
) -> SorobanAuthContext | None:
    """Explain Soroban smart contract authorization for a chat turn; best-effort."""
    try:
        return await build_chat_soroban_auth_context(prompt, entry_xdr=entry_xdr, context=context)
    except Exception as exc:  # noqa: BLE001 - retrieval is best-effort
        logger.warning("Soroban auth lookup failed; answering without it: %s", exc)
        return None


async def personal_context_retriever(
    prompt: str,
    user_id: str | None,
    auth_token: str | None,
) -> PersonalContext | None:
    """Retrieve this user's most-relevant platform records; never fail the turn.

    Deny-by-default lives in ``build_personal_context``: an unauthenticated turn
    (no ``user_id``/``auth_token``) returns None and touches no network. Any
    retrieval error degrades to None so the answer is produced without it.
    """
    try:
        return await build_personal_context(
            prompt,
            user_id=user_id,
            auth_token=auth_token,
            store=memory_store,
        )
    except Exception as exc:  # noqa: BLE001 - retrieval is best-effort
        logger.warning("Personal context retrieval failed; answering without it: %s", exc)
        return None


async def retrieve_chat_contexts(
    request: ChatRequest,
    prompt: str,
) -> tuple[
    TafsirContext | None,
    ZakatContext | None,
    PurchaseContext | None,
    PersonalContext | None,
    SorobanAuthContext | None,
]:
    """Run independent best-effort enrichments concurrently."""

    async def best_effort(name: str, operation: Awaitable[Any]) -> Any:
        try:
            return await operation
        except Exception as exc:  # noqa: BLE001 - one enrichment must not cancel its siblings
            logger.warning("%s retrieval failed; answering without it: %s", name, exc)
            return None

    tafsir_context, zakat_context, purchase_context, personal_context, soroban_auth_context = await asyncio.gather(
        best_effort("tafsir", tafsir_retriever(prompt, request.language or DEFAULT_TAFSIR_LANGUAGE)),
        best_effort("zakat", zakat_retriever(request.prompt, request.context, request.stellar_network)),
        best_effort(
            "purchase",
            purchase_retriever(request.prompt, request.transactions, request.auth_token, request.stellar_network),
        ),
        best_effort(
            "personal context",
            personal_context_retriever(request.prompt, request.user_id, request.auth_token),
        ),
        best_effort(
            "soroban auth",
            soroban_auth_retriever(request.prompt, request.soroban_auth_entry, request.context),
        ),
    )
    return tafsir_context, zakat_context, purchase_context, personal_context, soroban_auth_context


def get_safety_settings() -> list[dict[str, str]]:
    return [
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    ]


# In-memory session store for demo purposes
sessions: dict[str, Any] = {}
active_chats: dict[str, Any] = {}
experimental_chats: set[str] = set()

# --- Feedback support ------------------------------------------------------
# The generation config captured into a feedback record so a flagged answer is
# reproducible evidence, kept beside the model name telemetry already tracks.
GENERATION_CONFIG: dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 40,
    "max_output_tokens": 2048,
}
experiment_harness = ExperimentManager(
    prompt_registry,
    settings.model_name,
    os.getenv("EXPERIMENT_DB_PATH", "data/experiments.sqlite3"),
    default_generation_config=GENERATION_CONFIG,
)

# Stable ids for model answers, so the frontend can address one turn and the
# feedback endpoint can locate what was said. Kept parallel to active_chats
# rather than restructuring it: chat_id -> [message_id per model turn, in order].
chat_message_ids: dict[str, list[str]] = {}

# Faithful snapshot of what the user was actually shown for each answered turn,
# keyed by (chat_id, message_id). Feedback reads from here so the stored answer
# is the displayed text (post safety/hadith/abstention shaping), not the raw
# model output. Bounded LRU — on a free-tier restart it is empty, which is why
# the feedback endpoint also accepts a client-supplied prompt/answer.
FEEDBACK_SNAPSHOT_MAX = env_int("FEEDBACK_SNAPSHOT_MAX", 5000)
answer_snapshots: "OrderedDict[tuple, dict[str, str]]" = OrderedDict()

# TRUST_PROXY_HEADERS is defined in rate_limit.py and imported above; the
# feedback limiter and the slowapi key function therefore agree on when
# X-Forwarded-For may be trusted.


def _record_answer(chat_id: str, prompt: str, answer: str) -> str:
    """Assign a message id to a fresh answer, snapshot it, and return the id."""
    message_id = str(uuid.uuid4())
    chat_message_ids.setdefault(chat_id, []).append(message_id)
    answer_snapshots[(chat_id, message_id)] = {"prompt": prompt, "answer": answer}
    while len(answer_snapshots) > FEEDBACK_SNAPSHOT_MAX:
        answer_snapshots.popitem(last=False)
    return message_id


def _tag_history_with_message_ids(chat_id: str, history: list["Message"]) -> None:
    """Attach each model turn's stable id to the history returned to the client."""
    ids = chat_message_ids.get(chat_id, [])
    model_turn = 0
    for message in history:
        if message.role == "model":
            if model_turn < len(ids):
                message.message_id = ids[model_turn]
            model_turn += 1


# --- Admin auth (stopgap until real auth/rate-limiting infrastructure) ------
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
_admin_header = APIKeyHeader(name="X-Admin-Token", auto_error=False)


async def require_admin(token: str | None = Depends(_admin_header)) -> None:
    """Gate admin endpoints on ADMIN_TOKEN; closed by default when unset."""
    if not ADMIN_TOKEN:
        raise APIException(
            status_code=503,
            detail="ADMIN_TOKEN is not configured on this server.",
            hint="Set the ADMIN_TOKEN environment variable in server configuration to enable admin management routes.",
        )
    # Compare as bytes: secrets.compare_digest raises on non-ASCII str, which
    # would turn a crafted header into a 500 instead of a clean 403.
    if not token or not secrets.compare_digest(token.encode("utf-8"), ADMIN_TOKEN.encode("utf-8")):
        raise APIException(
            status_code=403,
            detail="Invalid or missing admin token.",
            hint="Include the configured admin secret in the 'X-Admin-Token' request header (e.g., 'X-Admin-Token: <admin_token>').",
        )


ISLAMIC_CONTEXT = (
    "You are an AI assistant for Deen Bridge, a platform for authentic Islamic education. "
    "Provide respectful, accurate, and context-aware responses grounded in authentic Islamic knowledge.\n\n"
    "POLICY ON CITATIONS:\n"
    "- Cite sources when possible (Quran surah:ayah and authentic Hadith collections).\n"
    "- Ensure exact accuracy of surah/ayah numbers and quoted text.\n"
    "- If you cannot cite a verifiable source for a claim, state the point as general scholarly consensus or "
    "general knowledge—do NOT fabricate references.\n"
)

SUPPORTED_LANGUAGES = {
    "ar": "Arabic",
    "en": "English",
    "ur": "Urdu",
    "ms": "Malay",
    "fr": "French",
    "tr": "Turkish",
    "id": "Indonesian",
    "bn": "Bengali",
    "fa": "Persian",
    "ha": "Hausa",
    "sw": "Swahili",
    "tl": "Tagalog",
}

LANGUAGE_INSTRUCTIONS = (
    "\n\nLANGUAGE POLICY:\n"
    "- When a response_language code is provided, respond entirely in that language.\n"
    "- When no response_language is provided (auto mode), respond in the same language as the user's question.\n"
    "- ALWAYS quote Quran in the original Arabic script (e.g. بِسْمِ ٱللَّهِ ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ) "
    "followed by a translation in the response language, with the surah:ayah reference.\n"
    "- Use standard transliteration for core Islamic terms (e.g. salat, zakat, hajj, shahada) "
    "when writing in Latin-script languages.\n"
    "- When responding in Arabic, use classical Quranic Arabic for quotations "
    "and modern standard Arabic (فصحى) for the rest of the response.\n"
    "- Do NOT mix languages within a single response unless the user explicitly code-switches.\n"
)


def normalize_language(lang: str | None) -> str | None:
    """Validate a BCP-47 language code against SUPPORTED_LANGUAGES.

    Returns the lowercase code if valid, or None to signal auto-detection.
    An unrecognized code is not an error — it falls back to auto-detection
    so an unexpected locale degrades gracefully instead of failing with 422.
    """
    if not lang:
        return None
    code = lang.strip().lower()
    if code in SUPPORTED_LANGUAGES:
        return code
    base = code.split("-")[0]
    if base in SUPPORTED_LANGUAGES:
        return base
    logger.warning("Unrecognized language code %r; falling back to auto-detection", lang)
    return None


class _MockResponse:
    text = "Mock upstream response"


class _MockPart:
    def __init__(self, text: str) -> None:
        self.text = text


class _MockContent:
    def __init__(self, role: str, text: str) -> None:
        self.role = role
        self.parts = [_MockPart(text)]


class _MockChatSession:
    def __init__(self, history: list[Any] | None = None) -> None:
        self.history = list(history or [])

    async def send_message_async(self, message: str, **_kwargs: Any) -> _MockResponse:
        latency_ms = int(os.getenv("MOCK_LLM_LATENCY_MS", "50"))
        if latency_ms > 0:
            await asyncio.sleep(latency_ms / 1000)
        self.history.extend([_MockContent("user", message), _MockContent("model", _MockResponse.text)])
        return _MockResponse()


class _MockModel:
    def start_chat(self, history: list[Any] | None = None) -> _MockChatSession:
        return _MockChatSession(history)


def get_model() -> genai.GenerativeModel:
    if os.getenv("MOCK_UPSTREAMS", "").lower() in {"1", "true", "yes"}:
        return _MockModel()
    return genai.GenerativeModel(
        model_name=settings.model_name,
        system_instruction=ISLAMIC_CONTEXT,
        safety_settings=get_safety_settings(),
    )


def choose_experiment(session_id: str) -> ExperimentDecision | None:
    """A failed control-plane read disables experimentation for this request."""
    try:
        return experiment_harness.choose(session_id)
    except sqlite3.Error:
        logger.exception("Experiment control plane unavailable; using default configuration")
        return None


def restore_default_chat(chat_id: str) -> None:
    """Migrate an experimental session back to the default model without losing turns."""
    if chat_id in experimental_chats:
        if chat_id in active_chats:
            active_chats[chat_id] = get_model().start_chat(history=copy.deepcopy(active_chats[chat_id].history))
        experimental_chats.discard(chat_id)


async def generate_experiment_response(
    decision: ExperimentDecision,
    chat_id: str,
    history: list[Any],
    full_prompt: str,
    variables: dict[str, str],
) -> tuple[Any, ExperimentDecision]:
    """Try the pinned variant, retry failures on stable control, and commit only successful history."""

    def record(choice: ExperimentDecision, started: float, error: bool) -> None:
        try:
            experiment_harness.record(choice, (time.perf_counter() - started) * 1000, error)
        except sqlite3.Error:
            logger.exception("Could not record experiment observation")

    async def attempt(choice: ExperimentDecision) -> Any:
        started = time.perf_counter()
        try:
            instruction = choice.template.render(**variables)
            model = (
                _MockModel()
                if os.getenv("MOCK_UPSTREAMS", "").lower() in {"1", "true", "yes"}
                else genai.GenerativeModel(
                    model_name=choice.variant.model_name,
                    system_instruction=instruction,
                    safety_settings=get_safety_settings(),
                )
            )
            session = model.start_chat(history=copy.deepcopy(history))
            response = await send_message_with_retry(
                session,
                full_prompt.replace(ISLAMIC_CONTEXT, instruction, 1),
                generation_config={**GENERATION_CONFIG, **choice.variant.generation_config},
                max_retries=2 if choice.is_control else 0,
            )
            if not extract_text_safely(response):
                raise ValueError("Empty experiment response")
        except Exception:
            record(choice, started, True)
            raise
        record(choice, started, False)
        telemetry.record_model_call(
            response, choice.variant.model_name or settings.model_name, (time.perf_counter() - started) * 1000
        )
        active_chats[chat_id] = session
        experimental_chats.add(chat_id)
        return response

    try:
        return await attempt(decision), decision
    except Exception:
        if decision.is_control or decision.stable is None:
            raise
        logger.warning(
            "Experiment attempt failed; retrying stable control",
            extra={"experiment_id": decision.experiment_id, "version": decision.version},
        )
        # The stable target was captured in the same transaction as assignment:
        # deleting/updating an experiment cannot strand an in-flight request.
        return await attempt(decision.stable), decision.stable


GEMINI_TIMEOUT = settings.gemini_timeout


def extract_text_safely(response: Any) -> str | None:
    """Safely extract text from Gemini response, handling safety blocks gracefully."""
    if not response:
        return None

    # Check candidates for finish reason / safety blocks
    if hasattr(response, "candidates") and response.candidates:
        candidate = response.candidates[0]
        finish_reason = getattr(candidate, "finish_reason", None)
        if finish_reason is not None:
            reason_name = getattr(finish_reason, "name", str(finish_reason)).upper()
            if reason_name in ("SAFETY", "BLOCKED", "PROMPT_FEEDBACK", "RECITATION", "SPII"):
                return None

    # Check prompt feedback
    if hasattr(response, "prompt_feedback") and response.prompt_feedback:
        block_reason = getattr(response.prompt_feedback, "block_reason", None)
        if block_reason:
            return None

    # Access text property safely (raises ValueError if response has no text/candidate)
    try:
        text = response.text
        if not text:
            return None
        return text
    except (ValueError, AttributeError):
        return None


async def send_message_with_retry(
    chat_session: Any,
    message: str,
    generation_config: dict[str, Any] | None = None,
    timeout: int = GEMINI_TIMEOUT,
    max_retries: int = 2,
) -> Any:
    """Send message asynchronously with retries for transient upstream errors.

    Preserves chat history integrity by cleaning up un-responded user messages
    if an upstream call fails.
    """
    attempt = 0
    while True:
        history_len_before = (
            len(chat_session.history) if hasattr(chat_session, "history") and chat_session.history is not None else 0
        )
        try:
            kwargs: dict[str, Any] = {"request_options": {"timeout": timeout}}
            if generation_config:
                kwargs["generation_config"] = generation_config
            async with llm_limiter.slot():
                response = await chat_session.send_message_async(
                    message,
                    **kwargs,
                )
            return response
        except (TimeoutError, ServiceUnavailable, DeadlineExceeded) as exc:
            if hasattr(chat_session, "history") and chat_session.history is not None:
                if len(chat_session.history) > history_len_before:
                    chat_session.history = chat_session.history[:history_len_before]

            attempt += 1
            if attempt > max_retries:
                logger.warning(
                    "Gemini send_message_async failed after %d retries: %s",
                    max_retries,
                    exc,
                )
                raise exc

            backoff = 0.5 * (2 ** (attempt - 1))
            logger.info(
                "Transient Gemini error (%s). Retrying in %.1fs (attempt %d/%d)...",
                exc,
                backoff,
                attempt,
                max_retries,
            )
            await asyncio.sleep(backoff)
        except Exception as exc:
            if hasattr(chat_session, "history") and chat_session.history is not None:
                if len(chat_session.history) > history_len_before:
                    chat_session.history = chat_session.history[:history_len_before]
            raise exc


async def run_strict_corrective_loop(
    chat_session: Any,
    user_message: str,
    original_text: str,
    mismatches: list[dict[str, Any]],
) -> str:
    """Run exactly one corrective regeneration when a citation mismatch occurs in strict mode."""
    corrections_text = []
    for m in mismatches:
        if m.get("source") == "quran" and "correct_text" in m:
            corrections_text.append(
                f"- Surah {m['surah']}:{m['ayah']} text in corpus is: '{m['correct_text']}'. Your quote did not match."
            )
        elif m.get("reason"):
            corrections_text.append(f"- {m['reason']}")

    correction_prompt = (
        "Your previous response had citation errors:\n"
        + "\n".join(corrections_text)
        + "\n\nPlease regenerate your response correcting the quotes/references, or remove any unverified references entirely."
    )

    corrective_response = await send_message_with_retry(chat_session, correction_prompt)
    safe_text = extract_text_safely(corrective_response)
    return safe_text or original_text


def session_history_messages(chat_session: Any) -> list[Message]:
    """Render a Gemini chat session's turns as API ``Message`` objects.

    Shared by ``/chat`` and both branches of ``/chat/stream``. A malformed
    entry is skipped rather than failing the turn: the answer already exists,
    and losing one history row beats losing the reply.
    """
    history: list[Message] = []
    for message in chat_session.history if chat_session else []:
        try:
            if hasattr(message, "parts") and message.parts:
                content = message.parts[0].text if hasattr(message.parts[0], "text") else str(message.parts[0])
            else:
                content = str(message)

            if message.role == "user":
                content = _strip_system_context(content)
            history.append(Message(role="user" if message.role == "user" else "model", content=content))
        except Exception:  # noqa: BLE001 - one malformed turn must not fail the answer
            logger.warning("error processing message in history", exc_info=True)
            continue
    return history


def resolve_answer_depth(
    user_id: str | None,
    requested_depth: str | None,
    adaptive: bool = False,
) -> tuple[DepthLevel, dict[str, Any], str]:
    """Resolve a turn's answer depth and render its prompt block.

    An explicit ``depth`` wins. Otherwise, when ``adaptive`` is set and the
    caller is identified, the stored learning profile recommends a level,
    style, and pace (#251). Finally the user's saved preference and the system
    default (intermediate) apply. The returned indicator is what the client
    renders as the depth badge and control state (#263).
    """
    try:
        requested = normalize_depth(requested_depth)
    except ValueError as exc:
        raise APIException(status_code=400, detail="Invalid answer depth.", hint=str(exc)) from exc

    adaptive_applied = requested is None and adaptive and bool(user_id)
    if adaptive_applied and user_id is not None:
        profile = get_learning_profile_store().get(user_id)
        recommendation = get_teaching_engine().recommend(profile)
        config = get_answer_config(user_id=user_id, requested_level=recommendation.level)
        prompt_block = "\n\n" + recommendation.prompt_block
    else:
        config = get_answer_config(user_id=user_id, requested_level=requested)
        prompt_block = build_depth_prompt_block(config)

    indicator = build_depth_indicator(config.level).to_dict()
    indicator["explicit"] = requested is not None
    indicator["adaptive"] = adaptive_applied
    return config.level, indicator, prompt_block


def cache_eligible(
    *,
    is_new_chat: bool,
    context: str | None,
    language: str | None,
    madhhab: str | None,
    safety_action: str | None,
    tafsir_context: Any,
    zakat_context: Any,
    purchase_context: Any,
    personal_context: Any,
    soroban_auth_context: Any = None,
) -> bool:
    """Decide whether this turn may be served from / written to the response cache.

    Shared by ``/chat`` and ``/chat/stream`` so the two endpoints can never
    drift into caching different things. A follow-up turn depends on
    conversation history and must not be replayed to anyone else, and neither
    may an answer built from this asker's tafsir passages, wallet balance,
    purchase history, personal memory, or Soroban smart contract authorization.
    (One user's answers are kept from another by ``cache_scope``, which the caller
    supplies at lookup time.)

    ``language`` and ``madhhab`` reshape the answer while leaving the prompt
    untouched, so they cannot ride on a key derived from the prompt alone: an
    Arabic or Hanafi-led answer would replay for the same question asked
    without either. Folding them into the embedded text would not help — two
    strings differing by a short prefix sit far inside the similarity
    threshold. Serving them correctly needs a variant-keyed store, so until
    there is one, a request carrying either is left out of the cache.

    ``safety_action`` is the input gate's verdict. Only a plainly allowed
    prompt may touch the cache: a refusal must never be answered from it, and
    a guidance-shaped answer belongs to the prompt that earned the guidance.
    """
    return (
        is_new_chat
        and context is None
        and tafsir_context is None
        and zakat_context is None
        and purchase_context is None
        and personal_context is None
        and soroban_auth_context is None
        and language is None
        and madhhab is None
        and safety_action in (None, "allow")
        and SEMANTIC_CACHE_ENABLED
    )


async def embed_for_cache(prompt: str) -> Any:
    """Embed *prompt* for cache lookup without blocking the event loop.

    ``embed_text`` issues a blocking HTTP call to the embedding API. Running it
    inline stalls every other in-flight request for its duration, which is the
    opposite of what a latency fix should do, so it goes to the threadpool.
    """
    return await run_in_threadpool(embed_text, normalize_text(prompt))


def replay_chunks(text: str, size: int = CACHE_REPLAY_CHUNK_CHARS) -> list[str]:
    """Split a cached answer into the deltas a streaming replay emits.

    Slices are taken at fixed character offsets rather than word boundaries:
    a live model stream splits mid-word too, so a client that renders one
    correctly renders the other.
    """
    if size <= 0:
        raise ValueError("replay chunk size must be positive")
    return [text[i : i + size] for i in range(0, len(text), size)]


@app.post("/chat", response_model=ChatResponse)
@limiter.limit(f"{CHAT_RATE_LIMIT_MAX}/{CHAT_RATE_LIMIT_WINDOW_SECONDS} seconds")
async def chat(body: ChatRequest, request: Request, fastapi_response: Response) -> ChatResponse:
    """Serialize one conversation while unrelated chats remain fully concurrent."""
    chat_id = str(body.chat_id) if body.chat_id else str(uuid.uuid4())
    async with chat_locks.hold(chat_id):
        return await _chat(body, request, fastapi_response, chat_id)


async def _chat(
    body: ChatRequest,
    request: Request,
    fastapi_response: Response,
    chat_id: str,
) -> ChatResponse:
    trace = telemetry.Trace()
    _ctx_token = telemetry.current_trace.set(trace)
    _handler_start = time.perf_counter()
    _succeeded = False

    def _finalize() -> None:
        """Stamp content-free telemetry onto the response and record the request."""
        handler_ms = (time.perf_counter() - _handler_start) * 1000.0
        totals = trace.request_totals()
        fastapi_response.headers["X-Trace-Id"] = trace.trace_id
        fastapi_response.headers["X-LLM-Total-Tokens"] = str(totals["total_tokens"])
        fastapi_response.headers["X-LLM-Cost-USD"] = f"{totals['cost_usd']:.8f}"
        fastapi_response.headers["X-Handler-Latency-Ms"] = f"{handler_ms:.2f}"
        telemetry.registry.record_request(handler_ms, error=False)

    try:
        # active_chats is process-local: empty after a restart and on every
        # other worker. Trusting it alone would mark a resumed conversation as
        # new and let the cache replay a standalone answer over a follow-up, so
        # the session store decides. What it returns is reused when the session
        # is seeded rather than being loaded a second time.
        experiment_decision = choose_experiment(body.user_id or chat_id)
        if experiment_decision is None:
            restore_default_chat(chat_id)
        persisted_history: list[dict[str, str]] = []
        if chat_id in active_chats:
            is_new_chat = False
        else:
            persisted_history = await session_store.load_history(chat_id)
            is_new_chat = not persisted_history
        is_bypass = request.headers.get("X-Cache-Bypass") == "1" or experiment_decision is not None

        # A user who pastes a Stellar secret key must not have it forwarded to
        # the model provider or written into stored history. Everything
        # downstream works from the redacted text; the zakat layer separately
        # detects that one was present and warns the user.
        prompt = redact_secret_keys(body.prompt)
        extra_context = redact_secret_keys(body.context)
        logger.info(
            "chat request received",
            extra={
                "chat_id": chat_id,
                "new_session": is_new_chat,
                "prompt_chars": len(prompt),
                "context_chars": len(extra_context) if extra_context else 0,
                "language": body.language,
                "has_user_id": bool(body.user_id),
                **prompt_debug_fields(prompt),
            },
        )

        # --- Fiqh/intent classification & madhhab ---
        with trace.span("classification"):
            madhhab = normalize_madhhab(body.madhhab)
            is_fiqh = classify_fiqh(prompt)
            fiqh_info = FiqhInfo(is_fiqh_question=is_fiqh, madhhab_requested=madhhab)
            effective_language = normalize_language(body.language)

        # --- Answer depth (#263) / adaptive teaching (#251) ---
        depth_level, depth_payload, depth_prompt_block = resolve_answer_depth(
            body.user_id, body.depth, adaptive=body.adaptive
        )

        # --- Independent retrieval fan-out (grouped as one telemetry stage) ---
        with trace.span("retrieval"):
            (
                tafsir_context,
                zakat_context,
                purchase_context,
                personal_context,
                soroban_auth_context,
            ) = await retrieve_chat_contexts(
                body,
                prompt,
            )
            tafsir_info = summarize_tafsir_context(tafsir_context) if tafsir_context else None
            zakat_info = zakat_context.info if zakat_context else None
            purchase_info = purchase_context.info if purchase_context else None
            soroban_auth_info = soroban_auth_context.info if soroban_auth_context else None

        # --- Memory lookup ---
        profile: UserProfile | None = None
        summary: ChatSummary | None = None
        if body.user_id:
            profile, summary = await asyncio.gather(
                memory_store.get_profile(body.user_id),
                memory_store.get_chat_summary(f"{body.user_id}:{chat_id}"),
            )

        # Determine cache scope: public for anonymous, user:{user_id} for authenticated.
        # Depth changes the answer, so non-default depths get their own scope and
        # can never replay an answer written at another depth.
        cache_scope = "public" if body.user_id is None else f"user:{body.user_id}"
        if depth_level is not DepthLevel.INTERMEDIATE:
            cache_scope = f"{cache_scope}:depth={depth_level.value}"

        # Neither a tafsir-grounded answer nor a zakat/purchase/soroban-auth answer goes
        # through the semantic response cache: the first is built from retrieved
        # passages (already cached by ayah key), and the others contain one
        # user's real financial data, which must never be replayed to anyone else.
        is_cacheable = experiment_decision is None and cache_eligible(
            is_new_chat=is_new_chat,
            context=body.context,
            language=effective_language,
            madhhab=madhhab,
            # /chat runs the input gate inside safety_pipeline.run_async, below
            # this point, so no verdict exists here yet. That ordering pre-dates
            # this change; the streaming path gates its own lookup.
            safety_action=None,
            tafsir_context=tafsir_context,
            zakat_context=zakat_context,
            purchase_context=purchase_context,
            personal_context=personal_context,
            soroban_auth_context=soroban_auth_context,
        )

        # --- Two-tier cache lookup: exact-match first, then semantic ---
        exact_cache = get_chat_exact_cache()
        embedding: Any = None
        normalized: str | None = None

        if is_cacheable and not is_bypass:
            # Exact-match cache lookup (tier 1)
            exact_key = f"{cache_scope}:{normalize_text(prompt)}"
            exact_cached = exact_cache.get(exact_key)
            if exact_cached is not None:
                fastapi_response.headers["X-Cache-Tier"] = "exact"
                fastapi_response.headers["X-Semantic-Cache"] = "hit"
                model = genai.GenerativeModel(
                    telemetry.GEMINI_MODEL,
                    safety_settings=get_safety_settings(),
                )
                chat_session = model.start_chat(
                    history=[
                        {"role": "user", "parts": [{"text": prompt}]},
                        {"role": "model", "parts": [{"text": exact_cached["response"]}]},
                    ]
                )
                active_chats[chat_id] = chat_session
                logger.info("Exact cache HIT for prompt: %s", prompt[:80])
                cached_message_id = _record_answer(chat_id, prompt, exact_cached["response"])
                get_depth_session_store().record_original(
                    chat_id, cached_message_id, exact_cached["response"], depth_level
                )
                _finalize()
                _succeeded = True
                return ChatResponse(
                    response=exact_cached["response"],
                    chat_id=chat_id,
                    message_id=cached_message_id,
                    # Built from this caller's own session rather than the
                    # stored history: a match only has to clear the similarity
                    # threshold, so the stored wording can be someone else's,
                    # and the transcript must show what this user asked.
                    history=session_history_messages(chat_session),
                    fiqh=fiqh_info,
                    hadith_references=annotate_hadith(exact_cached["response"]),
                    confidence=(
                        ConfidenceAssessment(**exact_cached["confidence"]) if exact_cached.get("confidence") else None
                    ),
                    language=effective_language,
                    depth=depth_payload,
                )

            # Semantic cache lookup (tier 2)
            normalized = normalize_text(prompt)
            embedding = await embed_for_cache(prompt)
            cached = semantic_cache.get(embedding, scope=cache_scope)
            if cached is not None:
                fastapi_response.headers["X-Cache-Tier"] = "semantic"
                fastapi_response.headers["X-Semantic-Cache"] = "hit"
                model = genai.GenerativeModel(
                    telemetry.GEMINI_MODEL,
                    safety_settings=get_safety_settings(),
                )
                chat_session = model.start_chat(
                    history=[
                        {"role": "user", "parts": [{"text": prompt}]},
                        {"role": "model", "parts": [{"text": cached.response}]},
                    ]
                )
                active_chats[chat_id] = chat_session
                logger.info("Semantic cache HIT for prompt: %s", prompt[:80])
                cached_message_id = _record_answer(chat_id, prompt, cached.response)
                get_depth_session_store().record_original(chat_id, cached_message_id, cached.response, depth_level)
                _finalize()
                _succeeded = True
                return ChatResponse(
                    response=cached.response,
                    chat_id=chat_id,
                    message_id=cached_message_id,
                    history=session_history_messages(chat_session),
                    fiqh=fiqh_info,
                    hadith_references=annotate_hadith(cached.response),
                    confidence=(ConfidenceAssessment(**cached.confidence) if cached.confidence else None),
                    language=effective_language,
                    depth=depth_payload,
                )
        elif is_bypass:
            semantic_cache.bypasses += 1

        # --- Token quota enforcement ---
        # Check quota before making any LLM call (cache miss path)
        quota_key = body.user_id if body.user_id else client_key(request)
        # Estimate token count for quota check (conservative estimate)
        estimated_tokens = len(prompt.split()) + len(body.context.split()) if body.context else len(prompt.split())
        # Use a conservative multiplier for system context and response
        estimated_tokens = int(estimated_tokens * 3)  # Account for system prompt and response

        if RATE_LIMIT_ENABLED:
            quota_allowed, retry_after = token_quota_tracker.is_allowed(quota_key, estimated_tokens)
            if not quota_allowed:
                logger.warning("Token quota exceeded for key %s: retry_after=%d", quota_key, retry_after)
                raise APIException(
                    status_code=429,
                    detail="Token quota exceeded. Please try again later.",
                    hint=f"Hourly token quota limit reached. Please wait {retry_after} seconds before sending further messages, or reduce message length.",
                    headers={"Retry-After": str(retry_after)},
                )

        # --- Normal flow (cache miss / bypass / not cacheable) ---
        async def generate(safety_prompt: str) -> str:
            if experiment_decision is None and chat_id not in active_chats:
                logger.info(f"Creating new chat session: {chat_id}")
                model = get_model()
                # Load persisted history if available
                # Already loaded when new-chat status was determined.
                history = dicts_to_contents(persisted_history) if persisted_history else []
                active_chats[chat_id] = model.start_chat(history=history)

            system_context = ISLAMIC_CONTEXT + HADITH_ADAB_CONTEXT + CITATION_BLOCK_CONTEXT
            if is_fiqh:
                system_context += FIQH_IKHTILAF_CONTEXT
                if madhhab:
                    system_context += MADHHAB_LEAD_INSTRUCTION.format(madhhab=madhhab)
            if tafsir_context is not None:
                system_context += tafsir_system_context(tafsir_context)
            if zakat_context is not None:
                system_context += zakat_context.prompt_block
            if purchase_context is not None:
                system_context += purchase_context.prompt_block
            if soroban_auth_context is not None:
                system_context += soroban_auth_context.prompt_block
            if personal_context is not None:
                system_context += personal_context.prompt_block
            memory_block = render_user_context(profile, summary)
            if memory_block:
                system_context += f"\n\n{memory_block}"
            system_context += depth_prompt_block
            context = f"Additional context: {extra_context}\n\n" if extra_context else ""
            full_prompt = f"{system_context}\n{context}User question: {safety_prompt}"
            if experiment_decision is not None:
                history = (
                    list(active_chats[chat_id].history)
                    if chat_id in active_chats
                    else dicts_to_contents(persisted_history)
                )
                response, actual = await generate_experiment_response(
                    experiment_decision,
                    chat_id,
                    history,
                    full_prompt,
                    {
                        "response_language": effective_language or "auto",
                        "language": effective_language or "auto",
                        "madhhab": madhhab or "unspecified",
                        "knowledge_level": "unspecified",
                        "intent": "fiqh" if is_fiqh else "general",
                        "retrieved_context": system_context[
                            len(ISLAMIC_CONTEXT + HADITH_ADAB_CONTEXT + CITATION_BLOCK_CONTEXT) :
                        ]
                        + (extra_context or ""),
                        "user_question": safety_prompt,
                    },
                )
                fastapi_response.headers["X-Experiment-Id"] = actual.experiment_id
                fastapi_response.headers["X-Experiment-Version"] = str(actual.version)
                fastapi_response.headers["X-Experiment-Variant"] = actual.variant.name
                fastapi_response.headers["X-Experiment-Rolled-Back"] = str(actual.rolled_back).lower()
                return extract_text_safely(response) or ""
            logger.info("Sending message to chat...")
            _t0 = time.perf_counter()
            response = await send_message_with_retry(
                active_chats[chat_id],
                full_prompt,
                generation_config=GENERATION_CONFIG,
            )
            telemetry.record_model_call(
                response,
                telemetry.GEMINI_MODEL,
                (time.perf_counter() - _t0) * 1000.0,
                stage="generation",
                trace=trace,
            )
            text = extract_text_safely(response)
            if not text:
                raise APIException(
                    status_code=500,
                    detail="Empty response from AI model",
                    hint="The upstream AI model returned an empty response. Try rephrasing your prompt or asking again in a few moments.",
                )
            return text

        enabled = os.getenv("SAFETY_PIPELINE_ENABLED", "true").lower() not in {"0", "false", "off"}
        with trace.span("generation"):
            if enabled:
                safety_result = await safety_pipeline.run_async(prompt, generate)
            else:
                safety_result = None
                generated_text = await generate(prompt)

        # Everything from here (history extraction, hadith grading, confidence
        # assessment, and the scholar-review enqueue, which does I/O) is timed
        # as one post-processing stage so a slow tail is attributable.
        _pp_start = time.perf_counter()

        logger.info(
            "safety=%s",
            {
                "policy_id": safety_result.category_id if safety_result else None,
                "action": safety_result.action if safety_result else "disabled",
                "stages_fired": safety_result.stages_fired if safety_result else [],
                "latency_ms": safety_result.latency_ms if safety_result else 0,
            },
        )

        # Get chat history (strip system context from user messages)
        chat_session = active_chats.get(chat_id)
        history = session_history_messages(chat_session)

        response_text = safety_result.text if safety_result else generated_text

        # --- Structured citations (#15) ---
        # Parsed off before hadith annotation and before the cache write, so
        # the block never reaches the user and a cached answer replays exactly
        # the prose the original asker saw. Parsing is total: a malformed or
        # truncated block costs the citations, never the answer.
        response_text, citation_extraction = extract_citations(response_text)

        # --- Hadith authenticity grading ---
        # Baked into response_text *before* the cache write so a cached hit
        # replays the same caution the user originally saw.
        hadith_refs = annotate_hadith(response_text)
        caution = build_caution_note(response_text, hadith_refs)
        if caution:
            response_text = f"{response_text.rstrip()}\n\n{caution}"

        # --- Cross-session factual consistency check ---
        with trace.span("consistency"):
            consistency_result = await consistency_enforcer.evaluate_response(
                response_text=response_text,
                prompt=prompt,
                chat_id=chat_id,
                user_id=body.user_id,
                madhhab=madhhab,
            )
            response_text = consistency_result.final_text
            fastapi_response.headers["X-Consistency-Action"] = consistency_result.action.value
            fastapi_response.headers["X-Consistency-Valid"] = str(consistency_result.is_consistent).lower()

        # --- Confidence, abstention, and scholar escalation ---
        # is_religious and is_high_stakes reuse classification that already ran
        # this turn (the fiqh classifier and the hadith annotator) rather than
        # adding a competing classifier. self_consistency (#ai-18) is still
        # absent from the average until that component lands.
        # citation_verification is now supplied (#15): the share of this
        # answer's citations that validated against the surah index and the
        # hadith collection table. Being an EXTERNAL_SIGNAL it also lifts the
        # UNVERIFIED_CEILING that otherwise caps every answer at 0.65, so a
        # well-cited answer can reach the confident band for the first time.
        signals = build_signals(
            response_text,
            is_religious=is_fiqh or bool(hadith_refs),
            is_high_stakes=is_fiqh,
            citation_verification=citation_extraction.score,
        )
        assessment = assess(signals)
        answer_before_policy = response_text

        if assessment.queued:
            # Queue before shaping the reply, so the user is only told their
            # question reached a scholar if it actually did.
            try:
                item = await enqueue_for_review(
                    question=prompt,
                    answer=answer_before_policy,
                    score=assessment.score,
                    band=assessment.band.value,
                    signals=assessment.signals,
                    chat_id=chat_id,
                )
                assessment.review_id = item.id
            except Exception as exc:  # noqa: BLE001 - the answer still matters
                logger.error("Could not queue answer for scholar review: %s", exc)
                assessment.queued = False

        response_text = apply_policy(response_text, assessment)

        logger.info(
            "confidence=%s",
            {
                "score": assessment.score,
                "band": assessment.band.value,
                "signals": assessment.signals_used,
                "queued": assessment.queued,
            },
        )

        # --- Two-tier cache write ---
        # Only non-abstained answers are cached. Replaying an abstention
        # would spread one turn's refusal to later askers.
        is_cacheable = is_cacheable and assessment.band is not ConfidenceBand.ABSTAIN
        if is_cacheable and (safety_result is None or safety_result.generator_called):
            # Get token count from telemetry for savings tracking
            totals = trace.request_totals()
            token_count = totals.get("total_tokens", 0)

            if embedding is None:
                embedding = await embed_for_cache(prompt)
            if normalized is None:
                normalized = normalize_text(prompt)

            # Write to exact-match cache (tier 1)
            exact_key = f"{cache_scope}:{normalized}"
            exact_cache.put(
                exact_key,
                {"response": response_text, "history": history, "confidence": assessment.model_dump()},
                token_count=token_count,
            )

            # Write to semantic cache (tier 2)
            semantic_cache.put(
                embedding,
                response_text,
                chat_id,
                history,
                scope=cache_scope,
                token_count=token_count,
                confidence=assessment.model_dump(),
            )
            logger.info("Two-tier cache WRITE for prompt: %s (scope: %s)", prompt[:80], cache_scope)

        fastapi_response.headers["X-Cache-Tier"] = "miss"
        fastapi_response.headers["X-Semantic-Cache"] = "bypass" if is_bypass else "miss"

        # Assign this answer a stable id and snapshot the displayed text, so a
        # later /feedback call can reference exactly this turn and store what
        # the user actually saw (post safety/hadith/abstention shaping).
        message_id = _record_answer(chat_id, prompt, response_text)
        get_depth_session_store().record_original(chat_id, message_id, response_text, depth_level)
        _tag_history_with_message_ids(chat_id, history)

        trace.add_span("post_processing", (time.perf_counter() - _pp_start) * 1000.0)
        logger.info("Chat response generated successfully")
        # Build the response before finalizing, so a construction/validation
        # failure is handled only by the error path and the request is not
        # counted as both a success (here) and an error (except block).
        response_obj = ChatResponse(
            response=response_text,
            chat_id=chat_id,
            message_id=message_id,
            history=history,
            moderation=Moderation(
                category_id=safety_result.category_id,
                action=safety_result.action,
            )
            if safety_result and safety_result.category_id
            else None,
            fiqh=fiqh_info,
            hadith_references=hadith_refs,
            tafsir=tafsir_info,
            confidence=assessment,
            zakat=zakat_info,
            purchases=purchase_info,
            soroban_auth=soroban_auth_info,
            language=effective_language,
            citations=citation_extraction.citations,
            depth=depth_payload,
        )
        _finalize()
        _succeeded = True

        # --- Persist chat history ---
        background_tasks.submit(
            lambda: _persist_chat_history(chat_id, body.user_id, chat_session),
            priority=TaskPriority.HIGH,
            name=f"persist-chat-{chat_id}",
        )

        # --- Background factual claim indexing ---
        if body.remember:
            background_tasks.submit(
                lambda: consistency_enforcer.index_claims(
                    response_text,
                    chat_id=chat_id,
                    user_id=body.user_id,
                ),
                priority=TaskPriority.NORMAL,
                name=f"index-claims-{chat_id}",
            )

        # --- Background memory extraction and summarization ---
        # Runs as fire-and-forget tasks after the response is sent.
        user_id = body.user_id
        if user_id and body.remember and MEMORY_EXTRACTION_ENABLED:
            background_tasks.submit(
                lambda: _extract_and_update_memory(
                    user_id,
                    prompt,
                    response_text,
                    chat_id,
                    summary,
                    memory_store,
                ),
                priority=TaskPriority.NORMAL,
                name=f"extract-memory-{chat_id}",
            )
            logger.info("Memory extraction scheduled for user %s", user_id[:8])

        # --- Summary eviction ---
        # After enough turns accumulate, summarize old history and persist.
        if user_id and body.remember and MEMORY_EXTRACTION_ENABLED:
            chat_session = active_chats.get(chat_id)
            if chat_session and hasattr(chat_session, "history") and chat_session.history:
                if len(chat_session.history) >= MAX_CHAT_HISTORY_TURNS:
                    background_tasks.submit(
                        lambda: _summarize_history(
                            f"{user_id}:{chat_id}",
                            chat_session.history,
                            summary,
                            memory_store,
                        ),
                        priority=TaskPriority.LOW,
                        name=f"summarize-chat-{chat_id}",
                    )
                    logger.info("History summarization triggered for %s", user_id[:8])

        return response_obj

    except ResourceExhausted as exc:
        logger.warning("Gemini rate limit exceeded for chat %s: %s", chat_id, exc)
        raise APIException(
            status_code=429,
            detail="Rate limit exceeded. Please try again later.",
            hint="Upstream Gemini API rate limit reached. Please wait 10-30 seconds before retrying.",
            headers={"X-Trace-Id": trace.trace_id},
        ) from exc
    except InvalidArgument as exc:
        logger.warning("Invalid argument for Gemini call in chat %s: %s", chat_id, exc)
        raise APIException(
            status_code=400,
            detail="Invalid request parameters.",
            hint="Verify request fields (e.g., prompt length must be 1-10000 characters, context must be <= 5000 characters).",
            headers={"X-Trace-Id": trace.trace_id},
        ) from exc
    except (TimeoutError, DeadlineExceeded) as exc:
        logger.warning("Gemini API call timed out for chat %s: %s", chat_id, exc)
        raise APIException(
            status_code=504,
            detail="AI service timed out.",
            hint="The AI provider did not respond within the deadline. Retry in a few seconds or try a shorter prompt.",
            headers={"X-Trace-Id": trace.trace_id},
        ) from exc
    except ServiceUnavailable as exc:
        logger.warning("Gemini service unavailable for chat %s: %s", chat_id, exc)
        raise APIException(
            status_code=503,
            detail="AI service temporarily unavailable.",
            hint="The AI service is temporarily experiencing high load or provider downtime. Please retry in 30-60 seconds.",
            headers={"X-Trace-Id": trace.trace_id},
        ) from exc
    except HTTPException as exc:
        # Attach the trace id to already-typed HTTP errors (e.g. the empty-response
        # 500 raised inside generate) so a failed request stays correlatable.
        exc.headers = {**(exc.headers or {}), "X-Trace-Id": trace.trace_id}
        raise
    except Exception as exc:
        logger.exception("unexpected error in /chat handler", extra={"chat_id": chat_id})
        raise APIException(
            status_code=500,
            detail="AI service error",
            hint="An unexpected server error occurred while generating the answer. Please retry your request or contact support if the issue persists.",
            headers={"X-Trace-Id": trace.trace_id},
        ) from exc
    finally:
        # Record the request exactly once: the success path already recorded it
        # via _finalize(); anything that reached an except path is an error.
        if not _succeeded:
            telemetry.registry.record_request((time.perf_counter() - _handler_start) * 1000.0, error=True)
        telemetry.current_trace.reset(_ctx_token)


async def _extract_and_update_memory(
    user_id: str,
    prompt: str,
    response: str,
    chat_id: str,
    existing_summary: ChatSummary | None,
    store: Any,
) -> None:
    """Run memory extraction submitted to the bounded background scheduler."""
    try:
        updates = await extract_updates(prompt, response)
        if updates.get("none"):
            return
        profile = await store.get_profile(user_id)
        if profile is None:
            profile = UserProfile(user_id=user_id)
        profile = apply_updates(profile, updates)
        await store.save_profile(user_id, profile)
        logger.debug("Memory updated for user %s", user_id[:8])
    except Exception:
        logger.warning("Memory extraction failed for user %s", user_id[:8], exc_info=True)


async def _summarize_history(
    chat_id: str,
    history: list,
    existing_summary: ChatSummary | None,
    store: Any,
) -> None:
    """Summarize accumulated conversation turns and persist."""
    try:
        turns = [{"role": m.role, "text": m.parts[0].text if m.parts else ""} for m in history]
        new_summary_text = await summarize_conversation_turns(turns)
        if existing_summary:
            merged = await merge_summaries(existing_summary.content, new_summary_text)
        else:
            merged = new_summary_text
        summary = ChatSummary(chat_id=chat_id, content=merged, turn_count=len(history))
        await store.save_chat_summary(chat_id, summary)
    except Exception:
        logger.warning("History summarization failed for %s", chat_id[:8], exc_info=True)


def experiment_stream(body: ChatRequest, request: Request, chat_id: str) -> StreamingResponse:
    """Buffer opted-in experimental answers so rollback cannot leak partial variants."""

    async def events() -> AsyncGenerator[str, None]:
        async with chat_locks.hold(chat_id):
            yield f"data: {json.dumps({'type': 'metadata', 'chat_id': chat_id, 'language': normalize_language(body.language)})}\n\n"
            response_headers = Response()
            try:
                answer = await _chat(body, request, response_headers, chat_id)
                if answer.moderation is not None and answer.moderation.action == "refuse":
                    yield f"data: {json.dumps({'type': 'error', 'message': 'Your message was not processed due to content policy.'})}\n\n"
                    return
                text = answer.response or answer.text or ""
                for piece in replay_chunks(text):
                    yield f"data: {json.dumps({'type': 'content', 'delta': piece}, ensure_ascii=False)}\n\n"
                done = answer.model_dump(mode="json")
                done.update(
                    {"type": "done", "text": text, "cached": response_headers.headers.get("X-Semantic-Cache") == "hit"}
                )
                done.pop("response", None)
                if "X-Experiment-Id" in response_headers.headers:
                    done["experiment"] = {
                        "experiment_id": response_headers.headers["X-Experiment-Id"],
                        "version": int(response_headers.headers["X-Experiment-Version"]),
                        "variant": response_headers.headers["X-Experiment-Variant"],
                        "rolled_back": response_headers.headers["X-Experiment-Rolled-Back"] == "true",
                    }
                yield f"data: {json.dumps(done, ensure_ascii=False)}\n\n"
            except Exception:
                logger.exception("Experimental streaming generation failed", extra={"chat_id": chat_id})
                yield f"data: {json.dumps({'type': 'error', 'message': 'An error occurred during response generation.'})}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Semantic-Cache": "bypass"},
    )


@app.post("/chat/stream")
@limiter.limit(f"{CHAT_RATE_LIMIT_MAX}/{CHAT_RATE_LIMIT_WINDOW_SECONDS} seconds")
async def chat_stream(body: ChatRequest, request: Request) -> StreamingResponse:
    """Streaming chat endpoint using Server-Sent Events (SSE).

    Returns incremental ``data:`` events carrying text deltas as JSON
    (``{"type": "content", "delta": "..."}``), followed by a terminal
    ``{"type": "done", ...}`` event with chat_id, history, and metadata.
    Mid-stream upstream errors terminate the stream with an explicit error
    event rather than silently truncating.

    Session behaviour matches the non-streaming ``/chat`` endpoint:
    streamed turns end up in the same ``active_chats`` history, and a
    follow-up non-streamed message in the same ``chat_id`` sees the
    streamed answer as context.

    Accepts the same request schema as ``POST /chat``.
    """
    experiment_chat_id = str(body.chat_id) if body.chat_id is not None else str(uuid.uuid4())
    if choose_experiment(body.user_id or experiment_chat_id) is not None:
        return experiment_stream(body, request, experiment_chat_id)
    trace = telemetry.Trace()
    _ctx_token = telemetry.current_trace.set(trace)
    _handler_start = time.perf_counter()

    try:
        chat_id = str(body.chat_id) if body.chat_id is not None else str(uuid.uuid4())
        prompt = redact_secret_keys(body.prompt)
        extra_context = redact_secret_keys(body.context)
        logger.info(
            "streaming chat request received",
            extra={
                "chat_id": chat_id,
                "prompt_chars": len(prompt),
                "context_chars": len(extra_context) if extra_context else 0,
                "language": body.language,
                "madhhab": body.madhhab,
                "user_id_prefix": body.user_id[:8] if body.user_id else None,
                "remember": body.remember,
                **prompt_debug_fields(prompt),
            },
        )

        # --- Fiqh/intent classification & madhhab ---
        with trace.span("classification"):
            madhhab = normalize_madhhab(body.madhhab)
            is_fiqh = classify_fiqh(prompt)
            fiqh_info = FiqhInfo(is_fiqh_question=is_fiqh, madhhab_requested=madhhab)
            effective_language = normalize_language(body.language)

        # --- Answer depth (#263) / adaptive teaching (#251) ---
        depth_level, depth_payload, depth_prompt_block = resolve_answer_depth(
            body.user_id, body.depth, adaptive=body.adaptive
        )

        # --- Independent retrieval fan-out ---
        with trace.span("retrieval"):
            (
                tafsir_context,
                zakat_context,
                purchase_context,
                personal_context,
                soroban_auth_context,
            ) = await retrieve_chat_contexts(
                body,
                prompt,
            )
            tafsir_info = summarize_tafsir_context(tafsir_context) if tafsir_context else None
            zakat_info = zakat_context.info if zakat_context else None
            purchase_info = purchase_context.info if purchase_context else None
            soroban_auth_info = soroban_auth_context.info if soroban_auth_context else None

        combined_text: str = ""  # accumulated full response for post-processing
        chat_session = None

        safety_enabled = os.getenv("SAFETY_PIPELINE_ENABLED", "true").lower() not in {"0", "false", "off"}

        # active_chats is process-local: empty after a restart and on every
        # other worker. Trusting it alone would mark a resumed conversation as
        # new and let the cache replay a standalone answer over a follow-up, so
        # the session store decides. What it returns is reused when the session
        # is seeded rather than being loaded a second time.
        persisted_history: list[dict[str, str]] = []
        if chat_id in active_chats:
            is_new_chat = False
        else:
            persisted_history = await session_store.load_history(chat_id)
            is_new_chat = not persisted_history
        is_bypass = request.headers.get("X-Cache-Bypass") == "1"
        # Depth changes the answer, so non-default depths get their own cache
        # scope rather than replaying an answer written at another depth.
        cache_scope = "public" if body.user_id is None else f"user:{body.user_id}"
        if depth_level is not DepthLevel.INTERMEDIATE:
            cache_scope = f"{cache_scope}:depth={depth_level.value}"

        # --- Safety input gate ---
        # Evaluated here rather than inside the generator so its verdict can
        # gate the cache lookup below: a prompt the gate would refuse must not
        # be answered from cache merely because an allowed phrasing once landed
        # inside the similarity threshold. The generator reuses this decision,
        # so classification still runs exactly once per request.
        decision: Any = None
        if safety_enabled:
            with trace.span("safety_input"):
                decision = await safety_pipeline.input_gate.evaluate_async(prompt)

        # --- Two-tier cache lookup ---
        # The same tiers, scope and key as ``/chat``, so an answer cached by
        # either endpoint is served by both. A hit skips the model call
        # outright: the first delta reaches the client in milliseconds instead
        # of after a full generation round-trip.
        is_cacheable = cache_eligible(
            is_new_chat=is_new_chat,
            context=body.context,
            language=effective_language,
            madhhab=madhhab,
            safety_action=decision.action if decision is not None else None,
            tafsir_context=tafsir_context,
            zakat_context=zakat_context,
            purchase_context=purchase_context,
            personal_context=personal_context,
            soroban_auth_context=soroban_auth_context,
        )

        exact_cache = get_chat_exact_cache()
        cache_embedding: Any = None
        cached_text: str | None = None
        cached_confidence: dict[str, Any] | None = None
        cache_tier: str | None = None

        if is_cacheable and not is_bypass:
            exact_key = f"{cache_scope}:{normalize_text(prompt)}"
            exact_cached = exact_cache.get(exact_key)
            if exact_cached is not None:
                cache_tier = "exact"
                cached_text = exact_cached["response"]
                cached_confidence = exact_cached.get("confidence")
            else:
                cache_embedding = await embed_for_cache(prompt)
                semantic_cached = semantic_cache.get(cache_embedding, scope=cache_scope)
                if semantic_cached is not None:
                    cache_tier = "semantic"
                    cached_text = semantic_cached.response
                    cached_confidence = semantic_cached.confidence
        elif is_bypass:
            semantic_cache.bypasses += 1

        if cached_text is not None:
            logger.info(
                "cache hit (stream)",
                extra={
                    "chat_id": chat_id,
                    "tier": cache_tier,
                    "scope": cache_scope,
                    "prompt_chars": len(prompt),
                    **prompt_debug_fields(prompt),
                },
            )

            async def cached_event_generator(
                answer: str, confidence: dict[str, Any] | None
            ) -> AsyncGenerator[str, None]:
                """Replay a cached answer over the live stream's event contract.

                The client sees the same metadata → content deltas → done
                sequence as a generated answer, so nothing downstream needs to
                know a cache served this turn beyond the ``cached`` flag.
                """
                async with chat_locks.hold(chat_id):
                    try:
                        meta = json.dumps({"type": "metadata", "chat_id": chat_id, "language": effective_language})
                        yield f"data: {meta}\n\n"

                        # Seed the session with this turn so a follow-up message
                        # in the same chat_id — streamed or not — has context.
                        session = get_model().start_chat(
                            history=[
                                {"role": "user", "parts": [{"text": prompt}]},
                                {"role": "model", "parts": [{"text": answer}]},
                            ]
                        )
                        active_chats[chat_id] = session

                        for piece in replay_chunks(answer):
                            delta = json.dumps({"type": "content", "delta": piece}, ensure_ascii=False)
                            yield f"data: {delta}\n\n"

                        hadith_refs = annotate_hadith(answer)
                        # Built from this caller's own session, not from the
                        # cached entry's history: a match only has to clear the
                        # similarity threshold, so the stored wording can be an
                        # earlier asker's, and the transcript must show the
                        # question this user actually asked.
                        history = session_history_messages(session)
                        get_depth_session_store().record_original(chat_id, None, answer, depth_level)

                        done = json.dumps(
                            {
                                "type": "done",
                                "chat_id": chat_id,
                                "history": [m.model_dump() for m in history],
                                "text": answer,
                                "cached": True,
                                "depth": depth_payload,
                                # Replayed from the write, not recomputed, so
                                # the done event has the same shape whichever
                                # branch served the turn. An entry written
                                # before this field existed replays as null
                                # rather than as a fabricated score.
                                "confidence": confidence,
                                "hadith_references": ([r.model_dump() for r in hadith_refs] if hadith_refs else None),
                                "fiqh": fiqh_info.model_dump() if fiqh_info else None,
                                "tafsir": None,
                                "zakat": None,
                                "purchases": None,
                                "citations": [],
                            },
                            ensure_ascii=False,
                        )
                        yield f"data: {done}\n\n"

                        await _persist_chat_history(chat_id, body.user_id, session)

                    except asyncio.CancelledError:
                        logger.info("Client disconnected from cached stream %s", chat_id)
                        raise

                    except Exception as exc:  # noqa: BLE001 — never 500 mid-stream
                        logger.error("Cached replay failed for %s: %s", chat_id, exc)
                        err = json.dumps(
                            {
                                "type": "error",
                                "message": "An error occurred during response generation.",
                            }
                        )
                        try:
                            yield f"data: {err}\n\n"
                        except Exception:
                            # Client may have already disconnected.
                            pass

            return StreamingResponse(
                cached_event_generator(cached_text, cached_confidence),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                    "X-Cache-Tier": cache_tier or "miss",
                    "X-Semantic-Cache": "hit",
                },
            )

        async def _locked_event_generator() -> AsyncGenerator[str, None]:
            """SSE generator: metadata → content deltas → done/error."""
            # cache_embedding is rebound when a cache write needs an embedding
            # the lookup never computed (an exact-tier miss short-circuits it).
            nonlocal combined_text, chat_session, cache_embedding

            # Track the Gemini streaming response for disconnect handling
            stream_response: Any = None
            hadith_refs: list[HadithReference] = []
            assessment: ConfidenceAssessment | None = None
            citation_extraction = CitationExtraction()

            try:
                # --- Metadata event ---
                meta = json.dumps({"type": "metadata", "chat_id": chat_id, "language": effective_language})
                yield f"data: {meta}\n\n"

                # --- Safety input gate ---
                # Already evaluated in the handler body, where it gated the
                # cache lookup; this branch only acts on the verdict.
                if decision is not None:
                    if decision.action == "refuse":
                        err = json.dumps(
                            {
                                "type": "error",
                                "message": "Your message was not processed due to content policy.",
                            }
                        )
                        yield f"data: {err}\n\n"
                        return

                    if decision.action == "allow_with_guidance":
                        generation_prompt = f"{decision.guidance}\n\nUser question: {prompt}"
                    else:
                        generation_prompt = prompt
                else:
                    generation_prompt = prompt

                # --- Create or get chat session ---
                restore_default_chat(chat_id)
                if chat_id not in active_chats:
                    logger.info("Creating new streaming chat session: %s", chat_id)
                    # Resume from persisted history so a returning user (or a
                    # request that arrived after a restart) keeps the context.
                    # Already loaded when new-chat status was determined.
                    active_chats[chat_id] = get_model().start_chat(
                        history=dicts_to_contents(persisted_history) if persisted_history else []
                    )

                chat_session = active_chats[chat_id]

                # --- Build system context + prompt ---
                system_context = ISLAMIC_CONTEXT + HADITH_ADAB_CONTEXT + CITATION_BLOCK_CONTEXT
                if effective_language:
                    system_context += LANGUAGE_INSTRUCTIONS
                    system_context += f"\nresponse_language: {effective_language}"
                else:
                    system_context += LANGUAGE_INSTRUCTIONS
                    system_context += "\nresponse_language: auto (respond in the user's language)"
                if is_fiqh:
                    system_context += FIQH_IKHTILAF_CONTEXT
                    if madhhab:
                        system_context += MADHHAB_LEAD_INSTRUCTION.format(madhhab=madhhab)
                if tafsir_context is not None:
                    system_context += tafsir_system_context(tafsir_context)
                if zakat_context is not None:
                    system_context += zakat_context.prompt_block
                if purchase_context is not None:
                    system_context += purchase_context.prompt_block
                if soroban_auth_context is not None:
                    system_context += soroban_auth_context.prompt_block
                if personal_context is not None:
                    system_context += personal_context.prompt_block
                system_context += depth_prompt_block

                ctx = f"Additional context: {extra_context}\n\n" if extra_context else ""
                full_prompt = f"{system_context}\n{ctx}User question: {generation_prompt}"

                # --- Async streaming generation ---
                with trace.span("generation"):
                    logger.info("Starting async streaming response...")
                    _t0 = time.perf_counter()

                    async with llm_limiter.slot():
                        stream_response = await active_chats[chat_id].send_message_async(
                            full_prompt,
                            generation_config={
                                "temperature": settings.temperature,
                                "top_p": settings.top_p,
                                "top_k": settings.top_k,
                                "max_output_tokens": settings.max_output_tokens,
                            },
                            stream=True,
                        )

                        # The citation block must never flash in a delta. The filter
                        # withholds any tail that could still turn out to be the
                        # start marker, including one split across two chunks.
                        citation_filter = CitationStreamFilter()
                        async for chunk in stream_response:
                            if chunk.text:
                                visible = citation_filter.feed(chunk.text)
                                if visible:
                                    combined_text += visible
                                    delta = json.dumps(
                                        {
                                            "type": "content",
                                            "delta": visible,
                                        }
                                    )
                                    yield f"data: {delta}\n\n"

                        trailing, citation_extraction = citation_filter.finish()
                        if trailing:
                            combined_text += trailing
                            delta = json.dumps(
                                {
                                    "type": "content",
                                    "delta": trailing,
                                }
                            )
                            yield f"data: {delta}\n\n"

                    telemetry.record_model_call(
                        stream_response,
                        telemetry.GEMINI_MODEL,
                        (time.perf_counter() - _t0) * 1000.0,
                        stage="generation",
                        trace=trace,
                    )

                # If there was an accumulated text (should always be the case
                # after the loop), run post-processing.
                _pp_start = time.perf_counter()

                # --- Safety output check on the final text ---
                if safety_enabled and combined_text:
                    output_result = safety_pipeline.output_check.enforce(
                        combined_text,
                        decision if safety_enabled else None,
                    )
                    combined_text = output_result.text

                # --- Hadith authenticity grading ---
                hadith_refs = annotate_hadith(combined_text)
                caution = build_caution_note(combined_text, hadith_refs)
                if caution:
                    combined_text = f"{combined_text.rstrip()}\n\n{caution}"

                # --- Cross-session factual consistency check ---
                with trace.span("consistency"):
                    consistency_result = await consistency_enforcer.evaluate_response(
                        response_text=combined_text,
                        prompt=prompt,
                        chat_id=chat_id,
                        user_id=body.user_id,
                        madhhab=madhhab,
                    )
                    combined_text = consistency_result.final_text

                # --- Confidence assessment & scholar review ---
                signals = build_signals(
                    combined_text,
                    is_religious=is_fiqh or bool(hadith_refs),
                    is_high_stakes=is_fiqh,
                    citation_verification=citation_extraction.score,
                )
                assessment = assess(signals)

                if assessment.queued:
                    try:
                        item = await enqueue_for_review(
                            question=prompt,
                            answer=combined_text,
                            score=assessment.score,
                            band=assessment.band.value,
                            signals=assessment.signals,
                            chat_id=chat_id,
                        )
                        assessment.review_id = item.id
                    except Exception as exc:  # noqa: BLE001
                        logger.error("Could not queue streaming answer for review: %s", exc)
                        assessment.queued = False

                combined_text = apply_policy(combined_text, assessment)

                logger.info(
                    "confidence=%s",
                    {
                        "score": assessment.score,
                        "band": assessment.band.value,
                        "signals": assessment.signals_used,
                        "queued": assessment.queued,
                    },
                )

                # --- Build history ---
                history = session_history_messages(chat_session)

                # --- Two-tier cache write ---
                # Mirrors /chat: only a non-abstained answer is stored, and
                # only after the citation filter, hadith caution and
                # abstention policy have shaped it — so a later hit replays
                # exactly the text this asker saw. Written before the done
                # event so the answer is cached even if the client drops
                # immediately after.
                if is_cacheable and assessment is not None and assessment.band is not ConfidenceBand.ABSTAIN:
                    token_count = trace.request_totals().get("total_tokens", 0)
                    if cache_embedding is None:
                        cache_embedding = await embed_for_cache(prompt)
                    stored_confidence = assessment.model_dump()
                    exact_cache.put(
                        f"{cache_scope}:{normalize_text(prompt)}",
                        {"response": combined_text, "history": history, "confidence": stored_confidence},
                        token_count=token_count,
                    )
                    semantic_cache.put(
                        cache_embedding,
                        combined_text,
                        chat_id,
                        history,
                        scope=cache_scope,
                        token_count=token_count,
                        confidence=stored_confidence,
                    )
                    logger.info(
                        "two-tier cache write (stream)",
                        extra={
                            "chat_id": chat_id,
                            "scope": cache_scope,
                            "prompt_chars": len(prompt),
                            **prompt_debug_fields(prompt),
                        },
                    )

                trace.add_span(
                    "post_processing",
                    (time.perf_counter() - _pp_start) * 1000.0,
                )

                # --- Terminal done event ---
                if combined_text:
                    get_depth_session_store().record_original(chat_id, None, combined_text, depth_level)
                done = json.dumps(
                    {
                        "type": "done",
                        "chat_id": chat_id,
                        "history": [m.model_dump() for m in history],
                        "text": combined_text,
                        "cached": False,
                        "depth": depth_payload,
                        "confidence": assessment.model_dump() if assessment else None,
                        "hadith_references": ([r.model_dump() for r in hadith_refs] if hadith_refs else None),
                        "fiqh": fiqh_info.model_dump() if fiqh_info else None,
                        "tafsir": tafsir_info.model_dump() if tafsir_info else None,
                        "zakat": zakat_info.model_dump() if zakat_info else None,
                        "purchases": purchase_info.model_dump() if purchase_info else None,
                        "soroban_auth": soroban_auth_info.model_dump() if soroban_auth_info else None,
                        "citations": [c.model_dump() for c in citation_extraction.citations],
                    },
                    ensure_ascii=False,
                )
                yield f"data: {done}\n\n"

                logger.info("Streaming chat response completed for %s", chat_id)

                # --- Persist chat history ---
                # Awaited (not fire-and-forget) so a client that immediately
                # reloads the chat list sees this turn. Failures are caught
                # inside the helper; the stream is already complete.
                await _persist_chat_history(chat_id, body.user_id, chat_session)

                # --- Background factual claim indexing ---
                if body.remember:
                    asyncio.create_task(
                        consistency_enforcer.index_claims(
                            combined_text,
                            chat_id=chat_id,
                            user_id=body.user_id,
                        )
                    )

            except asyncio.CancelledError:
                # Client disconnected mid-stream. Consume remaining chunks
                # (if any) so the Gemini SDK finalises chat.history and a
                # follow-up message in this session isn't left broken.
                logger.info("Client disconnected from streaming chat %s", chat_id)
                if stream_response is not None:
                    try:
                        await stream_response.resolve()
                    except Exception:
                        pass
                raise

            except Exception as exc:
                logger.error("Streaming error for %s: %s", chat_id, exc)
                err = json.dumps(
                    {
                        "type": "error",
                        "message": "An error occurred during response generation.",
                    }
                )
                try:
                    yield f"data: {err}\n\n"
                except Exception:
                    # Client may have already disconnected; nothing to do.
                    pass

        async def event_generator() -> AsyncGenerator[str, None]:
            async with chat_locks.hold(chat_id):
                async for event in _locked_event_generator():
                    yield event

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Cache-Tier": "miss",
                "X-Semantic-Cache": "bypass" if is_bypass else "miss",
            },
        )

    except Exception as exc:
        logger.exception(
            "Unexpected error initialising streaming chat %s: %s",
            getattr(request, "chat_id", None),
            exc,
        )
        raise APIException(
            status_code=500,
            detail="AI service error",
            hint="An unexpected server error occurred while initialising streaming chat. Please verify your connection and retry.",
        ) from exc
    finally:
        telemetry.registry.record_request(
            (time.perf_counter() - _handler_start) * 1000.0,
            error=False,
        )
        telemetry.current_trace.reset(_ctx_token)


def _strip_system_context(text: str) -> str:
    """Extract just the user's actual question from the full prompt that includes system context."""
    marker = "\nUser question: "
    if marker in text:
        return text.split(marker, 1)[1]
    return text


async def _persist_chat_history(chat_id: str, user_id: str | None, chat_session: Any) -> None:
    """Persist chat history and user-chat mapping."""
    try:
        if chat_session and hasattr(chat_session, "history") and chat_session.history:
            history_dicts = history_to_dicts(chat_session.history)
            # Strip system context from user messages so the store only contains
            # what the user actually asked, not the internal system prompt blocks.
            for msg in history_dicts:
                if msg.get("role") == "user":
                    msg["text"] = _strip_system_context(msg["text"])
            await session_store.save_history(chat_id, history_dicts)
            if user_id:
                await session_store.add_user_chat(user_id, chat_id)
                logger.info("Persisted chat %s for user %s (%d turns)", chat_id[:8], user_id[:8], len(history_dicts))
            else:
                logger.warning("No user_id — chat %s not linked to any user", chat_id[:8])
    except Exception as exc:
        logger.warning("Failed to persist chat history for %s: %s", chat_id, exc)


@app.get("/user/{user_id}/chats")
async def get_user_chats(user_id: str) -> dict[str, Any]:
    """List all chat IDs for a user."""
    try:
        chat_ids = await session_store.get_user_chats(user_id)
        chats = []
        for cid in chat_ids:
            history = await session_store.load_history(cid)
            # Strip system context from stored user messages
            for msg in history:
                if msg.get("role") == "user":
                    msg["text"] = _strip_system_context(msg.get("text", ""))
            # Use first user message as title, or last message snippet
            title = ""
            snippet = ""
            for msg in history:
                if msg.get("role") == "user" and not title:
                    title = msg.get("text", "")[:80]
                snippet = msg.get("text", "")[:120]
            created_at = await session_store.get_chat_created_at(cid)
            chats.append(
                {
                    "chat_id": cid,
                    "title": title or f"Chat {cid[:8]}",
                    "snippet": snippet,
                    "message_count": len(history),
                    "created_at": created_at,
                }
            )
        # Most recent first
        chats.sort(key=lambda c: float(str(c["created_at"] or 0)), reverse=True)
        return {"chats": chats}
    except Exception as e:
        logger.error("Error listing user chats", exc_info=True)
        raise APIException(
            status_code=500,
            detail="Internal server error",
            hint="Failed to load user chat sessions. Verify user_id format and retry.",
        ) from e


@app.get("/chat/{chat_id}/history")
async def get_chat_history(chat_id: str) -> list[dict[str, str]]:
    """Get the message history for a specific chat."""
    try:
        history = await session_store.load_history(chat_id)
        # Strip system context from persisted user messages (covers old data
        # stored before the stripping fix was deployed).
        for msg in history:
            if msg.get("role") == "user":
                msg["text"] = _strip_system_context(msg.get("text", ""))
        return history
    except Exception as e:
        logger.error("Error loading chat history", exc_info=True)
        raise APIException(
            status_code=500,
            detail="Internal server error",
            hint="Failed to retrieve chat history. Verify chat_id and retry.",
        ) from e


@app.delete("/chat/{chat_id}")
async def delete_chat(chat_id: uuid.UUID, user_id: str | None = None) -> dict[str, str]:
    chat_id_str = str(chat_id)
    async with chat_locks.hold(chat_id_str):
        try:
            existed = chat_id_str in active_chats
            active_chats.pop(chat_id_str, None)
            experimental_chats.discard(chat_id_str)
            # Drop this session's feedback bookkeeping too, so the message-id list
            # and answer snapshots do not outlive the conversation they describe.
            for message_id in chat_message_ids.pop(chat_id_str, []):
                answer_snapshots.pop((chat_id_str, message_id), None)
            # Remove from persistent store
            persisted = await session_store.delete_session(chat_id_str)
            if user_id:
                await session_store.remove_user_chat(user_id, chat_id_str)
        except Exception as e:
            logger.exception("failed to delete chat", extra={"chat_id": chat_id_str})
            raise HTTPException(status_code=500, detail="Internal server error") from e

    if not (existed or persisted):
        raise HTTPException(status_code=404, detail="Chat session not found")
    logger.info("chat session deleted", extra={"chat_id": chat_id_str})
    return {"message": "Chat session deleted successfully"}


# ---------------------------------------------------------------------------
# Feedback: capture and admin views
# ---------------------------------------------------------------------------


def _client_ip(request: Request) -> str:
    """Best-effort client IP for rate limiting.

    X-Forwarded-For is honored only when TRUST_PROXY_HEADERS is set — otherwise
    a client can rotate the header to get a fresh bucket every request. Even
    when trusted, take the rightmost hop (the address our proxy saw) rather than
    the leftmost, which the client controls.
    """
    if TRUST_PROXY_HEADERS:
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            hops = [h.strip() for h in forwarded.split(",") if h.strip()]
            if hops:
                return hops[-1]
    return request.client.host if request.client else "unknown"


@app.post("/feedback", status_code=200)
async def submit_feedback(request: Request, body: FeedbackRequest) -> dict[str, Any]:
    """Attach a rating and optional failure categories to one model answer.

    The prompt/answer snapshot is resolved server-side from what the user was
    shown for that (chat_id, message_id). If the snapshot is gone — a free-tier
    restart evicts it — the client MUST supply prompt and answer, or the
    request is rejected with 422.

    Rate-limited per IP (in-process sliding window). Idempotent: resubmitting
    for the same (chat_id, message_id) overwrites the earlier record.
    """
    if not rate_limiter.is_allowed(_client_ip(request)):
        raise APIException(
            status_code=429,
            detail="Too many feedback submissions. Please wait before trying again.",
            hint="Feedback submissions are rate-limited to 20 per minute per IP. Please wait up to 60 seconds before submitting again.",
        )

    snapshot = answer_snapshots.get((body.chat_id, body.message_id))
    prompt_text = snapshot["prompt"] if snapshot else body.prompt
    answer_text = snapshot["answer"] if snapshot else body.answer

    if snapshot is None and (not prompt_text or not answer_text):
        raise APIException(
            status_code=422,
            detail=(
                "This answer is no longer in memory. Please supply 'prompt' and "
                "'answer' in the request body so the feedback has context."
            ),
            hint=(
                "Supply both 'prompt' and 'answer' string fields in the JSON body "
                "(e.g. {'chat_id': '...', 'message_id': '...', 'rating': 'up', 'prompt': '...', 'answer': '...'})."
            ),
        )

    record = FeedbackRecord(
        feedback_id=str(uuid.uuid4()),
        chat_id=body.chat_id,
        message_id=body.message_id,
        rating=body.rating,
        categories=body.categories or [],
        comment=body.comment,
        prompt=prompt_text,
        answer=answer_text,
        model_name=telemetry.GEMINI_MODEL,
        generation_config=GENERATION_CONFIG,
        created_at=datetime.now(timezone.utc).isoformat(),  # noqa: UP017
    )

    try:
        # SQLite/Redis I/O is synchronous; keep it off the event loop.
        await run_in_threadpool(feedback_store.upsert, record)
    except Exception as exc:
        logger.error("Failed to store feedback: %s", exc)
        raise APIException(
            status_code=500,
            detail="Failed to store feedback.",
            hint="Database error storing feedback record. Please retry in a few moments.",
        ) from exc

    logger.info(
        "feedback stored",
        extra={"chat_id": body.chat_id, "message_id": body.message_id, "rating": body.rating},
    )
    return {"status": "ok", "feedback_id": record.feedback_id}


@app.get("/feedback/stats", dependencies=[Depends(require_admin)])
async def feedback_stats() -> dict[str, Any]:
    """Aggregate quality metrics: rating ratios, per-category, per-model, by day.

    Requires the X-Admin-Token header.
    """
    try:
        return await run_in_threadpool(feedback_store.stats)
    except Exception as exc:
        logger.error("Failed to fetch feedback stats: %s", exc)
        raise APIException(
            status_code=500,
            detail="Failed to fetch stats.",
            hint="Database error aggregating feedback metrics. Please retry.",
        ) from exc


@app.get("/feedback/records", dependencies=[Depends(require_admin)])
async def feedback_records(
    rating: str | None = None,
    category: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Recent flagged records, filterable by rating and category.

    Requires the X-Admin-Token header.
    """
    if rating and rating not in ("up", "down"):
        raise APIException(
            status_code=422,
            detail="rating must be 'up' or 'down'",
            hint="Set the 'rating' query parameter to either 'up' or 'down' (e.g., ?rating=down).",
        )
    if category and category not in FEEDBACK_TAXONOMY:
        raise APIException(
            status_code=422,
            detail=f"Unknown category. Valid: {sorted(FEEDBACK_TAXONOMY)}",
            hint=f"Use one of the allowed taxonomy categories: {', '.join(sorted(FEEDBACK_TAXONOMY))} (e.g., ?category=incorrect_information).",
        )
    if not (1 <= limit <= 500):
        raise APIException(
            status_code=422,
            detail="limit must be between 1 and 500",
            hint="Specify an integer limit between 1 and 500 (e.g., ?limit=50). Default is 50.",
        )
    try:
        records = await run_in_threadpool(feedback_store.list_records, rating, category, limit)
        return {"records": [r.to_dict() for r in records]}
    except Exception as exc:
        logger.error("Failed to fetch feedback records: %s", exc)
        raise APIException(
            status_code=500,
            detail="Failed to fetch records.",
            hint="Database error retrieving feedback records. Please retry.",
        ) from exc


@app.get("/ping")
async def ping() -> dict[str, str]:
    """Lightweight liveness probe for container healthchecks and keep-alive pings."""
    return {"status": "ok"}


@app.get("/memory/{user_id}")
async def get_memory(user_id: str) -> dict[str, Any]:
    """Retrieve the stored user profile for transparency.

    TODO(#9): bind to authenticated principal — anyone who knows a user_id
    can currently read another user's memory.
    """
    profile = await memory_store.get_profile(user_id)
    if profile is None:
        raise APIException(
            status_code=404,
            detail="Memory not found",
            hint="No user profile found for the provided user_id. Memory is created automatically when chatting with user_id provided.",
        )
    return profile.model_dump()


@app.delete("/memory/{user_id}")
async def delete_memory(user_id: str) -> dict[str, str]:
    """Completely erase the stored user profile.

    TODO(#9): bind to authenticated principal — anyone who knows a user_id
    can currently erase another user's memory.
    """
    existed = await memory_store.delete_profile(user_id)
    if existed:
        logger.info("Deleted memory for user %s", user_id[:8])
        return {"message": "Memory deleted successfully"}
    return {"message": "Memory not found"}


def get_health_status(deep: bool = False) -> tuple[dict, int]:
    key_configured = bool(GEMINI_API_KEY)
    checks = {"gemini_api_key_configured": "ok" if key_configured else "fail"}
    if deep:
        checks["gemini_api_reachable"] = "skipped"
    if key_configured:
        return {"status": "ok", "version": app.version, "checks": checks}, 200
    return {
        "status": "unhealthy",
        "version": app.version,
        "checks": checks,
        "failing_check": "gemini_api_key_configured",
        "hint": "Configure the GEMINI_API_KEY environment variable with a valid Google Gemini API key.",
    }, 503


@app.get("/health")
async def health(deep: bool = False) -> JSONResponse:
    body, code = get_health_status(deep=deep)
    return JSONResponse(content=body, status_code=code)


@app.get("/cache/stats")
async def cache_stats() -> dict[str, Any]:
    exact_cache = get_chat_exact_cache()
    return {
        "semantic": semantic_cache.get_stats(),
        "exact": exact_cache.get_stats(),
        "combined": {
            "total_hits": semantic_cache.hits + exact_cache.hits,
            "total_misses": semantic_cache.misses + exact_cache.misses,
            "total_tokens_saved": semantic_cache.tokens_saved + exact_cache.tokens_saved,
        },
    }


@app.get("/metrics")
async def prometheus_metrics(
    request: Request,
    format: str | None = None,
) -> Response:
    """Prometheus exposition metrics endpoint for monitoring and observability (#116).

    Exposes standard HTTP request metrics along with custom telemetry for model calls,
    latencies, tokens, cache hits/misses, confidence scores, and scholar queue depth.
    Access can be restricted via METRICS_TOKEN and/or METRICS_IP_ALLOWLIST.
    """
    metrics.verify_metrics_access(request)
    await metrics.refresh_scholar_queue_depth()

    accept_header = request.headers.get("accept", "")
    if format == "json" or "application/json" in accept_header:
        snapshot = telemetry.registry.snapshot()
        snapshot["semantic_cache"] = semantic_cache.get_stats()
        snapshot["async_runtime"] = {
            "background_tasks": background_tasks.stats(),
            "llm": llm_limiter.stats(),
            "http_pool": http_client_pool.stats(),
        }
        return JSONResponse(content=snapshot)

    return Response(
        content=metrics.generate_prometheus_metrics(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.get("/metrics/json")
async def metrics_json(request: Request) -> dict[str, Any]:
    """Return JSON telemetry snapshot for internal consumers."""
    metrics.verify_metrics_access(request)
    snapshot = telemetry.registry.snapshot()
    snapshot["semantic_cache"] = semantic_cache.get_stats()
    snapshot["async_runtime"] = {
        "background_tasks": background_tasks.stats(),
        "llm": llm_limiter.stats(),
        "http_pool": http_client_pool.stats(),
    }
    return snapshot


@app.get("/confidence/policy")
async def confidence_policy() -> dict[str, Any]:
    """Current confidence thresholds and the queue's durability."""
    return {
        "thresholds": confidence_thresholds(),
        "review_queue": await review_store.stats(),
    }


class AdhkarRecommendRequest(BaseModel):
    category: str | None = None
    query: str | None = None


@app.post("/adhkar/recommend")
@limiter.limit(analysis_rate_limit)
async def recommend_adhkar(body: AdhkarRecommendRequest, request: Request) -> dict[str, Any]:
    matches = adhkar_corpus.search(category=body.category, query=body.query)
    message = (
        f"Found {len(matches)} authenticated supplication(s) matching your request."
        if matches
        else "No authenticated supplication found matching your request."
    )
    return {"matches": matches, "message": message}


@app.post("/manuscripts/analyze", response_model=ManuscriptAnalysis)
async def analyze_manuscript(request: Request, file: UploadFile = File(...)) -> ManuscriptAnalysis:
    if not manuscript_rate_limiter.is_allowed(_client_ip(request)):
        raise HTTPException(
            status_code=429,
            detail="Too many manuscript analyses. Please wait and try again.",
        )
    data = await file.read()
    try:
        return await analyze_manuscript_bytes(file.filename or "", data)
    except UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except UnsupportedFormatError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except PoorQualityError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/search/hybrid", response_model=HybridSearchResponse)
async def search_hybrid(body: HybridSearchRequest) -> HybridSearchResponse:
    if not settings.hybrid_enabled:
        raise HTTPException(status_code=503, detail="Hybrid search is disabled.")
    return await run_in_threadpool(handle_hybrid_search, body)


@app.post("/search/crosslingual", response_model=CrosslingualSearchResponse)
async def search_crosslingual(body: CrosslingualSearchRequest) -> CrosslingualSearchResponse:
    return await crosslingual_search(body.query, body.k, body.lang_pref)


@app.post("/calligraphy/analyze", response_model=CalligraphyAnalysis)
@limiter.limit("10/minute")
async def analyze_calligraphy(request: Request, file: UploadFile = File(...)) -> CalligraphyAnalysis:
    """Recognize text in an Arabic calligraphy image and classify its style.

    Accepts a single multipart JPEG or PNG (validated by magic bytes, capped at
    ``calligraphy_max_image_bytes``). Heavy lifting lives in calligraphy_ocr;
    this handler only enforces transport rules and picks the provider.

    Errors: 413 oversize, 415 unsupported format, 422 no legible calligraphy,
    502 engine failure, 503 provider unavailable. Rate-limited per API key/IP.
    """
    max_bytes = settings.calligraphy_max_image_bytes
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds the {max_bytes // (1024 * 1024)}MB size limit.",
        )

    mime = sniff_image_mime(data)
    if mime is None:
        raise HTTPException(status_code=415, detail="Only JPEG and PNG images are supported.")

    environment = os.getenv("ENVIRONMENT", "").lower()
    if settings.calligraphy_provider == "stub":
        if environment == "production":
            raise HTTPException(status_code=503, detail="The stub calligraphy provider is disabled in production.")
        engine: GeminiCalligraphyEngine | StubCalligraphyEngine = StubCalligraphyEngine(
            min_confidence=settings.calligraphy_min_confidence
        )
    elif settings.calligraphy_provider == "gemini":
        if not GEMINI_API_KEY:
            raise HTTPException(status_code=503, detail="Calligraphy analysis is not configured on this server.")
        engine = GeminiCalligraphyEngine(
            timeout=settings.gemini_timeout, min_confidence=settings.calligraphy_min_confidence
        )
    else:
        raise HTTPException(status_code=503, detail="Calligraphy analysis is not configured on this server.")

    try:
        analysis = await run_in_threadpool(engine.analyze, data, mime)
    except Exception as exc:
        logger.error("Calligraphy analysis failed: %s", exc)
        raise HTTPException(status_code=502, detail="Calligraphy analysis failed upstream.") from exc

    if not analysis.extracted_text.strip():
        raise HTTPException(
            status_code=422,
            detail="No legible Arabic calligraphy was detected in the image.",
        )
    return analysis


@app.get("/uncertainty/taxonomy")
async def uncertainty_taxonomy() -> dict[str, Any]:
    """Islamic epistemology and uncertainty quantification taxonomy (#199)."""
    from uncertainty import EpistemicCertainty, EvidenceStrength, PositionType, UncertaintyFactor

    return {
        "epistemic_certainty": [e.value for e in EpistemicCertainty],
        "position_types": [p.value for p in PositionType],
        "evidence_strengths": [s.value for s in EvidenceStrength],
        "uncertainty_factors": [f.value for f in UncertaintyFactor],
        "description": "Taxonomy defining ruling certainty (Qat'i vs Dhanni), juristic positions, and evidence levels.",
    }


@app.get("/prompts")
async def list_prompt_templates() -> dict[str, str]:
    return prompt_registry.list_templates()


@app.get("/prompts/{name}")
async def get_prompt_template(name: str, version: str | None = None) -> dict[str, Any]:
    template = prompt_registry.get(name, version)
    if template is None:
        raise HTTPException(status_code=404, detail=f"Template '{name}' not found")
    return {
        "name": template.name,
        "version": template.version,
        "variables": list(template.variables),
        "changelog": template.changelog,
        "body": template.body,
    }


@app.get("/experiments")
async def list_experiments() -> dict[str, Any]:
    return {"experiments": experiment_operation(experiment_harness.list_experiments)}


class ExperimentVariantRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)
    template_name: str = Field(..., min_length=1, max_length=128)
    template_version: str | None = None
    weight: float = Field(1, gt=0, allow_inf_nan=False)
    model_name: str | None = Field(None, min_length=1, max_length=128)
    generation_config: GenerationOverrides = Field(default_factory=GenerationOverrides)


class ExperimentCreateRequest(BaseModel):
    experiment_id: str = Field(..., min_length=1, max_length=128)
    control_template: str = Field(..., min_length=1, max_length=128)
    control_version: str | None = None
    control_model_name: str | None = Field(None, min_length=1, max_length=128)
    control_generation_config: GenerationOverrides = Field(default_factory=GenerationOverrides)
    variants: list[ExperimentVariantRequest] = Field(default_factory=list)
    kill_switch: bool = False
    traffic_percent: float | None = Field(None, ge=0, le=100, allow_inf_nan=False)
    rollback_policy: RollbackPolicy = Field(default_factory=RollbackPolicy)
    activate: bool = False


_ExperimentResult = TypeVar("_ExperimentResult")


def experiment_operation(operation: Callable[[], _ExperimentResult], invalid_status: int = 409) -> _ExperimentResult:
    """Translate experiment control-plane errors without affecting other routes."""
    try:
        return operation()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=invalid_status, detail=str(exc)) from exc
    except sqlite3.Error as exc:
        raise HTTPException(status_code=503, detail="Experiment control plane unavailable") from exc


@app.post("/experiments", dependencies=[Depends(require_admin)])
async def create_experiment(body: ExperimentCreateRequest) -> dict[str, Any]:
    control = Variant(
        name="control",
        template_name=body.control_template,
        template_version=body.control_version,
        weight=1.0,
        model_name=body.control_model_name,
        generation_config=body.control_generation_config.model_dump(exclude_none=True),
    )
    variant_list = [
        Variant(
            name=v.name,
            template_name=v.template_name,
            template_version=v.template_version,
            weight=v.weight,
            model_name=v.model_name,
            generation_config=v.generation_config.model_dump(exclude_none=True),
        )
        for v in body.variants
    ]
    config = ExperimentConfig(
        experiment_id=body.experiment_id,
        control=control,
        variants=variant_list,
        kill_switch=body.kill_switch,
        traffic_percent=body.traffic_percent,
    )
    version = experiment_operation(lambda: experiment_harness.register_experiment(config, body.rollback_policy), 422)
    if body.activate:
        experiment_operation(lambda: experiment_harness.activate(body.experiment_id))
    return {"status": "ok", "experiment_id": body.experiment_id, "version": version}


@app.post("/experiments/{experiment_id}/kill", dependencies=[Depends(require_admin)])
async def kill_experiment(experiment_id: str) -> dict[str, Any]:
    experiment_operation(lambda: experiment_harness.set_killed(experiment_id, True))
    return {"status": "ok", "experiment_id": experiment_id, "kill_switch": True}


@app.post("/experiments/{experiment_id}/resume", dependencies=[Depends(require_admin)])
async def resume_experiment(experiment_id: str) -> dict[str, Any]:
    experiment_operation(lambda: experiment_harness.set_killed(experiment_id, False))
    return {"status": "ok", "experiment_id": experiment_id, "kill_switch": False}


@app.delete("/experiments/{experiment_id}", dependencies=[Depends(require_admin)])
async def delete_experiment(experiment_id: str) -> dict[str, str]:
    experiment_operation(lambda: experiment_harness.unregister_experiment(experiment_id))
    return {"status": "ok", "experiment_id": experiment_id}


@app.post("/experiments/{experiment_id}/activate", dependencies=[Depends(require_admin)])
async def activate_experiment(experiment_id: str) -> dict[str, str]:
    experiment_operation(lambda: experiment_harness.activate(experiment_id))
    return {"status": "ok", "experiment_id": experiment_id}


@app.post("/experiments/{experiment_id}/deactivate", dependencies=[Depends(require_admin)])
async def deactivate_experiment(experiment_id: str) -> dict[str, str]:
    experiment_operation(lambda: experiment_harness.deactivate(experiment_id))
    return {"status": "ok", "experiment_id": experiment_id}


@app.post("/experiments/{experiment_id}/rollback", dependencies=[Depends(require_admin)])
async def rollback_experiment(experiment_id: str) -> dict[str, str]:
    experiment_operation(lambda: experiment_harness.rollback(experiment_id))
    return {"status": "ok", "experiment_id": experiment_id}


class StableExperimentVersion(BaseModel):
    version: int = Field(..., ge=1)


@app.post("/experiments/{experiment_id}/stable", dependencies=[Depends(require_admin)])
async def mark_experiment_stable(experiment_id: str, body: StableExperimentVersion) -> dict[str, str]:
    experiment_operation(lambda: experiment_harness.mark_stable(experiment_id, body.version))
    return {"status": "ok", "experiment_id": experiment_id}


@app.get("/experiments/{experiment_id}/versions", dependencies=[Depends(require_admin)])
async def experiment_versions(experiment_id: str) -> dict[str, object]:
    return {"versions": experiment_operation(lambda: experiment_harness.versions(experiment_id))}


@app.get("/experiments/{experiment_id}/metrics", dependencies=[Depends(require_admin)])
async def experiment_metrics(experiment_id: str) -> dict[str, object]:
    return {"metrics": experiment_operation(lambda: experiment_harness.metrics(experiment_id))}


@app.get("/experiments/{experiment_id}/events", dependencies=[Depends(require_admin)])
async def experiment_events(experiment_id: str) -> dict[str, object]:
    return {"events": experiment_operation(lambda: experiment_harness.events(experiment_id))}


if __name__ == "__main__":
    import uvicorn

    logger.info("Starting server...")
    uvicorn.run(app, host="0.0.0.0", port=settings.port)
