import logging
from typing import Callable, TypeVar

import logfire
from langchain_groq import ChatGroq
from portkey_ai import Portkey, createHeaders, PORTKEY_GATEWAY_URL
from langchain_openai import ChatOpenAI

from app.config import settings


logger = logging.getLogger(__name__)
T = TypeVar("T")

# Production gateway config:
#   - Fallback: primary @rag/llama-3.3-70b-versatile → @brag/openai/gpt-oss-120bon failure
#   - Cache: semantic mode (requires Portkey Enterprise — silently falls back to simple on free/starter)
#   - Retry: 2 attempts on rate limit / server error before triggering the fallback target
# GATEWAY_CONFIG = {
#     "strategy": {"mode": "fallback"},
#     "cache": {"mode": "simple"},
#     "retry": {
#         "attempts": 2,
#         "on_status_codes": [429, 503]
#     },
#     "targets": [
#         {"override_params": {"model": f"@{settings.GROQ_SLUG}/openai/gpt-oss-120b"}},
#         {"override_params": {"model": f"@{settings.GROQ_SLUG_2}/openai/gpt-oss-120b"}},
#     ]
# }

portkey_client = Portkey(
    api_key=settings.PORTKEY_API_KEY,
    config=settings.PORTKEY_CONFIG_ID
)


def get_direct_groq_llm(
    temperature: float = 0.0,
    api_key: str | None = None,
    max_retries: int = 2,
) -> ChatGroq:
    return ChatGroq(
        api_key=api_key or settings.GROQ_API_KEY,
        model=settings.GROQ_MODEL,
        temperature=temperature,
        timeout=30,
        max_retries=max_retries,
    )


def call_with_groq_fallback(
    portkey_call: Callable[[], T],
    groq_call: Callable[[], T],
    feature: str,
    fallback_groq_call: Callable[[], T] | None = None,
) -> tuple[T, bool]:
    try:
        return portkey_call(), False
    except Exception as error:
        if getattr(error, "status_code", None) != 401:
            raise
        logger.warning(
            "Portkey returned HTTP 401 for %s; retrying directly with Groq",
            feature,
        )
        try:
            return groq_call(), True
        except Exception as groq_error:
            if (
                fallback_groq_call is not None
                and getattr(groq_error, "status_code", None) == 429
                and settings.GROQ_FALLBACK_API_KEY
                and settings.GROQ_FALLBACK_API_KEY != settings.GROQ_API_KEY
            ):
                logger.warning(
                    "Primary Groq key rate-limited (429) for %s; retrying with fallback Groq key",
                    feature,
                )
                return fallback_groq_call(), True
            raise


def get_langchain_llm(feature: str = "rag") -> ChatOpenAI:
    """
    Returns a Portkey-backed ChatOpenAI — a drop-in for ChatGroq in LangChain nodes.

    Why ChatOpenAI and not ChatGroq:
      Portkey is a proxy. It exposes an OpenAI-compatible endpoint at PORTKEY_GATEWAY_URL.
      ChatGroq is hardwired to Groq's API and does not support routing through a proxy.
      ChatOpenAI supports base_url (points at Portkey) and default_headers (passes Portkey
      auth + config). The @rag/model-name format is Portkey-specific — Groq's own client
      does not understand it. You are still using Groq models; Portkey is just in the middle.
    """
    return ChatOpenAI(
        api_key=settings.PORTKEY_API_KEY,
        base_url=PORTKEY_GATEWAY_URL,
        model=f"@{settings.GROQ_SLUG}/openai/gpt-oss-120b",
        temperature=0,
        default_headers=createHeaders(
            api_key=settings.PORTKEY_API_KEY,
            config=settings.PORTKEY_CONFIG_ID,
            metadata={
                "feature": feature,
                "_user": "rag-system",
                "environment": "production"
            }
        )
    )

def extract_cache_status(response) -> str:
    """
    Pull x-portkey-cache-status from the Portkey native client response headers.
    Tries multiple attribute paths defensively — returns 'MISS' if not found.
    """
    for attr in ("_raw_response", "_response", "_http_response"):
        raw = getattr(response, attr, None)
        if raw is not None:
            status = getattr(raw, "headers", {}).get("x-portkey-cache-status", "")
            if status:
                return status.upper()
    return "MISS"