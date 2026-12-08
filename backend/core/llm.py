# Thin model wrapper around Gemini + offline fakes for tests.
# Everything in the agent talks to `LLMClient` and `Embedder` instead of calling
# Gemini directly, so swapping in `FakeLLM` / `FakeEmbedder` keeps CI 100% offline.

from __future__ import annotations

import asyncio
import hashlib
import math
import types
from collections import deque
from collections.abc import AsyncIterator, Callable
from typing import Any, Literal, Protocol, TypeVar, Union, get_args, get_origin

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMClient(Protocol):
    # Handling protocol for async LLM calls (structured JSON, plain text, token stream).

    async def structured(
        self, prompt: str, schema: type[T], *, system: str | None = None
    ) -> T: ...

    async def text(self, prompt: str, *, system: str | None = None) -> str: ...

    def stream_text(
        self, prompt: str, *, system: str | None = None
    ) -> AsyncIterator[str]: ...


class Embedder(Protocol):
    # Handling protocol for embedding document chunks and search queries.

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


def _default_value_for_annotation(annotation: Any) -> Any:
    # Build a reasonable dummy value when FakeLLM has no scripted response left
    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is Literal:
        return args[0]
    if origin in (Union, types.UnionType):
        if type(None) in args:
            return None
        non_none = [arg for arg in args if arg is not type(None)]
        return _default_value_for_annotation(non_none[0])
    if origin is list:
        return []
    if origin is dict:
        return {}
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return _default_model_instance(annotation)
    if annotation is str:
        return "placeholder"
    if annotation is int:
        return 1
    if annotation is float:
        return 0.0
    if annotation is bool:
        return True
    return None


def _default_model_instance(schema: type[T]) -> T:
    values: dict[str, Any] = {}
    for name, field in schema.model_fields.items():
        if not field.is_required():
            continue
        values[name] = _default_value_for_annotation(field.annotation)
    return schema.model_validate(values)


class FakeLLM:
    # Handling scriptable fake LLM for tests — pop queued items or return valid defaults.

    def __init__(
        self,
        *,
        structured_responses: list[BaseModel | Exception] | None = None,
        text_responses: list[str | Exception] | None = None,
        stream_responses: list[list[str] | Exception] | None = None,
    ) -> None:
        self.structured_queue: deque[BaseModel | Exception] = deque(
            structured_responses or []
        )
        self.text_queue: deque[str | Exception] = deque(text_responses or [])
        self.stream_queue: deque[list[str] | Exception] = deque(stream_responses or [])
        # Record every call so tests can verify prompts and order of calls
        self.calls: list[dict[str, Any]] = []

    def queue_structured(self, item: BaseModel | Exception) -> None:
        # Queuing a structured response or exception for the next call.
        self.structured_queue.append(item)

    def queue_text(self, item: str | Exception) -> None:
        # Queuing a plain-text response or exception for the next call.
        self.text_queue.append(item)

    def queue_stream(self, item: list[str] | Exception) -> None:
        # Queuing token chunks or an exception for the next stream call.
        self.stream_queue.append(item)

    async def structured(
        self, prompt: str, schema: type[T], *, system: str | None = None
    ) -> T:
        # Returning the next queued structured output or a schema-valid placeholder.
        self.calls.append(
            {"method": "structured", "prompt": prompt, "schema": schema.__name__, "system": system}
        )
        if self.structured_queue:
            item = self.structured_queue.popleft()
            if isinstance(item, Exception):
                raise item
            if isinstance(item, schema):
                return item
            return schema.model_validate(item)
        return _default_model_instance(schema)

    async def text(self, prompt: str, *, system: str | None = None) -> str:
        # Returning the next queued text response or a placeholder string.
        self.calls.append({"method": "text", "prompt": prompt, "system": system})
        if self.text_queue:
            item = self.text_queue.popleft()
            if isinstance(item, Exception):
                raise item
            return item
        return "FakeLLM response."

    async def stream_text(
        self, prompt: str, *, system: str | None = None
    ) -> AsyncIterator[str]:
        # Yielding streamed chunks from the queue, or split queued text by word.
        self.calls.append({"method": "stream_text", "prompt": prompt, "system": system})
        if self.stream_queue:
            item = self.stream_queue.popleft()
            if isinstance(item, Exception):
                raise item
            chunks = item
        elif self.text_queue:
            item = self.text_queue.popleft()
            if isinstance(item, Exception):
                raise item
            words = item.split()
            chunks = [w + (" " if idx < len(words) - 1 else "") for idx, w in enumerate(words)]
            if not chunks:
                chunks = [item]
        else:
            chunks = ["FakeLLM ", "streamed ", "response."]

        for chunk in chunks:
            # Yield to the event loop between chunks like a real network stream
            await asyncio.sleep(0)
            yield chunk


class FakeEmbedder:
    # Handling deterministic hash-based embedder (unit-length vectors of size `dim`).

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim

    def _hash_vector(self, text: str) -> list[float]:
        # Expand SHA-256 digests until we have `dim` floats, then L2-normalize
        values: list[float] = []
        counter = 0
        while len(values) < self.dim:
            digest = hashlib.sha256(f"{counter}:{text}".encode()).digest()
            for idx in range(0, len(digest), 4):
                if len(values) >= self.dim:
                    break
                raw = int.from_bytes(digest[idx : idx + 4], "big", signed=False)
                values.append((raw / 0xFFFFFFFF) * 2.0 - 1.0)
            counter += 1
        norm = math.sqrt(sum(v * v for v in values)) or 1.0
        return [v / norm for v in values]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # Embedding document texts deterministically.
        return [self._hash_vector(f"doc:{t}") for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        # Embedding a search query deterministically.
        return self._hash_vector(f"query:{text}")


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in ("429", "503", "500", "rate limit", "resource exhausted", "unavailable", "timeout")
    )


async def _with_retry(
    fn: Callable[[], Any],
    *,
    max_tries: int = 3,
    base_delay_s: float = 0.5,
) -> Any:
    # Retry up to 3 times with exponential backoff on rate limits / network blips
    last_exc: Exception | None = None
    for attempt in range(max_tries):
        try:
            return await fn()
        except Exception as exc:
            last_exc = exc
            if attempt == max_tries - 1 or not _is_transient_error(exc):
                raise
            await asyncio.sleep(base_delay_s * (2**attempt))
    assert last_exc is not None
    raise last_exc


class GeminiLLM:
    # Handling live Google Gemini LLM client using the official `google-genai` SDK.

    def __init__(self, api_key: str, model: str) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model

    async def structured(
        self, prompt: str, schema: type[T], *, system: str | None = None
    ) -> T:
        # Generating structured JSON matching a Pydantic schema.
        from google.genai import types

        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            system_instruction=system,
            temperature=0.0,
        )

        async def _call() -> Any:
            return await self._client.aio.models.generate_content(
                model=self._model,
                contents=prompt,
                config=config,
            )

        response = await _with_retry(_call)
        if getattr(response, "parsed", None) is not None:
            parsed = response.parsed
            if isinstance(parsed, schema):
                return parsed
            return schema.model_validate(parsed)
        return schema.model_validate_json(response.text or "{}")

    async def text(self, prompt: str, *, system: str | None = None) -> str:
        # Generating a plain-text reply.
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.2,
        )

        async def _call() -> Any:
            return await self._client.aio.models.generate_content(
                model=self._model,
                contents=prompt,
                config=config,
            )

        response = await _with_retry(_call)
        return response.text or ""

    async def stream_text(
        self, prompt: str, *, system: str | None = None
    ) -> AsyncIterator[str]:
        # Streaming text tokens as Gemini produces them.
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.2,
        )

        async def _open_stream() -> Any:
            # google-genai v3 returns an AsyncIterator from an awaited coroutine
            return await self._client.aio.models.generate_content_stream(
                model=self._model,
                contents=prompt,
                config=config,
            )

        stream = await _with_retry(_open_stream)
        async for chunk in stream:
            chunk_text = getattr(chunk, "text", None)
            if chunk_text:
                yield chunk_text


class GeminiEmbedder:
    # Handling live Google Gemini embedder with document/query task types.

    def __init__(self, api_key: str, model: str, dim: int) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._dim = dim

    async def _embed(self, contents: list[str], task_type: str) -> list[list[float]]:
        from google.genai import types

        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self._dim,
        )

        async def _call() -> Any:
            return await self._client.aio.models.embed_content(
                model=self._model,
                contents=contents,
                config=config,
            )

        response = await _with_retry(_call)
        embeddings = getattr(response, "embeddings", None) or []
        return [list(emb.values) for emb in embeddings]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # Embedding document chunks using RETRIEVAL_DOCUMENT.
        if not texts:
            return []
        return await self._embed(texts, "RETRIEVAL_DOCUMENT")

    async def embed_query(self, text: str) -> list[float]:
        # Embedding a search query using RETRIEVAL_QUERY.
        vectors = await self._embed([text], "RETRIEVAL_QUERY")
        return vectors[0]


def get_llm_client(cfg: Any | None = None) -> LLMClient:
    # Returning FakeLLM when FAKE_MODELS=1, otherwise GeminiLLM.
    from backend.core.config import settings as default_settings

    active = cfg or default_settings
    if active.fake_models:
        return FakeLLM()
    return GeminiLLM(api_key=active.gemini_api_key, model=active.gemini_chat_model)


def get_embedder(cfg: Any | None = None) -> Embedder:
    # Returning FakeEmbedder when FAKE_MODELS=1, otherwise GeminiEmbedder.
    from backend.core.config import settings as default_settings

    active = cfg or default_settings
    if active.fake_models:
        return FakeEmbedder(dim=active.resolved_embed_dim)
    return GeminiEmbedder(
        api_key=active.gemini_api_key,
        model=active.gemini_embed_model,
        dim=active.resolved_embed_dim,
    )
