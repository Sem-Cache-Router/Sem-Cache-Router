# Chat completions.
#
# This module owns the ordering the whole design rests on:
#   1. validate the body against the chat completion schema
#   2. authenticate the caller, since the key is the budget identity
#   3. reserve the estimated token cost, or return 429 and stop
#   4. check Tier 1, and on a hit release the reservation in full
#   5. on a Tier 1 miss, embed and search Tier 2
#   6. on a Tier 2 miss, call the primary provider through its breaker
#   7. on provider failure, move to the secondary, in the same request
#   8. write both tiers with a TTL, reconcile the reservation, return
#
# Why the limiter runs before any cache lookup: a budget that depends on what
# happens to be cached is not a budget anyone can reason about. The same caller
# sending the same traffic would be admitted or refused depending on what an
# unrelated caller had cached a minute earlier. The accepted cost is that a
# caller at their limit is refused an answer that was free to serve.
#
# Steps 6 and 7 are one call, because failover is something the router does inside
# the call, not something the handler sequences: the handler asks for an answer and
# is told which provider gave it and whether it had to fail over to get it.
#
# Tier 2 is soft where Tier 1 is hard. A Tier 1 failure fails the request,
# because Redis also decides admission. A Tier 2 failure of any kind costs a
# cache hit and nothing else: the request carries on to the provider.
#
# A semantic hit is never copied into Tier 1. Doing so would later serve a
# paraphrase's answer as an exact hit with no similarity score, laundering an
# uncertain match into a certain one.

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from typing import Any

from fastapi import APIRouter, Request, Response

from app.attachments import (
    Attached,
    AttachmentStore,
    augment,
    combine_scopes,
    scope_of,
    system_scope,
)
from app.auth import require_api_key
from app.cache.keys import make_key
from app.cache.semantic_cache import SemanticHit, Tier2Result, prompt_text
from app.errors import GatewayError, request_id
from app.limiter.admission import LimiterUnavailable, Reservation
from app.limiter.bucket import ReserveStatus
from app.models import (
    CacheStatus,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    ErrorCode,
    Message,
    ProviderResponse,
    TokenReport,
    Usage,
)
from app.providers.base import ProviderError
from app.providers.router import AllProvidersFailed
from app.providers.vision import sees_pictures
from app.router import choose_model
from app.telemetry.request_record import RequestOutcome, breaker_state_of, record_request
from app.telemetry.tracing import child_span, request_span
from app.verification import same_question

router = APIRouter(tags=["chat"])

log = logging.getLogger(__name__)


@router.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def create_chat_completion(
    payload: ChatCompletionRequest,
    request: Request,
    response: Response,
) -> ChatCompletionResponse:
    """Serve a completion from cache or a provider, enforcing the budget first.

    Opens one span for the request and records what happened on it and in the
    log, whatever the outcome, failures included. The work itself is in
    _serve, which fills in the outcome as it reaches each exit.
    """
    state = request.app.state
    rid = request_id(request)
    response.headers["x-request-id"] = rid
    outcome = RequestOutcome(
        request_id=rid,
        provider=state.provider.name,
        model=payload.model,
        breaker_state=breaker_state_of(state),
    )
    start = time.monotonic()
    tracer_provider = getattr(state, "tracer_provider", None)

    # Span named "{operation} {model}", as the gen_ai conventions specify.
    with request_span(f"chat {payload.model}", provider=tracer_provider) as span:
        try:
            return await _serve(payload, request, response, outcome, start)
        except GatewayError as exc:
            outcome.error_code = exc.code.value
            raise
        except Exception:
            outcome.error_code = "UNHANDLED"
            raise
        finally:
            outcome.latency_ms = round((time.monotonic() - start) * 1000, 3)
            record_request(
                span,
                outcome,
                messages=payload.messages,
                log_prompts=state.settings.log_prompts,
                langsmith=getattr(state, "langsmith", None),
            )


async def _admit(
    state: Any,
    limiter: Any,
    api_key: str,
    payload: ChatCompletionRequest,
    response: Response,
    extra_tokens: int = 0,
) -> Reservation:
    """Reserve the request's estimated tokens, or refuse it with the reason.

    Fails closed: a limiter that cannot be reached is a 503, never a free pass,
    since a budget a caller can escape by waiting for an outage is no budget. A
    request larger than the whole bucket is a 413 with no retry hint, because no
    wait would let it through; one that only has to wait is a 429 with the wait.
    """
    # The reply is priced the same way with or without the tokenizer: the
    # request's max_tokens when it sets one, the configured allowance otherwise.
    reply = state.settings.limiter_default_completion_tokens
    estimator = getattr(state, "estimator", None)
    if estimator is not None:
        estimate = await estimator.estimate(
            payload.messages, max_tokens=payload.max_tokens, default_completion_tokens=reply
        )
    else:
        estimate = state.provider.estimate_tokens(payload.messages) + (
            reply if payload.max_tokens is None else payload.max_tokens
        )

    estimate += extra_tokens        # attached images, which the text estimate cannot see

    try:
        admission = await limiter.reserve(api_key, estimate)
    except LimiterUnavailable as exc:
        raise GatewayError(
            ErrorCode.DEPENDENCY_UNAVAILABLE,
            "The rate limiter is unreachable, so admission cannot be decided.",
            status_code=503,
        ) from exc

    if admission.reservation is not None:
        response.headers["x-ratelimit-remaining-tokens"] = str(admission.remaining)
        return admission.reservation

    state.metrics.record_throttled()
    if admission.status == ReserveStatus.TOO_LARGE:
        raise GatewayError(
            ErrorCode.REQUEST_TOO_LARGE,
            "This request needs more tokens than the budget can ever hold.",
            status_code=413,
        )
    raise GatewayError(
        ErrorCode.TOKEN_BUDGET_EXCEEDED,
        "Token budget exhausted for this key.",
        status_code=429,
        retry_after_seconds=max(1, admission.retry_after_seconds),
    )


async def _serve(
    payload: ChatCompletionRequest,
    request: Request,
    response: Response,
    outcome: RequestOutcome,
    start: float,
) -> ChatCompletionResponse:
    """The request pipeline, steps 2 to 8, recording its outcome as it exits."""
    state = request.app.state

    # Step 2. Authentication. Resolved once; the key is also the bucket
    # identity the limiter will charge against.
    api_key = require_api_key(request)

    # Attached files are written into the last user message from here on, so the
    # cache key, the token estimate and the provider all see them. The question as
    # the user asked it is kept, because the semantic tier embeds that.
    attached = await _attach(state, payload)
    _require_vision(state, payload, attached)
    payload = payload.model_copy(
        update={
            "messages": augment(payload.messages, attached.files),
            "images": attached.pictures(),      # always set here, so a caller cannot supply it
        }
    )

    # Step 3. Admission control, before anything that costs work. None when the
    # limiter is switched off, and then every request is admitted as before.
    limiter = getattr(state, "limiter", None)
    reservation = None
    if limiter is not None:
        reservation = await _admit(
            state, limiter, api_key, payload, response, attached.image_tokens
        )

    # Steps 4 and 5, unless the caller asked to skip the cache.
    bypass = _bypasses_cache(request)
    if not bypass:
        cached_response = await _lookup(
            state, payload, attached, outcome, limiter, reservation, start
        )
        if cached_response is not None:
            return _with_estimate(cached_response, reservation)

    # Identical requests that arrive together share one provider call: the first is the
    # leader, the rest wait for its answer and then find it in the cache.
    flight = None
    if not bypass:
        flight, cached_response = await _join_flight(
            state, payload, attached, outcome, limiter, reservation, start
        )
        if cached_response is not None:
            return _with_estimate(cached_response, reservation)

    try:
        return await _answer(
            state, payload, attached, outcome, limiter, reservation, start, bypass
        )
    finally:
        _leave_flight(state, flight)


async def _answer(
    state: Any,
    payload: ChatCompletionRequest,
    attached: Attached,
    outcome: RequestOutcome,
    limiter: Any,
    reservation: Any,
    start: float,
    bypass: bool,
) -> ChatCompletionResponse:
    """Steps 6 to 8: route, call the provider, settle the budget and write through."""
    metrics = state.metrics
    # Step 6. Model routing. The routing result controls which model the provider
    # is asked for; the cache key still uses the model the caller requested.
    routing = choose_model(payload.model, payload.messages, state.settings)
    outcome.routed_model = routing.model
    outcome.routing_reason = routing.reason
    if routing.reason == "routed_cheap":
        metrics.record_routed_cheap()
    else:
        metrics.record_routed_unchanged()

    # Steps 6 and 7. The provider call, through its breaker, with failover. The
    # child span covers the whole of it, so a failover shows in the trace as one
    # span that took two attempts rather than as unexplained latency.
    routed_payload = payload.model_copy(update={"model": routing.model})
    with child_span(f"provider call {routing.model}", state):
        try:
            provider_response = await _complete(state, routed_payload, outcome)
        except GatewayError:
            # Nothing was spent, so the caller gets the reservation back.
            await _release_for_hit(limiter, reservation)
            raise

    # Step 8. Settle, then write through. Settled first because the tokens are
    # spent whether or not the cache write that follows succeeds.
    if limiter is not None and reservation is not None:
        await limiter.reconcile(reservation, provider_response.usage.total_tokens)

    # The stub cannot see pixels, so only its usage leaves the pictures out.
    counted = bool(payload.images) and provider_response.provider != "stub"
    body = _to_body(
        provider_response, payload.model, answered_by=routing.model, pictures_counted=counted
    )
    metrics.add_spend(provider_response.cost_usd)
    outcome.input_tokens = provider_response.usage.prompt_tokens
    outcome.output_tokens = provider_response.usage.completion_tokens
    outcome.cost_usd = provider_response.cost_usd

    if bypass:
        # Asked not to use the cache: nothing is stored, and the request is
        # counted apart from misses so the hit ratio stays honest.
        metrics.record_bypass()
        outcome.cache_status = CacheStatus.BYPASS.value
        return _with_estimate(
            _respond(state, body, payload.model, CacheStatus.BYPASS, attached,
                     verification=outcome.verification_tokens, check=outcome.check),
            reservation
        )

    await _store(state, payload, attached, provider_response, body)
    metrics.record_miss()
    metrics.record_latency(time.monotonic() - start, hit=False)
    outcome.cache_status = CacheStatus.MISS.value
    return _with_estimate(
        _respond(state, body, payload.model, CacheStatus.MISS, attached,
                 verification=outcome.verification_tokens, check=outcome.check),
        reservation
    )


def _with_estimate(
    result: ChatCompletionResponse, reservation: Any
) -> ChatCompletionResponse:
    """Record what was reserved up front, so the caller can compare it with what was used."""
    if reservation is not None and result.semcache_tokens is not None:
        result.semcache_tokens.estimated = reservation.tokens
    return result


# --- one provider call for identical requests that arrive together -----------------


Flight = tuple[str, "asyncio.Future[None]"]


def _flight_key(state: Any, payload: ChatCompletionRequest, attached: Attached) -> str:
    """What makes two requests the same question: the Tier 1 key and the files they carry."""
    return f"{make_key(_cache_model(state, payload), payload.messages)}|{attached.scope}"


async def _join_flight(
    state: Any,
    payload: ChatCompletionRequest,
    attached: Attached,
    outcome: RequestOutcome,
    limiter: Any,
    reservation: Any,
    start: float,
) -> tuple[Flight | None, ChatCompletionResponse | None]:
    """Become the leader for this question, or wait for the leader and use its answer.

    Returns the flight to leave when this request is the leader, or the cached answer
    when it waited and the leader's answer is now stored. A leader that failed stored
    nothing, so a waiter then tries again and may become the leader itself. After two
    rounds it goes ahead alone rather than wait without end.
    """
    inflight: dict[str, asyncio.Future[None]] = state.__dict__.setdefault("inflight", {})
    key = _flight_key(state, payload, attached)
    for _ in range(2):
        pending = inflight.get(key)
        if pending is None:
            future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            inflight[key] = future
            return (key, future), None
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(
                asyncio.shield(pending), timeout=state.settings.provider_timeout_seconds
            )
        cached = await _lookup(state, payload, attached, outcome, limiter, reservation, start)
        if cached is not None:
            return None, cached
    return None, None


def _leave_flight(state: Any, flight: Flight | None) -> None:
    """Release the waiters, whether the leader answered or failed."""
    if flight is None:
        return
    key, future = flight
    inflight: dict[str, asyncio.Future[None]] = state.__dict__.get("inflight", {})
    if inflight.get(key) is future:
        del inflight[key]
    if not future.done():
        future.set_result(None)


def _cache_model(state: Any, payload: ChatCompletionRequest) -> str:
    """The model name the caches are keyed by: none when answers are shared across models.

    The empty string is a valid key part, so with sharing on the same question maps to the
    same entry whichever model is asked, and with it off each model keeps its own.
    """
    return "" if state.settings.cache_across_models else payload.model


async def _attach(state: Any, payload: ChatCompletionRequest) -> Attached:
    """Load the files a request names, or refuse it if one is gone.

    Uploads expire with the cache, so a file can be missing because it is old and not
    because the id is wrong; the message says to upload it again.
    """
    ids = list(dict.fromkeys(payload.attachments))
    limit = state.settings.max_attachments
    if len(ids) > limit:
        raise GatewayError(
            ErrorCode.INVALID_REQUEST,
            f"At most {limit} attachments per message; this one names {len(ids)}.",
            status_code=400,
        )
    question = _question_of(payload.messages)
    instructions = system_scope(payload.messages)
    if not ids:
        return Attached(files=[], question=question, scope=combine_scopes("", instructions))
    store = AttachmentStore(state.redis, state.settings.cache_ttl_seconds)
    files = []
    for attachment_id in ids:
        try:
            found = await store.get(attachment_id)
        except Exception as exc:
            raise GatewayError(
                ErrorCode.DEPENDENCY_UNAVAILABLE,
                "The store is unreachable, so the attachments could not be read.",
                status_code=503,
            ) from exc
        if found is None:
            raise GatewayError(
                ErrorCode.INVALID_REQUEST,
                f"Attachment {attachment_id[:12]} was not found or has expired. "
                "Upload it again.",
                status_code=400,
            )
        files.append(found)
    return Attached(
        files=files, question=question, scope=combine_scopes(scope_of(ids), instructions)
    )


def _require_vision(state: Any, payload: ChatCompletionRequest, attached: Attached) -> None:
    """Refuse a picture for a model that cannot look at one, before anything is spent."""
    if attached.pictures() and not sees_pictures(payload.model, state.settings.vision_models):
        raise GatewayError(
            ErrorCode.INVALID_REQUEST,
            f"The model {payload.model} cannot look at pictures, so it would guess. "
            "Ask a model that can see, such as gemini-3.1-flash-lite, or remove the picture.",
            status_code=400,
        )


def _question_of(messages: list[Message]) -> list[Message]:
    """What the user asked, without the instructions: the part a similar question is judged on."""
    asked = [message for message in messages if message.role != "system"]
    return asked or messages


def _token_report(
    usage: Usage,
    status: CacheStatus,
    attached: Attached,
    verification: int = 0,
    pictures: bool = False,
) -> TokenReport:
    """What a request cost in tokens, and what the cache saved; see TokenReport."""
    # A provider that was shown the pictures has already counted them in its usage.
    images = 0 if pictures else attached.image_tokens
    total = usage.total_tokens + images
    from_cache = status in (CacheStatus.EXACT_HIT, CacheStatus.SEMANTIC_HIT)
    return TokenReport(
        prompt=usage.prompt_tokens,
        completion=usage.completion_tokens,
        images=images,
        total=total,
        billed=verification + (0 if from_cache else total),
        saved=total if from_cache else 0,
        verification=verification,
        pictures=pictures,
        files=attached.listing(),
    )


def _respond(
    state: Any,
    body: dict[str, Any],
    model: str,
    status: CacheStatus,
    attached: Attached,
    *,
    similarity: float | None = None,
    verification: int = 0,
    check: str | None = None,
) -> ChatCompletionResponse:
    """The response, with its token report, and the gateway wide token counters updated."""
    report = _token_report(
        Usage.model_validate(body["usage"]), status, attached, verification,
        pictures=bool(body.get("semcache_pictures_counted")),
    )
    state.metrics.record_tokens(billed=report.billed, saved=report.saved)
    return _from_cached(body, model, status, similarity=similarity, tokens=report, check=check)


def _bypasses_cache(request: Request) -> bool:
    """Whether the caller asked to skip the cache, with Cache-Control: no-cache or no-store.

    The standard header, so any HTTP client can ask for it. Used to compare the
    cache against a direct provider call for the same question.
    """
    directives = request.headers.get("cache-control", "").lower()
    return any(part.strip() in ("no-cache", "no-store") for part in directives.split(","))


async def _lookup(
    state: Any,
    payload: ChatCompletionRequest,
    attached: Attached,
    outcome: RequestOutcome,
    limiter: Any,
    reservation: Any,
    start: float,
) -> ChatCompletionResponse | None:
    """Steps 4 and 5: answer from Tier 1, then Tier 2, or None to go to the provider."""
    metrics = state.metrics
    # Step 4. Tier 1.
    with child_span("cache tier1 lookup", state):
        try:
            cached = await state.cache.get(_cache_model(state, payload), payload.messages)
        except Exception as exc:
            # Fail closed: with the cache unreachable the request is refused, the
            # same with the limiter on or off. Nothing was spent, so the
            # reservation goes back before the refusal.
            await _release_for_hit(limiter, reservation)
            raise GatewayError(
                ErrorCode.DEPENDENCY_UNAVAILABLE,
                "Cache is unreachable, so admission cannot be decided.",
                status_code=503,
            ) from exc

    if cached is not None:
        await _release_for_hit(limiter, reservation)
        metrics.record_tier1_hit()
        metrics.record_latency(time.monotonic() - start, hit=True)
        outcome.cache_status = CacheStatus.EXACT_HIT.value
        return _respond(
            state, cached.response_body, payload.model, CacheStatus.EXACT_HIT, attached
        )

    # Step 5. Tier 2, only after an exact miss, since embedding is the
    # expensive step and an exact repeat does not need it.
    with child_span("cache tier2 lookup", state):
        semantic, tier2_status = await _lookup_tier2(state, payload, attached)
    outcome.tier2_status = tier2_status
    if tier2_status == "unavailable":
        metrics.record_tier2_unavailable()
    if semantic is not None and state.settings.semantic_verify:
        semantic = await _checked(state, payload, attached, outcome, semantic)
    if semantic is not None:
        await _release_for_hit(limiter, reservation)
        metrics.record_tier2_hit()
        metrics.record_latency(time.monotonic() - start, hit=True)
        outcome.cache_status = CacheStatus.SEMANTIC_HIT.value
        outcome.similarity = semantic.similarity
        return _respond(
            state,
            semantic.response_body,
            payload.model,
            CacheStatus.SEMANTIC_HIT,
            attached,
            similarity=semantic.similarity,
            verification=outcome.verification_tokens,
            check=outcome.check,
        )
    return None


def _same_words(stored: str, asked: str) -> bool:
    """Whether two questions are the same words in the same order, ignoring case and spacing.

    Similarity cannot stand in for this: "Delhi to London" and "London to Delhi" score 0.996
    because the embedding sees the same words, and they have different answers.
    """
    return " ".join(stored.lower().split()) == " ".join(asked.lower().split())


async def _checked(
    state: Any,
    payload: ChatCompletionRequest,
    attached: Attached,
    outcome: RequestOutcome,
    match: SemanticHit,
) -> SemanticHit | None:
    """Put a similar stored question to a check, and keep the match only if it passes.

    The tokens the check cost and its verdict are left on the outcome, so a refusal's cost
    reaches the answer that follows it. A request is checked once: if a waiting request
    looks again after another has answered, the earlier refusal stands.
    """
    if outcome.check == "rejected":
        return None
    asked = prompt_text(attached.question)
    if _same_words(match.stored_question, asked):
        return match
    verdict = await same_question(
        state,
        state.settings.semantic_verifier_model or payload.model,
        match.stored_question,
        asked,
    )
    outcome.verification_tokens += verdict.tokens
    if not verdict.same:
        outcome.check = "rejected"
        state.metrics.record_tier2_rejected()
        return None
    outcome.check = "confirmed"
    state.metrics.record_tier2_verified()
    # Remember this wording against the same answer, so asking it again needs no check.
    await _write_tier2(state, payload, attached, uuid.uuid4().hex, match.response_body)
    return match


async def _store(
    state: Any,
    payload: ChatCompletionRequest,
    attached: Attached,
    provider_response: ProviderResponse,
    body: dict[str, Any],
) -> None:
    """Write a provider answer through to both tiers. An unreachable Tier 1 is a 503."""
    try:
        entry = await state.cache.set(
            _cache_model(state, payload),
            payload.messages,
            body,
            prompt_tokens=provider_response.usage.prompt_tokens,
            completion_tokens=provider_response.usage.completion_tokens,
            cost_usd=provider_response.cost_usd,
        )
    except Exception as exc:
        raise GatewayError(
            ErrorCode.DEPENDENCY_UNAVAILABLE,
            "Cache is unreachable, so the response could not be stored.",
            status_code=503,
        ) from exc
    await _write_tier2(state, payload, attached, entry.entry_id, body)


async def _complete(
    state: Any, payload: ChatCompletionRequest, outcome: RequestOutcome
) -> ProviderResponse:
    """Get an answer from the first provider that can give one.

    Records on the outcome which provider actually answered and the state its
    breaker was in, since after a failover that is not the one the request
    started with, and counts the failover once per request.

    Two failures are told apart. A provider that rejects the request itself as
    malformed is reported to the caller as a 400: another provider would say the
    same, and it is the caller's to fix. Every provider failing is a 502, with the
    detail in the log rather than the response, since it names vendors and status
    codes the caller has no use for.
    """
    try:
        completion = await state.router.complete(payload)
    except ProviderError as exc:
        raise GatewayError(
            ErrorCode.INVALID_REQUEST,
            "The provider rejected the request as invalid.",
            status_code=400,
        ) from exc
    except AllProvidersFailed as exc:
        log.warning("no provider could answer: %s", exc)
        raise GatewayError(
            ErrorCode.ALL_PROVIDERS_UNAVAILABLE,
            "No provider could answer the request.",
            status_code=502,
        ) from exc

    outcome.provider = completion.provider
    outcome.breaker_state = completion.breaker_state
    if completion.failed_over:
        state.metrics.record_failover()
    return completion.response


async def _release_for_hit(limiter: Any, reservation: Any) -> None:
    """Return a reservation in full when nothing was spent on the provider.

    A hit from either tier spends no provider tokens, and neither does a
    provider call that failed, so nothing of the estimate was used. Shared by
    every such path so the rule lives in one place.
    """
    if limiter is not None and reservation is not None:
        await limiter.release(reservation)


async def _lookup_tier2(
    state: Any, payload: ChatCompletionRequest, attached: Attached
) -> tuple[SemanticHit | None, str | None]:
    """Search the semantic cache; return the hit and a status string.

    Status is "disabled" when Tier 2 is not configured, "unavailable" when
    Chroma could not be reached during this request, or "ok" when the search
    completed normally (whether or not it was a hit). None is returned only
    when Tier 1 answered before Tier 2 was tried; that case never reaches here.

    The status is what allows the caller to record a Chroma outage as a
    separate counter rather than conflating it with a genuine cache miss.
    Tier 2 must never be the reason a request fails, so exceptions are caught
    and treated as "ok" (not an outage, some other transient problem).
    """
    semantic_cache = getattr(state, "semantic_cache", None)
    if semantic_cache is None:
        return None, "disabled"
    try:
        # The question alone, scoped to its files; see Attached.
        result: Tier2Result = await semantic_cache.search_with_status(
            _cache_model(state, payload), attached.question, scope=attached.scope
        )
    except Exception:
        log.warning("Tier 2 lookup failed; continuing to the provider", exc_info=True)
        return None, "ok"
    if result.unavailable:
        return None, "unavailable"
    return result.hit or result.candidate, "ok"


async def _write_tier2(
    state: Any,
    payload: ChatCompletionRequest,
    attached: Attached,
    entry_id: str,
    body: dict[str, Any],
) -> None:
    """Index a fresh provider answer in the semantic cache, best effort.

    Uses Tier 1's entry id, so a later hit in either tier traces to the same
    origin request. A failure is logged and dropped: the caller already has a
    good answer and losing the index entry only costs a future hit.
    """
    semantic_cache = getattr(state, "semantic_cache", None)
    if semantic_cache is None:
        return
    try:
        await semantic_cache.add(
            _cache_model(state, payload), attached.question, entry_id, body, scope=attached.scope
        )
    except Exception:
        log.warning("Tier 2 write failed; the answer was still served", exc_info=True)


def _to_body(
    provider_response: ProviderResponse,
    model: str,
    answered_by: str | None = None,
    pictures_counted: bool = False,
) -> dict[str, Any]:
    """Render a provider reply into the OpenAI response body that gets cached.

    The cached value is the wire body rather than the provider object, so a hit
    replays exactly what a miss returned. Storing the richer internal shape
    would let the two drift.
    """
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "semcache_answered_by": answered_by or model,
        "semcache_pictures_counted": pictures_counted,
        "choices": [
            Choice(
                index=0,
                message=provider_response.message,
                finish_reason=provider_response.finish_reason,
            ).model_dump()
        ],
        "usage": provider_response.usage.model_dump(),
    }


def _from_cached(
    body: dict[str, Any],
    model: str,
    status: CacheStatus,
    *,
    similarity: float | None = None,
    tokens: TokenReport | None = None,
    check: str | None = None,
) -> ChatCompletionResponse:
    """Assemble the response, stamping how it was produced.

    semcache_similarity is set only for a semantic hit. A score belongs only on
    a result that similarity actually decided; on an exact hit or a miss it
    would be misleading, so it stays null there.
    """
    return ChatCompletionResponse(
        id=body["id"],
        object=body.get("object", "chat.completion"),
        created=body["created"],
        model=body.get("model", model),
        choices=[Choice.model_validate(choice) for choice in body["choices"]],
        usage=Usage.model_validate(body["usage"]),
        semcache_status=status,
        semcache_similarity=similarity,
        semcache_tokens=tokens,
        semcache_answered_by=body.get("semcache_answered_by"),
        semcache_check=check,  # type: ignore[arg-type]
    )
