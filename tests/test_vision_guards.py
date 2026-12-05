"""A picture is never counted twice, and never put to a model that cannot see it."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from fakeredis import aioredis
from fastapi.testclient import TestClient

from app.api.chat import _token_report
from app.attachments import Attached
from app.cache.exact_cache import ExactCache
from app.config import Settings
from app.main import create_app
from app.models import CacheStatus, ChatCompletionRequest, ProviderResponse, Usage
from app.providers.stub import StubProvider
from app.providers.vision import sees_pictures
from tests.attachment_samples import pdf, png

AUTH = {"Authorization": "Bearer caller-key"}


class SeeingProvider(StubProvider):
    """Answers like a real vision provider: it is not the stub, and its usage counts pictures."""

    PICTURE_TOKENS = 1100

    async def complete(self, request: ChatCompletionRequest) -> ProviderResponse:
        response = await super().complete(request)
        usage = response.usage
        extra = self.PICTURE_TOKENS if request.images else 0
        counted = Usage(prompt_tokens=usage.prompt_tokens + extra,
                        completion_tokens=usage.completion_tokens,
                        total_tokens=usage.total_tokens + extra)
        return response.model_copy(update={"provider": "gemini", "usage": counted})


def build(settings: Settings, redis: aioredis.FakeRedis, provider: StubProvider,
          **overrides: Any) -> TestClient:
    app = create_app()
    app.state.settings = settings.model_copy(update=overrides)
    app.state.redis = redis
    app.state.provider = provider
    app.state.cache = ExactCache(redis, settings.cache_ttl_seconds)
    app.state.limiter = None
    app.state.semantic_cache = None
    return TestClient(app)


@pytest.fixture
def seeing(settings: Settings, fake_redis: aioredis.FakeRedis) -> Iterator[tuple[TestClient, Any]]:
    provider = SeeingProvider()
    with build(settings, fake_redis, provider) as client:
        yield client, provider


def upload(client: TestClient, data: bytes) -> str:
    response = client.post("/v1/attachments", content=data, headers={**AUTH, "X-Filename": "f"})
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


def ask(client: TestClient, content: str, *ids: str, model: str = "gemini-3.1-flash-lite",
        expect: int = 200) -> Any:
    body: dict[str, Any] = {"model": model, "messages": [{"role": "user", "content": content}]}
    if ids:
        body["attachments"] = list(ids)
    response = client.post("/v1/chat/completions", json=body, headers=AUTH)
    assert response.status_code == expect, response.text
    return response.json()


# --- a picture is counted once --------------------------------------------------------


def test_a_provider_that_saw_the_picture_has_already_counted_it(
    seeing: tuple[TestClient, Any]
) -> None:
    client, provider = seeing
    report = ask(client, "what is this", upload(client, png(64, 64)))["semcache_tokens"]
    assert report["pictures"] is True and report["images"] == 0
    assert report["total"] == report["prompt"] + report["completion"]
    assert report["prompt"] >= SeeingProvider.PICTURE_TOKENS
    assert report["billed"] == report["total"]


def test_a_repeat_saves_exactly_what_the_first_answer_cost(
    seeing: tuple[TestClient, Any]
) -> None:
    client, provider = seeing
    image = upload(client, png(64, 64))
    first = ask(client, "what is this", image)["semcache_tokens"]
    again = ask(client, "what is this", image)
    assert again["semcache_status"] == "exact_hit" and provider.call_count == 1
    assert again["semcache_tokens"]["pictures"] is True
    assert again["semcache_tokens"]["saved"] == first["total"]
    assert again["semcache_tokens"]["billed"] == 0


def test_the_stub_cannot_see_pixels_so_the_estimate_stays_in_the_total(
    client: TestClient
) -> None:
    report = ask(client, "what is this", upload(client, png(1024, 1024)),
                 model="gpt-4o-mini")["semcache_tokens"]
    assert report["pictures"] is False and report["images"] == 765
    assert report["total"] == report["prompt"] + report["completion"] + 765


def test_the_report_leaves_the_estimate_out_only_when_told_the_pictures_were_counted() -> None:
    usage = Usage(prompt_tokens=1000, completion_tokens=20, total_tokens=1020)
    attached = Attached(files=[], question=[], scope="")
    plain = _token_report(usage, CacheStatus.MISS, attached)
    assert plain.pictures is False and plain.total == 1020


# --- a model that cannot see is not given a picture -----------------------------------


def test_a_text_only_model_is_refused_a_picture_before_anything_is_spent(
    seeing: tuple[TestClient, Any]
) -> None:
    client, provider = seeing
    image = upload(client, png(64, 64))
    refused = ask(client, "what is this", image, model="llama3.2:1b", expect=400)
    assert refused["error"]["code"] == "INVALID_REQUEST"
    assert "llama3.2:1b" in refused["error"]["message"] and "see" in refused["error"]["message"]
    assert provider.call_count == 0


def test_a_refused_picture_leaves_no_answer_for_a_model_that_can_see(
    seeing: tuple[TestClient, Any]
) -> None:
    client, provider = seeing
    image = upload(client, png(64, 64))
    ask(client, "what is this", image, model="llama3.2:1b", expect=400)
    seen = ask(client, "what is this", image)
    assert seen["semcache_status"] == "miss" and provider.call_count == 1


def test_a_scanned_pdf_is_refused_to_a_text_only_model_but_a_text_pdf_is_not(
    seeing: tuple[TestClient, Any]
) -> None:
    client, provider = seeing
    text = upload(client, pdf(["Refunds are allowed within 30 days."]))
    assert ask(client, "refund window?", text, model="llama3.2:1b")["semcache_status"] == "miss"
    scanned = upload(client, pdf([""]))                 # no text layer: shown as pictures
    ask(client, "what is on the page?", scanned, model="llama3.2:1b", expect=400)
    assert ask(client, "what is on the page?", scanned)["semcache_tokens"]["pictures"] is True


def test_plain_questions_to_any_model_are_untouched(seeing: tuple[TestClient, Any]) -> None:
    client, provider = seeing
    assert ask(client, "hello", model="llama3.2:1b")["semcache_status"] == "miss"


def test_a_local_vision_model_can_be_allowed_by_setting(
    settings: Settings, fake_redis: aioredis.FakeRedis
) -> None:
    provider = SeeingProvider()
    with build(settings, fake_redis, provider, vision_models="bakllava, gemini") as client:
        image = upload(client, png(64, 64))
        ask(client, "what is this", image, model="bakllava:7b")
        ask(client, "what is this", image, model="llama3.2:1b", expect=400)


def test_the_model_list_says_which_models_can_see(
    settings: Settings, fake_redis: aioredis.FakeRedis
) -> None:
    with build(settings, fake_redis, SeeingProvider(),
               demo_models="gemini-3.1-flash-lite,llama3.2:1b") as client:
        listed = client.get("/models").json()["models"]
        assert listed == [{"id": "gemini-3.1-flash-lite", "vision": True},
                          {"id": "llama3.2:1b", "vision": False}]


@pytest.mark.parametrize("model,expected", [
    ("gemini-3.1-flash-lite", True), ("GPT-4o-mini", True), ("claude-3-haiku", True),
    ("gemma3:4b", True), ("llava:7b", True), ("llama3.2:1b", False), ("qwen2.5:0.5b", False),
    ("phi4-mini", False), ("", False),
])
def test_which_names_count_as_vision_models(model: str, expected: bool) -> None:
    assert sees_pictures(model, Settings().vision_models) is expected


def test_empty_setting_means_no_model_can_see() -> None:
    assert sees_pictures("gemini-3.1-flash-lite", "") is False


def test_prefixes_in_the_setting_match_whatever_their_case() -> None:
    assert sees_pictures("llava:7b", "LLaVA") is True
    assert sees_pictures("LLAVA:7B", "llava") is True
