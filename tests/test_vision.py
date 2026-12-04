"""Showing the model the pixels: images and scanned PDFs reach a provider as pictures.

Covers the upload (decoding, shrinking, refusing a corrupt file), the request (pictures
ride beside the messages and cannot be supplied by a caller), and the two vendor formats.
"""

from __future__ import annotations

import base64
import io
import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.attachments import AttachmentError, process
from app.config import Settings
from app.models import ChatCompletionRequest, ImagePart, Message
from app.providers.anthropic_client import AnthropicClient
from app.providers.openai_client import OpenAIClient
from app.providers.stub import StubProvider
from tests.attachment_samples import pdf, png
from tests.conftest import router_around

AUTH = {"Authorization": "Bearer caller-key"}


def photo(width: int, height: int, fmt: str = "PNG") -> bytes:
    out = io.BytesIO()
    Image.effect_noise((width, height), 80).convert("RGB").save(out, fmt)
    return out.getvalue()


def counted(text: str) -> tuple[int, bool]:
    return len(text.split()), True


def upload(client: TestClient, data: bytes) -> Any:
    return client.post("/v1/attachments", content=data, headers={**AUTH, "X-Filename": "f"})


# --- upload ------------------------------------------------------------------


async def test_an_image_is_kept_so_a_model_can_be_shown_it() -> None:
    processed = await process(png(40, 30), "a.png", count_tokens=counted,
                              max_pages=30, max_characters=1000)
    assert len(processed.pictures) == 1
    picture = processed.pictures[0]
    assert picture.mime == "image/png" and (picture.width, picture.height) == (40, 30)
    assert base64.b64decode(picture.data) == png(40, 30)        # small: kept as uploaded
    assert processed.picture_tokens == processed.tokens


async def test_a_large_image_is_shrunk_and_counted_at_the_shrunk_size() -> None:
    processed = await process(photo(3000, 2000), "big.png", count_tokens=counted,
                              max_pages=30, max_characters=1000, max_side=1000)
    assert (processed.width, processed.height) == (1000, 667)
    assert processed.pictures[0].mime == "image/jpeg"
    assert "Shrunk from 3000x2000 to 1000x667" in (processed.note or "")
    stored = Image.open(io.BytesIO(base64.b64decode(processed.pictures[0].data)))
    assert stored.size == (1000, 667)


async def test_a_sideways_phone_photo_is_turned_upright() -> None:
    out = io.BytesIO()
    picture = Image.new("RGB", (200, 100), "red")
    exif = Image.Exif()
    exif[0x0112] = 6                      # stored sideways: turn 90 degrees to view
    picture.save(out, "JPEG", exif=exif)
    processed = await process(out.getvalue(), "p.jpg", count_tokens=counted,
                              max_pages=30, max_characters=1000)
    assert (processed.width, processed.height) == (100, 200)


async def test_an_mpo_camera_jpeg_is_accepted_as_a_jpeg() -> None:
    out = io.BytesIO()
    Image.new("RGB", (64, 48), "blue").save(out, "MPO")
    processed = await process(out.getvalue(), "n.jpg", count_tokens=counted,
                              max_pages=30, max_characters=1000)
    assert processed.pictures[0].mime == "image/jpeg"


async def test_a_cut_off_image_is_refused_on_upload() -> None:
    with pytest.raises(AttachmentError, match="corrupt or cut off"):
        await process(photo(400, 300)[:300], "cut.png", count_tokens=counted,
                      max_pages=30, max_characters=1000)


async def test_an_image_with_too_many_pixels_is_refused_before_decoding() -> None:
    with pytest.raises(AttachmentError, match="megapixel"):
        await process(png(400, 300), "a.png", count_tokens=counted, max_pages=30,
                      max_characters=1000, max_pixels=100_000)


async def test_a_header_only_file_is_not_an_image() -> None:
    from tests.attachment_samples import gif

    with pytest.raises(AttachmentError):
        await process(gif(10, 10), "fake.gif", count_tokens=counted,
                      max_pages=30, max_characters=1000)


async def test_control_characters_are_stripped_from_pdf_text() -> None:
    processed = await process(pdf(["hello \x05 world"]), "a.pdf", count_tokens=counted,
                              max_pages=30, max_characters=1000)
    assert "\x05" not in processed.text


def test_the_upload_reply_says_how_many_pictures_but_never_sends_them(
    client: TestClient,
) -> None:
    body = upload(client, png(40, 30)).json()
    assert body["pictures"] == 1 and "data" not in json.dumps(body)


# --- the request -------------------------------------------------------------


class Recorder(StubProvider):
    def __init__(self) -> None:
        super().__init__()
        self.seen: list[ChatCompletionRequest] = []

    async def complete(self, request: ChatCompletionRequest) -> Any:
        self.seen.append(request)
        return await super().complete(request)


def test_a_provider_is_handed_the_pictures_and_not_a_callers_own(
    client: TestClient,
) -> None:
    recorder = Recorder()
    client.app.state.router = router_around(recorder)  # type: ignore[attr-defined]
    attachment = upload(client, png(40, 30)).json()["id"]
    forged = {"mime": "image/png", "data": "Zm9yZ2Vk"}
    response = client.post("/v1/chat/completions", headers=AUTH, json={
        "model": "gpt-4o-mini", "messages": [{"role": "user", "content": "What is this?"}],
        "attachments": [attachment], "images": [forged]})
    assert response.status_code == 200
    images = recorder.seen[0].images
    assert [i.data for i in images] == [base64.b64encode(png(40, 30)).decode()]


def test_a_chat_without_files_carries_no_pictures_even_if_the_caller_sends_some(
    client: TestClient,
) -> None:
    recorder = Recorder()
    client.app.state.router = router_around(recorder)  # type: ignore[attr-defined]
    client.post("/v1/chat/completions", headers=AUTH, json={
        "model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}],
        "images": [{"mime": "image/png", "data": "Zm9yZ2Vk"}]})
    assert recorder.seen[0].images == []


def test_too_many_attachments_says_so(client: TestClient, settings: Settings) -> None:
    ids = [upload(client, png(10 + n, 10)).json()["id"] for n in range(6)]
    response = client.post("/v1/chat/completions", headers=AUTH, json={
        "model": "gpt-4o-mini", "messages": [{"role": "user", "content": "q"}],
        "attachments": ids})
    assert response.status_code == 400
    assert "At most 5 attachments" in response.json()["error"]["message"]


# --- the vendor formats --------------------------------------------------------


def request_with_image() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="m",
        messages=[Message(role="system", content="Be brief."),
                  Message(role="user", content="What is this?")],
        images=[ImagePart(mime="image/png", data="QUJD")],
    )


async def test_openai_gets_an_image_url_part_on_the_last_user_message() -> None:
    sent: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "ok"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        provider = OpenAIClient(http, Settings(_env_file=None, openai_api_key="k"))
        await provider.complete(request_with_image())
    assert sent["messages"][0] == {"role": "system", "content": "Be brief."}
    assert sent["messages"][1]["content"] == [
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
    ]
    assert "images" not in sent and "attachments" not in sent


async def test_anthropic_gets_an_image_block_before_the_text() -> None:
    sent: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        provider = AnthropicClient(http, Settings(_env_file=None, anthropic_api_key="k"))
        await provider.complete(request_with_image())
    assert sent["system"] == "Be brief."
    assert sent["messages"][0]["content"] == [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                     "data": "QUJD"}},
        {"type": "text", "text": "What is this?"},
    ]


async def test_a_request_without_pictures_is_sent_as_plain_text() -> None:
    sent: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "ok"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        await OpenAIClient(http, Settings(_env_file=None, openai_api_key="k")).complete(
            ChatCompletionRequest(model="m", messages=[Message(role="user", content="hi")]))
    assert sent["messages"] == [{"role": "user", "content": "hi"}]
