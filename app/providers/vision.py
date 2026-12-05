# Putting a request's pictures into a vendor's message format.
#
# The gateway carries a message as a string everywhere, so the pictures travel beside the
# messages (ChatCompletionRequest.images) and are joined to the last user message only
# here, at the last moment before a provider call. Each vendor writes an image its own
# way: OpenAI, Gemini's OpenAI compatible endpoint and Ollama take an image_url part with
# a data URI; Anthropic takes an image block with the base64 and its media type.

from __future__ import annotations

from typing import Any

from app.models import ChatCompletionRequest, ImagePart


def sees_pictures(model: str, prefixes: str) -> bool:
    """Whether a model is one that can look at a picture, by the name prefixes configured."""
    name = model.lower()
    return any(name.startswith(p.strip().lower()) for p in prefixes.split(",") if p.strip())


def _last_user(request: ChatCompletionRequest) -> int:
    users = [i for i, m in enumerate(request.messages) if m.role == "user"]
    return users[-1] if users else len(request.messages) - 1


def openai_image_part(image: ImagePart) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": f"data:{image.mime};base64,{image.data}"}}


def anthropic_image_part(image: ImagePart) -> dict[str, Any]:
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": image.mime, "data": image.data},
    }


def openai_messages(request: ChatCompletionRequest) -> list[dict[str, Any]]:
    """The messages as OpenAI style dicts, the last user message carrying the pictures."""
    messages: list[dict[str, Any]] = [m.model_dump() for m in request.messages]
    if request.images:
        target = _last_user(request)
        messages[target]["content"] = [
            {"type": "text", "text": messages[target]["content"]},
            *(openai_image_part(image) for image in request.images),
        ]
    return messages


def anthropic_content(request: ChatCompletionRequest, index: int, text: str) -> Any:
    """The content of message number index: the text, or the text and the pictures."""
    if not request.images or index != _last_user(request):
        return text
    return [*(anthropic_image_part(image) for image in request.images),
            {"type": "text", "text": text}]
