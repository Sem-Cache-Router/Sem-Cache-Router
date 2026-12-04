from __future__ import annotations

import time

import httpx

from app.config import Settings, get_settings
from app.models import ChatCompletionRequest, Message, ProviderResponse, Usage
from app.providers.base import LLMProvider, ProviderError
from app.providers.vision import openai_messages

Rates = dict[str, dict[str, float]]

OPENAI_PRICING: Rates = {
    "gpt-4o-mini": {"input": 0.150 / 1_000_000, "output": 0.600 / 1_000_000},
    "gpt-3.5-turbo": {"input": 0.50 / 1_000_000, "output": 1.50 / 1_000_000},
    "gpt-4o": {"input": 2.50 / 1_000_000, "output": 10.00 / 1_000_000},
}

# Approximate list prices in dollars per million tokens. Providers change these, so
# check Google's pricing page before quoting a figure from here.
GEMINI_PRICING: Rates = {
    "gemini-2.5-flash": {"input": 0.30 / 1_000_000, "output": 2.50 / 1_000_000},
    "gemini-2.5-flash-lite": {"input": 0.10 / 1_000_000, "output": 0.40 / 1_000_000},
    "gemini-2.5-pro": {"input": 1.25 / 1_000_000, "output": 10.00 / 1_000_000},
    "gemini-2.0-flash": {"input": 0.10 / 1_000_000, "output": 0.40 / 1_000_000},
}

# A model run on the host's own hardware costs no tokens.
FREE: dict[str, float] = {"input": 0.0, "output": 0.0}


class OpenAIClient(LLMProvider):
    """A client for any endpoint that speaks OpenAI's chat completions protocol.

    OpenAI itself by default. Gemini and Ollama both offer that protocol, so the same
    class serves them under their own name, URL, key and price table, which is what
    lets a request for each be answered side by side.
    """

    name = "openai"

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        settings: Settings | None = None,
        *,
        name: str = "openai",
        base_url: str | None = None,
        api_key: str | None = None,
        pricing: Rates | None = None,
        fallback_rates: dict[str, float] | None = None,
    ) -> None:
        """Hold the HTTP client and read credentials, endpoint and timeout from settings.

        Settings are a parameter so the lifespan hands over the same object the
        rest of the app uses. The fallback to the process wide settings keeps a
        bare OpenAIClient(client) working for anything that already builds one.
        The keyword arguments are for the other vendors; left out, this is OpenAI.
        """
        self.http_client = http_client
        self.settings = settings or get_settings()
        self.name = name
        self._label = "OpenAI" if name == "openai" else name.capitalize()
        self._api_key = api_key if name != "openai" else (api_key or self.settings.openai_api_key)
        if not self._api_key:
            raise ValueError(
                "OPENAI_API_KEY is not set" if name == "openai"
                else f"the {name} provider has no API key"
            )
        self.base_url = (base_url or self.settings.openai_base_url).rstrip("/")

        self.pricing = OPENAI_PRICING if pricing is None else pricing
        self._fallback_rates = fallback_rates or OPENAI_PRICING["gpt-4o-mini"]

    async def complete(self, request: ChatCompletionRequest) -> ProviderResponse:
        start_time = time.monotonic()

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json"
        }

        # attachments is the gateway's own field: its ids mean nothing to a vendor, which
        # rejects a request field it does not know, and what they stand for is already
        # in the messages.
        payload = request.model_dump(exclude_unset=True, exclude={"attachments"})
        if request.images:
            # The pictures are not a request field a vendor knows; they ride inside the
            # last user message, as an image part beside its text.
            payload["messages"] = openai_messages(request)

        try:
            response = await self.http_client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=self.settings.provider_timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as e:
            status_code = e.response.status_code
            raise ProviderError(
                f"{self._label} HTTP error: {e.response.text}",
                provider=self.name,
                status_code=status_code,
            ) from e
        except httpx.RequestError as e:
            raise ProviderError(
                f"{self._label} Network error: {str(e)}",
                provider=self.name,
                status_code=None,
            ) from e

        latency_ms = (time.monotonic() - start_time) * 1000.0

        choice = data["choices"][0]
        usage = data["usage"]

        provider_usage = Usage(
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            total_tokens=usage["total_tokens"]
        )

        cost = self.price_of(provider_usage, model=request.model)

        return ProviderResponse(
            provider=self.name,
            model=request.model,
            message=Message(role=choice["message"]["role"], content=choice["message"]["content"]),
            usage=provider_usage,
            cost_usd=cost,
            finish_reason=choice.get("finish_reason", "stop"),
            latency_ms=latency_ms
        )

    def estimate_tokens(self, messages: list[Message]) -> int:
        characters = sum(len(message.content) for message in messages)
        return max(1, characters // 4)

    def price_of(self, usage: Usage, model: str = "gpt-4o-mini") -> float:
        rates = self.pricing.get(model, self._fallback_rates)
        return (usage.prompt_tokens * rates["input"]) + (usage.completion_tokens * rates["output"])
