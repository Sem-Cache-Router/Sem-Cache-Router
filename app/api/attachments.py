# Uploading an image or a PDF so a later chat request can refer to it.
#
# POST /v1/attachments takes the file itself as the request body, with its name in
# the X-Filename header, so no multipart parser is needed. The gateway works out what
# the file is from its first bytes, never from what the caller claims, reads a PDF's
# text or an image's size, counts its tokens, and keeps the result in Redis under the
# SHA-256 of the file. The same file uploaded twice is the same id. A PDF's text is kept,
# never the file. An image is kept, shrunk to a size a model can use, so the model can be
# shown it; a scanned PDF keeps its first few pages the same way.
#
# The chat request then names the ids in `attachments`. Nothing here is served back:
# the reply says what the file is and what it costs, and the text stays on the gateway.

from __future__ import annotations

import re
from typing import Any
from urllib.parse import unquote

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.attachments import AttachmentError, AttachmentStore, process
from app.auth import require_api_key
from app.errors import GatewayError
from app.limiter.estimator import TokenEstimator
from app.models import ErrorCode

router = APIRouter(tags=["attachments"])

_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def clean_filename(raw: str | None) -> str:
    """A file name safe to show and store: no path, no control characters, bounded."""
    name = unquote(raw or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = _CONTROL.sub("", name).strip()
    return name[:120] or "attachment"


def token_counter(request: Request) -> Any:
    """Count tokens with the gateway's own tokenizer when it has one, else by characters."""
    estimator = getattr(request.app.state, "estimator", None) or TokenEstimator()

    def count(text: str) -> tuple[int, bool]:
        return (estimator.count(text), estimator.exact) if text else (0, estimator.exact)

    return count


@router.post("/v1/attachments")
async def upload_attachment(request: Request) -> JSONResponse:
    """Read an uploaded file, count its tokens, keep it, and say what it is."""
    require_api_key(request)
    state = request.app.state
    settings = state.settings

    data = await request.body()
    if not data:
        raise GatewayError(ErrorCode.INVALID_REQUEST, "The upload is empty.", status_code=400)

    try:
        processed = await process(
            data,
            clean_filename(request.headers.get("x-filename")),
            count_tokens=token_counter(request),
            max_pages=settings.max_pdf_pages,
            max_characters=settings.max_pdf_characters,
            max_side=settings.image_max_side,
            max_pixels=settings.image_max_pixels,
            scan_pages=settings.scan_pdf_pages,
        )
    except AttachmentError as exc:
        raise GatewayError(
            ErrorCode.INVALID_REQUEST, exc.message, status_code=415 if exc.unsupported else 400
        ) from exc

    try:
        await AttachmentStore(state.redis, settings.cache_ttl_seconds).put(processed)
    except Exception as exc:
        raise GatewayError(
            ErrorCode.DEPENDENCY_UNAVAILABLE,
            "The store is unreachable, so the file could not be kept.",
            status_code=503,
        ) from exc

    return JSONResponse(processed.summary(), status_code=201)
