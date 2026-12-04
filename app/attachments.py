# Uploaded images and PDFs: what they are, and what they cost in tokens.
#
# Holds:
#   image_size(), the width and height read from a PNG, JPEG, GIF or WebP header
#   image_tokens(), what a vision model charges for an image of that size
#   read_pdf(), the text of a PDF, with a page cap and a character cap
#   Processed, the result for one file, and AttachmentStore, which keeps it in Redis
#
# Why files are uploaded first and then referenced: every layer of the gateway
# treats a message as a plain string, the cache key, the embedding, the token
# estimate and both provider adapters. A PDF therefore becomes text appended to
# the question, and flows through all of that unchanged. An image cannot become
# text, so it is represented by a short description that carries its hash, which
# puts its identity in the cache key.
#
# The text stand-in is not all a provider gets. The pixels are kept too (see Picture) and
# travel beside the messages, so a vision model is shown the image in its own vendor's
# format. A scanned PDF has no text to read, so its first pages are rendered to images
# and shown the same way.
#
# Why a type is decided from the header first and Pillow only afterwards: the header
# says cheaply what a file claims to be, so anything else is refused without decoding it.
# Pillow then decodes what passed, which catches a cut off or corrupt file here rather
# than at the provider, and shrinks a large picture to what a model can use, which keeps
# a phone photo inside the size cap and Redis. A pixel cap runs before any decoding, so
# a small file that expands to a huge picture is refused.
#
# The image token figure is OpenAI's published tile rule applied to the size of the
# image the model is shown. It is an estimate of what a vision model would charge, not
# what any provider billed, and it is flagged as one everywhere it is shown. The stub
# and the mock cannot see pixels.

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import math
import re
import struct
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel
from redis.asyncio import Redis

from app.models import AttachmentTokens, ImagePart, Message

# Counts the tokens of a text and says whether the count is exact (a real tokenizer)
# or the character rule it falls back to.
TokenCounter = Callable[[str], tuple[int, bool]]

STORE_PREFIX = "semcache:att:v1:"

# OpenAI's published rule for high detail images: fit inside 2048 by 2048, scale the
# shortest side down to 768, then charge 170 tokens for each 512 pixel tile plus 85.
BASE_IMAGE_TOKENS = 85
TOKENS_PER_TILE = 170
TILE = 512
FIT_LIMIT = 2048
SHORT_SIDE = 768

PDF_MAGIC = b"%PDF-"

# An image already this small, and within the side limit, is kept as uploaded.
KEEP_BYTES = 1_048_576
# MPO is a JPEG with extra frames appended, which Nikon and other cameras write; the first
# frame is an ordinary JPEG, so it is treated as one and re-encoded to drop the rest.
_MIME = {"PNG": "image/png", "JPEG": "image/jpeg", "MPO": "image/jpeg", "GIF": "image/gif",
         "WEBP": "image/webp"}
EXIF_ORIENTATION = 0x0112

# Control characters other than newline and tab, which some fonts leave in extracted text.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

# How much of a PDF's text is returned to the caller, so a page can show that the file
# was actually read. The full text stays in the store.
PREVIEW_CHARACTERS = 600


class AttachmentError(Exception):
    """A file the gateway cannot use, with a reason fit to show the caller."""

    def __init__(self, message: str, *, unsupported: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.unsupported = unsupported


class Picture(BaseModel):
    """An image as it is shown to a model: base64 bytes, MIME type and size in pixels."""

    mime: str
    data: str
    width: int
    height: int


class Processed(BaseModel):
    """One uploaded file, as the gateway keeps it.

    text is only for PDFs. pictures are an image itself, or the first pages of a scanned
    PDF; picture_tokens is what showing them to a vision model costs, and is part of
    tokens.
    """

    id: str
    kind: Literal["image", "pdf"]
    filename: str
    bytes: int
    tokens: int
    estimated: bool
    width: int | None = None
    height: int | None = None
    pages: int | None = None
    truncated: bool = False
    note: str | None = None
    text: str = ""
    pictures: list[Picture] = []
    picture_tokens: int = 0

    def summary(self) -> dict[str, object]:
        """What the caller is told: everything except the text and pixels, plus a text preview."""
        summary = self.model_dump(exclude={"text", "pictures"})
        summary["preview"] = " ".join(self.text[:PREVIEW_CHARACTERS].split())
        summary["pictures"] = len(self.pictures)
        return summary


def file_id(data: bytes) -> str:
    """The identity of a file: the SHA-256 of its bytes, so the same file is the same id."""
    return hashlib.sha256(data).hexdigest()


# --- images -----------------------------------------------------------------


def image_size(data: bytes) -> tuple[int, int] | None:
    """The (width, height) of a PNG, JPEG, GIF or WebP, or None if it is none of them."""
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        width, height = struct.unpack(">II", data[16:24])
        return _valid(width, height)
    if data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 10:
        width, height = struct.unpack("<HH", data[6:10])
        return _valid(width, height)
    if data.startswith(b"\xff\xd8"):
        return _jpeg_size(data)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return _webp_size(data)
    return None


def _valid(width: int, height: int) -> tuple[int, int] | None:
    return (width, height) if width > 0 and height > 0 else None


def _jpeg_size(data: bytes) -> tuple[int, int] | None:
    """Walk the JPEG segments to the first start-of-frame marker, which holds the size."""
    position = 2
    while position + 4 <= len(data):
        if data[position] != 0xFF:
            return None
        marker = data[position + 1]
        position += 2
        if marker == 0xFF:           # fill byte
            position -= 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:   # markers with no length
            continue
        if position + 2 > len(data):
            return None
        length = struct.unpack(">H", data[position:position + 2])[0]
        if marker in range(0xC0, 0xD0) and marker not in (0xC4, 0xC8, 0xCC):
            if position + 7 > len(data):
                return None
            height, width = struct.unpack(">HH", data[position + 3:position + 7])
            return _valid(width, height)
        position += length
    return None


def _webp_size(data: bytes) -> tuple[int, int] | None:
    kind = data[12:16]
    if kind == b"VP8 " and len(data) >= 30:                      # lossy
        width, height = struct.unpack("<HH", data[26:30])
        return _valid(width & 0x3FFF, height & 0x3FFF)
    if kind == b"VP8L" and len(data) >= 25 and data[20] == 0x2F:  # lossless
        bits = struct.unpack("<I", data[21:25])[0]
        return _valid((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1)
    if kind == b"VP8X" and len(data) >= 30:                      # extended
        width = int.from_bytes(data[24:27], "little") + 1
        height = int.from_bytes(data[27:30], "little") + 1
        return _valid(width, height)
    return None


def image_tokens(width: int, height: int) -> int:
    """What a vision model charges for an image of this size, by OpenAI's published rule."""
    wide, high = float(width), float(height)
    if max(wide, high) > FIT_LIMIT:
        scale = FIT_LIMIT / max(wide, high)
        wide, high = wide * scale, high * scale
    if min(wide, high) > SHORT_SIDE:
        scale = SHORT_SIDE / min(wide, high)
        wide, high = wide * scale, high * scale
    tiles = math.ceil(wide / TILE) * math.ceil(high / TILE)
    return BASE_IMAGE_TOKENS + TOKENS_PER_TILE * tiles


def prepare_image(
    data: bytes, *, max_side: int, max_pixels: int
) -> tuple[bytes, str, int, int, str | None]:
    """Decode an image fully, shrinking it to fit max_side. CPU bound: run it in a thread.

    Returns (bytes, MIME type, width, height, note). The original bytes are kept when
    they already fit and are small, so a normal file is not re-encoded. Raises
    AttachmentError for a file that is cut off, corrupt or too large in pixels.
    """
    from PIL import Image, ImageOps

    claimed = image_size(data)
    if claimed is not None and claimed[0] * claimed[1] > max_pixels:
        raise AttachmentError(
            f"That image is {claimed[0]}x{claimed[1]} pixels, more than the "
            f"{max_pixels // 1_000_000} megapixel limit."
        )
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()                       # the whole file, so a cut off one fails here
            format_name = image.format or ""
            width, height = image.size
            mime = _MIME.get(format_name)
            if mime is None:
                raise AttachmentError(
                    "Only PNG, JPEG, GIF, WebP and PDF files are supported.", unsupported=True
                )
            # A phone photo is often stored sideways with a tag saying how to turn it. A
            # model does not read the tag, and re-encoding drops it, so turn it here.
            turned = image.getexif().get(EXIF_ORIENTATION, 1) not in (0, 1)
            if (max(width, height) <= max_side and len(data) <= KEEP_BYTES
                    and not turned and format_name != "MPO"):
                return data, mime, width, height, None
            source = ImageOps.exif_transpose(image) if turned else image
            width, height = source.size
            scale = min(1.0, max_side / max(width, height))
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            shrunk = source.convert("RGBA" if _has_alpha(source) else "RGB")
            if size != (width, height):
                shrunk = shrunk.resize(size, Image.Resampling.LANCZOS)
            out = io.BytesIO()
            if shrunk.mode == "RGBA":
                shrunk.save(out, "PNG", optimize=True)
                mime = "image/png"
            else:
                shrunk.save(out, "JPEG", quality=85, optimize=True)
                mime = "image/jpeg"
    except AttachmentError:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise AttachmentError(
            "That image could not be decoded; it may be corrupt or cut off."
        ) from exc
    note = (
        f"Shrunk from {width}x{height} to {size[0]}x{size[1]} to fit what a model can use."
        if size != (width, height) else None
    )
    return out.getvalue(), mime, size[0], size[1], note


def _has_alpha(image: object) -> bool:
    mode = getattr(image, "mode", "")
    return mode in ("RGBA", "LA", "PA") or (
        mode == "P" and "transparency" in getattr(image, "info", {})
    )


def picture_of(data: bytes, mime: str, width: int, height: int) -> Picture:
    return Picture(mime=mime, data=base64.b64encode(data).decode("ascii"), width=width,
                   height=height)


# --- PDFs -------------------------------------------------------------------


class PdfText(BaseModel):
    """The text of a PDF and how much of it was read."""

    pages: int
    text: str
    truncated: bool


def read_pdf(data: bytes, *, max_pages: int, max_characters: int) -> PdfText:
    """Extract the text of the first max_pages pages, up to max_characters characters.

    CPU bound, so callers on the event loop run it in a thread. Raises AttachmentError
    for a file pypdf cannot read or one that is encrypted.
    """
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise AttachmentError("That PDF is encrypted, so its text cannot be read.")
        total = len(reader.pages)
        parts: list[str] = []
        length = 0
        truncated = total > max_pages
        for page in reader.pages[:max_pages]:
            text = _CONTROL.sub("", page.extract_text() or "").strip()
            if length + len(text) > max_characters:
                parts.append(text[: max(0, max_characters - length)])
                truncated = True
                break
            parts.append(text)
            length += len(text) + 2
    except AttachmentError:
        raise
    except (PyPdfError, ValueError, KeyError, TypeError, AssertionError) as exc:
        raise AttachmentError("That file could not be read as a PDF.") from exc
    joined = "\n\n".join(part for part in parts if part)
    return PdfText(pages=total, text=joined, truncated=truncated)


def render_pages(
    data: bytes, *, count: int, max_side: int
) -> list[tuple[bytes, str, int, int]]:
    """The first count pages of a PDF as JPEGs no larger than max_side. Thread work.

    Returns an empty list if the pages cannot be drawn, so a scanned PDF that will not
    render is still accepted and simply shows the model nothing.
    """
    if count <= 0:
        return []
    import pypdfium2 as pdfium

    pages: list[tuple[bytes, str, int, int]] = []
    try:
        document = pdfium.PdfDocument(data)
        try:
            for index in range(min(count, len(document))):
                page = document[index]
                width, height = page.get_size()
                scale = min(2.0, max_side / max(width, height, 1.0))
                picture = page.render(scale=scale).to_pil().convert("RGB")
                out = io.BytesIO()
                picture.save(out, "JPEG", quality=80, optimize=True)
                pages.append((out.getvalue(), "image/jpeg", picture.width, picture.height))
        finally:
            document.close()
    except Exception:                              # noqa: BLE001 - any failure means no pictures
        return pages
    return pages


# --- one file ---------------------------------------------------------------


async def process(
    data: bytes,
    filename: str,
    *,
    count_tokens: TokenCounter,
    max_pages: int,
    max_characters: int,
    max_side: int = 1568,
    max_pixels: int = 50_000_000,
    scan_pages: int = 3,
) -> Processed:
    """Work out what a file is and what it costs, or raise AttachmentError."""
    identity = file_id(data)
    if data.startswith(PDF_MAGIC):
        pdf = await asyncio.to_thread(
            read_pdf, data, max_pages=max_pages, max_characters=max_characters
        )
        tokens, exact = count_tokens(pdf.text)
        note = None
        pictures: list[Picture] = []
        picture_tokens = 0
        if not pdf.text:
            rendered = await asyncio.to_thread(
                render_pages, data, count=min(scan_pages, pdf.pages), max_side=max_side
            )
            pictures = [picture_of(*page) for page in rendered]
            picture_tokens = sum(image_tokens(p.width, p.height) for p in pictures)
            tokens += picture_tokens
            exact = False
            if pictures:
                note = (
                    f"No text layer: this looks like a scanned PDF, so its first "
                    f"{len(pictures)} of {pdf.pages} pages are shown to the model as images."
                )
            else:
                note = "No text layer, and its pages could not be drawn, so the model sees nothing."
        elif pdf.truncated:
            note = f"Only the first {max_pages} pages or {max_characters} characters were read."
        return Processed(
            id=identity, kind="pdf", filename=filename, bytes=len(data), tokens=tokens,
            estimated=not exact, pages=pdf.pages, truncated=pdf.truncated, note=note,
            text=pdf.text, pictures=pictures, picture_tokens=picture_tokens,
        )
    if image_size(data) is not None:
        kept, mime, width, height, shrunk = await asyncio.to_thread(
            prepare_image, data, max_side=max_side, max_pixels=max_pixels
        )
        tokens = image_tokens(width, height)
        return Processed(
            id=identity, kind="image", filename=filename, bytes=len(data),
            tokens=tokens, estimated=True, width=width, height=height,
            note=(shrunk + " " if shrunk else "")
            + "Token count estimated with the published image tile rule.",
            pictures=[picture_of(kept, mime, width, height)], picture_tokens=tokens,
        )
    raise AttachmentError(
        "Only PNG, JPEG, GIF, WebP and PDF files are supported.", unsupported=True
    )


# --- attached to one request -----------------------------------------------


def scope_of(ids: list[str]) -> str:
    """A short name for a set of files, the same whatever order they were attached in."""
    if not ids:
        return ""
    return hashlib.sha256("\n".join(sorted(set(ids))).encode()).hexdigest()[:16]


def system_scope(messages: list[Message]) -> str:
    """A short name for the instructions a conversation carries, empty when it has none.

    Instructions decide whether two requests may share an answer, but they are not what
    the question is about, so they travel as scope and are kept out of the embedding.
    """
    system = [" ".join(m.content.split()) for m in messages if m.role == "system"]
    if not system:
        return ""
    return hashlib.sha256("\n".join(system).encode()).hexdigest()[:16]


def combine_scopes(files: str, system: str) -> str:
    """The one scope string a semantic entry is filed under: files first, then instructions."""
    return f"{files}:{system}" if system else files


def augment(messages: list[Message], files: list[Processed]) -> list[Message]:
    """The conversation with each file written into its last user message.

    A PDF's text follows the question under a header; an image, which cannot become
    text, is described by its size and the start of its hash, which puts its identity
    in the cache key. The question always comes first, so a provider that sees only
    text, and the stub, can tell it from the attachments.
    """
    if not files:
        return messages
    blocks = []
    for number, file in enumerate(files, start=1):
        if file.kind == "pdf":
            body = file.text or (
                f"(no text layer; the first {len(file.pictures)} pages are attached as images)"
                if file.pictures else "(no readable text)"
            )
            header = f"[Attachment {number}: {file.filename}, PDF, {file.pages} pages]"
            blocks.append(f"{header}\n{body}")
        else:
            blocks.append(
                f"[Attachment {number}: {file.filename}, image {file.width}x{file.height}, "
                f"id {file.id[:12]}]"
            )
    target = max(
        (i for i, m in enumerate(messages) if m.role == "user"), default=len(messages) - 1
    )
    extended = list(messages)
    extended[target] = Message(
        role=messages[target].role,
        content=messages[target].content + "\n\n" + "\n\n".join(blocks),
    )
    return extended


@dataclass(frozen=True)
class Attached:
    """The files a request refers to, and the question as the user asked it.

    question is the conversation before the files were written into it. The semantic
    tier embeds that, not the augmented text: a document would swamp the few words of
    the question in the embedding, and two different questions about one document
    would look alike. scope names the files, so a semantic hit can only come from an
    entry made with the same files.
    """

    files: list[Processed]
    question: list[Message]
    scope: str

    @property
    def image_tokens(self) -> int:
        return sum(file.picture_tokens for file in self.files)

    def pictures(self) -> list[ImagePart]:
        """Every picture to show the model, in the order the files were attached."""
        return [ImagePart(mime=p.mime, data=p.data) for f in self.files for p in f.pictures]

    def listing(self) -> list[AttachmentTokens]:
        return [
            AttachmentTokens(id=f.id, name=f.filename, kind=f.kind, tokens=f.tokens,
                             estimated=f.estimated)
            for f in self.files
        ]


# --- storage ----------------------------------------------------------------


class AttachmentStore:
    """Processed files in Redis under their content hash, for as long as a cache entry lives."""

    def __init__(self, redis: Redis, ttl_seconds: int) -> None:
        self._redis = redis
        self._ttl = ttl_seconds

    async def put(self, processed: Processed) -> None:
        await self._redis.set(
            f"{STORE_PREFIX}{processed.id}", processed.model_dump_json(), ex=self._ttl
        )

    async def get(self, attachment_id: str) -> Processed | None:
        raw = await self._redis.get(f"{STORE_PREFIX}{attachment_id}")
        return Processed.model_validate_json(raw) if raw else None
