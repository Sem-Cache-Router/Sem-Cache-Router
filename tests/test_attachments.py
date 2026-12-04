"""Reading images and PDFs: sizes from headers, the image token rule, and PDF text."""

from __future__ import annotations

import pytest

from app.attachments import (
    AttachmentError,
    file_id,
    image_size,
    image_tokens,
    process,
    read_pdf,
)
from tests.attachment_samples import (
    encrypted_pdf,
    gif,
    jpeg,
    pdf,
    png,
    webp_extended,
    webp_lossless,
    webp_lossy,
)


@pytest.mark.parametrize(
    ("data", "size"),
    [
        (png(300, 200), (300, 200)),
        (png(1, 1), (1, 1)),
        (gif(40, 30), (40, 30)),
        (jpeg(640, 480), (640, 480)),
        (jpeg(640, 480, tables=True), (640, 480)),
        (webp_lossy(320, 240), (320, 240)),
        (webp_lossless(321, 241), (321, 241)),
        (webp_extended(1000, 700), (1000, 700)),
    ],
)
def test_the_size_of_each_format_is_read_from_its_header(
    data: bytes, size: tuple[int, int]
) -> None:
    assert image_size(data) == size


@pytest.mark.parametrize(
    "data",
    [b"", b"hello", b"\x89PNG\r\n\x1a\n", png(0, 5), gif(0, 0), b"\xff\xd8\xff", b"RIFF....WEBP",
     b"\xff\xd8" + b"\x00" * 10, pdf(["x"])],
)
def test_anything_else_has_no_size(data: bytes) -> None:
    assert image_size(data) is None


def test_a_truncated_jpeg_does_not_crash() -> None:
    assert image_size(jpeg(640, 480)[:12]) is None


@pytest.mark.parametrize(
    ("width", "height", "tokens"),
    [
        (512, 512, 255),       # one tile
        (100, 100, 255),       # small images still cost a whole tile
        (1024, 1024, 765),     # OpenAI's documented example
        (2048, 4096, 1105),    # OpenAI's documented example
        (800, 600, 765),
        (4000, 3000, 765),     # scaled down to fit before tiling
        (513, 512, 425),       # one pixel over a tile edge costs another tile
        (100, 4000, 765),      # too tall: fitted to 2048 first, which a thin image needs
        (4000, 100, 765),
    ],
)
def test_image_tokens_follow_the_published_tile_rule(width: int, height: int, tokens: int) -> None:
    assert image_tokens(width, height) == tokens


def test_the_same_bytes_are_the_same_id_and_different_bytes_are_not() -> None:
    assert file_id(png(10, 10)) == file_id(png(10, 10))
    assert file_id(png(10, 10)) != file_id(png(10, 11))
    assert len(file_id(b"x")) == 64


def test_pdf_text_is_read_page_by_page() -> None:
    result = read_pdf(pdf(["Refunds within 30 days", "Contact support"]),
                      max_pages=30, max_characters=1000)
    assert result.pages == 2 and not result.truncated
    assert "Refunds within 30 days" in result.text and "Contact support" in result.text


def test_pdf_reading_stops_at_the_page_cap_and_says_so() -> None:
    result = read_pdf(pdf([f"page number {n}" for n in range(5)]), max_pages=2, max_characters=1000)
    assert result.pages == 5 and result.truncated
    assert "page number 1" in result.text and "page number 2" not in result.text


def test_pdf_reading_stops_at_the_character_cap_and_says_so() -> None:
    result = read_pdf(pdf(["a" * 80, "b" * 80]), max_pages=30, max_characters=100)
    assert result.truncated and len(result.text) <= 100


def test_a_pdf_with_no_text_layer_has_empty_text() -> None:
    result = read_pdf(pdf(["", ""]), max_pages=30, max_characters=1000)
    assert result.pages == 2 and result.text == ""


@pytest.mark.parametrize("data", [b"%PDF-1.4\nnot really a pdf", b"%PDF-", pdf(["x"])[:60]])
def test_a_broken_pdf_is_refused_with_a_reason(data: bytes) -> None:
    with pytest.raises(AttachmentError, match="PDF"):
        read_pdf(data, max_pages=30, max_characters=1000)


def counted(text: str) -> tuple[int, bool]:
    return len(text.split()), True


async def test_process_a_pdf_counts_its_text_tokens_and_keeps_the_text() -> None:
    processed = await process(pdf(["one two three four"]), "policy.pdf", count_tokens=counted,
                              max_pages=30, max_characters=1000)
    assert (processed.kind, processed.filename, processed.pages) == ("pdf", "policy.pdf", 1)
    assert processed.tokens == 4 and processed.estimated is False
    assert "one two three four" in processed.text and processed.note is None
    assert "text" not in processed.summary()


async def test_process_flags_a_pdf_counted_by_the_character_rule_as_estimated() -> None:
    processed = await process(pdf(["some words"]), "a.pdf", count_tokens=lambda t: (3, False),
                              max_pages=30, max_characters=1000)
    assert processed.estimated is True


async def test_process_says_when_a_pdf_has_no_text_layer() -> None:
    processed = await process(pdf([""]), "scan.pdf", count_tokens=counted,
                              max_pages=30, max_characters=1000)
    # Its page is drawn as an image for the model, and that is what it costs.
    assert "scanned" in (processed.note or "") and len(processed.pictures) == 1
    assert processed.tokens == processed.picture_tokens > 0


async def test_a_scanned_pdf_with_the_feature_off_shows_the_model_nothing() -> None:
    processed = await process(pdf([""]), "scan.pdf", count_tokens=counted,
                              max_pages=30, max_characters=1000, scan_pages=0)
    assert processed.pictures == [] and processed.tokens == 0
    assert "sees nothing" in (processed.note or "")


async def test_process_says_when_a_pdf_was_cut_short() -> None:
    processed = await process(pdf(["a", "b", "c"]), "long.pdf", count_tokens=counted,
                              max_pages=1, max_characters=1000)
    assert processed.truncated and "first 1 pages" in (processed.note or "")


async def test_process_an_image_is_an_estimate_from_its_size() -> None:
    processed = await process(png(1024, 1024), "photo.png", count_tokens=counted,
                              max_pages=30, max_characters=1000)
    assert (processed.kind, processed.width, processed.height) == ("image", 1024, 1024)
    assert processed.tokens == 765 and processed.estimated is True and processed.text == ""


@pytest.mark.parametrize("data", [b"just some text", b"\x00\x01\x02", b"GIF89a"])
async def test_process_refuses_what_it_does_not_understand(data: bytes) -> None:
    with pytest.raises(AttachmentError) as caught:
        await process(data, "x.bin", count_tokens=counted, max_pages=30, max_characters=1000)
    assert caught.value.unsupported is True


def test_an_encrypted_pdf_is_refused_with_a_reason() -> None:
    with pytest.raises(AttachmentError, match="encrypted"):
        read_pdf(encrypted_pdf(), max_pages=30, max_characters=1000)


async def test_the_summary_carries_a_short_preview_of_a_pdf_and_none_of_an_image() -> None:
    long_text = "word " * 400
    processed = await process(pdf([long_text]), "long.pdf", count_tokens=counted,
                              max_pages=30, max_characters=5000)
    preview = processed.summary()["preview"]
    assert isinstance(preview, str) and preview.startswith("word word")
    assert 0 < len(preview) <= 600
    assert "text" not in processed.summary()
    image = await process(png(4, 4), "tiny.png", count_tokens=counted, max_pages=30,
                          max_characters=1000)
    assert image.summary()["preview"] == ""
