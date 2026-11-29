"""The console: five pages served by the gateway, self contained, and safe with what they show."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.demo import PAGE, PAGES, STATIC

ROUTES = ["/", "/demo", "/savings", "/how-it-works", "/risks", "/evidence"]
SCRIPTS = sorted((STATIC / "js").glob("*.js"))


def script_text() -> str:
    return "\n".join(path.read_text() for path in SCRIPTS)


def test_the_home_page_is_the_first_page() -> None:
    assert PAGE == STATIC / "index.html"
    assert list(PAGES) == ROUTES


@pytest.mark.parametrize("route", ROUTES)
def test_every_page_is_served(client: TestClient, route: str) -> None:
    response = client.get(route)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.text == (STATIC / PAGES[route]).read_text()
    assert '<script type="module"' in response.text


@pytest.mark.parametrize("route", ROUTES)
def test_browsers_are_told_to_check_for_newer_files(client: TestClient, route: str) -> None:
    # A cached old page outlived a redesign once; no-cache makes the browser revalidate.
    assert client.get(route).headers["cache-control"] == "no-cache"


def test_the_stylesheet_and_scripts_are_served_with_no_cache(client: TestClient) -> None:
    for url in ("/static/css/app.css", "/static/js/common.js", "/static/js/try.js"):
        response = client.get(url)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-cache"


def test_the_static_mount_does_not_expose_other_files(client: TestClient) -> None:
    assert client.get("/static/../main.py").status_code == 404
    assert client.get("/static/js/missing.js").status_code == 404


def test_pages_load_their_own_script_and_the_shared_stylesheet() -> None:
    for name in PAGES.values():
        html = (STATIC / name).read_text()
        assert '<link rel="stylesheet" href="/static/css/app.css">' in html
        assert 'id="bar"' in html
        for source in re.findall(r'<script type="module" src="([^"]+)"', html):
            assert (STATIC / source.removeprefix("/static/")).exists()


def test_the_scripts_call_only_endpoints_the_gateway_has() -> None:
    called = set(re.findall(r'(?:fetch|getJSON)\(\s*["`](/[a-z0-9/._-]*)', script_text()))
    assert called == {
        "/v1/chat/completions", "/v1/attachments", "/metrics", "/health", "/admin/cache",
        "/admin/cache/entries", "/config", "/benchmark", "/models",
    }


def test_the_scripts_never_write_a_response_as_markup() -> None:
    # Answers come from a model; written as HTML they could inject script into a page.
    text = script_text()
    for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert forbidden not in text


def test_nothing_is_loaded_from_outside() -> None:
    for name in PAGES.values():
        assert not re.search(r'(src|href)="https?://', (STATIC / name).read_text())
    css = (STATIC / "css" / "app.css").read_text()
    assert "url(http" not in css and "@import" not in css
    assert not re.search(r"""import[^;]*from\s+["']https?://""", script_text())


def test_the_pages_are_not_in_the_api_schema(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert not set(ROUTES) & set(paths)


def test_the_api_still_answers_beside_the_pages(client: TestClient) -> None:
    body = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}
    response = client.post("/v1/chat/completions", json=body,
                           headers={"Authorization": "Bearer demo"})
    assert response.status_code == 200
    assert "semcache_tokens" in response.json()


def test_there_are_no_example_prompts_on_the_try_page() -> None:
    html = PAGE.read_text()
    assert "example" not in html.lower()
    assert 'id="prompt"' in html and 'id="picker"' in html


def test_every_answer_gets_a_receipt_of_estimated_burned_and_saved_tokens() -> None:
    common = (STATIC / "js" / "common.js").read_text()
    for line in ("Estimated before sending", "Burned (billed)", "Saved by the cache"):
        assert line in common
    assert "receipt(" in (STATIC / "js" / "try.js").read_text()
    assert "tokens left" not in (STATIC / "js" / "try.js").read_text().lower()


def test_the_chat_page_has_a_model_picker_and_remembers_nothing_by_default() -> None:
    html = PAGE.read_text()
    assert 'id="model"' in html and 'id="remember"' in html and 'id="skip"' in html
    assert 'id="remember" checked' not in html


def test_the_guided_demo_has_six_steps_and_measured_question_pairs() -> None:
    script = (STATIC / "js" / "demo.js").read_text()
    assert script.count("    label: ") == 6
    pairs = script.split("const PAIRS = [")[1].split("];")[0]
    assert pairs.count('", "') >= 7           # each pair is two questions on one line
    traps = script.split("const TRAPS = [")[1].split("];")[0]
    assert "5 mg" in traps and "50 mg" in traps


def test_the_savings_page_can_summarise_export_and_inspect() -> None:
    html = (STATIC / "savings.html").read_text()
    for part in ("copy-summary", "save-csv", "inspect-key", "inspect-tables"):
        assert f'id="{part}"' in html


def test_the_comparison_skips_the_cache_with_the_standard_header() -> None:
    assert 'headers["Cache-Control"] = "no-cache"' in (STATIC / "js" / "common.js").read_text()


def test_the_shared_header_links_every_page() -> None:
    common = (STATIC / "js" / "common.js").read_text()
    for route in ROUTES:
        assert f'["{route}"' in common


def test_a_failed_answer_can_be_retried_and_a_shared_answer_names_its_model() -> None:
    script = (STATIC / "js" / "try.js").read_text()
    assert "retryRow" in script and '"Retry"' in script
    assert "Answered earlier by" in script and "answeredBy" in script


def test_replies_are_capped_and_the_model_picker_is_locked_while_waiting() -> None:
    common = (STATIC / "js" / "common.js").read_text()
    assert "max_tokens: maxTokens" in common and "maxTokens = replyLimit(model)" in common
    script = (STATIC / "js" / "try.js").read_text()
    assert '$("model").disabled = true' in script and '$("model").disabled = false' in script
    assert '$("model").value = chosenModel()' in script


def test_the_console_asks_for_short_answers_and_the_page_can_opt_out() -> None:
    common = (STATIC / "js" / "common.js").read_text()
    assert "BREVITY" in common and "brief = true" in common and "brief ? [BREVITY] : []" in common


def test_a_hosted_model_gets_more_reply_room_than_a_local_one(tmp_path: Path) -> None:
    """Gemini thinking models spend the cap on hidden reasoning; 300 left a dozen visible words."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    source = (STATIC / "js" / "common.js").read_text()
    start, end = source.index("const LOCAL_REPLY_LIMIT"), source.index("// Small local models")
    module = tmp_path / "limits.mjs"
    module.write_text(source[start:end] + "\nfor (const m of process.argv.slice(2)) "
                      "console.log(m + \" \" + replyLimit(m));\n")

    out = subprocess.run(
        [node, str(module), "llama3.2:1b", "qwen2.5:0.5b", "gemini-3.1-flash-lite", "gpt-4o-mini"],
        capture_output=True, text=True, check=True,
    ).stdout.split("\n")

    assert out[:4] == ["llama3.2:1b 300", "qwen2.5:0.5b 300",
                       "gemini-3.1-flash-lite 1500", "gpt-4o-mini 1500"]
