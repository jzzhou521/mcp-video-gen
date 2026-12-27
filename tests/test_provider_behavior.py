"""Provider behavior against a fake HTTP transport (no network, no billing)."""

import asyncio

import httpx
import pytest

from video_gen import providers, server
from video_gen.providers.ark import ArkVideoProvider
from video_gen.providers.dashscope import DashScopeProvider
from video_gen.providers.kling import KlingProvider
from video_gen.providers.minimax import MiniMaxProvider
from video_gen.providers.siliconflow import SiliconFlowProvider
from video_gen.providers.veo import VeoProvider
from video_gen.providers.vidu import ViduProvider

DOWNLOAD_URL = "https://cdn.example/video.mp4?signature=abc"


@pytest.fixture
def http(monkeypatch):
    """Route all httpx traffic to `http.handler` and record the requests."""

    class Http:
        def __init__(self):
            self.requests = []
            self.handler = lambda request: httpx.Response(500)

        def reply(self, status, **kwargs):
            self.handler = lambda request: httpx.Response(status, **kwargs)

    fake = Http()

    def handle(request):
        fake.requests.append(request)
        return fake.handler(request)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handle), **kwargs),
    )
    return fake


def call_tool(monkeypatch, provider, tool, **arguments):
    monkeypatch.setattr(providers, "_providers", {provider.name: provider})
    contents = asyncio.run(
        server.handle_call_tool(tool, {"provider": provider.name, **arguments})
    )
    return "\n".join(content.text for content in contents)


# --- MiniMax download ---------------------------------------------------------


def minimax_api(retrieve_response):
    def handler(request):
        if request.url.path == "/v1/query/video_generation":
            return httpx.Response(
                200,
                json={"status": "Success", "file_id": "42", "base_resp": {"status_code": 0}},
            )
        if request.url.path == "/v1/files/retrieve":
            if request.headers.get("authorization") != "Bearer key":
                return httpx.Response(
                    200, json={"base_resp": {"status_code": 1004, "status_msg": "login fail"}}
                )
            assert request.url.params["file_id"] == "42"
            return retrieve_response
        return httpx.Response(200, content=b"mp4-bytes")

    return handler


def test_minimax_downloads_the_video_rather_than_the_file_metadata(http, monkeypatch, tmp_path):
    http.handler = minimax_api(
        httpx.Response(
            200, json={"file": {"download_url": DOWNLOAD_URL}, "base_resp": {"status_code": 0}}
        )
    )

    text = call_tool(
        monkeypatch,
        MiniMaxProvider("key"),
        "query_video_status",
        task_id="t",
        output_directory=str(tmp_path),
    )

    assert DOWNLOAD_URL in text
    assert [f.read_bytes() for f in tmp_path.iterdir()] == [b"mp4-bytes"]


def test_minimax_does_not_send_the_api_key_to_the_download_host(http, monkeypatch, tmp_path):
    http.handler = minimax_api(httpx.Response(200, json={"file": {"download_url": DOWNLOAD_URL}}))

    call_tool(
        monkeypatch,
        MiniMaxProvider("key"),
        "query_video_status",
        task_id="t",
        output_directory=str(tmp_path),
    )

    assert http.requests[-1].url.host == "cdn.example"
    assert "authorization" not in http.requests[-1].headers


@pytest.mark.parametrize(
    "retrieve_response",
    [
        httpx.Response(200, json={"base_resp": {"status_code": 1004, "status_msg": "lookup broke"}}),
        httpx.Response(500, json={"message": "lookup broke"}),
        httpx.Response(200, json={"file": {}, "base_resp": {"status_code": 0}}),
        httpx.Response(200, json={"file": None}),
        httpx.Response(502, text="<html>bad gateway</html>"),
    ],
    ids=["api-error", "http-error", "no-url", "null-file", "not-json"],
)
def test_minimax_file_lookup_failure_is_reported(http, retrieve_response):
    http.handler = minimax_api(retrieve_response)

    result = asyncio.run(MiniMaxProvider("key").query("t"))

    assert result.status == "failed"
    assert "42" in result.error


# --- Reference images ---------------------------------------------------------

TEXT_ONLY = [
    KlingProvider("ak", "s" * 32),
    MiniMaxProvider("key"),
    DashScopeProvider("key"),
    SiliconFlowProvider("key"),
    ViduProvider("key"),
]


@pytest.mark.parametrize("provider", TEXT_ONLY, ids=lambda p: p.name)
def test_text_only_provider_refuses_a_reference_image_without_submitting(
    http, monkeypatch, provider
):
    text = call_tool(
        monkeypatch,
        provider,
        "generate_video",
        prompt="cat",
        image_url="https://cdn.example/cat.png",
    )

    assert text.startswith("Failed:")
    assert "image" in text
    assert http.requests == []


def test_veo_refuses_to_submit_when_the_reference_image_cannot_be_loaded(
    http, monkeypatch, tmp_path
):
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    http.reply(200, json={"name": "operations/1"})

    text = call_tool(
        monkeypatch,
        VeoProvider("project"),
        "generate_video",
        prompt="cat",
        image_url=str(tmp_path / "missing.png"),
    )

    assert text.startswith("Failed:")
    assert "image" in text
    assert http.requests == []


@pytest.mark.parametrize("provider", [ArkVideoProvider("key"), VeoProvider("project")], ids=lambda p: p.name)
def test_image_capable_provider_still_submits_the_reference_image(
    http, monkeypatch, tmp_path, provider
):
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    http.handler = lambda request: (
        httpx.Response(200, content=b"png", headers={"content-type": "image/png"})
        if request.method == "GET"
        else httpx.Response(200, json={"id": "t", "name": "operations/1"})
    )

    text = call_tool(
        monkeypatch,
        provider,
        "generate_video",
        prompt="cat",
        image_url="https://cdn.example/cat.png",
    )

    assert "submitted" in text
    assert b'"image' in http.requests[-1].content


# --- Polling ------------------------------------------------------------------

POLLING = [
    MiniMaxProvider("key"),
    DashScopeProvider("key"),
    SiliconFlowProvider("key"),
    ViduProvider("key"),
]


@pytest.mark.parametrize("provider", POLLING, ids=lambda p: p.name)
@pytest.mark.parametrize(
    "body",
    [{"message": "bad key"}, {"error": {"message": "bad key"}}, "bad key"],
    ids=["message", "nested-error", "bare-string"],
)
def test_http_error_while_polling_is_reported(http, provider, body):
    http.reply(401, json=body)

    result = asyncio.run(provider.query("t"))

    assert result.status == "failed"
    assert "401" in result.error
    assert "bad key" in result.error


@pytest.mark.parametrize("provider", POLLING, ids=lambda p: p.name)
def test_failed_status_check_warns_against_regenerating(http, provider):
    """The task may still be running, and a second submission is billed again."""
    http.reply(503, json={"message": "busy"})

    result = asyncio.run(provider.query("t"))

    assert "may still be running" in result.error


@pytest.mark.parametrize("provider", POLLING, ids=lambda p: p.name)
def test_response_without_a_task_status_is_reported(http, provider):
    http.reply(200, json={})

    assert asyncio.run(provider.query("t")).status == "failed"


@pytest.mark.parametrize(
    "provider, body",
    [
        (MiniMaxProvider("key"), {"status": "Fail", "base_resp": {"status_code": 0}}),
        (DashScopeProvider("key"), {"output": {"task_status": "CANCELED"}}),
    ],
    ids=["minimax-Fail", "dashscope-CANCELED"],
)
def test_terminal_failure_status_stops_polling(http, provider, body):
    http.reply(200, json=body)

    assert asyncio.run(provider.query("t")).status == "failed"


@pytest.mark.parametrize(
    "provider, body",
    [
        (MiniMaxProvider("key"), {"status": "Processing", "base_resp": {"status_code": 0}}),
        (DashScopeProvider("key"), {"output": {"task_status": "RUNNING"}}),
        (SiliconFlowProvider("key"), {"status": "InProgress"}),
        (ViduProvider("key"), {"state": "processing"}),
    ],
    ids=lambda value: getattr(value, "name", ""),
)
def test_running_task_is_still_processing(http, provider, body):
    http.reply(200, json=body)

    assert asyncio.run(provider.query("t")).status == "processing"
