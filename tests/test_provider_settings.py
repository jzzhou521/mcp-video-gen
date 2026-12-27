"""Requested settings must reach the provider, be adjusted openly, or be refused."""

import base64
import json

import httpx
import pytest

from video_gen import server
from video_gen.providers import veo
from video_gen.providers.ark import ArkVideoProvider
from video_gen.providers.dashscope import DashScopeProvider
from video_gen.providers.minimax import MiniMaxProvider
from video_gen.providers.siliconflow import SiliconFlowProvider
from video_gen.providers.veo import VeoProvider

from test_provider_behavior import call_tool

ACCEPTED = {
    "id": "t",
    "task_id": "t",
    "requestId": "t",
    "name": "operations/1",
    "output": {"task_id": "t"},
    "base_resp": {"status_code": 0},
}


@pytest.fixture
def submit(http, monkeypatch):
    """Call generate_video; return (reply text, request body or None if nothing was sent)."""
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    http.reply(200, json=ACCEPTED)

    def run(provider, **arguments):
        text = call_tool(monkeypatch, provider, "generate_video", prompt="cat", **arguments)
        return text, json.loads(http.requests[-1].content) if http.requests else None

    return run


# --- Ark ----------------------------------------------------------------------


def test_ark_sends_settings_as_request_fields_and_leaves_the_prompt_alone(submit):
    _, body = submit(ArkVideoProvider("key"), aspect_ratio="9:16", duration=10)

    assert (body["ratio"], body["duration"], body["resolution"]) == ("9:16", 10, "720p")
    assert body["content"] == [{"type": "text", "text": "cat"}]


def test_ark_text_to_video_defaults_to_the_documented_16_9(submit):
    assert submit(ArkVideoProvider("key"))[1]["ratio"] == "16:9"


def test_ark_image_to_video_keeps_the_image_shape_unless_a_ratio_is_requested(submit):
    image = "https://cdn.example/portrait.png"

    assert "ratio" not in submit(ArkVideoProvider("key"), image_url=image)[1]
    assert submit(ArkVideoProvider("key"), image_url=image, aspect_ratio="1:1")[1]["ratio"] == "1:1"


@pytest.mark.parametrize("suffix, mime", [(".png", "image/png"), (".JPG", "image/jpeg"), (".webp", "image/webp")])
def test_ark_inlines_a_local_image(submit, tmp_path, suffix, mime):
    path = tmp_path / f"cat{suffix}"
    path.write_bytes(b"pixels")

    _, body = submit(ArkVideoProvider("key"), image_url=str(path))

    encoded = base64.b64encode(b"pixels").decode()
    assert body["content"][1]["image_url"]["url"] == f"data:{mime};base64,{encoded}"


@pytest.mark.parametrize("url", ["https://cdn.example/a.png", "data:image/png;base64,AAAA", "asset://asset-1"])
def test_ark_passes_through_references_it_understands(submit, url):
    _, body = submit(ArkVideoProvider("key"), image_url=url)

    assert body["content"][1]["image_url"]["url"] == url


@pytest.mark.parametrize("name", ["missing.png", "secrets.env"])
def test_ark_refuses_a_path_that_is_not_a_readable_image(submit, tmp_path, name):
    (tmp_path / "secrets.env").write_text("KEY=1")

    text, body = submit(ArkVideoProvider("key"), image_url=str(tmp_path / name))

    assert text.startswith("Failed:")
    assert body is None


def test_ark_refuses_a_gs_uri(submit):
    text, body = submit(ArkVideoProvider("key"), image_url="gs://bucket/cat.png")

    assert text.startswith("Failed:")
    assert body is None


def test_ark_refuses_an_oversized_local_image(submit, tmp_path, monkeypatch):
    from video_gen.providers import ark

    monkeypatch.setattr(ark, "MAX_LOCAL_IMAGE_BYTES", 4)
    path = tmp_path / "cat.png"
    path.write_bytes(b"12345")

    assert submit(ArkVideoProvider("key"), image_url=str(path))[1] is None


# --- DashScope ----------------------------------------------------------------


def test_dashscope_wan27_uses_ratio_and_resolution(submit):
    _, body = submit(DashScopeProvider("key"), model="wan2.7-t2v", aspect_ratio="9:16")

    assert body["parameters"]["ratio"] == "9:16"
    assert body["parameters"]["resolution"] == "720P"
    assert "size" not in body["parameters"]


@pytest.mark.parametrize("ratio, size", [("9:16", "720*1280"), ("1:1", "960*960")])
def test_dashscope_older_models_use_size(submit, ratio, size):
    _, body = submit(DashScopeProvider("key"), model="wan2.6-t2v", aspect_ratio=ratio)

    assert body["parameters"]["size"] == size
    assert "ratio" not in body["parameters"]


# --- MiniMax ------------------------------------------------------------------


@pytest.mark.parametrize("requested, sent", [(5, 6), (6, 6), (7, 10), (10, 10), (15, 10)])
def test_minimax_sends_a_supported_duration(submit, requested, sent):
    text, body = submit(MiniMaxProvider("key"), duration=requested)

    assert body["duration"] == sent
    assert (f"{sent}s" in text) == (requested != sent)


def test_minimax_refuses_an_aspect_ratio_it_cannot_produce(submit):
    text, body = submit(MiniMaxProvider("key"), aspect_ratio="9:16")

    assert text.startswith("Failed:")
    assert "9:16" in text
    assert body is None


# --- SiliconFlow --------------------------------------------------------------


def test_siliconflow_refuses_a_duration_it_cannot_produce(submit):
    text, body = submit(SiliconFlowProvider("key"), duration=10)

    assert text.startswith("Failed:")
    assert "5" in text
    assert body is None


def test_siliconflow_square_uses_a_supported_size(submit):
    assert submit(SiliconFlowProvider("key"), aspect_ratio="1:1")[1]["image_size"] == "960x960"


# --- Veo ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "model, requested, sent",
    [
        ("veo-3.1-fast-generate-001", 5, 6),
        ("veo-3.1-fast-generate-001", 4, 4),
        ("veo-3.0-generate-001", 10, 8),
        ("veo-2.0-generate-001", 5, 5),
        ("veo-2.0-generate-001", 10, 8),
    ],
)
def test_veo_sends_a_supported_duration(submit, model, requested, sent):
    text, body = submit(VeoProvider("project"), model=model, duration=requested)

    assert body["parameters"]["durationSeconds"] == sent
    assert (f"{sent}s" in text) == (requested != sent)


def gcs_api(request):
    if request.url.host == "storage.googleapis.com":
        assert request.headers["authorization"] == "Bearer adc-token"
        assert request.url.raw_path == b"/storage/v1/b/bucket/o/some%2Fdir%2Fclip%201.mp4?alt=media"
        return httpx.Response(200, content=b"mp4-bytes")
    return httpx.Response(
        200,
        json={"done": True, "response": {"videos": [{"gcsUri": "gs://bucket/some/dir/clip 1.mp4"}]}},
    )


def test_veo_downloads_videos_from_the_storage_bucket(http, monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    monkeypatch.setattr(veo, "_get_access_token", lambda: "adc-token")
    http.handler = gcs_api

    call_tool(
        monkeypatch, VeoProvider("project"), "query_video_status", task_id="t", output_directory=str(tmp_path)
    )

    assert [f.read_bytes() for f in tmp_path.iterdir()] == [b"mp4-bytes"]


def test_veo_bucket_download_without_google_sign_in_explains_what_to_do(http, monkeypatch, tmp_path):
    def no_credentials():
        raise RuntimeError("no credentials")

    monkeypatch.setenv("GEMINI_API_KEY", "key")
    monkeypatch.setattr(veo, "_get_access_token", no_credentials)
    http.handler = gcs_api

    text = call_tool(
        monkeypatch, VeoProvider("project"), "query_video_status", task_id="t", output_directory=str(tmp_path)
    )

    assert "gs://bucket/some/dir/clip 1.mp4" in text
    assert "gcloud auth application-default login" in text
    assert list(tmp_path.iterdir()) == []


# --- Output files -------------------------------------------------------------


def test_files_saved_in_the_same_second_do_not_overwrite_each_other(tmp_path):
    paths = {server._save_audio_bytes(str(i).encode(), str(tmp_path), "minimax") for i in range(5)}

    assert len(paths) == 5
    assert sorted(p.read_bytes() for p in tmp_path.iterdir()) == [b"0", b"1", b"2", b"3", b"4"]


def test_videos_downloaded_in_the_same_second_do_not_overwrite_each_other(http, monkeypatch, tmp_path):
    http.reply(200, content=b"mp4-bytes")
    monkeypatch.setattr(
        MiniMaxProvider, "query", lambda self, task_id: _success("https://cdn.example/video.mp4")
    )

    for _ in range(3):
        call_tool(
            monkeypatch, MiniMaxProvider("key"), "query_video_status", task_id="t", output_directory=str(tmp_path)
        )

    assert len(list(tmp_path.iterdir())) == 3


def test_inline_veo_videos_do_not_overwrite_each_other(http, monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "key")
    monkeypatch.setenv("VIDEO_OUTPUT_DIR", str(tmp_path))
    encoded = base64.b64encode(b"mp4-bytes").decode()
    http.reply(200, json={"done": True, "response": {"videos": [{"bytesBase64Encoded": encoded}]}})

    for _ in range(3):
        call_tool(monkeypatch, VeoProvider("project"), "query_video_status", task_id="t")

    assert len(list(tmp_path.iterdir())) == 3


async def _success(url):
    from video_gen.providers import VideoResult

    return VideoResult(task_id="t", status="success", video_url=url)
