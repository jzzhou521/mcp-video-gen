# CLAUDE.md — mcp-video-gen

## Project Overview

Multi-provider MCP server for AI video, speech, music, and transcription. 7 video providers (including Veo img2vid) + 2 TTS + 2 music + STT under one unified interface.

## Architecture

- **Entry**: `src/video_gen/__init__.py` → `server.main()` via asyncio
- **Core**: `src/video_gen/server.py` — 7 MCP tool handlers, provider registry init, download helpers
- **Video Providers**: `src/video_gen/providers/` — one file per provider, all implement `BaseProvider`
- **Audio**: `src/video_gen/audio/` — TTS, music, and STT modules

## Key Design Decisions

- **Registry pattern**: Providers register at import time via `_init_providers()`, gated by env var presence
- **Async two-step**: All video APIs are async — `generate()` returns task_id, `query()` polls until done
- **Veo dual auth**: API key preferred (`?key=`), ADC fallback. Env vars read at call time, not import time.
- **Optional deps**: `google-auth` is in `[project.optional-dependencies]` under `gcp` extra. Import wrapped in `try/except ImportError`.
- **Local file detection**: `query_video_status` checks if `video_url` starts with `/` to skip HTTP download (Veo base64 mode saves locally in `query()`)
- **img2vid**: `BaseProvider.generate()` accepts optional `image_url` param. Providers that use it (Ark, Veo) return `supports_image = True`; `server.py` refuses `image_url` for the rest. Never drop a reference image silently: the user would pay for a video they didn't ask for.
- **Veo reference image boundary**: local files, `gs://` URIs, and public HTTP(S) URLs are accepted. Reject localhost, `.local`, and private/loopback IP-literal URLs; verify TLS; cap local/remote images at 20 MiB.
- **Lyria is synchronous**: Uses `:predict` (not `predictLongRunning`), returns audio inline. Response field is `bytesBase64Encoded` (same as Imagen).
- **Google TTS requires ADC**: Cloud TTS endpoint rejects Vertex AI API keys. Only registered when `google.auth.default()` succeeds.
- **STT module is standalone**: Not a provider class — just an async `transcribe()` function called directly from server.py.

## Provider Patterns

Video providers follow this structure:
1. `__init__` takes API key(s)
2. `generate(prompt, duration, aspect_ratio, image_url)` → `VideoResult(task_id, status="processing")`
3. `query(task_id)` → `VideoResult` with status and video_url

Audio providers:
- TTS: `speak(text, voice_id, speed)` → `AudioResult`
- Music: `generate(prompt, lyrics)` → `AudioResult`
- STT: standalone `transcribe(audio_path, language_code)` → `dict`

## Common Pitfalls

- **uv --extra placement**: `--extra gcp` must come AFTER `run`. `uv --directory /path run --extra gcp video-gen`
- **Veo env vars at import time**: `_get_api_key()` reads env at call time because MCP reconnect may reuse a process started before env changes
- **Lyria response field**: Vertex AI predict returns `bytesBase64Encoded`, NOT `audioContent` as docs suggest
- **Lyria recitation check**: Too-specific music style prompts may trigger copyright protection. Use abstract descriptions.
- **Cloud TTS auth split**: Vertex AI endpoints accept API keys; standalone Cloud APIs (TTS, STT v2) do NOT
- **SiliconFlow URL expiry**: Download URLs expire in 10 minutes, auto-download is critical
- **Status checks must terminate**: return `status_check_failed(...)` for an HTTP error or missing status in `query()`. Falling through to `processing` makes clients poll forever.
- **MiniMax video download**: `query` returns a `file_id`; `/v1/files/retrieve` (needs the API key) returns JSON with `file.download_url`. The failure status is `Fail`.
- **Never ignore a requested setting**: send it, adjust it and say so (`fit_duration` + `VideoResult.note`), or refuse before submitting. MiniMax has no ratio parameter; SiliconFlow has no duration parameter.
- **Ark settings are body fields** (`ratio`, `resolution`, `duration`), not `--flags` in the prompt. Omit `ratio` for image-to-video unless requested, so the image's shape is kept.
- **DashScope sizing differs by model**: Wan 2.1-2.6 take `size`; Wan 2.7 takes `ratio` + `resolution` (and defaults to 1080P if omitted, which costs more).
- **Veo durations**: Veo 3.x accepts only 4, 6 or 8 seconds; Veo 2 accepts 5-8.
- **Veo `gs://` output needs ADC**: `download_source()` uses OAuth even when Vertex AI uses an API key.
- **Output names**: use `files.output_path()`; second-resolution timestamps collide.
- **MiniMax lyrics required**: Music API requires `lyrics` field — defaults to `"[Instrumental]"` if not provided

## Development

```bash
uv sync --extra gcp     # all deps
uv run video-gen        # run server
npx @modelcontextprotocol/inspector uv --directory . run --extra gcp video-gen  # debug
```
