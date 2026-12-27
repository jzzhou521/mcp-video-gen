"""Alibaba DashScope / Wan provider (通义万相) - 50s free video quota."""

from __future__ import annotations
import os
import httpx
from . import BaseProvider, VideoResult, status_check_failed

API_BASE = "https://dashscope.aliyuncs.com/api/v1"


class DashScopeProvider(BaseProvider):
    MODELS = {
        "wan2.7-t2v": {"name": "Wan 2.7 T2V", "resolution": "1080p", "pricing": "Per-second"},
        "wan2.6-t2v": {"name": "Wan 2.6 T2V", "resolution": "1080p", "pricing": "Per-second"},
    }

    def __init__(self, api_key: str):
        self.api_key = api_key
        self._default_model = os.getenv("DASHSCOPE_MODEL", "wan2.7-t2v")

    @property
    def name(self) -> str:
        return "dashscope"

    @property
    def description(self) -> str:
        return "Alibaba Wan 2.7 (通义万相) - High quality video generation (up to 1080P, 5-15s)"

    @property
    def free_tier_info(self) -> str:
        return "50 seconds free for new users (valid 90 days)"

    @property
    def models(self) -> dict:
        return self.MODELS

    @property
    def default_model(self) -> str:
        return self._default_model

    async def generate(
        self,
        prompt: str,
        duration: int = 5,
        aspect_ratio: str = "16:9",
        image_url: str | None = None,
        model: str | None = None,
    ) -> VideoResult:
        model = model or self._default_model

        if model.startswith(("wan2.1", "wan2.2", "wan2.5", "wan2.6", "wanx")):
            size_map = {
                "16:9": "1280*720",
                "9:16": "720*1280",
                "1:1": "960*960",
            }
            frame = {"size": size_map.get(aspect_ratio, "1280*720")}
        else:  # Wan 2.7 replaced size with ratio and resolution
            frame = {"ratio": aspect_ratio, "resolution": "720P"}

        body = {
            "model": model,
            "input": {
                "prompt": prompt,
            },
            "parameters": {
                **frame,
                "duration": duration,
                "prompt_extend": True,
            },
        }

        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{API_BASE}/services/aigc/video-generation/video-synthesis",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "X-DashScope-Async": "enable",
                },
                json=body,
                timeout=30.0,
            )
            try:
                data = resp.json()
            except Exception:
                return VideoResult(task_id="", status="failed", error=f"HTTP {resp.status_code}")

            if resp.status_code != 200:
                msg = data.get("message", "") or data.get("error", {}).get("message", "Unknown error")
                return VideoResult(task_id="", status="failed", error=f"DashScope API error: {msg}")

            task_id = data.get("output", {}).get("task_id", "")
            if not task_id:
                return VideoResult(task_id="", status="failed", error="No task_id returned")
            return VideoResult(task_id=task_id, status="processing")

    async def query(self, task_id: str) -> VideoResult:
        async with httpx.AsyncClient() as client:
            resp = await client.get(
                f"{API_BASE}/tasks/{task_id}",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=30.0,
            )
            if resp.status_code != 200:
                return status_check_failed("DashScope", task_id, resp)
            try:
                data = resp.json()
            except Exception:
                return VideoResult(task_id=task_id, status="failed", error=f"HTTP {resp.status_code}")

            output = data.get("output", {})
            task_status = output.get("task_status", "")
            if not task_status:
                return status_check_failed("DashScope", task_id, resp)

            if task_status == "SUCCEEDED":
                video_url = output.get("video_url", "")
                return VideoResult(task_id=task_id, status="success", video_url=video_url)
            elif task_status in ("FAILED", "CANCELED", "UNKNOWN"):
                msg = output.get("message", "Video generation failed")
                return VideoResult(task_id=task_id, status="failed", error=msg)
            else:
                return VideoResult(task_id=task_id, status="processing")
