"""MiniMax Hailuo provider (海螺) - Paid video generation."""

from __future__ import annotations
import os
import httpx
from . import BaseProvider, VideoResult, fit_duration, status_check_failed


class MiniMaxProvider(BaseProvider):
    MODELS = {
        "MiniMax-Hailuo-2.3": {"name": "Hailuo 2.3", "resolution": "1080p", "pricing": "~$0.10-0.52/video"},
        "MiniMax-Hailuo-02": {"name": "Hailuo 02", "resolution": "768p", "pricing": "~$0.05-0.26/video"},
    }

    def __init__(self, api_key: str, api_host: str = "https://api.minimax.chat"):
        self.api_key = api_key
        self.api_host = api_host
        self._default_video_model = os.getenv("MINIMAX_VIDEO_MODEL", "MiniMax-Hailuo-2.3")

    @property
    def name(self) -> str:
        return "minimax"

    @property
    def description(self) -> str:
        return "MiniMax Hailuo 2.3 - High quality video generation (up to 1080P, 6-10s)"

    @property
    def free_tier_info(self) -> str:
        return "Paid. ~$0.10/video (512P 6s) to ~$0.52/video (1080P 6s)"

    @property
    def models(self) -> dict:
        return self.MODELS

    @property
    def default_model(self) -> str:
        return self._default_video_model

    async def generate(
        self,
        prompt: str,
        duration: int = 6,
        aspect_ratio: str = "16:9",
        image_url: str | None = None,
        model: str | None = None,
    ) -> VideoResult:
        model = model or self._default_video_model

        if aspect_ratio != "16:9":
            return VideoResult(
                task_id="",
                status="failed",
                error=f"MiniMax text-to-video only produces 16:9, not {aspect_ratio}. Nothing was submitted.",
            )
        duration, note = fit_duration("MiniMax", duration, (6, 10))

        body = {
            "model": model,
            "prompt": prompt,
            "duration": duration,
        }

        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{self.api_host}/v1/video_generation",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=body,
                timeout=30.0,
            )
            try:
                data = resp.json()
            except Exception:
                return VideoResult(task_id="", status="failed", error=f"HTTP {resp.status_code}")

            base_resp = data.get("base_resp", {})
            if base_resp.get("status_code", 0) != 0:
                msg = base_resp.get("status_msg", "Unknown error")
                return VideoResult(task_id="", status="failed", error=f"MiniMax API error: {msg}")

            task_id = data.get("task_id", "")
            return VideoResult(task_id=task_id, status="processing", note=note)

    async def _download_url(self, client: httpx.AsyncClient, file_id: str) -> str | None:
        """Exchange a file_id for its download URL.

        files/retrieve needs the API key and returns JSON metadata, not the video.
        """
        resp = await client.get(
            f"{self.api_host}/v1/files/retrieve",
            headers={"Authorization": f"Bearer {self.api_key}"},
            params={"file_id": file_id},
            timeout=30.0,
        )
        if resp.status_code != 200:
            return None
        try:
            file_info = resp.json().get("file") or {}
        except ValueError:
            return None
        return file_info.get("download_url")

    async def query(self, task_id: str) -> VideoResult:
        async with httpx.AsyncClient() as client:
            resp = await client.get(
                f"{self.api_host}/v1/query/video_generation",
                headers={"Authorization": f"Bearer {self.api_key}"},
                params={"task_id": task_id},
                timeout=30.0,
            )
            if resp.status_code != 200:
                return status_check_failed("MiniMax", task_id, resp)
            try:
                data = resp.json()
            except Exception:
                return VideoResult(task_id=task_id, status="failed", error=f"HTTP {resp.status_code}")

            base_resp = data.get("base_resp", {})
            if base_resp.get("status_code", 0) != 0:
                msg = base_resp.get("status_msg", "Unknown error")
                return VideoResult(task_id=task_id, status="failed", error=f"MiniMax API error: {msg}")

            status = data.get("status", "")
            if not status:
                return status_check_failed("MiniMax", task_id, resp)

            if status == "Success":
                # Hailuo returns download_url directly in some API versions
                url = data.get("download_url")
                if not url:
                    file_id = data.get("file_id", "")
                    url = await self._download_url(client, file_id)
                    if not url:
                        return VideoResult(
                            task_id=task_id,
                            status="failed",
                            error=(
                                f"MiniMax generated the video but its download URL could not be retrieved (file_id: {file_id}). "
                                "Check the task again before generating a new video."
                            ),
                        )
                return VideoResult(task_id=task_id, status="success", video_url=url)
            elif status in ("Fail", "Failed", "Timeout"):
                return VideoResult(task_id=task_id, status="failed", error=f"Video generation {status}")
            else:
                return VideoResult(task_id=task_id, status="processing")
