from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class VideoResult:
    task_id: str
    status: str  # "processing", "success", "failed"
    video_url: str | None = None
    error: str | None = None


def _error_detail(resp: httpx.Response) -> str:
    """Best-effort message from an API response; error bodies vary by provider."""
    try:
        data: Any = resp.json()
    except ValueError:
        return ""
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            error = error.get("message") or error.get("code")
        base_resp = data.get("base_resp")
        status_msg = base_resp.get("status_msg") if isinstance(base_resp, dict) else None
        data = data.get("message") or error or status_msg
    return str(data) if data else ""


def status_check_failed(label: str, task_id: str, resp: httpx.Response) -> VideoResult:
    """Result for a status request that did not tell us the state of the task.

    Reported as failed, not processing, so callers do not poll forever. The task
    itself may be fine, so the message steers them away from paying for another.
    """
    detail = _error_detail(resp) or "no task status in response"
    return VideoResult(
        task_id=task_id,
        status="failed",
        error=(
            f"{label} status check failed (HTTP {resp.status_code}): {detail}. "
            "The task may still be running: fix the problem and check it again before generating a new video."
        ),
    )


class BaseProvider(ABC):
    """Base class for video generation providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        ...

    @property
    @abstractmethod
    def free_tier_info(self) -> str:
        ...

    @property
    def models(self) -> dict:
        """Available models for this provider. Override in subclasses."""
        return {}

    @property
    def default_model(self) -> str:
        """Default model ID. Override in subclasses if multiple models exist."""
        return ""

    @property
    def supports_image(self) -> bool:
        """Whether generate() uses image_url. Override in image-to-video providers."""
        return False

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        duration: int = 5,
        aspect_ratio: str = "16:9",
        image_url: str | None = None,
        model: str | None = None,
    ) -> VideoResult:
        ...

    @abstractmethod
    async def query(self, task_id: str) -> VideoResult:
        ...


# Provider registry
_providers: dict[str, BaseProvider] = {}


def register_provider(provider: BaseProvider) -> None:
    _providers[provider.name] = provider


def get_provider(name: str) -> BaseProvider | None:
    return _providers.get(name)


def list_providers() -> dict[str, BaseProvider]:
    return dict(_providers)
