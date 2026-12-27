import httpx
import pytest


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
