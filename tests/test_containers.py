import json

import httpx2
import pytest

from huggingface_hub import HfApi
from huggingface_hub.errors import ContainerNotFoundError, HfHubHTTPError


ENDPOINT = "https://hub.test"


class FakeHub:
    """Serves /api/containers/{ns}/{name} like the Hub: create, info, delete."""

    def __init__(self, existing: set[str] = frozenset(), opted_in: bool = True):
        self.containers = {name: {"private": False} for name in existing}
        self.opted_in = opted_in
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        container_id = request.url.path.removeprefix("/api/containers/")
        url = f"{ENDPOINT}/containers/{container_id}"
        match request.method:
            case _ if "authorization" not in request.headers:
                return self._error(401, "Repository not found")
            case _ if request.headers["authorization"] == "Bearer hf_invalid":
                return self._error(401, "Invalid credentials in Authorization header")
            case "POST" if not self.opted_in:
                return self._error(403, f'Container publishing is not enabled for "{container_id.split("/")[0]}".')
            case "POST" if container_id in self.containers:
                return httpx2.Response(409, json={"error": "You already created this container repo", "url": url})
            case "POST":
                self.containers[container_id] = {"private": json.loads(request.content).get("private", False)}
                return httpx2.Response(200, json={"url": url, "name": container_id, "id": "0" * 24})
            case _ if container_id not in self.containers:
                return self._error(404, "Repository not found", error_code="RepoNotFound")
            case "GET":
                return httpx2.Response(
                    200,
                    json={
                        "id": container_id,
                        "private": self.containers[container_id]["private"],
                        "createdAt": "2026-12-07T10:00:00.000Z",
                        "size": 1234,
                        "totalFiles": 3,
                        "repoType": "container",
                    },
                )
            case "DELETE":
                del self.containers[container_id]
                return httpx2.Response(204)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    @staticmethod
    def _error(status: int, message: str, error_code: str | None = None) -> httpx2.Response:
        headers = {"X-Error-Message": message} | ({"X-Error-Code": error_code} if error_code else {})
        return httpx2.Response(status, headers=headers, json={"error": message})


@pytest.fixture
def hub(mocker) -> FakeHub:
    hub = FakeHub(existing={"user/existing"})
    mocker.patch("huggingface_hub.hf_api.get_session", return_value=httpx2.Client(transport=httpx2.MockTransport(hub)))
    return hub


@pytest.fixture
def api() -> HfApi:
    return HfApi(endpoint=ENDPOINT, token="hf_fake")


class TestCreateContainer:
    def test_create_private(self, api: HfApi, hub: FakeHub):
        url = api.create_container("user/new", private=True)

        assert url == f"{ENDPOINT}/containers/user/new"
        assert json.loads(hub.requests[0].content) == {"private": True}
        assert api.container_info("user/new").private is True

    def test_create_existing(self, api: HfApi, hub: FakeHub):
        with pytest.raises(HfHubHTTPError) as exc:
            api.create_container("user/existing")
        assert exc.value.response.status_code == 409

        assert api.create_container("user/existing", exist_ok=True) == f"{ENDPOINT}/containers/user/existing"

    def test_create_not_opted_in(self, api: HfApi, hub: FakeHub):
        hub.opted_in = False

        with pytest.raises(HfHubHTTPError, match="Container publishing is not enabled") as exc:
            api.create_container("user/new", exist_ok=True)
        assert f"{ENDPOINT}/settings/account" in str(exc.value)
        assert f"{ENDPOINT}/organizations/user/settings/account" in str(exc.value)

        # A repo created by a push exists even if the namespace has not opted in
        assert api.create_container("user/existing", exist_ok=True) == f"{ENDPOINT}/containers/user/existing"

    @pytest.mark.parametrize("container_id", ["new", "user/", "/new", "user/new/extra", "cr.hf.co/user/new"])
    def test_invalid_id(self, api: HfApi, hub: FakeHub, container_id: str):
        with pytest.raises(ValueError, match="Invalid container ID"):
            api.create_container(container_id)
        assert hub.requests == []


class TestContainerInfo:
    def test_info(self, api: HfApi, hub: FakeHub):
        info = api.container_info("user/existing")

        assert info.id == "user/existing"
        assert info.private is False
        assert info.created_at.year == 2026
        assert info.size == 1234
        assert info.description is None

    def test_missing(self, api: HfApi, hub: FakeHub):
        with pytest.raises(ContainerNotFoundError, match="Container Not Found") as exc:
            api.container_info("user/missing")
        assert exc.value.container_id == "user/missing"
        assert "repo_type" not in str(exc.value)

    @pytest.mark.parametrize("container_id", ["user/existing", "user/missing"])
    def test_anonymous(self, hub: FakeHub, container_id: str):
        # The Hub answers 401 to anonymous requests, whether the container exists or not
        with pytest.raises(ContainerNotFoundError) as exc:
            HfApi(endpoint=ENDPOINT, token=False).container_info(container_id)
        assert exc.value.response.status_code == 401
        assert exc.value.container_id == container_id

    def test_invalid_token(self, hub: FakeHub):
        with pytest.raises(HfHubHTTPError) as exc:
            HfApi(endpoint=ENDPOINT, token="hf_invalid").container_info("user/existing")
        assert not isinstance(exc.value, ContainerNotFoundError)


def test_delete_container(api: HfApi, hub: FakeHub):
    api.delete_container("user/existing")
    assert "user/existing" not in hub.containers

    with pytest.raises(ContainerNotFoundError):
        api.delete_container("user/existing")
    api.delete_container("user/existing", missing_ok=True)
