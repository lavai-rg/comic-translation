import pytest

from mangatl.errors import ApiError
from mangatl.http import MAX_ATTEMPTS, MAX_BACKOFF_SECONDS, post_json
from tests.fake_llm import fake_llm


def test_returns_parsed_json() -> None:
    with fake_llm(lambda _p, body: (200, {"echo": body})) as server:
        assert post_json(server.url + "/x", {"X-Test": "1"}, {"a": 1}) == {"echo": {"a": 1}}
        assert server.requests[0].headers["x-test"] == "1"


def test_retries_transient_status_then_succeeds() -> None:
    statuses = iter([429, 503, 200])
    sleeps: list[float] = []
    with fake_llm(lambda _p, _b: (next(statuses), {"ok": True})) as server:
        result = post_json(server.url, {}, {}, sleep=sleeps.append)
        assert result == {"ok": True}
        assert len(server.requests) == 3
        assert len(sleeps) == 2 and all(0 < delay <= MAX_BACKOFF_SECONDS for delay in sleeps)


def test_gives_up_after_bounded_attempts() -> None:
    with fake_llm(lambda _p, _b: (500, {})) as server:
        with pytest.raises(ApiError, match="HTTP 500"):
            post_json(server.url, {}, {}, sleep=lambda _s: None)
        assert len(server.requests) == MAX_ATTEMPTS


def test_client_error_is_not_retried() -> None:
    with fake_llm(lambda _p, _b: (401, {"error": "kunci salah"})) as server:
        with pytest.raises(ApiError, match="HTTP 401"):
            post_json(server.url, {}, {}, sleep=lambda _s: None)
        assert len(server.requests) == 1


def test_non_http_scheme_is_refused() -> None:
    with pytest.raises(ApiError, match="skema"):
        post_json("file:///etc/passwd", {}, {})


def test_error_never_leaks_credentials() -> None:
    with fake_llm(lambda _p, _b: (401, {})) as server:
        with pytest.raises(ApiError) as info:
            post_json(server.url, {"Authorization": "Bearer RAHASIA"}, {}, sleep=lambda _s: None)
        assert "RAHASIA" not in str(info.value)


def test_not_found_hints_at_the_model_name() -> None:
    with fake_llm(lambda _p, _b: (404, {})) as server, pytest.raises(ApiError, match="nama model"):
        post_json(server.url, {}, {}, sleep=lambda _s: None)


def test_overload_is_retried_patiently_with_growing_waits() -> None:
    sleeps: list[float] = []
    with fake_llm(lambda _p, _b: (503, {})) as server:
        with pytest.raises(ApiError, match="503"):
            post_json(server.url, {}, {}, sleep=sleeps.append)
        assert len(server.requests) == MAX_ATTEMPTS >= 5
    assert sum(sleeps) >= 30
    assert max(sleeps) <= MAX_BACKOFF_SECONDS


def test_retry_after_header_is_honoured_within_bounds() -> None:
    statuses = iter([-429, 200])
    sleeps: list[float] = []
    with fake_llm(lambda _p, _b: (next(statuses), {"ok": True})) as server:
        assert post_json(server.url, {}, {}, sleep=sleeps.append) == {"ok": True}
        assert len(server.requests) == 2
    assert sleeps == [7.0]


def test_server_message_is_shown() -> None:
    body = {"error": {"code": 503, "message": "The model is overloaded.", "status": "UNAVAILABLE"}}
    with fake_llm(lambda _p, _b: (503, body)) as server, pytest.raises(ApiError) as info:
        post_json(server.url, {}, {}, sleep=lambda _s: None)
    assert "The model is overloaded." in str(info.value)


def test_client_error_message_is_shown() -> None:
    body = {"error": {"message": "API key not valid. Please pass a valid API key."}}
    with fake_llm(lambda _p, _b: (400, body)) as server, pytest.raises(ApiError) as info:
        post_json(server.url, {}, {}, sleep=lambda _s: None)
    assert "API key not valid" in str(info.value)
