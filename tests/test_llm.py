from types import SimpleNamespace

import httpx2
import pytest
from mistralai.client.errors import SDKError
from pydantic import BaseModel

from lotse.generation import llm

DROPPED = httpx2.RemoteProtocolError("Server disconnected without sending a response.")
REQUEST = httpx2.Request("POST", "https://api.mistral.ai/v1/chat/completions")


class Reply(BaseModel):
    ok: bool


def status(code: int) -> SDKError:
    return SDKError("API error occurred", httpx2.Response(code, request=REQUEST))


@pytest.fixture
def server(monkeypatch):
    """A client whose calls go as listed: an exception is raised, anything else is the reply.
    Each call's keyword arguments are kept in .calls."""
    monkeypatch.setattr(llm, "FAILURES", [])
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)

    def serve(*outcomes):
        planned = iter(outcomes)

        def complete(**request):
            serve.calls.append(request)
            outcome = next(planned)
            if isinstance(outcome, Exception):
                raise outcome
            usage = SimpleNamespace(prompt_tokens=1, completion_tokens=1)
            message = SimpleNamespace(content=outcome)
            return SimpleNamespace(usage=usage, choices=[SimpleNamespace(message=message)])

        serve.calls = []
        monkeypatch.setattr(
            llm, "client", lambda: SimpleNamespace(chat=SimpleNamespace(complete=complete))
        )

    return serve


def ask(patient: bool = False) -> Reply | None:
    return llm.ask("a-model", [], Reply, 10, "none", 1000, patient=patient)


def test_an_answer_is_sent_again_only_when_its_connection_dropped(server):
    server(DROPPED, '{"ok": true}')
    assert ask() == Reply(ok=True)
    assert [f["error"] for f in llm.FAILURES] == ["connection closed without a reply"]
    assert server.calls[0]["retries"] is llm.RETRIES  # the SDK still retries the rest itself

    server(status(503))
    with pytest.raises(SDKError):
        ask()
    assert len(server.calls) == 1

    server(*[DROPPED] * (llm.QUICK_RESENDS + 1))
    with pytest.raises(httpx2.RemoteProtocolError):
        ask()


def test_the_judge_is_sent_again_after_a_server_error_and_every_failure_is_kept(server):
    server(status(520), DROPPED, status(429), '{"ok": true}')
    assert ask(patient=True) == Reply(ok=True)
    assert [f["error"] for f in llm.FAILURES] == [
        "status 520",
        "connection closed without a reply",
        "status 429",
    ]
    assert all(call["retries"] is None for call in server.calls)  # so none goes unrecorded

    server(status(400))  # a bad request won't get better
    with pytest.raises(SDKError):
        ask(patient=True)
    assert len(server.calls) == 1

    server(*[status(502)] * (llm.PATIENT_RESENDS + 1))
    with pytest.raises(SDKError):
        ask(patient=True)
