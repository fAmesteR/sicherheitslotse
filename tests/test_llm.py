from types import SimpleNamespace

import httpx2
import pytest
from pydantic import BaseModel

from lotse.generation import llm


class Reply(BaseModel):
    ok: bool


def server(*outcomes):
    """A client whose calls go as listed: an exception is raised, anything else is the reply."""
    calls = iter(outcomes)

    def complete(**_):
        outcome = next(calls)
        if isinstance(outcome, Exception):
            raise outcome
        usage = SimpleNamespace(prompt_tokens=1, completion_tokens=1)
        message = SimpleNamespace(content=outcome)
        return SimpleNamespace(usage=usage, choices=[SimpleNamespace(message=message)])

    return lambda: SimpleNamespace(chat=SimpleNamespace(complete=complete))


def ask():
    return llm.ask("a-model", [], Reply, 10, "none", 1000)


def test_a_dropped_connection_is_sent_again_and_recorded(monkeypatch):
    dropped = httpx2.RemoteProtocolError("Server disconnected without sending a response.")
    monkeypatch.setattr(llm, "DROPPED", [])
    monkeypatch.setattr(llm, "client", server(dropped, '{"ok": true}'))
    assert ask() == Reply(ok=True)
    assert [call["model"] for call in llm.DROPPED] == ["a-model"]

    monkeypatch.setattr(llm, "client", server(*[dropped] * (llm.RESENDS + 1)))
    with pytest.raises(httpx2.RemoteProtocolError):
        ask()
    assert len(llm.DROPPED) == 1 + llm.RESENDS + 1
