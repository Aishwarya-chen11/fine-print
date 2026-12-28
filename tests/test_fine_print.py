import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fine_print import agent as A
from fine_print import api
from fine_print.corpus import load
from fine_print.retrieve import Index


@pytest.fixture(scope="session")
def index():
    return Index()


class FakeLLM:
    """Replays scripted replies and remembers what it was asked."""

    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    def fill(self, system, user, form):
        self.asked.append(user)
        reply = self.replies.pop(0)
        assert isinstance(reply, form)
        return reply


PLAN = A.Plan(in_scope=True, searches=["maximum liability unauthorized use of credit card"])
GOOD = A.Claim(text="You owe at most $50.", passage="BA-627.33(1)", quote="The maximum liability of a borrower for the unauthorized use of a credit card")


# corpus ---------------------------------------------------------------
def test_known_provisions_are_parsed_exactly():
    by_id = {p.id: p for p in load()}
    assert "is $50, unless the borrower has demonstrated gross negligence" in by_id["BA-627.33(1)"].text
    assert by_id["FCPF-9"].text.endswith("the prescribed amount is $1,500.")
    assert "withdraw consent at any time" in by_id["PIPEDA-Sch1-4.3.8"].text
    assert by_id["FCPF-Sch-9"].cite.endswith("Schedule, item 9")


def test_ids_are_unique_and_nothing_is_repealed():
    passages = load(consumer_only=False)
    assert len({p.id for p in passages}) == len(passages)
    assert not [p.id for p in passages if p.text.startswith("[Repealed")]


# search ---------------------------------------------------------------
def test_cross_references_join_the_act_to_its_regulation(index):
    assert "BA-627.43(1)" in index.links["FCPF-14"]
    assert "FCPF-14" in index.links["BA-627.43(1)"]


def test_search_brings_back_the_number_the_act_leaves_out(index):
    found = [p.id for p in index.search("prescribed period for dealing with complaints procedures")]
    assert {"BA-627.43(1)", "FCPF-14"} <= set(found)


def test_search_score_does_not_slip(index):
    questions = [json.loads(x) for x in Path("eval/questions.jsonl").read_text().splitlines()]
    hits = sum(set(q["gold"]) <= {p.id for p in index.search(q["q"])} for q in questions)
    assert hits / len(questions) >= 0.55


# agent ----------------------------------------------------------------
def test_a_supported_claim_is_answered_with_its_citation(index):
    result = A.ask(A.build_agent(index, FakeLLM(PLAN, A.Draft(answered=True, claims=[GOOD]))), "Someone stole my card")
    assert result["known"] and result["claims"][0]["cite"] == "Bank Act, s. 627.33(1)"


@pytest.mark.parametrize("bad", [
    GOOD.model_copy(update={"quote": "The maximum liability of a borrower is zero dollars"}),  # invented words
    GOOD.model_copy(update={"passage": "BA-999"}),                                              # invented source
    GOOD.model_copy(update={"passage": "BA-627.34(2)"}),                                        # real words, wrong source
    GOOD.model_copy(update={"quote": "the"}),                                                   # too short to prove anything
])
def test_unsupported_claims_never_reach_the_reader(index, bad):
    draft = A.Draft(answered=True, claims=[bad])
    result = A.ask(A.build_agent(index, FakeLLM(PLAN, draft, PLAN, draft)), "Someone stole my card")
    assert not result["known"] and result["message"] == A.DONT_KNOW and result["dropped"] == 1


def test_good_claims_survive_when_a_bad_one_is_dropped(index):
    bad = GOOD.model_copy(update={"quote": "you owe absolutely nothing at all"})
    result = A.ask(A.build_agent(index, FakeLLM(PLAN, A.Draft(answered=True, claims=[GOOD, bad]))), "Someone stole my card")
    assert len(result["claims"]) == 1 and result["dropped"] == 1


def test_it_tries_different_words_once_then_gives_up(index):
    llm = FakeLLM(PLAN, A.Draft(answered=False), PLAN, A.Draft(answered=False))
    assert not A.ask(A.build_agent(index, llm), "Something obscure")["known"]
    assert len(llm.asked) == 4 and "different words" in llm.asked[2]


def test_out_of_scope_stops_before_searching(index):
    llm = FakeLLM(A.Plan(in_scope=False))
    assert not A.ask(A.build_agent(index, llm), "What's the weather?")["known"]
    assert len(llm.asked) == 1


# api ------------------------------------------------------------------
def test_api_works_without_a_key_and_limits_use(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(api, "PER_MINUTE", 2)
    with TestClient(api.app) as client:
        assert client.get("/health").json()["mode"] == "search"
        assert "Fine Print" in client.get("/").text
        assert client.post("/ask", json={"question": "x"}).status_code == 422
        good = client.post("/ask", json={"question": "Can my prepaid card expire?"})
        assert good.status_code == 200 and good.json()["claims"]
        client.post("/ask", json={"question": "Can my prepaid card expire?"})
        assert client.post("/ask", json={"question": "Can my prepaid card expire?"}).status_code == 429


def test_api_hides_model_errors(monkeypatch):
    class Broken:
        def invoke(self, _):
            raise RuntimeError("secret detail")

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with TestClient(api.app) as client:
        client.app.state.agent = Broken()
        reply = client.post("/ask", json={"question": "Can my prepaid card expire?"})
        assert reply.status_code == 502 and "secret" not in reply.text
