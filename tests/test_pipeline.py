import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.answer import NOT_FOUND, LLMAnswer
from app.config import Settings
from app.llm import LLMError, OllamaLLM
from app.main import create_app
from eval.run import evaluate_retrieval, load

HOTEL = {
    "text": "The hotel limit in London is $310 per night.",
    "source": 1,
    "quote": "In London, New York and San Francisco the limit is $310 per night",
}


# --- ingestion ---------------------------------------------------------------


def test_sync_skips_unchanged_updates_edited_and_removes_deleted(services):
    docs = services.settings.docs_dir
    before = services.store.documents()
    report = services.sync()
    assert not report["indexed"] and len(report["unchanged"]) == len(before)

    (docs / "onboarding.md").write_text("# Onboarding\nBring a towel on day one.")
    (docs / "leave-policy.md").unlink()
    report = services.sync()
    assert report["indexed"] == {"onboarding.md": 1}
    assert report["removed"] == ["leave-policy.md"]
    after = services.store.documents()
    assert after["onboarding.md"]["chunks"] == 1  # old chunks are gone
    assert "leave-policy.md" not in after


def test_bad_file_does_not_stop_the_others(services):
    docs = services.settings.docs_dir
    (docs / "broken.pdf").write_bytes(b"not a pdf")
    (docs / "fine.md").write_text("# Fine\nAll good here.")
    report = services.sync()
    assert "broken.pdf" in report["failed"] and "fine.md" in report["indexed"]


def test_missing_docs_folder_does_not_wipe_the_index(services):
    before = services.store.documents()
    services.settings.docs_dir = services.settings.docs_dir / "typo"
    with pytest.raises(FileNotFoundError):
        services.sync()
    assert services.store.documents() == before


# --- retrieval ---------------------------------------------------------------


def test_bm25_finds_the_exact_error_code(services):
    for code in ("ERR-4012", "ERR-4021", "ERR-4102"):
        top = services.retriever.search(f"what is {code}", "bm25", 1)[0]
        assert top.chunk.heading.endswith(code)


def test_every_mode_returns_results_and_pdf_pages_survive(services):
    for mode in ("dense", "bm25", "hybrid", "hybrid+rerank"):
        assert services.retriever.search("SEV-1 incident acknowledged", mode)
    top = services.retriever.search("SEV-1 incident acknowledged", "bm25", 1)[0]
    assert top.chunk.doc == "incident-response.pdf" and top.chunk.page == 1


def test_golden_questions_point_at_text_that_exists(services):
    cases = [c for c in load() if c["doc"]]
    for case in cases:
        hits = services.store.search(
            "dense", case["question"], services.embedder.embed_query(case["question"]), 100, 100
        )
        texts = [" ".join(c.text.split()) for c, _ in hits if c.doc == case["doc"]]
        assert any(case["contains"] in t for t in texts), case
    assert set(evaluate_retrieval(services, cases)) == {"dense", "bm25", "hybrid", "hybrid+rerank"}


# --- answering ---------------------------------------------------------------


def test_verified_answer(services):
    services.answerer.llm.replies = [{"answerable": True, "claims": [HOTEL]}]
    result = services.answerer.ask("What is the hotel limit in London?")
    assert result.answered and not result.rejected
    source = result.claims[0].source
    assert result.answer == f"{HOTEL['text']} [{source}]"
    assert result.sources[source - 1]["doc"] == "travel-and-expenses.md"


def test_failed_claim_gets_one_retry(services):
    wrong = HOTEL | {"text": "The hotel limit in London is $400 per night."}
    llm = services.answerer.llm
    llm.replies = [
        {"answerable": True, "claims": [wrong]},
        {"answerable": True, "claims": [HOTEL]},
    ]
    result = services.answerer.ask("What is the hotel limit in London?")
    assert "$310" in result.answer and "$400" not in result.answer
    assert "number not in the quote: 400" in llm.calls[1][-1]["content"]
    assert len(result.rejected) == 1


def test_abstains_when_nothing_can_be_verified(services):
    fake = {"text": "Options vest in 4 years.", "source": 1, "quote": "options vest over 4 years"}
    services.answerer.llm.replies = [{"answerable": True, "claims": [fake]}] * 2
    result = services.answerer.ask("What is the vesting schedule?")
    assert not result.answered and result.answer == NOT_FOUND


def test_abstains_when_model_says_unanswerable(services):
    services.answerer.llm.replies = [{"answerable": False, "claims": [HOTEL]}]
    result = services.answerer.ask("Who is the dentist?")
    assert result.answer == NOT_FOUND and not result.claims


# --- Ollama client -----------------------------------------------------------


def ollama_with(handler) -> OllamaLLM:
    llm = OllamaLLM(Settings(_env_file=None))
    llm.http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://ollama")
    return llm


def test_ollama_request_and_reply():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content), path=request.url.path)
        content = json.dumps({"answerable": False, "claims": []})
        return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})

    reply = ollama_with(handler).chat([{"role": "user", "content": "hi"}], LLMAnswer)
    assert reply == LLMAnswer(answerable=False, claims=[])
    assert seen["path"] == "/api/chat" and seen["stream"] is False
    assert seen["format"]["properties"].keys() == {"answerable", "claims"}


def test_ollama_errors_are_readable():
    with pytest.raises(LLMError, match="ollama pull"):
        ollama_with(lambda r: httpx.Response(404)).chat([], LLMAnswer)

    def refuse(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError, match="Is it running"):
        ollama_with(refuse).chat([], LLMAnswer)
    cut_off = {"message": {"content": '{"answerable": tr'}}
    with pytest.raises(LLMError, match="not valid JSON"):
        ollama_with(lambda r: httpx.Response(200, json=cut_off)).chat([], LLMAnswer)


# --- API ---------------------------------------------------------------------


@pytest.fixture
def api(services):
    with TestClient(create_app(lambda: services)) as client:
        yield client


def test_api_ask_search_and_validation(api, services):
    services.answerer.llm.replies = [{"answerable": True, "claims": [HOTEL]}]
    reply = api.post("/ask", json={"question": "Hotel limit in London?"})
    assert reply.status_code == 200 and reply.json()["answered"]
    assert api.post("/search", json={"question": "hotel", "mode": "bm25"}).json()
    assert api.post("/search", json={"question": "hotel", "mode": "magic"}).status_code == 422
    assert api.post("/ask", json={"question": ""}).status_code == 422
    assert api.get("/").status_code == 200
    assert api.get("/health").json()["status"] == "ok"


def test_api_upload(api, services):
    docs = services.settings.docs_dir
    ok = api.post("/documents", files={"file": ("../../evil.md", b"# Pets\nDogs are welcome.")})
    assert ok.status_code == 201 and ok.json()["doc"] == "evil.md"
    assert (docs / "evil.md").exists() and not (docs.parent.parent / "evil.md").exists()
    assert api.post("/documents", files={"file": ("a.exe", b"x")}).status_code == 415
    bad = api.post("/documents", files={"file": ("bad.pdf", b"nope")})
    assert bad.status_code == 422 and not (docs / "bad.pdf").exists()


def test_api_reports_llm_outage(api, services):
    def down(*_):
        raise LLMError("Cannot reach Ollama")

    services.answerer.llm.chat = down
    reply = api.post("/ask", json={"question": "Hotel limit?"})
    assert reply.status_code == 503 and "Ollama" in reply.json()["detail"]
