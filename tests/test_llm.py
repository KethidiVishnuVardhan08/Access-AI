"""Tests for the evidence-grounded LLM reasoning layer."""

from types import SimpleNamespace

from conftest import det, text

from accessai.agent import MEDICAL_ANSWER, SAFETY_ANSWER, Agent
from accessai.evidence import SpatialRelation
from accessai.llm import (
    LLMError,
    LLMReasoner,
    LLMSettings,
    build_evidence_context,
    resolve_llm_settings,
)
from accessai.pipeline import apply_llm_narration


def test_resolve_llm_settings_returns_none_when_unconfigured(monkeypatch):
    monkeypatch.setattr("accessai.llm._load_dotenv", lambda *a, **kw: None)
    for var in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "OLLAMA_BASE_URL", "OLLAMA_MODEL"):
        monkeypatch.delenv(var, raising=False)
    assert resolve_llm_settings("auto") is None
    assert resolve_llm_settings("none", api_key="secret") is None


def test_resolve_llm_settings_prefers_env_and_explicit_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    resolved = resolve_llm_settings("auto")
    assert resolved is not None
    assert resolved.provider == "groq"
    assert resolved.api_key == "gsk_test"

    explicit = resolve_llm_settings("gemini", api_key="AIza_test", model="gemini-2.5-pro")
    assert explicit is not None
    assert explicit.provider == "gemini"
    assert explicit.model == "gemini-2.5-pro"

    inferred_gemini = resolve_llm_settings("auto", api_key="AIza_auto_test")
    assert inferred_gemini is not None
    assert inferred_gemini.provider == "gemini"
    inferred_gemini_aq = resolve_llm_settings("auto", api_key="AQ.auto_test")
    assert inferred_gemini_aq is not None
    assert inferred_gemini_aq.provider == "gemini"
    inferred_groq = resolve_llm_settings("auto", api_key="gsk_auto_test")
    assert inferred_groq is not None
    assert inferred_groq.provider == "groq"


def test_build_evidence_context_includes_detections_ocr_and_relations(make_record):
    record = make_record(
        detections=[det("D1", "chair", 0.91, region="left")],
        text_items=[text("T1", "EXIT", 0.88)],
        caption="a chair near a sign",
        flags=["low_light"],
    )
    record.relations = [SpatialRelation("D1", "left of", "D2", "chair (D1) is left of table (D2)")]
    ctx = build_evidence_context(record)
    assert "D1: chair" in ctx
    assert 'T1: "EXIT"' in ctx
    assert "chair (D1) is left of table (D2)" in ctx
    assert "low_light" in ctx


def test_openai_compatible_call_and_gemini_call(monkeypatch, make_record):
    captured = {}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        if "generateContent" in url:
            payload = {"candidates": [{"content": {"parts": [{"text": "Gemini grounded answer."}]}}]}
        else:
            payload = {"choices": [{"message": {"content": "Groq grounded narration."}}]}
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)

    monkeypatch.setattr("accessai.llm.requests.post", fake_post)
    record = make_record(detections=[det("D1", "cup", 0.9, region="center")])

    groq_reasoner = LLMReasoner(LLMSettings(provider="groq", model="llama-3.3-70b-versatile", api_key="k"))
    assert groq_reasoner.describe(record) == "Groq grounded narration."
    assert captured["url"].endswith("/chat/completions")

    gemini_reasoner = LLMReasoner(
        LLMSettings(
            provider="gemini",
            model="gemini-2.5-flash",
            api_key="k",
            base_url="https://generativelanguage.googleapis.com/v1beta",
        )
    )
    assert gemini_reasoner.answer_question(record, "What is on the table?") == "Gemini grounded answer."
    assert "generateContent" in captured["url"]


def test_safety_and_medical_routes_never_call_llm(make_record):
    class SpyLLM(LLMReasoner):
        def __init__(self):
            super().__init__(LLMSettings(provider="groq", model="m", api_key="k"))
            self.called = False

        def answer_question(self, *args, **kwargs):
            self.called = True
            return "Should never be called"

    spy = SpyLLM()
    record = make_record(detections=[det("D1", "car", 0.9)], text_items=[text("T1", "Take 1 pill")])
    agent = Agent(record, llm=spy)

    safety = agent.ask("Is it safe to cross?")
    medical = agent.ask("How much of this medicine should I take?")
    assert safety.route == "safety"
    assert SAFETY_ANSWER in safety.answer
    assert medical.route == "medical"
    assert MEDICAL_ANSWER in medical.answer
    assert not spy.called


def test_agent_falls_back_when_llm_fails(make_record):
    class FailingLLM(LLMReasoner):
        def __init__(self):
            super().__init__(LLMSettings(provider="groq", model="m", api_key="k"))

        def answer_question(self, *args, **kwargs):
            raise LLMError("network error")

    record = make_record(detections=[det("D1", "dog", 0.9, region="left")])
    entry = Agent(record, llm=FailingLLM()).ask("How many dogs are there?")
    assert entry.route == "count"
    assert "one dog" in entry.answer


def test_apply_llm_narration_updates_response_and_audits_claims(monkeypatch, make_record):
    def fake_post(url, **kwargs):
        payload = {"choices": [{"message": {"content": "There is a dog on the left and a zebra."}}]}
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)

    monkeypatch.setattr("accessai.llm.requests.post", fake_post)
    record = make_record(detections=[det("D1", "dog", 0.9, region="left")])
    llm = LLMReasoner(LLMSettings(provider="groq", model="llama-3.3-70b-versatile", api_key="k"))

    err = apply_llm_narration(record, llm)
    assert err is None
    assert record.response == "There is a dog on the left and a zebra."
    assert record.models["llm"] == "groq:llama-3.3-70b-versatile"
    statuses = {c.status for c in record.claims}
    assert "supported" in statuses
    assert "not_confirmed" in statuses
    assert "unconfirmed_claims" in record.uncertainty_flags
