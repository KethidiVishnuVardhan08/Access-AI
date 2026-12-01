"""Evidence-grounded LLM reasoning for natural narration and conversational Q&A.

The LLM never replaces deterministic safety refusals or claim checking. Every
LLM-generated description or answer is conditioned strictly on the recorded
detections, OCR text, 2D spatial relations, and quality flags, and can be
audited through ``extract_and_check``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import requests

from .config import ROOT
from .evidence import AuditRecord, QAEntry

PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "groq": {
        "model": "llama-3.3-70b-versatile",
        "base_url": "https://api.groq.com/openai/v1",
        "env_key": "GROQ_API_KEY",
    },
    "gemini": {
        "model": "gemini-2.5-flash",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "env_key": "GEMINI_API_KEY",
    },
    "openai": {
        "model": "gpt-4o-mini",
        "base_url": "https://api.openai.com/v1",
        "env_key": "OPENAI_API_KEY",
    },
    "ollama": {
        "model": "llama3.2",
        "base_url": "http://localhost:11434/v1",
        "env_key": "",
    },
}

_NARRATION_SYSTEM = (
    "You are AccessAI, an assistive visual narrator for a blind or visually impaired user. "
    "Write a clear, natural, spoken-friendly scene description in 2 to 4 short sentences using "
    "ONLY the verified evidence below. Rules:\n"
    "1. Only mention objects, counts, text, and 2D image positions (left, center, right) present in the evidence.\n"
    "2. Never invent objects or details not in the evidence.\n"
    "3. Never claim a path is safe, clear, or obstacle-free, and never estimate physical distances.\n"
    "4. If image quality warnings or unconfirmed caption claims are noted, mention the uncertainty briefly.\n"
    "5. Read any extracted OCR text verbatim."
)

_QA_SYSTEM = (
    "You are AccessAI, an assistive visual assistant for a blind or visually impaired user. "
    "Answer the user's question concisely for spoken audio using the verified visual evidence below. Rules:\n"
    "1. Ground every factual claim in the listed detections (cite IDs like D1), OCR text (cite T1), or 2D relations.\n"
    "2. If a BLIP VQA hint is provided for an attribute or detail not in detections/OCR, label it clearly as an unverified visual guess.\n"
    "3. Never claim a path is safe or clear, never give medical/dosing advice, and never estimate physical distances.\n"
    "4. If the evidence is insufficient, say so honestly instead of guessing."
)


class LLMError(RuntimeError):
    """Raised when an LLM provider call fails."""


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    model: str
    api_key: str = ""
    base_url: str = ""
    timeout: float = 20.0


def _load_dotenv(env_path: Path = ROOT / ".env") -> None:
    """Load simple KEY=VALUE entries from .env without overriding real env vars."""
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value:
            os.environ.setdefault(key, value)


def _infer_provider_from_key(api_key: str) -> str | None:
    key = api_key.strip()
    if key.startswith("gsk_"):
        return "groq"
    if key.startswith(("AIza", "AQ.")):
        return "gemini"
    if key.startswith("sk-"):
        return "openai"
    return None


def resolve_llm_settings(
    provider: str = "auto",
    api_key: str = "",
    model: str = "",
    base_url: str = "",
    timeout: float = 20.0,
) -> LLMSettings | None:
    """Resolve provider, credentials, and endpoint from explicit args, .env, or environment."""
    _load_dotenv()
    choice = (provider or "auto").strip().lower()
    if choice == "none":
        return None

    if choice == "auto":
        inferred = _infer_provider_from_key(api_key) if api_key.strip() else None
        if inferred:
            choice = inferred
        else:
            for candidate in ("groq", "gemini", "openai"):
                env_name = PROVIDER_DEFAULTS[candidate]["env_key"]
                if os.environ.get(env_name, "").strip():
                    choice = candidate
                    break
            else:
                if os.environ.get("OLLAMA_BASE_URL", "").strip() or os.environ.get("OLLAMA_MODEL", "").strip():
                    choice = "ollama"
                else:
                    return None

    if choice not in PROVIDER_DEFAULTS:
        return None

    defaults = PROVIDER_DEFAULTS[choice]
    resolved_key = api_key.strip() or (os.environ.get(defaults["env_key"], "").strip() if defaults["env_key"] else "")
    if choice != "ollama" and not resolved_key:
        return None

    resolved_base = (
        base_url.strip()
        or (os.environ.get("OLLAMA_BASE_URL", "").strip() if choice == "ollama" else "")
        or defaults["base_url"]
    ).rstrip("/")
    resolved_model = (
        model.strip()
        or (os.environ.get("OLLAMA_MODEL", "").strip() if choice == "ollama" else "")
        or defaults["model"]
    )
    return LLMSettings(
        provider=choice,
        model=resolved_model,
        api_key=resolved_key,
        base_url=resolved_base,
        timeout=timeout,
    )


def build_evidence_context(record: AuditRecord) -> str:
    """Serialize observable pipeline outputs into a compact prompt context."""
    lines = []
    if record.uncertainty_flags:
        lines.append("Quality & uncertainty flags: " + ", ".join(record.uncertainty_flags))
    if record.module_errors:
        lines.append("Module errors: " + "; ".join(f"{k}: {v}" for k, v in record.module_errors.items()))

    if record.detections:
        det_lines = [
            f"- {d.id}: {d.label} (confidence {d.confidence:.2f}, region {d.region})"
            for d in record.detections
        ]
        lines.append("Detected objects:\n" + "\n".join(det_lines))
    else:
        lines.append("Detected objects: none")

    if record.text_items:
        ocr_lines = [f'- {t.id}: "{t.text}" (confidence {t.confidence:.2f})' for t in record.text_items]
        lines.append("Extracted OCR text:\n" + "\n".join(ocr_lines))
    else:
        lines.append("Extracted OCR text: none")

    if record.relations:
        lines.append("2D spatial relations (image plane only):\n" + "\n".join(f"- {r.description}" for r in record.relations))

    if record.caption:
        lines.append(f'Raw BLIP caption (unverified): "{record.caption.text}"')
    if record.claims:
        unconfirmed = [c.text for c in record.claims if c.status == "not_confirmed"]
        if unconfirmed:
            lines.append("Unconfirmed caption claims: " + ", ".join(unconfirmed))
    return "\n".join(lines)


class LLMReasoner:
    """Grounded LLM client supporting Groq, Gemini, OpenAI, and Ollama."""

    def __init__(self, settings: LLMSettings | None = None):
        self.settings = settings

    @property
    def is_available(self) -> bool:
        return self.settings is not None

    def _call(self, system_prompt: str, user_prompt: str) -> str:
        if not self.settings:
            raise LLMError("No LLM provider is configured.")
        if self.settings.provider == "gemini":
            return self._call_gemini(system_prompt, user_prompt)
        return self._call_openai_compatible(system_prompt, user_prompt)

    def _call_openai_compatible(self, system_prompt: str, user_prompt: str) -> str:
        assert self.settings is not None
        url = f"{self.settings.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        payload = {
            "model": self.settings.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 300,
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=self.settings.timeout)
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"].strip()
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"{self.settings.provider} request failed: {exc}") from exc
        if not text:
            raise LLMError(f"{self.settings.provider} returned an empty response.")
        return text

    def _call_gemini(self, system_prompt: str, user_prompt: str) -> str:
        assert self.settings is not None
        urls = [f"{self.settings.base_url}/models/{self.settings.model}:generateContent"]
        if (
            self.settings.api_key.startswith("AQ.")
            and self.settings.base_url == PROVIDER_DEFAULTS["gemini"]["base_url"]
        ):
            urls.insert(
                0,
                f"https://aiplatform.googleapis.com/v1beta1/publishers/google/models/{self.settings.model}:generateContent",
            )
        params = {"key": self.settings.api_key}
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 300},
        }
        last_exc: Exception | None = None
        for url in urls:
            try:
                resp = requests.post(url, params=params, json=payload, timeout=self.settings.timeout)
                resp.raise_for_status()
                data = resp.json()
                parts = data["candidates"][0]["content"]["parts"]
                text = "".join(p.get("text", "") for p in parts).strip()
                if text:
                    return text
                last_exc = LLMError("gemini returned an empty response.")
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
        raise LLMError(f"gemini request failed: {last_exc}") from last_exc

    def describe(self, record: AuditRecord) -> str:
        """Generate a natural, evidence-grounded scene narration."""
        context = build_evidence_context(record)
        return self._call(_NARRATION_SYSTEM, f"Evidence:\n{context}\n\nProvide the assistive scene description.")

    def answer_question(
        self,
        record: AuditRecord,
        question: str,
        vqa_hint: str | None = None,
        history: list[QAEntry] | None = None,
    ) -> str:
        """Answer a user question grounded in recorded evidence and optional VQA hint."""
        context = build_evidence_context(record)
        sections = [f"Evidence:\n{context}"]
        if history:
            recent = "\n".join(f"Q: {entry.question}\nA: {entry.answer}" for entry in history[-3:])
            sections.append(f"Recent conversation:\n{recent}")
        if vqa_hint:
            sections.append(f'Unverified BLIP VQA hint for this question: "{vqa_hint}"')
        sections.append(f"User question: {question}")
        return self._call(_QA_SYSTEM, "\n\n".join(sections))
