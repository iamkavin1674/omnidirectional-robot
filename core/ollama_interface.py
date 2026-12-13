# -*- coding: utf-8 -*-
"""
core/ollama_interface.py -- Pure Python interface to a local Ollama LLM.

Handles local Ollama REST communication without any ROS imports:
    - Time-aware receptionist greeting generation
    - Natural-language destination classification into NAMED_DESTINATIONS
    - Graceful fallback when Ollama is offline
"""

import json
import logging
import os
import sys
import urllib.error
import urllib.request
from typing import Dict, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    LLM_FALLBACK_GREETING,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT,
)
from core.stt_engine import extract_destination

logger = logging.getLogger(__name__)

_GREETING_PROMPT_TEMPLATE = """\
A visitor has just arrived at the office reception area.
Current time (24h): {time}

Write ONE friendly, professional receptionist greeting.
Rules:
- Maximum 15 words
- Mention the time of day (morning, afternoon, or evening)
- Return ONLY the greeting text with no quotes or explanation.
"""

_DESTINATION_HINTS: Dict[str, str] = {
    "reception": "front desk, lobby, check-in",
    "conference_room": "team meetings, group syncs, presentations",
    "hr_room": "job interviews, hiring team, human resources",
    "manager_cabin": "manager, boss, director, executive office",
}

_ROUTE_PROMPT_TEMPLATE = """\
You are a receptionist robot routing a visitor to one office location.

Available destinations:
{options}

Visitor said: "{utterance}"

Reply with ONLY the matching destination key (one of: {keys}), or "unknown" if none apply. Do not add punctuation or explanation.
"""


class OllamaInterface:
    """Pure Python interface to local Ollama (/api/generate)."""

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        model: str = OLLAMA_MODEL,
        timeout: float = OLLAMA_TIMEOUT,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout
        self._fallback = LLM_FALLBACK_GREETING
        logger.info(
            "OllamaInterface configured: model='%s', url='%s'",
            self._model,
            self._base_url,
        )

    def generate_greeting(self, time_str: str) -> str:
        """Generate a short time-aware receptionist greeting."""
        prompt = _GREETING_PROMPT_TEMPLATE.format(time=time_str)
        raw = self._generate(prompt, max_tokens=50, temperature=0.7)
        if not raw:
            logger.info("Ollama unavailable — using fallback greeting.")
            return self._fallback
        cleaned = raw.strip().strip('"').strip("'").strip()
        return cleaned if cleaned else self._fallback

    def classify_destination(
        self, utterance: str, destinations: Dict[str, dict]
    ) -> Optional[str]:
        """Map natural-language *utterance* to a key in *destinations*, or None."""
        if not utterance or not destinations:
            return None

        # Fast-path exact/synonym match before invoking the LLM
        direct = extract_destination(utterance, destinations)
        if direct is not None:
            return direct

        options = "\n".join(
            f"- {key}: {_DESTINATION_HINTS.get(key, key.replace('_', ' '))}"
            for key in destinations.keys()
        )
        keys = ", ".join(destinations.keys())
        prompt = _ROUTE_PROMPT_TEMPLATE.format(
            options=options, keys=keys, utterance=utterance.strip()
        )
        raw = self._generate(prompt, max_tokens=20, temperature=0.0)
        if not raw:
            return None

        # Validate strictly against allowed destination keys
        cleaned = raw.strip().strip('"').strip("'").lower()
        if "unknown" in cleaned:
            return None
        return extract_destination(cleaned, destinations)

    def _generate(
        self, prompt: str, max_tokens: int = 60, temperature: float = 0.7
    ) -> str:
        """Call Ollama's /api/generate endpoint synchronously."""
        payload = json.dumps(
            {
                "model": self._model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": max_tokens,
                    "temperature": temperature,
                },
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{self._base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return str(data.get("response", "")).strip()
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            logger.warning("Ollama request failed: %s", exc)
            return ""
