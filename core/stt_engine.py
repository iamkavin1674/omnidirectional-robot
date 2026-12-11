# -*- coding: utf-8 -*-
"""
core/stt_engine.py -- Pure Python speech-to-text & destination parser.

Handles ALL microphone speech recognition and natural-language
destination extraction without any ROS imports:
    - Captures audio via SpeechRecognition (or `arecord` + SpeechRecognition)
    - Transcribes speech to text (degrades gracefully if offline / unavailable)
    - Extracts destination keys from natural phrases such as
      "guide me to the conference room"
"""

import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import STT_LISTEN_TIMEOUT, STT_PHRASE_LIMIT, STT_SAMPLE_RATE

logger = logging.getLogger(__name__)

# Optional synonym phrases mapped to canonical NAMED_DESTINATIONS keys
_DESTINATION_SYNONYMS: Dict[str, tuple] = {
    "reception": ("reception", "front desk", "lobby", "entrance"),
    "conference_room": ("conference room", "conference", "meeting room"),
    "hr_room": ("hr room", "hr", "human resources"),
    "manager_cabin": ("manager cabin", "managers cabin", "manager office", "cabin"),
}


def extract_destination(text: str, destinations: Dict[str, dict]) -> Optional[str]:
    """Match a spoken or QR string against *destinations*.

    Supports exact keys (``"conference_room"``) and natural sentences
    (``"please guide me to the conference room"``).
    """
    if not text or not destinations:
        return None

    raw = text.strip()
    if raw in destinations:
        return raw

    # Normalise punctuation/underscores for phrase matching
    cleaned = re.sub(r"[^a-z0-9\s]", " ", raw.lower().replace("_", " "))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return None

    # 1. Exact phrase match against destination keys (longest first)
    for key in sorted(destinations.keys(), key=len, reverse=True):
        phrase = key.lower().replace("_", " ")
        if re.search(rf"\b{re.escape(phrase)}\b", cleaned):
            return key

    # 2. Synonym phrase match for keys that exist in *destinations*
    for key, aliases in _DESTINATION_SYNONYMS.items():
        if key not in destinations:
            continue
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", cleaned):
                return key

    return None


class STTEngine:
    """Speech-to-text engine with graceful fallback when audio libs are absent."""

    def __init__(self, sample_rate: int = STT_SAMPLE_RATE) -> None:
        self._sample_rate = sample_rate
        self._sr = None
        self._recognizer = None
        self._available = False
        self._has_pyaudio = False
        self._arecord_path = shutil.which("arecord")

        try:
            import speech_recognition as sr

            self._sr = sr
            self._recognizer = sr.Recognizer()
            try:
                with sr.Microphone(sample_rate=sample_rate):
                    pass
                self._has_pyaudio = True
                self._available = True
            except Exception:
                # PyAudio missing or no default mic; can still transcribe via arecord
                if self._arecord_path:
                    self._available = True
            if self._available:
                logger.info("STTEngine initialised (pyaudio=%s).", self._has_pyaudio)
        except ImportError:
            logger.warning(
                "speech_recognition not installed — microphone STT disabled "
                "(manual /stt_result topic input still works)."
            )

    def is_available(self) -> bool:
        """Return True if a microphone STT backend is ready."""
        return self._available

    def listen(
        self,
        timeout: float = STT_LISTEN_TIMEOUT,
        phrase_time_limit: float = STT_PHRASE_LIMIT,
    ) -> Optional[str]:
        """Record one utterance from the microphone and return transcribed text."""
        if not self._available or self._sr is None or self._recognizer is None:
            return None

        sr = self._sr
        try:
            if self._has_pyaudio:
                with sr.Microphone(sample_rate=self._sample_rate) as source:
                    self._recognizer.adjust_for_ambient_noise(source, duration=0.3)
                    audio = self._recognizer.listen(
                        source, timeout=timeout, phrase_time_limit=phrase_time_limit
                    )
            elif self._arecord_path:
                audio = self._record_with_arecord(phrase_time_limit)
                if audio is None:
                    return None
            else:
                return None

            text = self._recognizer.recognize_google(audio)
            cleaned = text.strip()
            return cleaned if cleaned else None
        except sr.WaitTimeoutError:
            return None
        except sr.UnknownValueError:
            return None
        except Exception as exc:
            logger.warning("STT recognition error: %s", exc)
            return None

    def _record_with_arecord(self, duration_sec: float):
        """Capture a temporary WAV clip using ALSA `arecord` and load via AudioFile."""
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".wav")
        os.close(tmp_fd)
        try:
            secs = max(1, int(round(duration_sec)))
            proc = subprocess.run(
                [
                    self._arecord_path,
                    "-q",
                    "-f",
                    "S16_LE",
                    "-r",
                    str(self._sample_rate),
                    "-c",
                    "1",
                    "-d",
                    str(secs),
                    tmp_path,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=secs + 3,
            )
            if proc.returncode != 0:
                return None
            with self._sr.AudioFile(tmp_path) as source:
                return self._recognizer.record(source)
        except Exception:
            return None
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
