"""
Faz os pedidos ao modelo Gemini e trata os erros de quota e de ritmo.
Todos os outros componentes usam este ficheiro para comunicar com o modelo.
"""
from __future__ import annotations

import json
import re
import time
from collections import deque
from pathlib import Path
from typing import Optional

try:
    from . import config
except ImportError:
    import config


class QuotaExhaustedError(RuntimeError):
    """Quando a quota da API se esgota e não há modelo alternativo disponível."""


class LLMUnavailableError(RuntimeError):
    """Quando o modelo não pode ser iniciado, geralmente por falta de chave de API."""


class GeminiClient:
    """Envia pedidos ao modelo com controlo automático de ritmo e tentativas em caso de erro."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        max_rpm: Optional[int] = None,
        max_retries: int = 5,
    ) -> None:
        self.api_key = api_key if api_key is not None else config.GEMINI_API_KEY
        raw_model_name = model_name or config.GEMINI_MODEL
        self.model_names = [m.strip() for m in raw_model_name.split(",") if m.strip()]
        if not self.model_names:
            self.model_names = ["gemini-2.5-flash-lite"]
        self._model_index = 0
        self.model_name = self.model_names[self._model_index]
        self.max_rpm = max_rpm or config.GEMINI_MAX_RPM
        self.max_retries = max_retries
        self._calls: deque[float] = deque()
        self._model = None

    def _init_model(self):
        """Inicia a ligação ao modelo na primeira vez que é chamado."""
        if self._model is not None:
            return
        if not self.api_key:
            raise LLMUnavailableError(
                "GEMINI_API_KEY não definida. Copie .env.example para .env e "
                "preencha a chave (https://aistudio.google.com)."
            )
        try:
            import google.genai as genai
        except ImportError as exc:
            raise LLMUnavailableError(
                "google-genai não instalado. Corra: pip install -r requirements.txt"
            ) from exc
        self._genai_client = genai.Client(api_key=self.api_key)
        self._model = self._genai_client

    def _rotate_model(self) -> bool:
        """Muda para o próximo modelo configurado. Devolve False se não houver alternativa."""
        if self._model_index + 1 >= len(self.model_names):
            return False
        self._model_index += 1
        self.model_name = self.model_names[self._model_index]
        self._model = None
        return True

    def _respect_rate_limit(self) -> None:
        """Aguarda se necessário para não ultrapassar o limite de pedidos por minuto."""
        now = time.monotonic()
        while self._calls and now - self._calls[0] >= 60.0:
            self._calls.popleft()
        if len(self._calls) >= self.max_rpm:
            sleep_for = 60.0 - (now - self._calls[0]) + 0.05
            if sleep_for > 0:
                time.sleep(sleep_for)
            self._respect_rate_limit()
            return
        self._calls.append(time.monotonic())

    @staticmethod
    def _is_rate_limit_error(exc: Exception) -> bool:
        """Verifica se um erro é de limite de ritmo ou de quota."""
        name = exc.__class__.__name__.lower()
        text = str(exc).lower()
        return (
            "resourceexhausted" in name
            or "429" in text
            or "quota" in text
            or ("rate" in text and "limit" in text)
        )

    @staticmethod
    def _is_quota_exhausted(exc: Exception) -> bool:
        """Verifica se o erro é de quota diária esgotada, diferente de um limite por minuto."""
        text = str(exc).lower()
        return (
            "generaterequestsperday" in text
            or "requests per day" in text
            or "current quota" in text
            or "quota exceeded" in text
        )

    def generate(
        self,
        prompt: str,
        image_path: Optional[str | Path] = None,
        temperature: float = 0.0,
    ) -> str:
        """Envia um prompt ao modelo e devolve a resposta em texto. Aceita uma imagem opcional."""
        from google.genai import types as _gtypes
        from PIL import Image

        contents: list = [prompt]
        if image_path is not None:
            contents.append(Image.open(image_path))

        delay = 2.0
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            self._init_model()
            self._respect_rate_limit()
            try:
                resp = self._model.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=_gtypes.GenerateContentConfig(temperature=temperature),
                )
                return resp.text or ""
            except Exception as exc:
                last_exc = exc
                if self._is_rate_limit_error(exc):
                    if self._is_quota_exhausted(exc) and self._rotate_model():
                        print(f"[aviso] Quota esgotada; a mudar para modelo {self.model_name}.")
                        continue
                    if attempt < self.max_retries - 1:
                        time.sleep(delay)
                        delay *= 2
                        continue
                    if self._rotate_model():
                        print(f"[aviso] Limite persistente; a mudar para modelo {self.model_name}.")
                        continue
                    raise QuotaExhaustedError(str(exc)) from exc
                raise
        raise QuotaExhaustedError(str(last_exc))


def extract_json(text: str) -> Optional[dict]:
    """Extrai um objeto JSON da resposta do modelo, mesmo que o texto tenha conteúdo extra. Devolve None se não encontrar JSON."""
    if not text:
        return None

    stripped = text.strip()
    try:
        obj = json.loads(stripped)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass

    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        try:
            return json.loads(fence.group(1))
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start : i + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    return None
    return None
