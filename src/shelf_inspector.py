"""
Analisa imagens de prateleiras com o modelo Gemini e devolve um relatório estruturado.
Guarda os resultados em cache para poupar quota quando a mesma imagem é analisada mais de uma vez.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

try:
    from . import config
    from .llm import GeminiClient, QuotaExhaustedError, extract_json
except ImportError:
    import config
    from llm import GeminiClient, QuotaExhaustedError, extract_json


VALID_STRATEGIES = ("zero_shot", "cot_visual", "few_shot")
PROMPT_FILES = {
    "zero_shot": "shelf_zero_shot.txt",
    "cot_visual": "shelf_cot_visual.txt",
    "few_shot": "shelf_few_shot.txt",
}

ISSUE_TYPES = {
    "empty_shelf",
    "wrong_product",
    "damaged",
    "misaligned",
    "label_missing",
    "other",
}
SEVERITIES = {"low", "medium", "high"}
STATUSES = {"ok", "warning", "critical"}


class ShelfInspector:
    """Faz a análise visual de imagens de prateleiras e guarda os resultados em disco."""

    def __init__(self, client: Optional[GeminiClient] = None) -> None:
        config.ensure_dirs()
        self.client = client or GeminiClient()
        self._prompt_cache: dict[str, str] = {}

    def inspect_image(
        self,
        image_path: str | Path,
        zone_id: str,
        strategy: str = "cot_visual",
    ) -> dict:
        """Analisa uma imagem e devolve o registo de inspeção. Usa a cache se a imagem já foi analisada com a mesma estratégia."""
        if strategy not in VALID_STRATEGIES:
            raise ValueError(
                f"Estratégia inválida: {strategy}. Use uma de {VALID_STRATEGIES}."
            )
        image_path = Path(image_path)
        if not image_path.exists():
            return self._error_record(
                image_path, zone_id, f"Imagem não encontrada: {image_path}"
            )

        img_hash = self._get_image_hash(image_path)
        cached = self._load_from_cache(img_hash, strategy)
        if cached is not None:
            record = self._build_record(
                cached["analysis"], image_path, zone_id, strategy, from_cache=True
            )
            self._save_inspection(record)
            return record

        prompt = self._load_prompt(strategy)
        try:
            response_text = self._call_model(image_path, prompt)
        except QuotaExhaustedError as exc:
            return self._error_record(
                image_path,
                zone_id,
                "Quota da API esgotada e imagem não está em cache. "
                f"Não foi possível processar imagem nova. ({exc})",
            )

        parsed = self._parse_json(response_text)
        json_ok = parsed is not None
        analysis = self._validate_schema(parsed)
        analysis["json_parse_ok"] = json_ok
        analysis["strategy"] = strategy

        self._save_to_cache(img_hash, strategy, response_text, analysis)
        record = self._build_record(
            analysis, image_path, zone_id, strategy, from_cache=False
        )
        self._save_inspection(record)
        return record

    def _load_prompt(self, strategy: str) -> str:
        """Lê o ficheiro de prompt da estratégia. Guarda em memória para não ler o disco repetidamente."""
        if strategy in self._prompt_cache:
            return self._prompt_cache[strategy]
        path = config.PROMPTS_DIR / PROMPT_FILES[strategy]
        text = path.read_text(encoding="utf-8")
        self._prompt_cache[strategy] = text
        return text

    def _call_model(self, image_path: Path, prompt: str) -> str:
        """Envia a imagem e o prompt ao modelo e devolve a resposta em texto."""
        return self.client.generate(prompt, image_path=image_path, temperature=0.0)

    def _parse_json(self, response_text: str) -> Optional[dict]:
        """Tenta extrair um objeto JSON da resposta do modelo. Devolve None se não for possível."""
        return extract_json(response_text)

    def _validate_schema(self, data: Optional[dict]) -> dict:
        """Normaliza o JSON do modelo para garantir que tem todos os campos obrigatórios com valores válidos."""
        if not isinstance(data, dict):
            data = {}

        status = data.get("overall_status")
        if status not in STATUSES:
            status = "ok"

        issues_out = []
        raw_issues = data.get("issues")
        if isinstance(raw_issues, list):
            for i, raw in enumerate(raw_issues, start=1):
                if not isinstance(raw, dict):
                    continue
                itype = raw.get("type")
                if itype not in ISSUE_TYPES:
                    itype = "other"
                severity = raw.get("severity")
                if severity not in SEVERITIES:
                    severity = "low"
                issues_out.append(
                    {
                        "issue_id": f"ISS_{i:03d}",
                        "type": itype,
                        "location": str(raw.get("location", "")),
                        "severity": severity,
                        "description": str(raw.get("description", "")),
                        "confidence": self._clamp_float(raw.get("confidence")),
                        "affected_area_pct": self._clamp_float(
                            raw.get("affected_area_pct")
                        ),
                    }
                )

        products = data.get("products_detected")
        if not isinstance(products, list):
            products = []
        products = [str(p) for p in products]

        return {
            "overall_status": status,
            "issues": issues_out,
            "shelf_fill_rate": self._clamp_float(data.get("shelf_fill_rate")),
            "products_detected": products,
            "model_reasoning": str(data.get("model_reasoning", "")),
        }

    @staticmethod
    def _clamp_float(value) -> float:
        """Converte um valor para número decimal e limita-o entre 0 e 1."""
        try:
            f = float(value)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, f))

    def _get_image_hash(self, image_path: Path) -> str:
        """Calcula um código único para o ficheiro de imagem, usado como chave de cache."""
        h = hashlib.md5()
        with open(image_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    def _cache_path(self, img_hash: str, strategy: str) -> Path:
        """Devolve o caminho do ficheiro de cache para uma imagem e estratégia específicas."""
        return config.CACHE_DIR / f"{img_hash}_{strategy}.json"

    def _load_from_cache(self, img_hash: str, strategy: str) -> Optional[dict]:
        """Carrega o resultado guardado em cache para uma imagem. Devolve None se não existir ou estiver corrompido."""
        path = self._cache_path(img_hash, strategy)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def _save_to_cache(
        self, img_hash: str, strategy: str, raw: str, analysis: dict
    ) -> None:
        """Guarda a resposta do modelo e a análise normalizada em cache."""
        path = self._cache_path(img_hash, strategy)
        payload = {"raw": raw, "analysis": analysis}
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _build_record(
        self,
        analysis: dict,
        image_path: Path,
        zone_id: str,
        strategy: str,
        from_cache: bool,
    ) -> dict:
        """Monta o registo de inspeção final com todos os campos necessários."""
        now = datetime.now(timezone.utc)
        inspection_id = self._inspection_id_for(image_path, strategy)
        record = {
            "inspection_id": inspection_id,
            "timestamp": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "image_path": str(image_path),
            "zone_id": zone_id,
            "overall_status": analysis["overall_status"],
            "issues": analysis["issues"],
            "shelf_fill_rate": analysis["shelf_fill_rate"],
            "products_detected": analysis["products_detected"],
            "model_reasoning": analysis["model_reasoning"],
            "strategy": strategy,
            "from_cache": from_cache,
            "json_parse_ok": analysis.get("json_parse_ok", True),
        }
        return record

    @staticmethod
    def _inspection_id_for(image_path: Path, strategy: str) -> str:
        """Gera um identificador determinístico com base na imagem e na estratégia.

        O mesmo par imagem+estratégia produz sempre o mesmo ID, o que garante
        estabilidade do rag_eval.json entre corridas que usem o mesmo conjunto de imagens.
        """
        digest = hashlib.md5(
            f"{image_path.resolve()}|{strategy}".encode()
        ).hexdigest()[:12]
        return f"INS_{digest.upper()}"

    def _new_inspection_id(self, now: datetime) -> str:
        """Gera um identificador único baseado em timestamp (usado apenas em registos de erro)."""
        prefix = now.strftime("INS_%Y%m%d_%H%M%S")
        existing = list(config.INSPECTIONS_DIR.glob(f"{prefix}_*.json"))
        seq = len(existing) + 1
        return f"{prefix}_{seq:03d}"

    def _save_inspection(self, record: dict) -> None:
        """Grava o registo de inspeção em disco na pasta de inspeções."""
        path = config.INSPECTIONS_DIR / f"{record['inspection_id']}.json"
        path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _error_record(
        self, image_path: Path, zone_id: str, message: str
    ) -> dict:
        """Cria um registo de erro com o esquema completo para quando a análise não é possível."""
        now = datetime.now(timezone.utc)
        return {
            "inspection_id": self._new_inspection_id(now),
            "timestamp": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "image_path": str(image_path),
            "zone_id": zone_id,
            "overall_status": "error",
            "issues": [],
            "shelf_fill_rate": 0.0,
            "products_detected": [],
            "model_reasoning": "",
            "error": message,
            "json_parse_ok": False,
        }


def _main() -> None:
    """Ponto de entrada para correr o inspetor isoladamente pela linha de comandos."""
    parser = argparse.ArgumentParser(description="Shelf Inspector (TP2 LIACD)")
    parser.add_argument("--image", required=True, help="Caminho da imagem")
    parser.add_argument("--zone", default="Z_UNKNOWN", help="Identificador de zona")
    parser.add_argument(
        "--strategy",
        default="cot_visual",
        choices=VALID_STRATEGIES,
        help="Estratégia de prompting",
    )
    args = parser.parse_args()

    inspector = ShelfInspector()
    record = inspector.inspect_image(args.image, args.zone, args.strategy)
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _main()
