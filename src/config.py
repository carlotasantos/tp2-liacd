"""
Guarda todos os caminhos de ficheiros e as configurações de ambiente do projeto.
Lê as variáveis do ficheiro .env na raiz e disponibiliza-as ao resto do sistema.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
INSPECTIONS_DIR = DATA_DIR / "inspections"
RULES_DIR = DATA_DIR / "rules"
RULES_FILE = RULES_DIR / "rules.json"
REPORTS_DIR = DATA_DIR / "reports"

PROMPTS_DIR = ROOT / "prompts"
VECTORSTORE_DIR = ROOT / "vectorstore"
CACHE_DIR = ROOT / "cache"

TRAJECTORY_FILE = DATA_DIR / "trajectory.json"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite").strip()
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
).strip()
GEMINI_MAX_RPM = int(os.getenv("GEMINI_MAX_RPM", "15"))


def ensure_dirs() -> None:
    """Cria as pastas do projeto se ainda não existirem."""
    for d in (
        DATA_DIR,
        IMAGES_DIR,
        INSPECTIONS_DIR,
        RULES_DIR,
        REPORTS_DIR,
        VECTORSTORE_DIR,
        CACHE_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
