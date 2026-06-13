"""
Guarda resumos das inspeções num formato pesquisável e responde a perguntas sobre o histórico.
Funciona com ou sem dependências externas: usa ChromaDB e sentence-transformers se disponíveis, ou alternativas simples caso contrário.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

try:
    from . import config
    from .llm import GeminiClient, QuotaExhaustedError, LLMUnavailableError
except ImportError:
    import config
    from llm import GeminiClient, QuotaExhaustedError, LLMUnavailableError


WEEKDAYS_PT = [
    "segunda-feira",
    "terça-feira",
    "quarta-feira",
    "quinta-feira",
    "sexta-feira",
    "sábado",
    "domingo",
]
SEVERITY_ORDER = {"low": 1, "medium": 2, "high": 3}

ISSUE_TYPE_PT = {
    "empty_shelf": "prateleira vazia (rutura de stock, stock em falta, espaço vazio)",
    "wrong_product": "produto errado (produto fora do lugar, violação de planograma)",
    "damaged": "produto danificado (embalagem danificada, amassado)",
    "misaligned": "produto desalinhado (produto tombado, mal posicionado, código de barras virado)",
    "label_missing": "etiqueta em falta (preço em falta, etiqueta ilegível)",
    "other": "outro problema",
}
COLLECTION_PREFIX = "inspections"
FALLBACK_EMBED_DIM = 1024
FALLBACK_STORE_PREFIX = "fallback_store"
CHUNKING_STRATEGIES = {"inspection_summary", "issue_chunks"}


class _FallbackStore:
    """Armazenamento vetorial simples em ficheiro JSON, usado quando o ChromaDB não está instalado."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.items: list[dict] = self._load()

    def _load(self) -> list[dict]:
        """Lê os itens guardados em disco. Devolve lista vazia se o ficheiro não existir."""
        if self.path.exists():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return []
        return []

    def _save(self) -> None:
        """Grava os itens atuais em disco."""
        self.path.write_text(
            json.dumps(self.items, ensure_ascii=False), encoding="utf-8"
        )

    def upsert(self, ids, embeddings, documents, metadatas) -> None:
        """Insere ou atualiza itens pelo seu identificador e grava em disco."""
        by_id = {it["id"]: it for it in self.items}
        for i, _id in enumerate(ids):
            by_id[_id] = {
                "id": _id,
                "embedding": embeddings[i],
                "document": documents[i],
                "metadata": metadatas[i],
            }
        self.items = list(by_id.values())
        self._save()

    def count(self) -> int:
        """Devolve o número de itens guardados."""
        return len(self.items)

    def query(self, embedding, n_results) -> dict:
        """Devolve os itens mais semelhantes ao vetor recebido, ordenados por proximidade."""
        scored = []
        for it in self.items:
            sim = sum(a * b for a, b in zip(embedding, it["embedding"]))
            scored.append((1.0 - sim, it))
        scored.sort(key=lambda x: x[0])
        top = scored[:n_results]
        return {
            "ids": [[it["id"] for _, it in top]],
            "documents": [[it["document"] for _, it in top]],
            "metadatas": [[it["metadata"] for _, it in top]],
            "distances": [[d for d, _ in top]],
        }


class RAGMemory:
    """Indexa inspeções e responde a perguntas históricas com base nos registos guardados."""

    def __init__(
        self,
        client: Optional[GeminiClient] = None,
        chunking_strategy: str = "inspection_summary",
    ) -> None:
        if chunking_strategy not in CHUNKING_STRATEGIES:
            allowed = ", ".join(sorted(CHUNKING_STRATEGIES))
            raise ValueError(f"chunking_strategy inválida: {chunking_strategy}. Use: {allowed}")
        config.ensure_dirs()
        self.client = client or GeminiClient()
        self.chunking_strategy = chunking_strategy
        self.collection_name = f"{COLLECTION_PREFIX}_{chunking_strategy}"
        self.fallback_store_file = f"{FALLBACK_STORE_PREFIX}_{chunking_strategy}.json"
        self._embedder = None
        self._collection = None
        self._fallback_store: Optional[_FallbackStore] = None
        self.embedder_kind: Optional[str] = None
        self.store_kind: Optional[str] = None

    def _ensure_embedder(self) -> None:
        """Carrega o modelo de criação de vetores na primeira utilização."""
        if self.embedder_kind is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(config.EMBEDDING_MODEL)
            self.embedder_kind = "sentence-transformers"
        except Exception:
            self._embedder = None
            self.embedder_kind = "hashing-fallback"

    def _ensure_store(self) -> None:
        """Abre o armazenamento vetorial na primeira utilização."""
        if self.store_kind is not None:
            return
        try:
            import chromadb

            chroma_client = chromadb.PersistentClient(path=str(config.VECTORSTORE_DIR))
            self._collection = chroma_client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self.store_kind = "chromadb"
        except Exception:
            self._fallback_store = _FallbackStore(
                config.VECTORSTORE_DIR / self.fallback_store_file
            )
            self.store_kind = "memory-fallback"

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Converte uma lista de textos em vetores numéricos."""
        self._ensure_embedder()
        if self.embedder_kind == "sentence-transformers":
            vectors = self._embedder.encode(texts, normalize_embeddings=True)
            return [v.tolist() for v in vectors]
        return [self._hash_embed(t) for t in texts]

    def _hash_embed(self, text: str) -> list[float]:
        """Versão alternativa de criação de vetores que não precisa de modelo externo, usada quando sentence-transformers não está disponível."""
        vec = [0.0] * FALLBACK_EMBED_DIM
        for token in re.findall(r"\w+", text.lower(), re.UNICODE):
            h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
            vec[h % FALLBACK_EMBED_DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def _upsert(self, ids, embeddings, documents, metadatas) -> None:
        """Insere ou atualiza registos no armazenamento ativo."""
        self._ensure_store()
        if self.store_kind == "chromadb":
            self._collection.upsert(
                ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas
            )
        else:
            self._fallback_store.upsert(ids, embeddings, documents, metadatas)

    def _count(self) -> int:
        """Devolve o número de registos indexados."""
        self._ensure_store()
        if self.store_kind == "chromadb":
            return self._collection.count()
        return self._fallback_store.count()

    def _query(self, embedding, n_results) -> dict:
        """Pesquisa os registos mais próximos do vetor recebido."""
        self._ensure_store()
        if self.store_kind == "chromadb":
            return self._collection.query(
                query_embeddings=[embedding], n_results=n_results
            )
        return self._fallback_store.query(embedding, n_results)

    def _clear_store(self) -> None:
        """Apaga todos os registos do armazenamento atual."""
        self._ensure_store()
        if self.store_kind == "chromadb":
            try:
                existing = self._collection.get()
                ids = existing.get("ids", [])
                if ids:
                    self._collection.delete(ids=ids)
            except Exception:
                pass
        else:
            self._fallback_store.items = []
            self._fallback_store._save()

    def build_summary(self, inspection: dict) -> str:
        """Cria um resumo em texto de uma inspeção com os detalhes mais relevantes para pesquisa futura."""
        zone = inspection.get("zone_id", "zona desconhecida")
        fill = float(inspection.get("shelf_fill_rate", 0.0))
        status = inspection.get("overall_status", "ok")
        weekday, hour = self._weekday_hour(inspection.get("timestamp", ""))
        ts = inspection.get("timestamp", "")
        products = ", ".join(inspection.get("products_detected", [])) or "sem produtos identificados"
        reasoning = str(inspection.get("model_reasoning", "")).strip()

        parts = [
            f"Zona {zone}, fill rate {int(round(fill * 100))}%, estado {status}.",
            f"Produtos visíveis: {products}.",
        ]
        issues = inspection.get("issues", [])
        if issues:
            for issue in issues:
                itype = issue.get("type", "other")
                itype_pt = ISSUE_TYPE_PT.get(itype, itype)
                parts.append(
                    f"Problema: {itype_pt}, severidade {issue.get('severity')}, "
                    f"em {issue.get('location')}: {issue.get('description')}"
                )
        else:
            parts.append("Sem problemas detetados. Prateleira em bom estado.")
        if reasoning and issues:
            parts.append(f"Raciocínio: {reasoning}")
        moment = f"Inspeção em {ts}" if ts else "Inspeção sem data"
        if weekday:
            moment += f" ({weekday} às {hour}h)"
        parts.append(moment + ".")
        return " ".join(parts)

    def index_inspection(self, inspection: dict) -> str:
        """Indexa uma inspeção no armazenamento e devolve o resumo gerado."""
        chunks = self.build_chunks(inspection)
        documents = [c["text"] for c in chunks]
        embeddings = self._embed(documents)
        self._upsert(
            ids=[c["chunk_id"] for c in chunks],
            embeddings=embeddings,
            documents=documents,
            metadatas=[c["metadata"] for c in chunks],
        )
        return self.build_summary(inspection)

    def search(self, query: str, k: int = 3) -> list[dict]:
        """Devolve os registos mais semelhantes à pergunta recebida."""
        if self._count() == 0:
            return []
        embedding = self._embed([query])[0]
        res = self._query(embedding, min(k, self._count()))
        out = []
        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        for i in range(len(ids)):
            meta = metas[i] or {}
            inspection_id = meta.get("inspection_id") or ids[i].split("::", 1)[0]
            similarity = 1.0 - float(dists[i])
            out.append(
                {
                    "id": ids[i],
                    "chunk_id": ids[i],
                    "inspection_id": inspection_id,
                    "summary": docs[i],
                    "text": docs[i],
                    "metadata": metas[i],
                    "distance": dists[i],
                    "similarity_score": similarity,
                }
            )
        return out

    def answer_query(self, query: str, k: int = 3) -> dict:
        """Responde a uma pergunta sobre o histórico com base nas inspeções mais relevantes. Usa o modelo se disponível, ou uma resposta direta caso contrário."""
        retrieved = self.search(query, k=k)
        if not retrieved:
            return {
                "query": query,
                "answer": "Não há evidência suficiente nas inspeções recuperadas para responder (memória vazia).",
                "retrieved": [],
            }
        context = self._format_context(retrieved)
        prompt = config.PROMPTS_DIR.joinpath("rag_answer.txt").read_text(encoding="utf-8")
        full_prompt = prompt.replace("{query}", query).replace("{context}", context)
        try:
            answer = self.client.generate(full_prompt, temperature=0.0).strip()
        except (QuotaExhaustedError, LLMUnavailableError):
            answer = self._fallback_answer(retrieved)
        except Exception:
            answer = self._fallback_answer(retrieved)
        return {"query": query, "answer": answer, "retrieved": retrieved}

    def _fallback_answer(self, retrieved: list[dict]) -> str:
        """Resposta sem modelo: lista os registos recuperados com os seus dados principais."""
        strong = [r for r in retrieved if (1.0 - float(r.get("distance", 1.0))) >= 0.05]
        if not strong:
            return "Não há evidência suficiente nas inspeções recuperadas para responder."
        lines = ["Com base no histórico recuperado:"]
        for r in strong:
            m = r.get("metadata", {})
            lines.append(
                f"- {r['inspection_id']} ({m.get('timestamp', '?')}, "
                f"{m.get('zone_id', '?')}, estado {m.get('overall_status', '?')}, "
                f"fill rate {m.get('fill_rate', '?')}): {r['summary']}"
            )
        return "\n".join(lines)

    def build_chunks(self, inspection: dict) -> list[dict]:
        """Divide uma inspeção em pedaços indexáveis conforme a estratégia configurada."""
        inspection_id = inspection.get("inspection_id", "")
        if self.chunking_strategy == "inspection_summary":
            metadata = self._build_metadata(inspection)
            metadata.update(
                {
                    "chunk_id": f"{inspection_id}::summary",
                    "chunk_type": "inspection_summary",
                    "severity": metadata.get("max_severity", "none"),
                }
            )
            return [
                {
                    "chunk_id": metadata["chunk_id"],
                    "text": self.build_summary(inspection),
                    "metadata": metadata,
                }
            ]

        chunks = []
        issues = inspection.get("issues", []) or []
        if not issues:
            metadata = self._build_metadata(inspection)
            metadata.update(
                {
                    "chunk_id": f"{inspection_id}::normal",
                    "chunk_type": "normal_inspection",
                    "severity": "none",
                }
            )
            return [
                {
                    "chunk_id": metadata["chunk_id"],
                    "text": self._build_normal_chunk_text(inspection),
                    "metadata": metadata,
                }
            ]

        for idx, issue in enumerate(issues, start=1):
            issue_id = issue.get("issue_id") or f"ISS_{idx:03d}"
            chunk_id = f"{inspection_id}::{issue_id}"
            metadata = self._build_metadata(inspection)
            metadata.update(
                {
                    "chunk_id": chunk_id,
                    "chunk_type": "issue",
                    "issue_id": issue_id,
                    "issue_type": issue.get("type") or "",
                    "severity": issue.get("severity") or "",
                }
            )
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": self._build_issue_chunk_text(inspection, issue, issue_id),
                    "metadata": metadata,
                }
            )
        return chunks

    def index_all_inspections(self) -> int:
        """Indexa todas as inspeções guardadas em disco. Devolve o número de registos indexados."""
        count = 0
        for path in sorted(config.INSPECTIONS_DIR.glob("*.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if record.get("overall_status") == "error":
                continue
            self.index_inspection(record)
            count += 1
        return count

    def _format_context(self, retrieved: list[dict]) -> str:
        """Formata os registos recuperados como texto para incluir no prompt do modelo."""
        lines = []
        for r in retrieved:
            meta = r.get("metadata", {})
            lines.append(
                f"- {r['inspection_id']} (data {meta.get('date', '?')}, "
                f"{meta.get('zone_id', '?')}, chunk {meta.get('chunk_type', '?')}): {r['summary']}"
            )
        return "\n".join(lines)

    def _build_metadata(self, inspection: dict) -> dict:
        """Extrai os campos simples de uma inspeção para guardar junto ao vetor no armazenamento."""
        issues = inspection.get("issues", [])
        issue_types = sorted({i.get("type", "other") for i in issues})
        max_sev = max(
            (SEVERITY_ORDER.get(i.get("severity"), 0) for i in issues), default=0
        )
        sev_name = {1: "low", 2: "medium", 3: "high"}.get(max_sev, "none")
        weekday, hour = self._weekday_hour(inspection.get("timestamp", ""))
        ts = inspection.get("timestamp", "")
        return {
            "inspection_id": inspection.get("inspection_id", ""),
            "timestamp": ts,
            "date": ts[:10] if ts else "",
            "zone_id": inspection.get("zone_id", ""),
            "overall_status": inspection.get("overall_status", ""),
            "issue_types": ",".join(issue_types),
            "max_severity": sev_name,
            "fill_rate": float(inspection.get("shelf_fill_rate", 0.0)),
            "image_path": inspection.get("image_path", ""),
            "weekday": weekday or "",
            "hour": hour if hour is not None else -1,
        }

    def _build_issue_chunk_text(self, inspection: dict, issue: dict, issue_id: str) -> str:
        """Cria o texto de um pedaço focado num problema específico da inspeção."""
        products = ", ".join(inspection.get("products_detected", [])) or "sem produtos identificados"
        reasoning = str(inspection.get("model_reasoning", "")).strip()
        if len(reasoning) > 220:
            reasoning = reasoning[:217].rstrip() + "..."
        return " ".join(
            [
                f"inspection_id: {inspection.get('inspection_id', '')}.",
                f"timestamp: {inspection.get('timestamp', '')}.",
                f"zone_id: {inspection.get('zone_id', '')}.",
                f"overall_status: {inspection.get('overall_status', '')}.",
                f"shelf_fill_rate: {inspection.get('shelf_fill_rate', 0.0)}.",
                f"products_detected: {products}.",
                f"issue_id: {issue_id}.",
                f"issue_type: {issue.get('type', '')}.",
                f"severity: {issue.get('severity', '')}.",
                f"location: {issue.get('location', '')}.",
                f"affected_area_pct: {issue.get('affected_area_pct', '')}.",
                f"description: {issue.get('description', '')}.",
                f"model_reasoning: {reasoning}.",
            ]
        )

    def _build_normal_chunk_text(self, inspection: dict) -> str:
        """Cria o texto de uma inspeção sem problemas para a estratégia de pedaços por problema."""
        products = ", ".join(inspection.get("products_detected", [])) or "sem produtos identificados"
        return " ".join(
            [
                f"inspection_id: {inspection.get('inspection_id', '')}.",
                f"timestamp: {inspection.get('timestamp', '')}.",
                f"zone_id: {inspection.get('zone_id', '')}.",
                f"overall_status: {inspection.get('overall_status', '')}.",
                f"shelf_fill_rate: {inspection.get('shelf_fill_rate', 0.0)}.",
                f"products_detected: {products}.",
                "chunk_type: normal_inspection.",
                "Sem problemas detetados; prateleira normal.",
                f"model_reasoning: {inspection.get('model_reasoning', '')}.",
            ]
        )

    def _weekday_hour(self, ts: str) -> tuple[Optional[str], Optional[int]]:
        """Extrai o dia da semana em português e a hora de um timestamp. Devolve (None, None) se o formato for inválido."""
        try:
            dt = datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ")
            return WEEKDAYS_PT[dt.weekday()], dt.hour
        except (ValueError, TypeError):
            return None, None

    def offline_demo(self, output_path: Optional[Path] = None) -> Path:
        """Indexa inspeções simuladas, corre queries e escreve o relatório. Devolve o caminho do ficheiro criado."""
        inspections = self._demo_inspections()
        self._clear_store()
        for insp in inspections:
            self.index_inspection(insp)

        queries = [
            "Quando foi a última vez que a zona Z_S1 teve prateleira vazia?",
            "Que zonas tiveram problemas de planograma?",
            "Existe algum padrão nos problemas de produtos danificados?",
            "Que inspeções mostram desalinhamento?",
        ]
        results = [self.answer_query(q, k=3) for q in queries]

        self._print_demo(inspections, results)
        if output_path is None:
            output_path = config.REPORTS_DIR / "rag_demo.md"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            self._render_demo_markdown(inspections, results), encoding="utf-8"
        )
        return output_path

    def _print_demo(self, inspections: list[dict], results: list[dict]) -> None:
        """Imprime no terminal os resultados da demonstração offline."""
        print(f"Embedder: {self.embedder_kind} | Vector store: {self.store_kind}")
        print(f"Inspeções indexadas: {len(inspections)}\n")
        for res in results:
            print(f"QUERY: {res['query']}")
            for r in res["retrieved"]:
                m = r.get("metadata", {})
                sim = 1.0 - float(r.get("distance", 1.0))
                print(
                    f"  - {r['inspection_id']} ({m.get('timestamp', '?')}, "
                    f"{m.get('zone_id', '?')}) dist={float(r.get('distance', 0)):.3f} "
                    f"sim={sim:.3f}"
                )
            print(f"  RESPOSTA: {res['answer']}\n")

    def _render_demo_markdown(self, inspections: list[dict], results: list[dict]) -> str:
        """Constrói o Markdown da demonstração com as inspeções, queries e nota sobre o backend utilizado."""
        lines = ["# Demonstração RAG Offline", ""]
        lines += ["## Inspeções Indexadas", ""]
        lines.append("| inspection_id | timestamp | zone_id | status | summary |")
        lines.append("|---|---|---|---|---|")
        for insp in inspections:
            summary = self.build_summary(insp).replace("|", "/").replace("\n", " ")
            lines.append(
                f"| {insp['inspection_id']} | {insp['timestamp']} | {insp['zone_id']} "
                f"| {insp['overall_status']} | {summary} |"
            )
        lines.append("")

        lines += ["## Queries Testadas", ""]
        for res in results:
            lines.append(f"### Query: {res['query']}")
            lines.append("")
            lines.append("Resultados recuperados:")
            for r in res["retrieved"]:
                m = r.get("metadata", {})
                sim = 1.0 - float(r.get("distance", 1.0))
                lines.append(
                    f"- {r['inspection_id']} ({m.get('timestamp', '?')}, "
                    f"{m.get('zone_id', '?')}, dist {float(r.get('distance', 0)):.3f}, "
                    f"sim {sim:.3f}): {r['summary']}"
                )
            lines.append("")
            lines.append(f"**Resposta final:** {res['answer']}")
            lines.append("")

        lines += ["## Nota Técnica", ""]
        if self.embedder_kind == "sentence-transformers":
            lines.append(
                "Embeddings gerados com `sentence-transformers/"
                "paraphrase-multilingual-MiniLM-L12-v2` (multilingue, suporta português)."
            )
        else:
            lines.append(
                "sentence-transformers indisponível: foi usado o embedder de "
                "fallback determinístico por hashing (bag-of-words, hashing trick, "
                "normalizado L2). Captura sobreposição de termos, não semântica "
                "profunda; serve apenas para validar o pipeline offline. A versão "
                "principal usa sentence-transformers."
            )
        if self.store_kind == "chromadb":
            lines.append("Vector store: ChromaDB persistente em `vectorstore/`.")
        else:
            lines.append(
                "ChromaDB indisponível: foi usado o vector store de fallback "
                "(JSON persistente em `vectorstore/fallback_store.json`, similaridade "
                "de cosseno). A versão principal usa ChromaDB."
            )
        if not getattr(self.client, "api_key", ""):
            lines.append(
                "Respostas geradas pelo fallback determinístico (sem GEMINI_API_KEY): "
                "usam apenas os registos recuperados e citam inspection_id e timestamp."
            )
        lines.append("")
        return "\n".join(lines)

    def _demo_inspections(self) -> list[dict]:
        """Devolve um conjunto fixo de inspeções simuladas usado pela demonstração offline."""
        return [
            {
                "inspection_id": "INS_20250601_090000_001",
                "timestamp": "2025-06-01T09:00:00Z",
                "image_path": "data/images/demo_normal.jpg",
                "zone_id": "Z_S1",
                "overall_status": "ok",
                "issues": [],
                "shelf_fill_rate": 0.96,
                "products_detected": ["cereais", "bolachas"],
                "model_reasoning": "Prateleira cheia e alinhada, sem anomalias visíveis.",
            },
            {
                "inspection_id": "INS_20250601_100000_002",
                "timestamp": "2025-06-01T10:00:00Z",
                "image_path": "data/images/demo_empty_s3.jpg",
                "zone_id": "Z_S3",
                "overall_status": "warning",
                "issues": [
                    {
                        "issue_id": "ISS_001",
                        "type": "empty_shelf",
                        "location": "prateleira inferior, lado esquerdo",
                        "severity": "medium",
                        "description": "Área parcialmente vazia na prateleira inferior.",
                        "confidence": 0.82,
                        "affected_area_pct": 0.35,
                    }
                ],
                "shelf_fill_rate": 0.65,
                "products_detected": ["detergentes", "produtos de limpeza"],
                "model_reasoning": "Zona vazia no lado esquerdo inferior; restante prateleira normal.",
            },
            {
                "inspection_id": "INS_20250603_150000_003",
                "timestamp": "2025-06-03T15:00:00Z",
                "image_path": "data/images/demo_empty_s1.jpg",
                "zone_id": "Z_S1",
                "overall_status": "critical",
                "issues": [
                    {
                        "issue_id": "ISS_001",
                        "type": "empty_shelf",
                        "location": "prateleira central e inferior",
                        "severity": "high",
                        "description": "Mais de metade da prateleira sem produto (rutura de stock).",
                        "confidence": 0.9,
                        "affected_area_pct": 0.62,
                    }
                ],
                "shelf_fill_rate": 0.38,
                "products_detected": ["conservas"],
                "model_reasoning": "Rutura de stock acentuada na zona central e inferior.",
            },
            {
                "inspection_id": "INS_20250604_113000_004",
                "timestamp": "2025-06-04T11:30:00Z",
                "image_path": "data/images/demo_planogram_s3.jpg",
                "zone_id": "Z_S3",
                "overall_status": "warning",
                "issues": [
                    {
                        "issue_id": "ISS_001",
                        "type": "wrong_product",
                        "location": "prateleira do meio, secção central",
                        "severity": "low",
                        "description": "Produto fora da posição do planograma.",
                        "confidence": 0.6,
                        "affected_area_pct": 0.1,
                    },
                    {
                        "issue_id": "ISS_002",
                        "type": "label_missing",
                        "location": "prateleira do meio",
                        "severity": "medium",
                        "description": "Etiqueta de preço em falta.",
                        "confidence": 0.7,
                        "affected_area_pct": 0.05,
                    },
                ],
                "shelf_fill_rate": 0.8,
                "products_detected": ["snacks"],
                "model_reasoning": "Violação de planograma: produto trocado e etiqueta em falta.",
            },
            {
                "inspection_id": "INS_20250605_173000_005",
                "timestamp": "2025-06-05T17:30:00Z",
                "image_path": "data/images/demo_damaged_s2.jpg",
                "zone_id": "Z_S2",
                "overall_status": "warning",
                "issues": [
                    {
                        "issue_id": "ISS_001",
                        "type": "damaged",
                        "location": "lado direito",
                        "severity": "high",
                        "description": "Embalagem visivelmente danificada junto à borda.",
                        "confidence": 0.74,
                        "affected_area_pct": 0.1,
                    }
                ],
                "shelf_fill_rate": 0.7,
                "products_detected": ["bebidas"],
                "model_reasoning": "Embalagem danificada no lado direito da prateleira.",
            },
            {
                "inspection_id": "INS_20250602_140000_006",
                "timestamp": "2025-06-02T14:00:00Z",
                "image_path": "data/images/demo_misaligned_s4.jpg",
                "zone_id": "Z_S4",
                "overall_status": "warning",
                "issues": [
                    {
                        "issue_id": "ISS_001",
                        "type": "misaligned",
                        "location": "prateleira superior, ao centro",
                        "severity": "low",
                        "description": "Desalinhamento visível: produtos desalinhados e tombados ao centro.",
                        "confidence": 0.66,
                        "affected_area_pct": 0.15,
                    }
                ],
                "shelf_fill_rate": 0.85,
                "products_detected": ["produtos de higiene"],
                "model_reasoning": "Desalinhamento de produtos na prateleira superior.",
            },
        ]


def compare_chunking_strategies(
    eval_queries: list[dict], inspections: list[dict], k: int = 3
) -> dict:
    """Compara as duas estratégias de divisão em pedaços com Recall@k. Devolve métricas e resultados por query."""
    strategies = ["inspection_summary", "issue_chunks"]
    memories = {s: RAGMemory(chunking_strategy=s) for s in strategies}
    for rag in memories.values():
        rag._clear_store()
        for inspection in inspections:
            rag.index_inspection(inspection)

    per_query = []
    hits = {s: 0 for s in strategies}
    for item in eval_queries:
        query = item["query"]
        expected = item.get("relevant_inspection_ids", item.get("relevant_ids", []))
        expected_set = set(expected)
        row = {"query": query, "expected": expected, "strategies": {}}
        for strategy, rag in memories.items():
            results = rag.search(query, k=k)
            retrieved = [r.get("inspection_id", "") for r in results]
            hit = bool(expected_set & set(retrieved))
            hits[strategy] += 1 if hit else 0
            row["strategies"][strategy] = {
                "retrieved_inspection_ids": retrieved,
                "retrieved_chunk_ids": [r.get("chunk_id", r.get("id", "")) for r in results],
                "hit": hit,
            }
        per_query.append(row)

    n = len(eval_queries)
    metrics = {
        s: {
            f"recall_at_{k}": round(hits[s] / n, 3) if n else 0.0,
            "hits": hits[s],
            "n_queries": n,
        }
        for s in strategies
    }
    first = memories[strategies[0]]
    return {
        "k": k,
        "n_inspections": len(inspections),
        "n_queries": n,
        "embedder_kind": first.embedder_kind,
        "store_kind": first.store_kind,
        "metrics": metrics,
        "per_query": per_query,
    }


def _chunking_demo_inspections() -> list[dict]:
    """Devolve as inspeções simuladas para a comparação de estratégias de divisão em pedaços."""
    rag = RAGMemory()
    inspections = rag._demo_inspections()
    inspections.append(
        {
            "inspection_id": "INS_20250606_121500_007",
            "timestamp": "2025-06-06T12:15:00Z",
            "image_path": "data/images/demo_tipped_s4.jpg",
            "zone_id": "Z_S4",
            "overall_status": "critical",
            "issues": [
                {
                    "issue_id": "ISS_001",
                    "type": "tipped_product",
                    "location": "prateleira inferior, lado direito",
                    "severity": "high",
                    "description": "Produtos tombados bloqueiam parte da frente da prateleira.",
                    "confidence": 0.84,
                    "affected_area_pct": 0.28,
                },
                {
                    "issue_id": "ISS_002",
                    "type": "misaligned",
                    "location": "prateleira inferior",
                    "severity": "medium",
                    "description": "Fileiras desalinhadas junto aos produtos tombados.",
                    "confidence": 0.77,
                    "affected_area_pct": 0.22,
                },
            ],
            "shelf_fill_rate": 0.72,
            "products_detected": ["iogurtes", "sobremesas"],
            "model_reasoning": "Produtos tombados e desalinhados criam uma ocorrência de severidade alta.",
        }
    )
    inspections.append(
        {
            "inspection_id": "INS_20250607_090500_008",
            "timestamp": "2025-06-07T09:05:00Z",
            "image_path": "data/images/demo_planogram_s2.jpg",
            "zone_id": "Z_S2",
            "overall_status": "warning",
            "issues": [
                {
                    "issue_id": "ISS_001",
                    "type": "wrong_product",
                    "location": "prateleira superior, lado esquerdo",
                    "severity": "medium",
                    "description": "Produto de outra categoria ocupa espaço reservado no planograma.",
                    "confidence": 0.79,
                    "affected_area_pct": 0.18,
                }
            ],
            "shelf_fill_rate": 0.88,
            "products_detected": ["bebidas", "snacks"],
            "model_reasoning": "Há violação de planograma por produto colocado na categoria errada.",
        }
    )
    return inspections


def _chunking_demo_queries() -> list[dict]:
    """Devolve as queries com respostas esperadas para a comparação offline."""
    return [
        {
            "query": "Quando houve prateleira vazia na zona Z_S1?",
            "relevant_inspection_ids": ["INS_20250603_150000_003"],
        },
        {
            "query": "Que inspeção teve problema de planograma na zona Z_S3?",
            "relevant_inspection_ids": ["INS_20250604_113000_004"],
        },
        {
            "query": "Houve produto danificado na zona Z_S2?",
            "relevant_inspection_ids": ["INS_20250605_173000_005"],
        },
        {
            "query": "Onde apareceu desalinhamento na zona Z_S4?",
            "relevant_inspection_ids": ["INS_20250602_140000_006", "INS_20250606_121500_007"],
        },
        {
            "query": "Qual inspeção mostra prateleira normal na zona Z_S1?",
            "relevant_inspection_ids": ["INS_20250601_090000_001"],
        },
        {
            "query": "Quando houve produto tombado com severidade alta?",
            "relevant_inspection_ids": ["INS_20250606_121500_007"],
        },
    ]


def _render_chunking_comparison_markdown(result: dict) -> str:
    """Constrói o Markdown com os resultados da comparação entre as duas estratégias."""
    k = result["k"]
    metrics = result["metrics"]
    lines = ["# Comparação de Estratégias de Chunking RAG", ""]
    lines += ["## Estratégias Comparadas", ""]
    lines += [
        "### inspection_summary",
        "Descrição: um chunk por inspeção com summary rico.",
        "",
        "### issue_chunks",
        "Descrição: um chunk por issue com contexto da inspeção.",
        "",
    ]
    lines += ["## Configuração", ""]
    lines.append(f"- k: {k}")
    lines.append(f"- número de inspeções: {result['n_inspections']}")
    lines.append(f"- número de queries: {result['n_queries']}")
    lines.append(f"- embedder usado: {result.get('embedder_kind') or 'desconhecido'}")
    lines.append(f"- vector store: {result.get('store_kind') or 'desconhecido'}")
    lines.append("")
    lines += ["## Resultados Globais", ""]
    lines.append(f"| Estratégia | Recall@{k} |")
    lines.append("|---|---:|")
    for strategy in ["inspection_summary", "issue_chunks"]:
        lines.append(f"| {strategy} | {metrics[strategy][f'recall_at_{k}']:.3f} |")
    lines.append("")
    lines += ["## Resultados por Query", ""]
    lines.append(
        "| Query | Esperado | Recuperado inspection_summary | Hit | Recuperado issue_chunks | Hit |"
    )
    lines.append("|---|---|---|---|---|---|")
    for row in result["per_query"]:
        summary = row["strategies"]["inspection_summary"]
        issue = row["strategies"]["issue_chunks"]
        lines.append(
            "| "
            + " | ".join(
                [
                    row["query"].replace("|", "/"),
                    ", ".join(row["expected"]),
                    ", ".join(summary["retrieved_inspection_ids"]),
                    str(summary["hit"]),
                    ", ".join(issue["retrieved_inspection_ids"]),
                    str(issue["hit"]),
                ]
            )
            + " |"
        )
    lines.append("")
    lines += ["## Discussão", ""]
    lines.append(
        "- `inspection_summary` tende a funcionar melhor para queries gerais sobre estado da zona."
    )
    lines.append(
        "- `issue_chunks` tende a funcionar melhor para queries específicas sobre tipos de problema/localização."
    )
    lines.append("- Resultados dependem da qualidade dos summaries e embeddings.")
    lines.append(
        "- No modo fallback hashing os valores são apenas validação funcional, não avaliação semântica definitiva."
    )
    lines.append("")
    return "\n".join(lines)


def run_chunking_comparison_demo(k: int = 3) -> dict:
    """Executa a comparação offline e grava os resultados em Markdown e JSON. Devolve o dicionário de resultados."""
    inspections = _chunking_demo_inspections()
    queries = _chunking_demo_queries()
    result = compare_chunking_strategies(queries, inspections, k=k)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    md_path = config.REPORTS_DIR / "rag_chunking_comparison.md"
    json_path = config.REPORTS_DIR / "rag_chunking_comparison.json"
    md_path.write_text(_render_chunking_comparison_markdown(result), encoding="utf-8")
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Embedder: {result.get('embedder_kind')} | Vector store: {result.get('store_kind')}")
    print(f"Inspeções: {result['n_inspections']} | Queries: {result['n_queries']} | k={k}")
    for strategy, metric in result["metrics"].items():
        print(f"{strategy}: Recall@{k}={metric[f'recall_at_{k}']:.3f}")
    print(f"Relatório Markdown: {md_path}")
    print(f"Relatório JSON: {json_path}")
    return result


def _main() -> None:
    """Ponto de entrada da linha de comandos: demonstração, reindexação e queries."""
    parser = argparse.ArgumentParser(description="RAG Memory (TP2 LIACD)")
    parser.add_argument(
        "--offline-demo",
        action="store_true",
        help="Indexar inspeções simuladas e correr queries sem API",
    )
    parser.add_argument(
        "--compare-chunking-demo",
        action="store_true",
        help="Comparar inspection_summary vs issue_chunks com Recall@3 offline",
    )
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("reindex", help="Indexar todas as inspeções em data/inspections/")
    p_q = sub.add_parser("query", help="Responder a uma pergunta histórica")
    p_q.add_argument("text")
    p_q.add_argument("-k", type=int, default=3)
    args = parser.parse_args()

    rag = RAGMemory()
    if args.offline_demo:
        path = rag.offline_demo()
        print(f"Demonstração RAG escrita em {path}")
        return
    if args.compare_chunking_demo:
        run_chunking_comparison_demo(k=3)
        return
    if args.cmd == "reindex":
        n = rag.index_all_inspections()
        print(f"Indexadas {n} inspeções.")
    elif args.cmd == "query":
        result = rag.answer_query(args.text, k=args.k)
        print(result["answer"])
        print("\nInspeções recuperadas:")
        for r in result["retrieved"]:
            print(f"  - {r['inspection_id']} (dist={r['distance']:.3f})")
    else:
        parser.print_help()


if __name__ == "__main__":
    _main()
