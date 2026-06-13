"""
Compara os resultados do sistema com um ground truth e produz métricas de qualidade.
Guarda os resultados em JSON e em Markdown na pasta de relatórios.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import config
from llm import GeminiClient, QuotaExhaustedError, extract_json
from shelf_inspector import ShelfInspector, VALID_STRATEGIES
from rule_engine import RuleEngine
from rag_memory import RAGMemory

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")
EVAL_DIR = ROOT / "data"
STATUSES = {"ok", "warning", "critical"}
ISSUE_FIELDS = ("type", "location", "severity", "description", "confidence", "affected_area_pct")
RECORD_FIELDS = (
    "inspection_id",
    "timestamp",
    "zone_id",
    "overall_status",
    "issues",
    "shelf_fill_rate",
    "products_detected",
    "model_reasoning",
)


class LLMJudge:
    """Usa o modelo como avaliador externo para medir fidelidade e relevância das respostas."""

    def __init__(self, client: GeminiClient) -> None:
        self.client = client
        self.prompt = config.PROMPTS_DIR.joinpath("llm_judge.txt").read_text(encoding="utf-8")
        self.transcript: list[dict] = []

    def judge(self, criterion: str, system_output: str, reference: str = "") -> dict:
        """Avalia a saída do sistema segundo um critério com o modelo como juiz. Devolve pontuação e justificação."""
        full = (
            self.prompt.replace("{criterion}", criterion)
            .replace("{reference}", reference or "n/a")
            .replace("{system_output}", system_output)
        )
        response = self.client.generate(full, temperature=0.0)
        parsed = extract_json(response) or {
            "score": 0,
            "justification": "Resposta do juiz não parseável.",
            "detected_problems": ["json inválido"],
        }
        self.transcript.append({"criterion": criterion, "result": parsed})
        return parsed

    def judge_hallucination(self, image_path: str, descriptions: list[str]) -> Optional[float]:
        """Estima a taxa de alucinação verificando visualmente cada descrição contra a imagem. Devolve a proporção de afirmações não verificáveis, ou None em caso de erro."""
        if not descriptions:
            return 0.0
        listing = "\n".join(f"{i+1}. {d}" for i, d in enumerate(descriptions))
        prompt = (
            "És um verificador visual. Para cada afirmação abaixo, indica se é "
            "DIRECTAMENTE verificável na imagem fornecida (true) ou não (false). "
            "Devolve EXCLUSIVAMENTE JSON: {\"verifiable\": [true/false, ...]}.\n\n"
            f"AFIRMAÇÕES:\n{listing}"
        )
        try:
            response = self.client.generate(prompt, image_path=image_path, temperature=0.0)
        except Exception:
            return None
        parsed = extract_json(response) or {}
        flags = parsed.get("verifiable", [])
        if not isinstance(flags, list) or not flags:
            return None
        unverifiable = sum(1 for f in flags if not f)
        return unverifiable / len(descriptions)


def load_json_if_exists(path: Path) -> Optional[dict]:
    """Lê e faz parse de um ficheiro JSON. Devolve None se o ficheiro não existir ou estiver corrompido."""
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
    return None


def _infer_old_status(issues: list[dict]) -> str:
    """Deriva o status global a partir da lista de problemas quando o ground truth antigo não o indica. Devolve 'critical', 'warning' ou 'ok'."""
    if not issues:
        return "ok"
    if any(i.get("severity") == "high" for i in issues):
        return "critical"
    return "warning"


def _normalize_new(item: dict) -> dict:
    """Converte uma entrada no formato novo do ground truth para o esquema interno de avaliação. Devolve um dicionário normalizado."""
    image_path = item.get("image_path", "") or ""
    types = item.get("expected_issue_types", []) or []
    severity = item.get("expected_severity")
    return {
        "image_path": image_path,
        "image_name": Path(image_path).name if image_path else "",
        "zone_id": item.get("zone_id", "Z_EVAL"),
        "expected_overall_status": item.get("expected_overall_status"),
        "expected_issue_types": types,
        "expected_severity": severity,
        "expected_fill_rate_range": item.get("expected_fill_rate_range"),
        "expected_issues": [{"type": t, "severity": severity} for t in types],
        "notes": item.get("notes", ""),
    }


def _normalize_old(name: str, entry: dict) -> dict:
    """Converte uma entrada no formato antigo do ground truth para o esquema interno de avaliação. Devolve um dicionário normalizado."""
    issues = entry.get("issues", []) or []
    types = [i.get("type") for i in issues if i.get("type")]
    sevs = [i.get("severity") for i in issues if i.get("severity")]
    return {
        "image_path": entry.get("image_path", "") or "",
        "image_name": name,
        "zone_id": entry.get("zone_id", "Z_EVAL"),
        "expected_overall_status": _infer_old_status(issues),
        "expected_issue_types": types,
        "expected_severity": sevs[0] if sevs else None,
        "expected_fill_rate_range": None,
        "expected_issues": issues,
        "notes": entry.get("notes", ""),
    }


def load_ground_truth(path: str | Path) -> list[dict]:
    """Lê o ficheiro de ground truth e devolve a lista de casos normalizados. Aceita os formatos novo (lista em 'items') e antigo (dicionário por nome de imagem)."""
    path = Path(path)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    cases: list[dict] = []
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        for item in data["items"]:
            if isinstance(item, dict):
                cases.append(_normalize_new(item))
    elif isinstance(data, dict):
        for name, entry in data.items():
            if isinstance(entry, dict):
                cases.append(_normalize_old(name, entry))
    return cases


def resolve_image(case: dict, images_dir: Optional[Path]) -> Optional[Path]:
    """Encontra o ficheiro de imagem para um caso do ground truth, procurando por caminho absoluto e por nome. Devolve o caminho resolvido ou None se não existir."""
    ip = case.get("image_path", "")
    if ip:
        p = ROOT / ip
        if p.exists():
            return p
        p2 = Path(ip)
        if p2.is_absolute() and p2.exists():
            return p2
    name = case.get("image_name", "")
    if name and images_dir is not None and images_dir.is_dir():
        cand = images_dir / name
        if cand.exists():
            return cand
        matches = list(images_dir.rglob(name))
        if matches:
            return matches[0]
    return None


def normalize_fill(value) -> float:
    """Converte um valor de fill rate para a escala 0–1, corrigindo valores em percentagem (>1). Devolve 0.0 se o valor for inválido."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return 0.0
    if f > 1.5:
        f = f / 100.0
    return max(0.0, min(1.0, f))


def schema_valid(rec: dict) -> bool:
    """Verifica se um registo de inspeção tem todos os campos obrigatórios com valores válidos. Devolve True se o esquema estiver correto."""
    if any(k not in rec for k in RECORD_FIELDS):
        return False
    if rec.get("overall_status") not in STATUSES:
        return False
    issues = rec.get("issues")
    if not isinstance(issues, list):
        return False
    for it in issues:
        if not isinstance(it, dict) or any(f not in it for f in ISSUE_FIELDS):
            return False
    return True


def evaluate_visual(
    inspector: ShelfInspector,
    cases: list[dict],
    images_dir: Optional[Path],
    strategy: str,
    judge: Optional[LLMJudge],
) -> dict:
    """Corre o inspetor visual em todos os casos do ground truth com uma estratégia. Devolve as métricas agregadas e os detalhes por caso."""
    per_case: list[dict] = []
    errors: list[dict] = []
    det_recalls: list[float] = []
    fp_num = pred_total = 0
    sev_num = sev_den = 0
    fill_num = fill_den = 0
    status_num = status_den = 0
    json_ok = schema_ok = n_inspected = 0
    latencies: list[float] = []
    hallu: list[float] = []

    for case in cases:
        path = resolve_image(case, images_dir)
        label = case.get("image_name") or case.get("image_path") or "?"
        if path is None:
            errors.append({"image": label, "error": "imagem não encontrada"})
            continue

        t0 = time.perf_counter()
        try:
            rec = inspector.inspect_image(path, case["zone_id"], strategy)
        except Exception as exc:
            errors.append({"image": label, "error": f"falha na análise: {exc}"})
            continue
        latencies.append(time.perf_counter() - t0)

        if rec.get("overall_status") == "error":
            errors.append({"image": label, "error": rec.get("error", "erro de análise")})
            continue

        n_inspected += 1
        json_ok += 1 if rec.get("json_parse_ok", True) else 0
        schema_ok += 1 if schema_valid(rec) else 0

        pred_types = [i.get("type") for i in rec.get("issues", [])]
        pred_sevs = [i.get("severity") for i in rec.get("issues", [])]
        E = set(case["expected_issue_types"] or [])
        P = set(pred_types)

        if not E:
            det_recalls.append(1.0 if not P else 0.0)
        else:
            det_recalls.append(len(E & P) / len(E))

        pred_total += len(pred_types)
        fp_num += sum(1 for t in pred_types if t not in E)

        if case["expected_severity"] and E:
            sev_den += 1
            if case["expected_severity"] in pred_sevs:
                sev_num += 1

        rng = case["expected_fill_rate_range"]
        fill = normalize_fill(rec.get("shelf_fill_rate", 0))
        fill_in = None
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            fill_den += 1
            fill_in = rng[0] <= fill <= rng[1]
            if fill_in:
                fill_num += 1

        status_ok = None
        if case["expected_overall_status"]:
            status_den += 1
            status_ok = rec.get("overall_status") == case["expected_overall_status"]
            if status_ok:
                status_num += 1

        if judge is not None:
            r = judge.judge_hallucination(
                str(path), [i.get("description", "") for i in rec.get("issues", [])]
            )
            if r is not None:
                hallu.append(r)

        per_case.append(
            {
                "image": label,
                "expected_status": case["expected_overall_status"],
                "predicted_status": rec.get("overall_status"),
                "status_ok": status_ok,
                "expected_issue_types": sorted(E),
                "predicted_issue_types": sorted(P),
                "expected_severity": case["expected_severity"],
                "predicted_severities": pred_sevs,
                "fill_rate": fill,
                "expected_fill_rate_range": rng,
                "fill_in_range": fill_in,
            }
        )

    def ratio(num: int, den: int) -> Optional[float]:
        return round(num / den, 3) if den else None

    metrics = {
        "strategy": strategy,
        "n_cases": len(cases),
        "n_inspected": n_inspected,
        "n_errors": len(errors),
        "json_parse_rate": ratio(json_ok, n_inspected),
        "schema_valid_rate": ratio(schema_ok, n_inspected),
        "issue_detection_rate": round(sum(det_recalls) / len(det_recalls), 3) if det_recalls else None,
        "false_positive_rate": ratio(fp_num, pred_total) if pred_total else (0.0 if n_inspected else None),
        "severity_accuracy": ratio(sev_num, sev_den),
        "fill_rate_accuracy": ratio(fill_num, fill_den),
        "overall_status_accuracy": ratio(status_num, status_den),
        "hallucination_rate": (
            round(sum(hallu) / len(hallu), 3) if hallu else ("not_evaluated" if judge is None else None)
        ),
        "avg_latency_seconds": round(sum(latencies) / len(latencies), 3) if latencies else None,
    }
    return {"metrics": metrics, "per_case": per_case, "errors": errors}


def evaluate_rag(rag: RAGMemory, rag_gt: dict, judge: Optional[LLMJudge]) -> dict:
    """Avalia o componente RAG medindo recall e, se houver juiz, fidelidade e relevância das respostas. Devolve as métricas e os detalhes por query."""
    queries = rag_gt.get("queries", [])
    recall_hits = 0
    faithfulness_scores: list[int] = []
    relevance_scores: list[int] = []
    details = []

    for q in queries:
        query_text = q["query"]
        relevant_ids = set(q.get("relevant_ids", []))
        result = rag.answer_query(query_text, k=3)
        retrieved_ids = [r["inspection_id"] for r in result["retrieved"]]
        hit = bool(relevant_ids & set(retrieved_ids))
        recall_hits += 1 if hit else 0
        detail = {"query": query_text, "retrieved": retrieved_ids, "recall_hit": hit}

        if judge is not None and result["retrieved"]:
            context = "\n".join(r["summary"] for r in result["retrieved"])
            f = judge.judge(
                "Faithfulness: todas as afirmações da resposta são suportadas pelo contexto recuperado?",
                result["answer"],
                reference=context,
            )
            rel = judge.judge(
                "Answer Relevance: a resposta responde directamente à pergunta?",
                result["answer"],
                reference=query_text,
            )
            faithfulness_scores.append(f["score"])
            relevance_scores.append(rel["score"])
            detail["faithfulness_score"] = f["score"]
            detail["answer_relevance_score"] = rel["score"]
        details.append(detail)

    metrics = {"n_queries": len(queries)}
    if queries:
        metrics["recall_at_3"] = round(recall_hits / len(queries), 3)
    if faithfulness_scores:
        metrics["faithfulness_avg"] = round(sum(faithfulness_scores) / len(faithfulness_scores), 2)
    if relevance_scores:
        metrics["answer_relevance_avg"] = round(sum(relevance_scores) / len(relevance_scores), 2)
    return {"metrics": metrics, "details": details}


def evaluate_rules(engine: RuleEngine, rule_gt: dict) -> dict:
    """Avalia a capacidade do motor de regras de converter regras e de as executar corretamente. Devolve as métricas e os detalhes por caso."""
    cases = rule_gt.get("cases", [])
    parse_ok = correct = ambiguity_ok = 0
    n_ambiguous = 0
    details = []

    for case in cases:
        nl = case["natural_language"]
        rule = engine.parse_rule(nl)
        validation = rule.get("validation", {})
        is_parsed = bool(rule.get("conditions")) and validation.get("is_valid") is not None
        parse_ok += 1 if is_parsed else 0
        detail = {"natural_language": nl, "parsed": is_parsed}

        if case.get("expected_ambiguous"):
            n_ambiguous += 1
            detected = bool(validation.get("ambiguities")) or not validation.get("is_valid", True)
            ambiguity_ok += 1 if detected else 0
            detail["ambiguity_detected"] = detected

        if "test_inspection" in case:
            fired, _ = engine.evaluate_single_rule(rule, case["test_inspection"])
            expected = case.get("expected_fired", False)
            ok = fired == expected
            correct += 1 if ok else 0
            detail["fired"] = fired
            detail["expected_fired"] = expected
            detail["correct"] = ok
        details.append(detail)

    n = len(cases)
    n_exec = sum(1 for c in cases if "test_inspection" in c)
    metrics = {"n_cases": n}
    if n:
        metrics["rule_parse_rate"] = round(parse_ok / n, 3)
    if n_exec:
        metrics["rule_correctness"] = round(correct / n_exec, 3)
    if n_ambiguous:
        metrics["ambiguity_detection"] = round(ambiguity_ok / n_ambiguous, 3)
    return {"metrics": metrics, "details": details}


def _fmt(v) -> str:
    """Formata um valor para a tabela Markdown: 3 casas decimais para floats, 'N/A' para None."""
    if v is None:
        return "N/A"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def render_markdown(report: dict) -> str:
    """Constrói o relatório de avaliação em Markdown com configuração, métricas e erros. Devolve o texto completo do relatório."""
    cfg = report["config"]
    lines = ["# Relatório de Avaliação", ""]
    lines += ["## Configuração", ""]
    lines.append(f"- images-dir: {cfg.get('images_dir') or 'N/A'}")
    lines.append(f"- ground-truth: {cfg.get('ground_truth') or 'N/A'}")
    lines.append(f"- estratégias: {', '.join(cfg.get('strategies', []))}")
    lines.append(f"- judge: {'sim' if cfg.get('judge') else 'não'}")
    lines.append(f"- casos no ground truth: {report.get('n_cases', 0)}")
    lines.append(f"- imagens resolvidas: {report.get('n_found', 0)}")
    lines.append("")

    visual = report.get("visual", {})
    primary = cfg.get("strategies", [None])[0]
    lines += ["## Resumo Global", ""]
    if primary and primary in visual:
        m = visual[primary]["metrics"]
        lines.append(f"Estratégia de referência: **{primary}**")
        lines.append("")
        lines.append("| Métrica | Valor |")
        lines.append("|---|---|")
        lines.append(f"| imagens avaliadas | {m.get('n_inspected', 0)} |")
        lines.append(f"| parse rate | {_fmt(m.get('json_parse_rate'))} |")
        lines.append(f"| schema valid rate | {_fmt(m.get('schema_valid_rate'))} |")
        lines.append(f"| issue detection rate | {_fmt(m.get('issue_detection_rate'))} |")
        lines.append(f"| false positive rate | {_fmt(m.get('false_positive_rate'))} |")
        lines.append(f"| severity accuracy | {_fmt(m.get('severity_accuracy'))} |")
        lines.append(f"| fill rate accuracy | {_fmt(m.get('fill_rate_accuracy'))} |")
        lines.append(f"| overall status accuracy | {_fmt(m.get('overall_status_accuracy'))} |")
        lines.append(f"| hallucination rate | {_fmt(m.get('hallucination_rate'))} |")
    else:
        lines.append("Nenhuma análise visual executada (0 casos ou sem imagens).")
    lines.append("")

    lines += ["## Resultados por Estratégia", ""]
    lines.append("| estratégia | imagens | issue detection | false positives | severity acc | fill acc | status acc | latência média |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for strat in cfg.get("strategies", []):
        if strat not in visual:
            continue
        m = visual[strat]["metrics"]
        lines.append(
            f"| {strat} | {m.get('n_inspected', 0)} | {_fmt(m.get('issue_detection_rate'))} | "
            f"{_fmt(m.get('false_positive_rate'))} | {_fmt(m.get('severity_accuracy'))} | "
            f"{_fmt(m.get('fill_rate_accuracy'))} | {_fmt(m.get('overall_status_accuracy'))} | "
            f"{_fmt(m.get('avg_latency_seconds'))} |"
        )
    lines.append("")

    lines += ["## Erros", ""]
    missing = report.get("missing_images", [])
    if missing:
        lines.append(f"Imagens em falta ({len(missing)}):")
        for mm in missing[:50]:
            lines.append(f"- {mm}")
    else:
        lines.append("Sem imagens em falta.")
    lines.append("")
    seen = set()
    other_errors = []
    for strat in visual:
        for e in visual[strat]["errors"]:
            key = (e["image"], e["error"])
            if key not in seen and "não encontrada" not in e["error"]:
                seen.add(key)
                other_errors.append(e)
    if other_errors:
        lines.append("Outros erros/análises inválidas:")
        for e in other_errors[:50]:
            lines.append(f"- {e['image']}: {e['error']}")
    lines.append("")

    if "rag" in report:
        lines += ["## RAG", "", "```json", json.dumps(report["rag"]["metrics"], ensure_ascii=False, indent=2), "```", ""]
    if "rag_chunking" in report:
        lines += [
            "## RAG Chunking",
            "",
            "```json",
            json.dumps(report["rag_chunking"], ensure_ascii=False, indent=2),
            "```",
            "",
        ]
    if "rule_engine" in report:
        lines += ["## Rule Engine", "", "```json", json.dumps(report["rule_engine"]["metrics"], ensure_ascii=False, indent=2), "```", ""]

    lines += ["## Observações", ""]
    lines.append(
        "As métricas de severidade/fill rate só são calculadas quando o ground truth "
        "as especifica. Os resultados de hallucination rate requerem `--judge` activo."
    )
    lines.append("")
    return "\n".join(lines)


def find_sibling(name: str, images_dir: Optional[Path]) -> Optional[Path]:
    """Procura um ficheiro pelo nome na pasta de imagens. Devolve o caminho se existir, ou None."""
    if images_dir is not None:
        cand = images_dir / name
        if cand.exists():
            return cand
    return None


def load_rag_chunking_metrics() -> Optional[dict]:
    """Lê as métricas de chunking do RAG geradas por uma corrida anterior. Devolve um resumo com recall por estratégia, ou None se o ficheiro não existir."""
    path = config.REPORTS_DIR / "rag_chunking_comparison.json"
    data = load_json_if_exists(path)
    if not data:
        return None
    k = int(data.get("k", 3))
    metrics = data.get("metrics", {})
    return {
        f"inspection_summary_recall_at_{k}": metrics.get("inspection_summary", {}).get(f"recall_at_{k}"),
        f"issue_chunks_recall_at_{k}": metrics.get("issue_chunks", {}).get(f"recall_at_{k}"),
    }


def main() -> None:
    """Ponto de entrada do harness: lê os argumentos, corre a avaliação e guarda os relatórios JSON e Markdown."""
    parser = argparse.ArgumentParser(description="Harness de avaliação (TP2 LIACD)")
    parser.add_argument("--images-dir", default=None)
    parser.add_argument("--ground-truth", default=None)
    parser.add_argument("--output", default=str(config.REPORTS_DIR / "evaluation_report.json"))
    parser.add_argument("--strategy", default="cot_visual", choices=VALID_STRATEGIES)
    parser.add_argument("--compare-strategies", action="store_true")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Resolver ground truth/imagens sem chamar a API")
    args = parser.parse_args()

    config.ensure_dirs()
    images_dir = Path(args.images_dir) if args.images_dir else None

    if args.ground_truth:
        gt_path = Path(args.ground_truth)
    elif images_dir is not None and (images_dir / "ground_truth.json").exists():
        gt_path = images_dir / "ground_truth.json"
    else:
        gt_path = EVAL_DIR / "ground_truth.json"

    cases = load_ground_truth(gt_path)

    resolved = [(c, resolve_image(c, images_dir)) for c in cases]
    found = [c for c, p in resolved if p is not None]
    missing = [(c.get("image_name") or c.get("image_path") or "?") for c, p in resolved if p is None]

    if args.dry_run:
        print(f"[dry-run] Ground truth: {gt_path}")
        print(f"[dry-run] Casos no ground truth: {len(cases)}")
        print(f"[dry-run] Imagens resolvidas: {len(found)}")
        print(f"[dry-run] Imagens em falta: {len(missing)}")
        for mm in missing:
            print(f"   - em falta: {mm}")
        if not cases:
            print("[dry-run] 0 casos a avaliar. Verifique o ground truth e o --images-dir.")
        print("[dry-run] Concluído sem chamar a API.")
        return

    strategies = list(VALID_STRATEGIES) if args.compare_strategies else [args.strategy]
    report: dict = {
        "config": {
            "images_dir": str(images_dir) if images_dir else None,
            "ground_truth": str(gt_path),
            "strategies": strategies,
            "judge": bool(args.judge),
        },
        "n_cases": len(cases),
        "n_found": len(found),
        "missing_images": missing,
        "visual": {},
    }

    if not cases:
        print("[info] 0 casos no ground truth. A gerar relatório vazio (nada para avaliar).")
    else:
        client = GeminiClient()
        judge = LLMJudge(client) if args.judge else None
        inspector = ShelfInspector(client=client)
        for strat in strategies:
            print(f"A avaliar estratégia: {strat} ...")
            report["visual"][strat] = evaluate_visual(inspector, cases, images_dir, strat, judge)

        rag_gt = load_json_if_exists(
            find_sibling("rag_eval.json", images_dir) or EVAL_DIR / "rag_eval.json"
        )
        if rag_gt:
            print("A avaliar RAG ...")
            try:
                rag = RAGMemory(client=client)
                rag._ensure_store()
                rag._clear_store()
                rag.index_all_inspections()
                report["rag"] = evaluate_rag(rag, rag_gt, judge)
            except Exception as exc:
                print(f"[aviso] Avaliação RAG ignorada: {exc}")
                report["rag"] = {"metrics": {}, "error": str(exc)}

        rule_gt = load_json_if_exists(
            find_sibling("rule_eval.json", images_dir) or EVAL_DIR / "rule_eval.json"
        )
        if rule_gt:
            print("A avaliar Rule Engine ...")
            try:
                engine = RuleEngine(client=client)
                report["rule_engine"] = evaluate_rules(engine, rule_gt)
            except Exception as exc:
                print(f"[aviso] Avaliação Rule Engine ignorada: {exc}")
                report["rule_engine"] = {"metrics": {}, "error": str(exc)}

        if judge is not None:
            report["judge_transcript"] = judge.transcript

    rag_chunking = load_rag_chunking_metrics()
    if rag_chunking:
        report["rag_chunking"] = rag_chunking

    json_path = Path(args.output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = json_path.with_suffix(".md")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    print(f"\nRelatório JSON: {json_path.as_posix()}")
    print(f"Relatório Markdown: {md_path.as_posix()}")
    for strat, res in report["visual"].items():
        print(f"  [{strat}] {res['metrics']}")


if __name__ == "__main__":
    main()
