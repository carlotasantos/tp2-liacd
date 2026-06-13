"""
Gera relatórios de inspeção em Markdown com resumo, problemas, regras ativadas e contexto histórico.
Usa o modelo para sintetizar o texto quando disponível, ou produz um relatório estruturado diretamente caso contrário.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

try:
    from . import config
    from .llm import GeminiClient, QuotaExhaustedError, LLMUnavailableError
    from .rag_memory import RAGMemory
    from .rule_engine import RuleEngine
except ImportError:
    import config
    from llm import GeminiClient, QuotaExhaustedError, LLMUnavailableError
    from rag_memory import RAGMemory
    from rule_engine import RuleEngine


SEVERITY_ORDER = {"low": 1, "medium": 2, "high": 3}


class ReportGenerator:
    """Gera relatórios de sessão ou de zona a partir das inspeções, regras e histórico disponíveis."""

    def __init__(
        self,
        client: Optional[GeminiClient] = None,
        rag: Optional[RAGMemory] = None,
        rule_engine: Optional[RuleEngine] = None,
    ) -> None:
        config.ensure_dirs()
        self.client = client or GeminiClient()
        self.rag = rag or RAGMemory(client=self.client)
        self.rule_engine = rule_engine or RuleEngine(client=self.client)

    def generate_session_report(self, inspections: list[dict]) -> str:
        """Gera o relatório de um conjunto de inspeções. Usa o modelo se disponível, senão usa o renderizador direto."""
        inspections = [i for i in inspections if i.get("overall_status") != "error"]
        triggered = self._triggered_rules(inspections)
        stats = self._collect_stats(inspections)
        history = self._history_for_zones(stats["zones_with_issues"])

        session_data = self._format_session_data(inspections, stats)
        triggered_text = self._format_triggered_for_prompt(triggered)
        history_text = self._format_history_for_prompt(history)

        try:
            return self._llm_report(session_data, triggered_text, history_text)
        except (QuotaExhaustedError, LLMUnavailableError):
            return self.build_report_markdown(inspections, triggered, history)

    def generate_zone_report(self, zone_id: str, period: str) -> str:
        """Gera o relatório de uma zona num período de tempo."""
        start, end = self._parse_period(period)
        inspections = [
            r
            for r in self._load_all_inspections()
            if r.get("zone_id") == zone_id and self._in_period(r, start, end)
        ]
        if not inspections:
            return f"# Relatório {zone_id}\n\nSem inspeções no período '{period}'."
        return self.generate_session_report(inspections)

    def build_report_markdown(
        self,
        inspections: list[dict],
        triggered: list[dict],
        history: list[dict],
    ) -> str:
        """Constrói o relatório em Markdown diretamente a partir dos dados, sem usar o modelo. Garante sempre as cinco secções obrigatórias."""
        stats = self._collect_stats(inspections)
        all_issues = []
        for r in inspections:
            for i in r.get("issues", []):
                i = dict(i)
                i["_zone"] = r.get("zone_id", "?")
                all_issues.append(i)
        recommendations = self.format_recommendations(all_issues, triggered, history)
        history = [self._normalize_history(h) for h in history]

        lines: list[str] = ["# Relatório de Inspeção", ""]

        lines += ["## 1. Resumo Executivo", ""]
        avg_fill_all = (
            sum(float(r.get("shelf_fill_rate", 0)) for r in inspections) / len(inspections)
            if inspections else 0.0
        )
        critical_zones = [
            z for z, recs in stats["zones"].items()
            if any(r.get("overall_status") == "critical" for r in recs)
        ]
        warning_zones = [
            z for z, recs in stats["zones"].items()
            if not any(r.get("overall_status") == "critical" for r in recs)
            and any(r.get("overall_status") == "warning" for r in recs)
        ]
        issue_counts: dict[str, int] = {}
        for r in inspections:
            for i in r.get("issues", []):
                t = i.get("type", "other")
                issue_counts[t] = issue_counts.get(t, 0) + 1
        top_issues = sorted(issue_counts.items(), key=lambda x: x[1], reverse=True)[:3]

        fill_label = (
            "satisfatório" if avg_fill_all >= 0.80
            else ("preocupante" if avg_fill_all < 0.60 else "aceitável")
        )

        def _pl(n: int, singular: str, plural: str) -> str:
            return singular if n == 1 else plural

        para: list[str] = []
        para.append(
            f"Foram realizadas {stats['n_inspections']} "
            f"{_pl(stats['n_inspections'], 'inspeção', 'inspeções')} em "
            f"{stats['n_zones']} {_pl(stats['n_zones'], 'zona distinta', 'zonas distintas')}."
        )
        para.append(
            f"O fill rate médio da sessão foi de {avg_fill_all:.0%}, um valor {fill_label} "
            f"para o conjunto da loja."
        )
        ok_txt = (
            f"{stats['ok']} {_pl(stats['ok'], 'encontra-se em bom estado', 'encontram-se em bom estado')}"
        )
        warn_txt = f"{stats['warnings']} {_pl(stats['warnings'], 'apresenta alertas', 'apresentam alertas')}"
        crit_txt = f"{stats['critical']} {_pl(stats['critical'], 'está em estado crítico', 'estão em estado crítico')}"
        para.append(f"Das zonas inspecionadas, {ok_txt}, {warn_txt} e {crit_txt}.")
        if critical_zones:
            para.append(
                f"As zonas críticas — {', '.join(critical_zones)} — requerem intervenção imediata "
                f"antes da próxima hora de maior afluência."
            )
        if warning_zones:
            para.append(
                f"As zonas em alerta ({', '.join(warning_zones)}) têm problemas que devem ser "
                f"resolvidos com brevidade para evitar perda de vendas."
            )
        if stats["total_issues"] > 0 and top_issues:
            issue_names = {
                "empty_shelf": "prateleira vazia", "misaligned": "desalinhamento",
                "damaged": "produto danificado", "wrong_product": "produto errado",
                "label_missing": "etiqueta em falta", "other": "outra anomalia",
            }
            top_str = " e ".join(
                f"{issue_names.get(t, t)} ({n} {_pl(n, 'ocorrência', 'ocorrências')})"
                for t, n in top_issues[:2]
            )
            para.append(f"Os problemas mais frequentes foram {top_str}.")
        n_rules = len(triggered)
        if n_rules:
            para.append(
                f"{n_rules} {_pl(n_rules, 'regra de alerta disparou', 'regras de alerta dispararam')} "
                f"nesta sessão com base nos dados recolhidos."
            )
        else:
            para.append("Nenhuma regra de alerta foi ativada nesta sessão.")
        para.append(self._operational_conclusion(stats))

        lines.append(" ".join(para))
        lines.append("")

        lines += ["## 2. Problemas por Zona", ""]
        any_zone = False
        for zone, recs_z in stats["zones"].items():
            issues = [i for r in recs_z for i in r.get("issues", [])]
            if not issues:
                continue
            any_zone = True
            avg_fill = sum(float(r.get("shelf_fill_rate", 0)) for r in recs_z) / len(recs_z)
            status = self._worst_status(recs_z)
            products = sorted({p for r in recs_z for p in r.get("products_detected", [])})
            lines.append(f"### {zone}")
            lines.append(f"- Estado: {status}")
            lines.append(f"- Fill rate médio: {avg_fill:.2f}")
            lines.append(
                f"- Produtos visíveis: {', '.join(products) if products else 'nenhum identificado'}"
            )
            lines.append("- Problemas:")
            for i in issues:
                lines.append(
                    f"  - {i.get('type')} [{i.get('severity')}] em {i.get('location')} "
                    f"(confiança {float(i.get('confidence', 0)):.2f}): {i.get('description')}"
                )
            zone_history = [h for h in history if h.get("zone_id") == zone]
            if zone_history:
                lines.append("- Histórico da zona (RAG):")
                for h in zone_history:
                    lines.append(
                        f"  - {h['inspection_id']} ({h['date']}, similaridade {h['similarity_score']:.2f}): {h['summary']}"
                    )
            lines.append("")
        if not any_zone:
            lines.append("Nenhuma zona com problemas nesta sessão.")
            lines.append("")

        lines += ["## 3. Regras Disparadas", ""]
        if triggered:
            for note in triggered:
                lines.extend(self._render_rule(note))
                lines.append("")
        else:
            lines.append("Nenhuma regra disparou nesta sessão.")
            lines.append("")

        lines += ["## 4. Contexto Histórico Relevante", ""]
        if history:
            for h in history:
                lines.append(
                    f"- {h['inspection_id']} ({h['date']}, {h['zone_id']}, "
                    f"similaridade {h['similarity_score']:.2f}): {h['summary']}"
                )
        else:
            lines.append("Sem contexto histórico recuperado.")
        lines.append("")

        lines += ["## 5. Recomendações Operacionais", ""]
        if recommendations:
            for idx, rec in enumerate(recommendations, 1):
                lines.append(f"{idx}. {rec}")
        else:
            lines.append("Sem ações necessárias.")
        lines.append("")

        return "\n".join(lines)

    def format_recommendations(
        self, issues: list[dict], rules: list[dict], history: list[dict]
    ) -> list[str]:
        """Gera até cinco recomendações concretas a partir dos problemas e regras ativadas, ordenadas por urgência."""
        recs: list[tuple[int, str]] = []
        for issue in issues:
            rank = SEVERITY_ORDER.get(issue.get("severity"), 1)
            zone = issue.get("_zone", "")
            loc = issue.get("location", "")
            itype = issue.get("type")
            if itype == "empty_shelf":
                recs.append((rank, f"Repor produto em {zone} ({loc})."))
            elif itype == "damaged":
                recs.append((rank, f"Remover/substituir embalagem danificada em {zone} ({loc})."))
            elif itype in ("misaligned", "wrong_product"):
                recs.append((rank, f"Corrigir posicionamento do produto em {zone} ({loc})."))
            elif itype == "label_missing":
                recs.append((rank, f"Repor etiqueta em falta em {zone} ({loc})."))
            else:
                recs.append((rank, f"Verificar anomalia em {zone} ({loc})."))
        for note in rules:
            msg = note.get("notification") or note.get("message") or note.get("description", "")
            recs.append((3, f"Atender alerta {note.get('rule_id')}: {msg}"))

        recs.sort(key=lambda x: x[0], reverse=True)
        seen, out = set(), []
        for _, text in recs:
            if text not in seen:
                seen.add(text)
                out.append(text)
            if len(out) == 5:
                break
        return out

    def offline_demo(self, output_path: Optional[Path] = None) -> Path:
        """Gera um relatório de demonstração com dados simulados, sem precisar de API. Devolve o caminho do ficheiro criado."""
        inspections = self._demo_inspections()
        triggered = self._demo_triggered_rules()
        history = self._demo_history()
        report = self.build_report_markdown(inspections, triggered, history)

        if output_path is None:
            output_path = config.REPORTS_DIR / "report_demo.md"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")
        return output_path

    def _demo_inspections(self) -> list[dict]:
        """Devolve três inspeções simuladas (ok, warning e critical) para a demonstração offline."""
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
                "inspection_id": "INS_20250601_100000_001",
                "timestamp": "2025-06-01T10:00:00Z",
                "image_path": "data/images/demo_empty_shelf.jpg",
                "zone_id": "Z_S3",
                "overall_status": "warning",
                "issues": [
                    {
                        "issue_id": "ISS_001",
                        "type": "empty_shelf",
                        "location": "prateleira inferior, lado esquerdo",
                        "severity": "medium",
                        "description": "Área parcialmente vazia visível na prateleira inferior.",
                        "confidence": 0.82,
                        "affected_area_pct": 0.35,
                    }
                ],
                "shelf_fill_rate": 0.65,
                "products_detected": ["detergentes", "produtos de limpeza"],
                "model_reasoning": "A prateleira inferior apresenta uma zona vazia no lado esquerdo, mas existem produtos nas restantes secções.",
            },
            {
                "inspection_id": "INS_20250601_110000_001",
                "timestamp": "2025-06-01T11:00:00Z",
                "image_path": "data/images/demo_critical.jpg",
                "zone_id": "Z_S2",
                "overall_status": "critical",
                "issues": [
                    {
                        "issue_id": "ISS_001",
                        "type": "empty_shelf",
                        "location": "prateleira central e inferior",
                        "severity": "high",
                        "description": "Mais de metade da prateleira sem produto.",
                        "confidence": 0.9,
                        "affected_area_pct": 0.6,
                    },
                    {
                        "issue_id": "ISS_002",
                        "type": "damaged",
                        "location": "lado direito",
                        "severity": "high",
                        "description": "Embalagem visivelmente danificada junto à borda.",
                        "confidence": 0.74,
                        "affected_area_pct": 0.1,
                    },
                ],
                "shelf_fill_rate": 0.3,
                "products_detected": ["conservas"],
                "model_reasoning": "Rutura de stock acentuada na zona central/inferior e embalagem danificada no lado direito.",
            },
        ]

    def _demo_triggered_rules(self) -> list[dict]:
        """Devolve notificações de regras simuladas para a demonstração offline."""
        return [
            {
                "rule_id": "RULE_001",
                "description": "Alertar quando uma prateleira inferior estiver mais de 30% vazia.",
                "alert_level": "warning",
                "notification": "Zona Z_S3: prateleira inferior com área vazia acima do limite definido.",
                "triggered_reason": "issue type empty_shelf com affected_area_pct=35.0",
                "zone_id": "Z_S3",
            },
            {
                "rule_id": "RULE_002",
                "description": "Alertar criticamente quando o fill rate de uma zona cair abaixo de 40%.",
                "alert_level": "critical",
                "notification": "Zona Z_S2: fill rate em 30%, abaixo do limite crítico de 40%.",
                "triggered_reason": "shelf_fill_rate=0.30 < 0.40",
                "zone_id": "Z_S2",
            },
        ]

    def _demo_history(self) -> list[dict]:
        """Devolve itens de contexto histórico simulados para a demonstração offline."""
        return [
            {
                "inspection_id": "INS_20250525_100000_001",
                "timestamp": "2025-05-25T10:00:00Z",
                "zone_id": "Z_S3",
                "summary": "Inspeção da Z_S3, estado warning, fill rate 70%. Problema empty_shelf (medium) na prateleira inferior. Registo em domingo às 10h.",
                "similarity_score": 0.88,
            },
            {
                "inspection_id": "INS_20250524_160000_001",
                "timestamp": "2025-05-24T16:00:00Z",
                "zone_id": "Z_S1",
                "summary": "Inspeção da Z_S1, estado critical, fill rate 25%. Rutura de stock generalizada. Registo em sábado às 16h.",
                "similarity_score": 0.71,
            },
            {
                "inspection_id": "INS_20250523_120000_001",
                "timestamp": "2025-05-23T12:00:00Z",
                "zone_id": "Z_S1",
                "summary": "Inspeção da Z_S1, estado ok, fill rate 95%. Sem problemas detetados. Registo em sexta-feira às 12h.",
                "similarity_score": 0.42,
            },
        ]

    def _normalize_history(self, h: dict) -> dict:
        """Uniformiza um item de histórico para ter sempre os mesmos campos, independentemente da sua origem."""
        meta = h.get("metadata", {})
        ts = h.get("timestamp") or meta.get("timestamp", "")
        date = h.get("date") or meta.get("date") or (ts[:10] if ts else "?")
        zone = h.get("zone_id") or meta.get("zone_id", "?")
        if "similarity_score" in h:
            sim = float(h["similarity_score"])
        elif "distance" in h:
            sim = max(0.0, 1.0 - float(h["distance"]))
        else:
            sim = 0.0
        return {
            "inspection_id": h.get("inspection_id", "?"),
            "date": date,
            "zone_id": zone,
            "summary": h.get("summary", ""),
            "similarity_score": sim,
        }

    def _render_rule(self, note: dict) -> list[str]:
        """Formata uma regra ativada como linhas de Markdown."""
        rid = note.get("rule_id", "?")
        out = [f"### {rid}"]
        if note.get("description"):
            out.append(f"- Descrição: {note['description']}")
        out.append(f"- Nível de alerta: {note.get('alert_level', 'info')}")
        msg = note.get("notification") or note.get("message", "")
        if msg:
            out.append(f"- Notificação: {msg}")
        if note.get("triggered_reason"):
            out.append(f"- Razão de disparo: {note['triggered_reason']}")
        return out

    def _operational_conclusion(self, stats: dict) -> str:
        """Devolve uma frase de conclusão consoante o pior estado encontrado nas inspeções."""
        if stats["critical"]:
            return "Ação imediata necessária: existem zonas em estado crítico."
        if stats["warnings"]:
            return "Há problemas a corrigir; intervir nas zonas em warning."
        return "Loja em bom estado operacional; sem ações urgentes."

    def _worst_status(self, recs: list[dict]) -> str:
        """Devolve o estado mais grave entre vários registos da mesma zona."""
        order = {"ok": 0, "warning": 1, "critical": 2}
        worst = max(recs, key=lambda r: order.get(r.get("overall_status", "ok"), 0))
        return worst.get("overall_status", "ok")

    def _collect_stats(self, inspections: list[dict]) -> dict:
        """Agrega contagens por estado e agrupa as inspeções por zona."""
        zones: dict[str, list[dict]] = {}
        ok = critical = warnings = total_issues = 0
        for r in inspections:
            zone = r.get("zone_id", "?")
            zones.setdefault(zone, []).append(r)
            status = r.get("overall_status")
            if status == "critical":
                critical += 1
            elif status == "warning":
                warnings += 1
            elif status == "ok":
                ok += 1
            total_issues += len(r.get("issues", []))
        zones_with_issues = [z for z, recs in zones.items() if any(rr.get("issues") for rr in recs)]
        return {
            "n_inspections": len(inspections),
            "n_zones": len(zones),
            "zones": zones,
            "ok": ok,
            "critical": critical,
            "warnings": warnings,
            "total_issues": total_issues,
            "zones_with_issues": zones_with_issues,
        }

    def _triggered_rules(self, inspections: list[dict]) -> list[dict]:
        """Reúne todas as notificações das regras que dispararam para cada inspeção."""
        notifications = []
        for r in inspections:
            try:
                result = self.rule_engine.evaluate_rules(r)
            except Exception:
                continue
            notifications.extend(result["notifications"])
        return notifications

    def _history_for_zones(self, zones: list[str]) -> list[dict]:
        """Recupera do RAG contexto histórico relevante para cada zona com problemas."""
        history = []
        for zone in zones:
            try:
                results = self.rag.search(f"problemas na zona {zone}", k=2)
            except Exception:
                results = []
            history.extend(results)
        return history

    def _format_session_data(self, inspections: list[dict], stats: dict) -> str:
        """Serializa os dados da sessão em texto para o prompt do modelo."""
        lines = [
            f"Inspeções: {stats['n_inspections']}, zonas: {stats['n_zones']}, "
            f"ok: {stats['ok']}, warnings: {stats['warnings']}, críticas: {stats['critical']}, "
            f"total de problemas: {stats['total_issues']}."
        ]
        for zone, recs in stats["zones"].items():
            for r in recs:
                issue_str = "; ".join(
                    f"{i.get('type')}/{i.get('severity')} em {i.get('location')} "
                    f"(conf {i.get('confidence')}): {i.get('description')}"
                    for i in r.get("issues", [])
                ) or "sem problemas"
                lines.append(
                    f"[{zone}] {r.get('inspection_id')} ({r.get('timestamp')}) "
                    f"status={r.get('overall_status')} fill={r.get('shelf_fill_rate')} "
                    f"produtos={r.get('products_detected')}: {issue_str}"
                )
        return "\n".join(lines)

    def _format_triggered_for_prompt(self, triggered: list[dict]) -> str:
        """Serializa as regras ativadas em texto para o prompt do modelo."""
        if not triggered:
            return "Nenhuma regra disparou nesta sessão."
        out = []
        for n in triggered:
            msg = n.get("notification") or n.get("message", "")
            out.append(
                f"{n.get('rule_id')} [{n.get('alert_level')}] ({n.get('zone_id')}): {msg} "
                f"| razão: {n.get('triggered_reason', '')}"
            )
        return "\n".join(out)

    def _format_history_for_prompt(self, history: list[dict]) -> str:
        """Serializa o contexto histórico em texto para o prompt do modelo."""
        if not history:
            return "Sem contexto histórico recuperado."
        out = []
        for h in history:
            n = self._normalize_history(h)
            out.append(f"{n['inspection_id']} (data {n['date']}, {n['zone_id']}): {n['summary']}")
        return "\n".join(out)

    def _llm_report(self, session_data: str, triggered: str, history: str) -> str:
        """Pede ao modelo o relatório final preenchendo o prompt com os dados da sessão."""
        prompt = config.PROMPTS_DIR.joinpath("report_generator.txt").read_text(encoding="utf-8")
        full = (
            prompt.replace("{session_data}", session_data)
            .replace("{triggered_rules}", triggered)
            .replace("{history_context}", history)
        )
        return self.client.generate(full, temperature=0.0).strip()

    def _load_all_inspections(self) -> list[dict]:
        """Lê todos os registos de inspeção guardados em disco."""
        out = []
        for path in sorted(config.INSPECTIONS_DIR.glob("*.json")):
            try:
                out.append(json.loads(path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                continue
        return out

    def _parse_period(self, period: str) -> tuple[Optional[datetime], datetime]:
        """Converte um período em texto para datas concretas. Aceita 'today', 'hoje' ou 'last N days'. Devolve (início, fim)."""
        now = datetime.now(timezone.utc)
        period = (period or "").lower().strip()
        if period in ("today", "hoje"):
            start = now.replace(hour=0, minute=0, second=0, microsecond=0)
            return start, now
        if period.startswith("last"):
            tokens = period.split()
            try:
                days = int(tokens[1])
                return now - timedelta(days=days), now
            except (IndexError, ValueError):
                pass
        return None, now

    def _in_period(self, record: dict, start: Optional[datetime], end: datetime) -> bool:
        """Verifica se o timestamp de um registo está dentro do intervalo de datas indicado."""
        try:
            ts = datetime.strptime(record.get("timestamp", ""), "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=timezone.utc
            )
        except (ValueError, TypeError):
            return False
        if start is not None and ts < start:
            return False
        return ts <= end


def _main() -> None:
    """Ponto de entrada da linha de comandos, incluindo o modo de demonstração offline."""
    parser = argparse.ArgumentParser(description="Report Generator (TP2 LIACD)")
    parser.add_argument("--zone", help="Gerar relatório de uma zona")
    parser.add_argument("--period", default="last 14 days")
    parser.add_argument("--session", action="store_true", help="Relatório da sessão (inspeções de hoje)")
    parser.add_argument(
        "--offline-demo",
        action="store_true",
        help="Gerar relatório de demonstração determinístico, sem API",
    )
    args = parser.parse_args()

    if args.offline_demo:
        gen = ReportGenerator.__new__(ReportGenerator)
        config.ensure_dirs()
        path = gen.offline_demo()
        print(f"Relatório de demonstração escrito em {path}")
        return

    gen = ReportGenerator()
    if args.zone:
        print(gen.generate_zone_report(args.zone, args.period))
    else:
        start, end = gen._parse_period("today")
        inspections = [r for r in gen._load_all_inspections() if gen._in_period(r, start, end)]
        print(gen.generate_session_report(inspections))


if __name__ == "__main__":
    _main()
