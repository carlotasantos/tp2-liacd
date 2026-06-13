"""
Converte regras escritas em português para um formato executável e avalia-as sobre inspeções.
As regras são guardadas em ficheiro e a execução não precisa de ligar ao modelo.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from typing import Optional

try:
    from . import config
    from .llm import GeminiClient, extract_json
except ImportError:
    import config
    from llm import GeminiClient, extract_json


SEVERITY_ORDER = {"low": 1, "medium": 2, "high": 3}
LOCATION_KEYWORDS = {
    "bottom": ("inferior", "fundo", "baixo", "baixa"),
    "middle": ("meio", "central", "centro"),
    "top": ("superior", "topo", "cima", "alto"),
}


class RuleEngine:
    """Gere o ciclo de vida das regras: tradução para JSON, armazenamento e avaliação."""

    def __init__(self, client: Optional[GeminiClient] = None) -> None:
        config.ensure_dirs()
        self.client = client or GeminiClient()

    def parse_rule(self, natural_language: str) -> dict:
        """Converte uma regra em texto para o formato JSON executável, usando o modelo. Devolve a regra com o campo de validação preenchido."""
        prompt = config.PROMPTS_DIR.joinpath("rule_parser.txt").read_text(
            encoding="utf-8"
        )
        full_prompt = f"{prompt}\n\nREGRA EM LINGUAGEM NATURAL\n{natural_language}\n"
        response = self.client.generate(full_prompt, temperature=0.0)
        parsed = extract_json(response)
        if parsed is None:
            return {
                "natural_language": natural_language,
                "description": "",
                "conditions": {
                    "zone_filter": [],
                    "time_filter": None,
                    "issue_types": [],
                    "severity_threshold": None,
                    "fill_rate_threshold": None,
                    "location_filter": "any",
                },
                "action": {
                    "alert_level": "info",
                    "notification_message": "",
                },
                "validation": {
                    "is_valid": False,
                    "ambiguities": ["O modelo não devolveu JSON parseável."],
                    "assumptions": [],
                },
            }
        parsed.setdefault("natural_language", natural_language)
        parsed.setdefault("validation", {"is_valid": True, "ambiguities": [], "assumptions": []})
        return parsed

    def save_rule(self, rule: dict) -> dict:
        """Atribui um identificador à regra e guarda-a no ficheiro de regras. Devolve a regra guardada."""
        rules = self.list_rules()
        rule_id = self._new_rule_id(rules)
        rule["rule_id"] = rule_id
        rule["created_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        rules.append(rule)
        self._write_rules(rules)
        return rule

    def list_rules(self) -> list[dict]:
        """Lê e devolve todas as regras guardadas. Devolve lista vazia se não houver ficheiro."""
        if not config.RULES_FILE.exists():
            return []
        try:
            return json.loads(config.RULES_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []

    def delete_rule(self, rule_id: str) -> bool:
        """Remove a regra com o identificador indicado. Devolve True se foi removida, False se não existia."""
        rules = self.list_rules()
        remaining = [r for r in rules if r.get("rule_id") != rule_id]
        if len(remaining) == len(rules):
            return False
        self._write_rules(remaining)
        return True

    def evaluate_rules(self, inspection: dict) -> dict:
        """Avalia todas as regras guardadas sobre uma inspeção. Devolve os resultados e as notificações geradas."""
        rules = self.list_rules()
        logs: list[dict] = []
        notifications: list[dict] = []
        for rule in rules:
            fired, reasons = self.evaluate_single_rule(rule, inspection)
            logs.append(
                {
                    "rule_id": rule.get("rule_id"),
                    "fired": fired,
                    "reasons": reasons,
                }
            )
            if fired:
                notifications.append(self.generate_notification(rule, inspection))
        return {"logs": logs, "notifications": notifications}

    def evaluate_single_rule(self, rule: dict, inspection: dict) -> tuple[bool, list[str]]:
        """Verifica se uma regra dispara sobre uma inspeção. Devolve se disparou e as razões."""
        cond = rule.get("conditions", {})
        reasons: list[str] = []
        active = 0

        zone_filter = cond.get("zone_filter") or []
        if zone_filter:
            active += 1
            if inspection.get("zone_id") not in zone_filter:
                return False, [f"zona {inspection.get('zone_id')} fora de {zone_filter}"]
            reasons.append(f"zona {inspection.get('zone_id')} corresponde")

        time_filter = cond.get("time_filter")
        if time_filter:
            active += 1
            hour = self._inspection_hour(inspection)
            start = time_filter.get("hours_start")
            end = time_filter.get("hours_end")
            if hour is None or start is None or end is None or not (start <= hour < end):
                return False, [f"hora {hour} fora de [{start}, {end})"]
            reasons.append(f"hora {hour} dentro da janela")

        fill_threshold = cond.get("fill_rate_threshold")
        if fill_threshold is not None:
            active += 1
            fill = float(inspection.get("shelf_fill_rate", 1.0))
            if fill >= fill_threshold:
                return False, [f"fill rate {fill:.2f} >= limite {fill_threshold}"]
            reasons.append(f"fill rate {fill:.2f} abaixo de {fill_threshold}")

        issues = inspection.get("issues", [])
        issue_types = cond.get("issue_types") or []
        if issue_types:
            active += 1
            matched = [i for i in issues if i.get("type") in issue_types]
            if not matched:
                return False, [f"sem issues dos tipos {issue_types}"]
            reasons.append(f"{len(matched)} issue(s) dos tipos {issue_types}")

        severity_threshold = cond.get("severity_threshold")
        if severity_threshold:
            active += 1
            min_rank = SEVERITY_ORDER.get(severity_threshold, 1)
            sev_matched = [
                i for i in issues
                if SEVERITY_ORDER.get(i.get("severity"), 0) >= min_rank
            ]
            if not sev_matched:
                return False, [f"nenhum issue com severidade >= {severity_threshold}"]
            reasons.append(f"severidade >= {severity_threshold} presente")

        location_filter = cond.get("location_filter", "any")
        if location_filter and location_filter != "any":
            active += 1
            keywords = LOCATION_KEYWORDS.get(location_filter, ())
            loc_matched = [
                i for i in issues
                if any(k in i.get("location", "").lower() for k in keywords)
            ]
            if not loc_matched:
                return False, [f"nenhum issue na localização '{location_filter}'"]
            reasons.append(f"issue na localização '{location_filter}'")

        if active == 0:
            return False, ["regra sem condições activas"]
        return True, reasons

    def generate_notification(self, rule: dict, inspection: dict) -> dict:
        """Preenche a mensagem da regra com os dados da inspeção. Devolve a notificação pronta a usar."""
        action = rule.get("action", {})
        template = action.get("notification_message", "")
        issue_type = inspection["issues"][0]["type"] if inspection.get("issues") else "n/a"
        fields = {
            "zone_id": inspection.get("zone_id", "n/a"),
            "fill_rate": round(float(inspection.get("shelf_fill_rate", 0.0)), 2),
            "issue_type": issue_type,
            "inspection_id": inspection.get("inspection_id", "n/a"),
            "timestamp": inspection.get("timestamp", "n/a"),
        }
        try:
            message = template.format(**fields)
        except (KeyError, IndexError, ValueError):
            message = template
        return {
            "rule_id": rule.get("rule_id"),
            "alert_level": action.get("alert_level", "info"),
            "message": message or rule.get("description", "Regra disparada."),
            "inspection_id": inspection.get("inspection_id"),
            "zone_id": inspection.get("zone_id"),
        }

    def _inspection_hour(self, inspection: dict) -> Optional[int]:
        """Extrai a hora do timestamp da inspeção. Devolve None se o formato for inválido."""
        ts = inspection.get("timestamp", "")
        try:
            return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").hour
        except (ValueError, TypeError):
            return None

    def _new_rule_id(self, rules: list[dict]) -> str:
        """Gera o próximo identificador sequencial para uma nova regra."""
        nums = []
        for r in rules:
            rid = r.get("rule_id", "")
            if rid.startswith("RULE_"):
                try:
                    nums.append(int(rid.split("_")[1]))
                except (IndexError, ValueError):
                    pass
        nxt = (max(nums) + 1) if nums else 1
        return f"RULE_{nxt:03d}"

    def _write_rules(self, rules: list[dict]) -> None:
        """Grava a lista de regras atualizada no ficheiro."""
        config.RULES_FILE.write_text(
            json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def _main() -> None:
    """Ponto de entrada para converter, listar e apagar regras pela linha de comandos."""
    parser = argparse.ArgumentParser(description="Rule Engine (TP2 LIACD)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_parse = sub.add_parser("parse", help="Converter regra em linguagem natural")
    p_parse.add_argument("text")
    p_parse.add_argument("--save", action="store_true", help="Guardar se não houver ambiguidades")

    sub.add_parser("list", help="Listar regras guardadas")

    p_del = sub.add_parser("delete", help="Apagar regra")
    p_del.add_argument("rule_id")

    args = parser.parse_args()
    engine = RuleEngine()

    if args.cmd == "parse":
        rule = engine.parse_rule(args.text)
        print(json.dumps(rule, ensure_ascii=False, indent=2))
        ambiguities = rule.get("validation", {}).get("ambiguities", [])
        if args.save:
            if ambiguities or not rule.get("validation", {}).get("is_valid", False):
                print("\n[!] Regra ambígua ou inválida: não foi guardada. Resolva as ambiguidades.")
            else:
                saved = engine.save_rule(rule)
                print(f"\n[ok] Guardada como {saved['rule_id']}")
    elif args.cmd == "list":
        for r in engine.list_rules():
            print(f"{r.get('rule_id')}: {r.get('description', r.get('natural_language'))}")
    elif args.cmd == "delete":
        ok = engine.delete_rule(args.rule_id)
        print("Apagada." if ok else "Regra não encontrada.")


if __name__ == "__main__":
    _main()
