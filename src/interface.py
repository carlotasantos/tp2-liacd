"""
Interface de linha de comandos que liga todos os componentes do sistema.
Aceita comandos para inspecionar imagens, gerir regras, consultar o histórico e gerar relatórios.
"""
from __future__ import annotations

import shlex
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

try:
    from . import config
    from .llm import GeminiClient
    from .shelf_inspector import ShelfInspector, VALID_STRATEGIES
    from .rule_engine import RuleEngine
    from .rag_memory import RAGMemory
    from .report_generator import ReportGenerator
except ImportError:
    import config
    from llm import GeminiClient
    from shelf_inspector import ShelfInspector, VALID_STRATEGIES
    from rule_engine import RuleEngine
    from rag_memory import RAGMemory
    from report_generator import ReportGenerator


HELP_TEXT = """
Comandos disponíveis:

  Inspeção:
    inspect <ZONA> --image <ficheiro> [--strategy zero_shot|cot_visual|few_shot]
    inspect all --images-dir <pasta> [--zone <ZONA>] [--strategy ...]

  Regras:
    add rule "<regra em português>"
    list rules
    delete rule <RULE_ID>
    test rule <RULE_ID> --image <ficheiro> [--zone <ZONA>]

  Histórico:
    history "<pergunta>"
    compare <ZONA1> <ZONA2> --period "last 7 days"

  Relatório:
    report --session today
    report --zone <ZONA> --period "last 14 days"

  Outros:
    help
    exit | quit
"""


class RetailCLI:
    """Interface principal do sistema: recebe comandos do utilizador e coordena os outros componentes."""

    def __init__(self) -> None:
        config.ensure_dirs()
        self.client = GeminiClient()
        self.inspector = ShelfInspector(client=self.client)
        self.rules = RuleEngine(client=self.client)
        self.rag = RAGMemory(client=self.client)
        self.reporter = ReportGenerator(
            client=self.client, rag=self.rag, rule_engine=self.rules
        )
        self.session_inspections: list[dict] = []
        self.interactive = True

    def run_repl(self) -> None:
        """Inicia o ciclo interativo de leitura e execução de comandos."""
        print("Retail Vision Intelligence System (TP2 LIACD). Escreva 'help' para ajuda.")
        n_rules = len(self.rules.list_rules())
        print(f"Regras carregadas: {n_rules}.")
        while True:
            try:
                line = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nAté já.")
                return
            if not line:
                continue
            if line in ("exit", "quit"):
                print("Até já.")
                return
            self.dispatch(line)

    def dispatch(self, line: str) -> None:
        """Interpreta uma linha de comando e encaminha para o método correto. Os erros nunca chegam ao utilizador como stack trace."""
        try:
            tokens = shlex.split(line)
        except ValueError:
            print("Erro: aspas não fechadas no comando.")
            return
        if not tokens:
            return
        cmd = tokens[0]
        try:
            if cmd == "help":
                print(HELP_TEXT)
            elif cmd == "inspect":
                self._cmd_inspect(tokens[1:])
            elif cmd == "add" and len(tokens) >= 2 and tokens[1] == "rule":
                self._cmd_add_rule(tokens[2:])
            elif cmd == "list" and len(tokens) >= 2 and tokens[1] == "rules":
                self._cmd_list_rules()
            elif cmd == "delete" and len(tokens) >= 2 and tokens[1] == "rule":
                self._cmd_delete_rule(tokens[2:])
            elif cmd == "test" and len(tokens) >= 2 and tokens[1] == "rule":
                self._cmd_test_rule(tokens[2:])
            elif cmd == "history":
                self._cmd_history(tokens[1:])
            elif cmd == "compare":
                self._cmd_compare(tokens[1:])
            elif cmd == "report":
                self._cmd_report(tokens[1:])
            else:
                print(f"Comando não reconhecido: '{line}'. Escreva 'help'.")
        except Exception as exc:
            print(f"Erro ao processar o comando: {exc}")

    def _opt(self, tokens: list[str], name: str, default=None):
        """Devolve o valor que se segue a uma opção na lista de argumentos, ou o valor por defeito."""
        if name in tokens:
            idx = tokens.index(name)
            if idx + 1 < len(tokens):
                return tokens[idx + 1]
        return default

    def _cmd_inspect(self, args: list[str]) -> None:
        """Trata o comando inspect: analisa uma imagem ou todas as imagens de uma pasta."""
        if not args:
            print("Uso: inspect <ZONA> --image <ficheiro> | inspect all --images-dir <pasta>")
            return
        strategy = self._opt(args, "--strategy", "cot_visual")
        if strategy not in VALID_STRATEGIES:
            print(f"Estratégia inválida. Use uma de {VALID_STRATEGIES}.")
            return

        if args[0] == "all":
            images_dir = self._opt(args, "--images-dir")
            zone = self._opt(args, "--zone", "Z_UNKNOWN")
            if not images_dir:
                print("Uso: inspect all --images-dir <pasta>")
                return
            folder = Path(images_dir)
            if not folder.is_dir():
                print(f"Pasta não encontrada: {images_dir}")
                return
            images = [
                p for p in sorted(folder.iterdir())
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
            ]
            if not images:
                print("Nenhuma imagem encontrada na pasta.")
                return
            for img in images:
                self._inspect_one(img, zone, strategy)
        else:
            zone = args[0]
            image = self._opt(args, "--image")
            if not image:
                print("Uso: inspect <ZONA> --image <ficheiro>")
                return
            self._inspect_one(Path(image), zone, strategy)

    def _inspect_one(self, image: Path, zone: str, strategy: str) -> None:
        """Analisa uma imagem, indexa o resultado no RAG e avalia as regras guardadas."""
        record = self.inspector.inspect_image(image, zone, strategy)
        if record.get("overall_status") == "error":
            print(f"[{image.name}] Não processada: {record.get('error')}")
            return
        self.session_inspections.append(record)
        cache_tag = " (cache)" if record.get("from_cache") else ""
        print(
            f"[{record['inspection_id']}] {zone} -> {record['overall_status']}{cache_tag}, "
            f"fill {record['shelf_fill_rate']:.2f}, {len(record['issues'])} problema(s)."
        )
        for i in record["issues"]:
            print(f"    - {i['type']} [{i['severity']}] em {i['location']}: {i['description']}")

        try:
            self.rag.index_inspection(record)
        except Exception as exc:
            print(f"    (aviso: não foi possível indexar no RAG: {exc})")

        result = self.rules.evaluate_rules(record)
        for note in result["notifications"]:
            print(f"    [ALERTA {note['alert_level']}] {note['rule_id']}: {note['message']}")

    def _cmd_add_rule(self, args: list[str]) -> None:
        """Trata o comando add rule: converte e guarda uma regra. Pede esclarecimento se for ambígua."""
        if not args:
            print('Uso: add rule "<regra em português>"')
            return
        nl = args[0]
        rule = self.rules.parse_rule(nl)
        validation = rule.get("validation", {})
        ambiguities = validation.get("ambiguities", [])
        print(f"Descrição interpretada: {rule.get('description')}")
        if validation.get("assumptions"):
            print("Pressupostos assumidos:")
            for a in validation["assumptions"]:
                print(f"  - {a}")
        if ambiguities or not validation.get("is_valid", False):
            print("Ambiguidades detetadas (a regra não será guardada até serem resolvidas):")
            for a in ambiguities:
                print(f"  - {a}")
            if not self.interactive:
                return
            clarification = input("Esclareça (ou 'cancelar'): ").strip()
            if clarification.lower() in ("cancelar", "cancel", ""):
                print("Regra cancelada.")
                return
            combined = f"{nl}. Esclarecimento: {clarification}"
            self._cmd_add_rule([combined])
            return
        saved = self.rules.save_rule(rule)
        print(f"[ok] Regra guardada como {saved['rule_id']}.")

    def _cmd_list_rules(self) -> None:
        """Trata o comando list rules: mostra todas as regras guardadas."""
        rules = self.rules.list_rules()
        if not rules:
            print("Sem regras guardadas.")
            return
        for r in rules:
            print(f"{r.get('rule_id')}: {r.get('description', r.get('natural_language'))}")

    def _cmd_delete_rule(self, args: list[str]) -> None:
        """Trata o comando delete rule: remove uma regra pelo seu identificador."""
        if not args:
            print("Uso: delete rule <RULE_ID>")
            return
        ok = self.rules.delete_rule(args[0])
        print("Regra apagada." if ok else "Regra não encontrada.")

    def _cmd_test_rule(self, args: list[str]) -> None:
        """Trata o comando test rule: testa uma regra contra a inspeção de uma imagem."""
        if not args:
            print("Uso: test rule <RULE_ID> --image <ficheiro>")
            return
        rule_id = args[0]
        image = self._opt(args, "--image")
        zone = self._opt(args, "--zone", "Z_TEST")
        if not image:
            print("Uso: test rule <RULE_ID> --image <ficheiro>")
            return
        rule = next((r for r in self.rules.list_rules() if r.get("rule_id") == rule_id), None)
        if rule is None:
            print(f"Regra {rule_id} não encontrada.")
            return
        record = self.inspector.inspect_image(Path(image), zone, "cot_visual")
        if record.get("overall_status") == "error":
            print(f"Não foi possível inspecionar a imagem: {record.get('error')}")
            return
        fired, reasons = self.rules.evaluate_single_rule(rule, record)
        print(f"Regra {rule_id} {'DISPAROU' if fired else 'não disparou'}.")
        for reason in reasons:
            print(f"  - {reason}")
        if fired:
            note = self.rules.generate_notification(rule, record)
            print(f"  Notificação: {note['message']}")

    def _cmd_history(self, args: list[str]) -> None:
        """Trata o comando history: responde a uma pergunta sobre o histórico de inspeções."""
        if not args:
            print('Uso: history "<pergunta>"')
            return
        result = self.rag.answer_query(args[0], k=3)
        print(result["answer"])
        if result["retrieved"]:
            print("\nInspeções consultadas:")
            for r in result["retrieved"]:
                meta = r.get("metadata", {})
                print(f"  - {r['inspection_id']} ({meta.get('date', '?')}, {meta.get('zone_id', '?')})")

    def _cmd_compare(self, args: list[str]) -> None:
        """Trata o comando compare: compara duas zonas num período com base nas inspeções guardadas."""
        zones = [a for a in args if not a.startswith("--") and a != self._opt(args, "--period")]
        if len(zones) < 2:
            print('Uso: compare <ZONA1> <ZONA2> --period "last 7 days"')
            return
        period = self._opt(args, "--period", "last 7 days")
        start, end = self.reporter._parse_period(period)
        all_recs = self.reporter._load_all_inspections()
        print(f"Comparação ({period}):")
        for zone in zones[:2]:
            recs = [r for r in all_recs if r.get("zone_id") == zone and self.reporter._in_period(r, start, end)]
            n_issues = sum(len(r.get("issues", [])) for r in recs)
            avg_fill = (sum(float(r.get("shelf_fill_rate", 0)) for r in recs) / len(recs)) if recs else 0.0
            crit = sum(1 for r in recs if r.get("overall_status") == "critical")
            print(f"  {zone}: {len(recs)} inspeção(ões), {n_issues} problema(s), {crit} crítica(s), fill médio {avg_fill:.2f}")

    def _cmd_report(self, args: list[str]) -> None:
        """Trata o comando report: gera o relatório de uma zona ou da sessão atual."""
        zone = self._opt(args, "--zone")
        period = self._opt(args, "--period", "last 14 days")
        if zone:
            report = self.reporter.generate_zone_report(zone, period)
        elif "--session" in args:
            inspections = self.session_inspections
            if not inspections:
                start, end = self.reporter._parse_period("today")
                inspections = [r for r in self.reporter._load_all_inspections() if self.reporter._in_period(r, start, end)]
            report = self.reporter.generate_session_report(inspections)
        else:
            print('Uso: report --session today | report --zone <ZONA> --period "last 14 days"')
            return
        print("\n" + report)


def _smoke_inspections() -> list[dict]:
    """Devolve três inspeções simuladas usadas pelo teste de validação offline."""
    return [
        {
            "inspection_id": "INS_SMOKE_0001",
            "timestamp": "2026-06-02T09:00:00Z",
            "image_path": "data/images/smoke_normal.jpg",
            "zone_id": "Z_S1",
            "overall_status": "ok",
            "issues": [],
            "shelf_fill_rate": 0.95,
            "products_detected": ["cereais", "bolachas"],
            "model_reasoning": "Prateleira cheia e alinhada, sem anomalias visíveis.",
        },
        {
            "inspection_id": "INS_SMOKE_0002",
            "timestamp": "2026-06-04T15:00:00Z",
            "image_path": "data/images/smoke_empty.jpg",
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
            "inspection_id": "INS_SMOKE_0003",
            "timestamp": "2026-06-03T17:00:00Z",
            "image_path": "data/images/smoke_misaligned.jpg",
            "zone_id": "Z_S4",
            "overall_status": "warning",
            "issues": [
                {
                    "issue_id": "ISS_001",
                    "type": "misaligned",
                    "location": "prateleira superior, ao centro",
                    "severity": "low",
                    "description": "Desalinhamento visível: produtos desalinhados ao centro.",
                    "confidence": 0.66,
                    "affected_area_pct": 0.15,
                }
            ],
            "shelf_fill_rate": 0.85,
            "products_detected": ["produtos de higiene"],
            "model_reasoning": "Desalinhamento de produtos na prateleira superior.",
        },
    ]


def _smoke_rule() -> dict:
    """Devolve uma regra válida pré-construída para o teste de validação offline."""
    return {
        "rule_id": "RULE_SMOKE_001",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "natural_language": "Avisa-me quando a prateleira inferior estiver mais de 30% vazia.",
        "description": "Alertar quando a prateleira inferior tiver fill rate abaixo de 70% (mais de 30% vazia).",
        "conditions": {
            "zone_filter": [],
            "time_filter": None,
            "issue_types": ["empty_shelf"],
            "severity_threshold": None,
            "fill_rate_threshold": 0.7,
            "location_filter": "bottom",
        },
        "action": {
            "alert_level": "warning",
            "notification_message": "Zona {zone_id}: prateleira inferior com fill rate {fill_rate} (mais de 30% vazia).",
        },
        "validation": {
            "is_valid": True,
            "ambiguities": [],
            "assumptions": [
                "'mais de 30% vazia' interpretado como fill rate < 0.70",
                "aplica-se a todas as zonas",
            ],
        },
    }


def run_smoke_test() -> bool:
    """Executa o teste de validação offline sem API e sem alterar os dados reais. Devolve True se tudo passou."""
    results: list[tuple[str, str, str]] = []
    generated_files: list[str] = []

    def record(step: str, ok: bool, detail: str) -> None:
        status = "OK" if ok else "FALHA"
        results.append((step, status, detail))
        print(f"[{status}] {step}: {detail}")

    config.ensure_dirs()
    expected_dirs = [
        config.INSPECTIONS_DIR,
        config.RULES_DIR,
        config.REPORTS_DIR,
        config.CACHE_DIR,
        config.VECTORSTORE_DIR,
    ]
    dirs_ok = all(d.exists() for d in expected_dirs)
    record("Directories checked", dirs_ok, ", ".join(d.name for d in expected_dirs))

    reports_dir = config.REPORTS_DIR
    orig_rules_dir, orig_rules_file, orig_vs = (
        config.RULES_DIR,
        config.RULES_FILE,
        config.VECTORSTORE_DIR,
    )
    tmp = Path(tempfile.mkdtemp(prefix="tp2_smoke_"))
    overall_ok = dirs_ok
    try:
        config.RULES_DIR = tmp / "rules"
        config.RULES_FILE = config.RULES_DIR / "rules.json"
        config.VECTORSTORE_DIR = tmp / "vectorstore"
        config.RULES_DIR.mkdir(parents=True, exist_ok=True)
        config.VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

        cli = RetailCLI()
        cli.interactive = False
        inspections = _smoke_inspections()
        insp_empty = inspections[1]

        rule = _smoke_rule()
        cli.rules._write_rules([rule])
        listed = cli.rules.list_rules()
        rule_saved = any(r.get("rule_id") == "RULE_SMOKE_001" for r in listed)
        record("Rule added/listed", rule_saved, f"{len(listed)} regra(s) carregada(s)")
        overall_ok &= rule_saved

        fired, reasons = cli.rules.evaluate_single_rule(rule, insp_empty)
        notification = cli.rules.generate_notification(rule, insp_empty) if fired else {}
        record(
            "Rule triggered: RULE_SMOKE_001",
            fired,
            notification.get("message", "; ".join(reasons)),
        )
        overall_ok &= fired

        for insp in inspections:
            cli.rag.index_inspection(insp)
        indexed_ok = cli.rag._count() >= 3
        record("RAG indexed 3 inspections", indexed_ok, f"backend={cli.rag.store_kind}, embedder={cli.rag.embedder_kind}")
        overall_ok &= indexed_ok

        rag_result = cli.rag.answer_query(
            "Quando foi a última vez que Z_S3 teve prateleira vazia?", k=3
        )
        answer = rag_result["answer"]
        cites = ("INS_SMOKE" in answer) and ("2026-" in answer)
        record("RAG query answered with citation", cites, answer.splitlines()[0][:90])
        overall_ok &= cites

        triggered = cli.rules.evaluate_rules(insp_empty)["notifications"]
        history = cli.rag.search("prateleira vazia Z_S3", k=2)
        report_md = cli.reporter.build_report_markdown(inspections, triggered, history)
        report_path = reports_dir / "interface_smoke_report.md"
        report_path.write_text(report_md, encoding="utf-8")
        generated_files.append(str(report_path))
        required_sections = [
            "## 1. Resumo Executivo",
            "## 2. Problemas por Zona",
            "## 3. Regras Disparadas",
            "## 4. Contexto Histórico Relevante",
            "## 5. Recomendações Operacionais",
        ]
        sections_ok = all(s in report_md for s in required_sections)
        record(
            f"Report generated: {report_path.as_posix()}",
            sections_ok,
            "5 secções obrigatórias presentes" if sections_ok else "secções em falta",
        )
        overall_ok &= sections_ok

        error_ok = True
        try:
            cli.dispatch("comando_invalido_xyz isto nao existe")
            cli.dispatch("inspect Z_SMOKE --image data/images/ficheiro_inexistente_smoke.jpg")
        except Exception as exc:
            error_ok = False
            record("Invalid command handled without stack trace", False, str(exc))
        if error_ok:
            record(
                "Invalid command handled without stack trace",
                True,
                "comando inválido e ficheiro inexistente tratados com mensagem clara",
            )
        overall_ok &= error_ok

    except Exception as exc:
        record("Smoke test execution", False, f"exceção inesperada: {exc}")
        overall_ok = False
    finally:
        config.RULES_DIR, config.RULES_FILE, config.VECTORSTORE_DIR = (
            orig_rules_dir,
            orig_rules_file,
            orig_vs,
        )
        shutil.rmtree(tmp, ignore_errors=True)

    transcript_path = reports_dir / "interface_smoke_test.md"
    transcript_path.write_text(
        _render_smoke_transcript(results, generated_files, overall_ok), encoding="utf-8"
    )
    generated_files.append(str(transcript_path))

    print("\nSMOKE TEST PASSED" if overall_ok else "\nSMOKE TEST FAILED")
    return overall_ok


def _render_smoke_transcript(
    results: list[tuple[str, str, str]], generated_files: list[str], overall_ok: bool
) -> str:
    """Constrói o relatório em Markdown dos resultados do teste de validação."""
    lines = ["# Interface Smoke Test", ""]
    lines += ["## Comandos/Operações Testadas", ""]
    lines += [
        "- Regras: adicionar, listar e executar uma regra contra uma inspeção simulada.",
        "- RAG: indexar 3 inspeções simuladas e responder a uma query histórica.",
        "- Relatório: gerar relatório fallback com inspeções, regras disparadas e histórico.",
        "- Erro controlado: comando inválido e ficheiro inexistente.",
        "",
    ]
    lines += ["## Resultados", ""]
    lines.append("| Etapa | Estado | Detalhe |")
    lines.append("|---|---|---|")
    for step, status, detail in results:
        safe = detail.replace("|", "/").replace("\n", " ")
        lines.append(f"| {step} | {status} | {safe} |")
    lines.append("")
    lines += ["## Ficheiros Gerados", ""]
    for f in generated_files:
        lines.append(f"- `{Path(f).as_posix()}`")
    if not generated_files:
        lines.append("- (nenhum)")
    lines.append("")
    lines += ["## Conclusão", ""]
    if overall_ok:
        lines.append(
            "Todos os passos passaram sem API e sem stack trace. A interface está "
            "pronta para teste com dados reais e com a API Gemini (definir GEMINI_API_KEY)."
        )
    else:
        lines.append(
            "Há etapas falhadas (ver tabela). Corrigir antes de testar com dados reais."
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Ponto de entrada: smoke test, comando único ou REPL interativo."""
    if "--smoke-test" in sys.argv[1:]:
        success = run_smoke_test()
        sys.exit(0 if success else 1)
    cli = RetailCLI()
    if len(sys.argv) > 1:
        cli.interactive = False
        cli.dispatch(" ".join(_quote(a) for a in sys.argv[1:]))
    else:
        cli.run_repl()


def _quote(arg: str) -> str:
    """Adiciona aspas a um argumento com espaços ao reconstruir a linha de comando."""
    if " " in arg and not (arg.startswith('"') or arg.startswith("'")):
        return f'"{arg}"'
    return arg


if __name__ == "__main__":
    main()
