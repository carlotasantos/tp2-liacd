# Interface Smoke Test

## Comandos/Operações Testadas

- Regras: adicionar, listar e executar uma regra contra uma inspeção simulada.
- RAG: indexar 3 inspeções simuladas e responder a uma query histórica.
- Relatório: gerar relatório fallback com inspeções, regras disparadas e histórico.
- Erro controlado: comando inválido e ficheiro inexistente.

## Resultados

| Etapa | Estado | Detalhe |
|---|---|---|
| Directories checked | OK | inspections, rules, reports, cache, vectorstore |
| Rule added/listed | OK | 1 regra(s) carregada(s) |
| Rule triggered: RULE_SMOKE_001 | OK | Zona Z_S3: prateleira inferior com fill rate 0.65 (mais de 30% vazia). |
| RAG indexed 3 inspections | OK | backend=chromadb, embedder=sentence-transformers |
| RAG query answered with citation | OK | A última vez que a zona Z_S3 teve uma prateleira vazia foi em 2026-06-04, com um fill rate |
| Report generated: C:/Users/carlo/Licenciatura/3_ano/2_semestre/IMLE/tp2/tp2/data/reports/interface_smoke_report.md | OK | 5 secções obrigatórias presentes |
| Invalid command handled without stack trace | OK | comando inválido e ficheiro inexistente tratados com mensagem clara |

## Ficheiros Gerados

- `C:/Users/carlo/Licenciatura/3_ano/2_semestre/IMLE/tp2/tp2/data/reports/interface_smoke_report.md`

## Conclusão

Todos os passos passaram sem API e sem stack trace. A interface está pronta para teste com dados reais e com a API Gemini (definir GEMINI_API_KEY).
