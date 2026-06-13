# Relatório de Avaliação

## Configuração

- images-dir: data\images
- ground-truth: C:\Users\carlo\Licenciatura\3_ano\2_semestre\IMLE\tp2\tp2\data\ground_truth.json
- estratégias: zero_shot, cot_visual, few_shot
- judge: sim
- casos no ground truth: 15
- imagens resolvidas: 15

## Resumo Global

Estratégia de referência: **zero_shot**

| Métrica | Valor |
|---|---|
| imagens avaliadas | 15 |
| parse rate | 1.000 |
| schema valid rate | 1.000 |
| issue detection rate | 0.667 |
| false positive rate | 0.571 |
| severity accuracy | 0.556 |
| fill rate accuracy | 0.867 |
| overall status accuracy | 0.733 |
| hallucination rate | 0.036 |

## Resultados por Estratégia

| estratégia | imagens | issue detection | false positives | severity acc | fill acc | status acc | latência média |
|---|---|---|---|---|---|---|---|
| zero_shot | 15 | 0.667 | 0.571 | 0.556 | 0.867 | 0.733 | 0.004 |
| cot_visual | 15 | 0.667 | 0.571 | 1.000 | 0.933 | 0.867 | 0.004 |
| few_shot | 15 | 0.800 | 0.300 | 0.556 | 0.867 | 0.800 | 0.004 |

## Erros

Sem imagens em falta.


## RAG

```json
{
  "n_queries": 5,
  "recall_at_3": 1.0,
  "faithfulness_avg": 2.0,
  "answer_relevance_avg": 0.0
}
```

## RAG Chunking

```json
{
  "inspection_summary_recall_at_3": 0.833,
  "issue_chunks_recall_at_3": 0.833
}
```

## Rule Engine

```json
{
  "n_cases": 5,
  "rule_parse_rate": 1.0,
  "rule_correctness": 1.0,
  "ambiguity_detection": 1.0
}
```

## Observações

As métricas de severidade/fill rate só são calculadas quando o ground truth as especifica. Os resultados de hallucination rate requerem `--judge` activo.
