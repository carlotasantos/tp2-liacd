# Retail Vision Intelligence System (TP2 - LIACD)

Sistema de inspecao continua de prateleiras de retalho com memoria historica.
Recebe imagens de prateleiras, analisa-as com um modelo multimodal via API,
deteta problemas operacionais, aplica regras definidas em linguagem natural pelo
gestor, indexa as inspecoes numa base vetorial e gera relatorios com contexto
historico.

## Arquitetura

```text
IMAGENS
  -> src/shelf_inspector.py   analise visual com LLM multimodal
  -> src/rule_engine.py       regras em linguagem natural -> JSON executavel
  -> src/rag_memory.py        indexacao e recuperacao semantica
  -> src/report_generator.py  relatorio de inspecao com contexto historico
  -> src/interface.py         interface conversacional (CLI)
evaluate.py                   harness de avaliacao com metricas + LLM-as-judge
```

## Instalacao

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Editar `.env` e preencher `GEMINI_API_KEY` com uma chave do Google AI Studio:
https://aistudio.google.com/app/apikey

## Estrutura

```text
tp2/
|-- README.md
|-- requirements.txt
|-- .env.example
|-- relatorio.pdf
|-- data/
|   |-- images/               549 imagens em 5 categorias
|   |-- inspections/          inspection records gerados (IDs deterministicos)
|   |-- reports/              relatorios de avaliacao e de sessao
|   |-- rules/                regras persistidas (rules.json)
|   |-- ground_truth.json     15 casos anotados manualmente
|   |-- rag_eval.json         5 queries com IDs relevantes para Recall@3
|   `-- rule_eval.json        5 casos de teste do rule engine
|-- src/
|   |-- shelf_inspector.py
|   |-- rule_engine.py
|   |-- rag_memory.py
|   |-- report_generator.py
|   `-- interface.py
|-- prompts/
|   `-- *.txt
|-- vectorstore/
|-- cache/
`-- evaluate.py
```

## Interface CLI

Abrir modo interativo:

```powershell
python src\interface.py
```

Comandos suportados:

```text
inspect Z_S3 --image data/images/shelf_photo.jpg
inspect all --images-dir data/images/ --zone Z_S1

add rule "Avisa-me quando a prateleira inferior estiver mais de 40% vazia"
list rules
delete rule RULE_003
test rule RULE_001 --image data/images/shelf_photo.jpg

history "quais as zonas com mais problemas esta semana?"
compare Z_S1 Z_S3 --period "last 7 days"

report --session today
report --zone Z_S3 --period "last 14 days"
```

Tambem e possivel executar um comando unico:

```powershell
python src\interface.py inspect Z_S3 --image "data/images/normal/004.jpg"
```

## Dataset

As imagens estao organizadas por categoria (549 no total, minimo 500):

```text
data/images/normal/                160 imagens (min 150)
data/images/empty_shelf/           136 imagens (min 100)
data/images/planogram_violation/   100 imagens (min 100)
data/images/dirty_disorganized/     80 imagens (min  80)
data/images/ambiguous/              73 imagens (min  70)
```

Fontes: SKU-110K (Goldman et al., 2019) e Retail Shelf Void Detection
Dataset (Kaggle). A origem e licenca estao documentadas no relatorio tecnico.

Contar imagens por categoria:

```powershell
(Get-ChildItem data\images\normal -File -Recurse | Measure-Object).Count
(Get-ChildItem data\images\empty_shelf -File -Recurse | Measure-Object).Count
(Get-ChildItem data\images\planogram_violation -File -Recurse | Measure-Object).Count
(Get-ChildItem data\images\dirty_disorganized -File -Recurse | Measure-Object).Count
(Get-ChildItem data\images\ambiguous -File -Recurse | Measure-Object).Count
```

A origem e licenca das imagens devem ser documentadas no relatorio tecnico.

## Ground Truth

O subset de avaliacao local esta em:

```text
data/ground_truth.json
```

Este ficheiro usa o schema:

```json
{
  "items": [
    {
      "image_path": "data/images/normal/004.jpg",
      "zone_id": "Z_EVAL",
      "expected_overall_status": "ok",
      "expected_issue_types": [],
      "expected_severity": null,
      "expected_fill_rate_range": [0.85, 1.0],
      "notes": "revisto manualmente"
    }
  ]
}
```

Os 15 casos foram revistos manualmente imagem a imagem; as decisoes de
anotacao nao obvias estao documentadas no relatorio tecnico (Seccao 2.3).

## Componentes Isolados

```powershell
python src\shelf_inspector.py --image data/images/normal/004.jpg --zone Z_S3 --strategy cot_visual
python src\rule_engine.py parse "Avisa quando a prateleira estiver vazia" --save
python src\rule_engine.py list
python src\rag_memory.py reindex
python src\rag_memory.py query "ultima vez que Z_S1 teve prateleira vazia?"
python src\report_generator.py --zone Z_S3 --period "last 14 days"
```

## Validacao

Compilar os ficheiros Python principais:

```powershell
python -m compileall evaluate.py src
```

Validar o ground truth sem chamar a API:

```powershell
python evaluate.py --images-dir data\images --ground-truth data\ground_truth.json --dry-run
```

Executar a avaliacao das tres estrategias:

```powershell
python evaluate.py --images-dir data\images --ground-truth data\ground_truth.json --compare-strategies
```

Executar tambem LLM-as-judge:

```powershell
python evaluate.py --images-dir data\images --ground-truth data\ground_truth.json --compare-strategies --judge
```

Outputs:

```text
data/reports/evaluation_report.json
data/reports/evaluation_report.md
```

## RAG

Demo offline:

```powershell
python src\rag_memory.py --offline-demo
```

Comparar estrategias de chunking:

```powershell
python src\rag_memory.py --compare-chunking-demo
```

Outputs:

```text
data/reports/rag_chunking_comparison.md
data/reports/rag_chunking_comparison.json
```

## Interface Smoke Test

```powershell
python src\interface.py --smoke-test
```

O teste valida regras, RAG, geracao de relatorio e tratamento de erros sem stack
trace.

## Resultados Obtidos

Avaliacao sobre 15 imagens com ground truth revisto manualmente
(`python evaluate.py --images-dir data/images --compare-strategies --judge`):

```text
Metrica                  zero_shot   cot_visual   few_shot
Issue detection rate     0.667       0.667        0.800
False positive rate      0.571       0.571        0.300
Severity accuracy        0.556       1.000        0.556
Fill rate accuracy       0.867       0.933        0.867
Overall status accuracy  0.733       0.867        0.800
Hallucination rate       0.036       0.000        0.000
JSON parse rate          1.000       1.000        1.000
```

RAG: Recall@3 = 1.000 (5 queries, 45 inspecoes reais indexadas com o
embedder multilingue). Comparacao de chunking offline: 0.833 para ambas as
estrategias; a adotada foi `inspection_summary`.

Rule engine: parse rate 1.000, correcao 1.000, detecao de ambiguidade 1.000
(5 casos em `data/rule_eval.json`).

A estrategia recomendada para operacao e a `few_shot` (melhor detecao e
menor taxa de falsos positivos).

## Relatorio Tecnico

O relatorio tecnico (`relatorio.tex`, formato IEEE double column) inclui:

- arquitetura do sistema;
- origem, licenca e distribuicao do dataset;
- prompts e comparacao das estrategias `zero_shot`, `cot_visual` e `few_shot`;
- exemplos de inspection records;
- exemplos de regras convertidas;
- estrategia de chunking RAG e Recall@3;
- resultados de `data/reports/evaluation_report.md`;
- resultados de `data/reports/rag_chunking_comparison.md`;
- limitacoes e conclusoes.

## Gestao de Quota

- Cache local por MD5 da imagem + estrategia em `cache/`.
- Rate limiting de 15 pedidos por minuto.
- Backoff exponencial em erro 429.
- Rotacao automatica para modelos alternativos quando a quota esgota.
- Fallback gracioso: imagens em cache continuam a funcionar sem quota.
- `temperature=0` nos testes para melhorar reprodutibilidade.

## Notas de Implementacao

- Modelo por defeito: `gemini-2.5-flash-lite` via SDK `google-genai`
  (o Gemini 1.5 Flash referido no enunciado foi descontinuado do free tier).
- Os `inspection_id` sao deterministicos (hash MD5 de imagem + estrategia),
  o que mantem `data/rag_eval.json` estavel entre corridas.
- Sem dependencias instaladas, o RAG degrada para um embedder local por
  hashing e uma base em memoria com persistencia JSON.
