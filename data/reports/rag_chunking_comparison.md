# Comparação de Estratégias de Chunking RAG

## Estratégias Comparadas

### inspection_summary
Descrição: um chunk por inspeção com summary rico.

### issue_chunks
Descrição: um chunk por issue com contexto da inspeção.

## Configuração

- k: 3
- número de inspeções: 8
- número de queries: 6
- embedder usado: sentence-transformers
- vector store: chromadb

## Resultados Globais

| Estratégia | Recall@3 |
|---|---:|
| inspection_summary | 0.833 |
| issue_chunks | 0.833 |

## Resultados por Query

| Query | Esperado | Recuperado inspection_summary | Hit | Recuperado issue_chunks | Hit |
|---|---|---|---|---|---|
| Quando houve prateleira vazia na zona Z_S1? | INS_20250603_150000_003 | INS_20250601_090000_001, INS_20250603_150000_003, INS_20250601_100000_002 | True | INS_20250601_090000_001, INS_20250603_150000_003, INS_20250607_090500_008 | True |
| Que inspeção teve problema de planograma na zona Z_S3? | INS_20250604_113000_004 | INS_20250601_090000_001, INS_20250601_100000_002, INS_20250603_150000_003 | False | INS_20250601_090000_001, INS_20250605_173000_005, INS_20250607_090500_008 | False |
| Houve produto danificado na zona Z_S2? | INS_20250605_173000_005 | INS_20250605_173000_005, INS_20250603_150000_003, INS_20250601_100000_002 | True | INS_20250605_173000_005, INS_20250607_090500_008, INS_20250601_100000_002 | True |
| Onde apareceu desalinhamento na zona Z_S4? | INS_20250602_140000_006, INS_20250606_121500_007 | INS_20250601_090000_001, INS_20250603_150000_003, INS_20250602_140000_006 | True | INS_20250601_090000_001, INS_20250603_150000_003, INS_20250602_140000_006 | True |
| Qual inspeção mostra prateleira normal na zona Z_S1? | INS_20250601_090000_001 | INS_20250601_090000_001, INS_20250601_100000_002, INS_20250603_150000_003 | True | INS_20250601_090000_001, INS_20250601_100000_002, INS_20250607_090500_008 | True |
| Quando houve produto tombado com severidade alta? | INS_20250606_121500_007 | INS_20250606_121500_007, INS_20250605_173000_005, INS_20250602_140000_006 | True | INS_20250605_173000_005, INS_20250606_121500_007, INS_20250602_140000_006 | True |

## Discussão

- `inspection_summary` tende a funcionar melhor para queries gerais sobre estado da zona.
- `issue_chunks` tende a funcionar melhor para queries específicas sobre tipos de problema/localização.
- Resultados dependem da qualidade dos summaries e embeddings.
- No modo fallback hashing os valores são apenas validação funcional, não avaliação semântica definitiva.
