# Relatório de Inspeção

## 1. Resumo Executivo

Foram realizadas 3 inspeções em 3 zonas distintas. O fill rate médio da sessão foi de 82%, um valor satisfatório para o conjunto da loja. Das zonas inspecionadas, 1 encontra-se em bom estado, 2 apresentam alertas e 0 estão em estado crítico. As zonas em alerta (Z_S3, Z_S4) têm problemas que devem ser resolvidos com brevidade para evitar perda de vendas. Os problemas mais frequentes foram prateleira vazia (1 ocorrência) e desalinhamento (1 ocorrência). 1 regra de alerta disparou nesta sessão com base nos dados recolhidos. Há problemas a corrigir; intervir nas zonas em warning.

## 2. Problemas por Zona

### Z_S3
- Estado: warning
- Fill rate médio: 0.65
- Produtos visíveis: detergentes, produtos de limpeza
- Problemas:
  - empty_shelf [medium] em prateleira inferior, lado esquerdo (confiança 0.82): Área parcialmente vazia na prateleira inferior.
- Histórico da zona (RAG):
  - INS_SMOKE_0002 (2026-06-04, similaridade 0.47): Zona Z_S3, fill rate 65%, estado warning. Produtos visíveis: detergentes, produtos de limpeza. Problema: prateleira vazia (rutura de stock, stock em falta, espaço vazio), severidade medium, em prateleira inferior, lado esquerdo: Área parcialmente vazia na prateleira inferior. Raciocínio: Zona vazia no lado esquerdo inferior; restante prateleira normal. Inspeção em 2026-06-04T15:00:00Z (quinta-feira às 15h).

### Z_S4
- Estado: warning
- Fill rate médio: 0.85
- Produtos visíveis: produtos de higiene
- Problemas:
  - misaligned [low] em prateleira superior, ao centro (confiança 0.66): Desalinhamento visível: produtos desalinhados ao centro.

## 3. Regras Disparadas

### RULE_SMOKE_001
- Nível de alerta: warning
- Notificação: Zona Z_S3: prateleira inferior com fill rate 0.65 (mais de 30% vazia).

## 4. Contexto Histórico Relevante

- INS_SMOKE_0001 (2026-06-02, Z_S1, similaridade 0.52): Zona Z_S1, fill rate 95%, estado ok. Produtos visíveis: cereais, bolachas. Sem problemas detetados. Prateleira em bom estado. Inspeção em 2026-06-02T09:00:00Z (terça-feira às 9h).
- INS_SMOKE_0002 (2026-06-04, Z_S3, similaridade 0.47): Zona Z_S3, fill rate 65%, estado warning. Produtos visíveis: detergentes, produtos de limpeza. Problema: prateleira vazia (rutura de stock, stock em falta, espaço vazio), severidade medium, em prateleira inferior, lado esquerdo: Área parcialmente vazia na prateleira inferior. Raciocínio: Zona vazia no lado esquerdo inferior; restante prateleira normal. Inspeção em 2026-06-04T15:00:00Z (quinta-feira às 15h).

## 5. Recomendações Operacionais

1. Atender alerta RULE_SMOKE_001: Zona Z_S3: prateleira inferior com fill rate 0.65 (mais de 30% vazia).
2. Repor produto em Z_S3 (prateleira inferior, lado esquerdo).
3. Corrigir posicionamento do produto em Z_S4 (prateleira superior, ao centro).
