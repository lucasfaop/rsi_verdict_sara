# SARA · VERDICT com RSI

Treino de políticas para o VERDICT no benchmark SARA v1. O Luna compila a legislação e a hipótese em pseudocódigo lógico. Um tradutor determinístico valida a fórmula, o extrator lê os fatos na narrativa e o solver MaxSMT testa a regra e sua negação.

### Resultado da versão incluída

| Teste oficial | Acertos | Decisões erradas | Abstenções | Erros técnicos |
| --- | ---: | ---: | ---: | ---: |
| Políticas ativas e pendentes | 62/100 | 8 | 27 | 3 |

A rodada usou `gpt-6-luna` para inferência e `gpt-6.2-sol` para revisão, agregação e autoria de políticas. O catálogo final ficou com sete políticas ativas. A pasta [sara/frozen/rsi-adaptativo-subsecoes](sara/frozen/rsi-adaptativo-subsecoes/) traz o catálogo, o manifesto do treino e o [resumo do teste](sara/frozen/rsi-adaptativo-subsecoes/test-with-pending/metrics.json).

## Preparar o ambiente

Na raiz do repositório, use Python 3.12. Os comandos abaixo são para PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force sara/data/evaluator | Out-Null
Invoke-WebRequest 'https://nlp.jhu.edu/law/sara/sara.tar.gz' -OutFile sara/data/evaluator/sara-v1.tar.gz
.\.venv\Scripts\python.exe sara/code/prepare.py
```

O preparador verifica o SHA-256 da distribuição e separa as entradas públicas dos rótulos de avaliação. O corpus preparado fica em `sara/data/`. As novas execuções escrevem em `sara/results/`. Essas duas pastas são ignoradas pelo Git.

Para chamadas à API, defina `OPENAI_API_KEY` ou `PILOT_API_KEY` na sessão do terminal. Use `PILOT_API_BASE` para um endpoint alternativo compatível com Chat Completions e respostas em objetos JSON. Se for treinar com outros modelos, passe os identificadores correspondentes ao seu endpoint.

## Treinar

```powershell
.\.venv\Scripts\python.exe sara/code/rsi.py train --run-dir sara/results/rsi-novo --seed 2026 --batches 3 --evaluations 4 --review-budget 60 --final-validation-size 100 --inference-model gpt-6-luna --reviewer-model gpt-6.2-sol --coder-model gpt-6.2-sol
```

Com três lotes, os 176 casos de treino são distribuídos em grupos de 60, 58 e 58. Quatro avaliações percorrem `1 → 2 → 3 → 1`, começando com o catálogo vazio. O revisor tenta reparar as falhas dentro do orçamento por lote. O agregador reúne reparos verificados, e o coder propõe correções para o compiler ou guias para a extração. O compiler aplica edições que encontram um trecho compatível ou usam um molde completo elegível. O runner compara as decisões para atribuir crédito por política e por escopo.

O treino registra as rodadas em `train/`, o histórico de crédito em `credit.json` e o catálogo congelado em `final.json`, dentro da pasta da execução. Repita o mesmo comando e parâmetros para retomar uma execução interrompida.

## Avaliar nos 100 casos oficiais

```powershell
.\.venv\Scripts\python.exe sara/code/rsi.py test --run-dir sara/results/rsi-novo
.\.venv\Scripts\python.exe sara/code/rsi.py test --run-dir sara/results/rsi-novo --include-pending
```

O primeiro comando avalia as políticas ativas e grava em `test/metrics.json`. O segundo inclui as pendentes e grava em `test-with-pending/metrics.json`. O teste lê os rótulos só após gravar todas as previsões.

Para avaliar o catálogo incluído sem treinar novamente, prepare os dados e copie os dois arquivos para uma pasta de execução. O runner exige o modelo e o endpoint registrados no manifesto histórico.

```powershell
New-Item -ItemType Directory -Force sara/results/rsi-congelado | Out-Null
Copy-Item -LiteralPath 'sara/frozen/rsi-adaptativo-subsecoes/manifest.json','sara/frozen/rsi-adaptativo-subsecoes/final.json' -Destination sara/results/rsi-congelado
.\.venv\Scripts\python.exe sara/code/rsi.py test --run-dir sara/results/rsi-congelado --include-pending
```

O placar de 62/100 descreve a execução registrada. Uma nova chamada à API pode gerar previsões diferentes.

## Verificar sem API

Com os dados preparados, rode o smoke test e a suíte do RSI.

```powershell
.\.venv\Scripts\python.exe sara/code/smoke.py
.\.venv\Scripts\python.exe -m unittest discover -s sara/code -p 'test_rsi*.py'
```

## Créditos

O benchmark e o programa Prolog de referência são de Holzenberger, Blair-Stanek e Van Durme. [Corpus SARA](https://nlp.jhu.edu/law/) · [Artigo do benchmark](https://arxiv.org/abs/2005.05257)

O núcleo MaxSMT vem do VERDICT. Sua licença Apache 2.0, avisos e referência acompanham o componente vendorizado. [VERDICT](https://github.com/zikai-zhou/clinical-trial-matching) · [Licença](vendor/verdict/LICENSE) · [Avisos](vendor/verdict/NOTICE) · [Citação](vendor/verdict/CITATION.cff)
