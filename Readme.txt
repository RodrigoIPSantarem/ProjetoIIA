================================================================================
 QUALITY INVESTOR — Sistema de Apoio à Decisão de Investimento
 IIA — Trabalho Prático 2025/2026
 Rodrigo Silva (240000762)  |  Guilherme Caçador (240000675)
 ESGTS / IPS  |  Prof. Artur Marques
================================================================================

DESCRIÇÃO
---------
Sistema que classifica empresas cotadas em bolsa segundo critérios de qualidade
fundamental, combinando regras determinísticas (kill switches) com um modelo de
aprendizagem automática supervisionada (MLP — Multilayer Perceptron).

O sistema NÃO prevê preços. Avalia a qualidade de uma empresa e responde:
vale a pena investir? E em que condições?


REQUISITOS
----------
  Python 3.10 ou superior
  pip install scikit-learn pandas numpy reportlab


COMO CORRER (ordem obrigatória)
--------------------------------
  PASSO 1 — Gerar o dataset de treino (correr uma vez)
    python generate_dataset.py
    → Cria a pasta datasets/ com o CSV e JSON de 380 empresas fictícias

  PASSO 2 — Interface interactiva (uso normal do sistema)
    python quality_investor_app.py
    → Menu com 4 opções:
        [1] Analisar empresa com input manual (campo a campo)
        [2] Analisar empresa a partir de ficheiro JSON (ver exemplos abaixo)
        [3] Ver estatísticas do modelo (accuracy, matriz de confusão)
        [4] Sair

  ALTERNATIVA — Pipeline completo com demonstração automática
    python quality_investor_classifier.py
    → Treina o modelo, avalia-o e analisa 5 empresas de demonstração


FICHEIROS JSON DE DEMONSTRAÇÃO (usar na opção [2] da app)
----------------------------------------------------------
  exemplo_microsoft.json         → Empresa EXCELENTE (tipo Microsoft)
  exemplo_empresa_boa.json       → Empresa MUITO BOA (limite 10%)
  exemplo_empresa_razoavel.json  → Empresa RAZOÁVEL (acompanhar)
  exemplo_kill_switch_fco.json   → REJEITADA: FCO negativo 3 anos
  exemplo_kill_switch_divida.json→ REJEITADA: Dívida/EBITDA = 5.8x

  Na opção [2], introduz o caminho exacto do ficheiro.
  Exemplo:  exemplo_microsoft.json


ESTRUTURA DE FICHEIROS
----------------------
  generate_dataset.py             Gerador do dataset sintético
  quality_investor_classifier.py  Pipeline ML: kill switches + MLP + avaliação
  quality_investor_app.py         Interface interactiva com menu
  gerar_enunciado_e_exemplos.py   Gera o enunciado PDF e os JSONs de demo
  enunciado.pdf                   Documento de enunciado do trabalho
  exemplo_*.json                  Empresas de demonstração
  datasets/                       Dataset gerado pelo passo 1 (criado ao correr)


CONCEITOS DE IIA APLICADOS
---------------------------
  - Aprendizagem supervisionada (classificação multiclasse, 5 classes)
  - Redes neuronais artificiais (MLPClassifier — sklearn)
  - Pré-processamento: normalização com StandardScaler
  - Avaliação: accuracy ~98.7%, classification report, matriz de confusão
  - Sistemas baseados em regras (kill switches determinísticos)
  - Qualidade de dados e construção de datasets

================================================================================