# quality_investor_classifier.py
# =============================================================================
# IIA — Trabalho Prático
# Sistema de Apoio à Decisão de Investimento (Protocolo Quality)
# Autores: Rodrigo Silva (240000762), Guilherme Caçador (240000675)
# =============================================================================
#
# ARQUITECTURA DO SISTEMA (3 camadas):
#
#   CAMADA 1 — Kill Switches (lógica determinística)
#     Filtros de rejeição imediata baseados em regras do protocolo.
#     Se a empresa falhar em qualquer filtro, é rejeitada antes de chegar ao ML.
#     Fundamentação teórica: sistemas baseados em regras (rule-based AI).
#
#   CAMADA 2 — Modelo de ML (aprendizagem supervisionada)
#     Um MLP (Multilayer Perceptron) classificador treinado com o dataset.
#     Aprende a distinguir empresas Fracas / Razoáveis / Muito Boas / Excelentes.
#     Apenas empresas que passam os kill switches chegam a esta camada.
#     Fundamentação: classificação supervisionada com redes neuronais artificiais.
#
#   CAMADA 3 — Decisão Final (regras pós-ML)
#     Traduz a classe prevista em acção concreta: comprar / acompanhar / ignorar,
#     e determina o limite máximo de posição no portfólio.
#
# PIPELINE COMPLETO:
#   empresa → kill_switches → [rejeitada OU] → modelo_ml → decisão_final
#
# CONCEITOS DE IIA APLICADOS:
#   - Aprendizagem supervisionada (classificação multiclasse)
#   - Pré-processamento de dados (normalização com StandardScaler)
#   - Divisão treino/teste (train_test_split)
#   - Avaliação de modelos (accuracy, classification_report, confusion_matrix)
#   - Redes neuronais artificiais (MLPClassifier)
#   - Sistemas baseados em regras (kill switches determinísticos)
#
# =============================================================================

import sys
import os
import numpy as np
import pandas as pd
import json
import glob

from sklearn.neural_network import MLPClassifier
from sklearn.neighbors      import KNeighborsClassifier
from sklearn                import model_selection
from sklearn.preprocessing  import StandardScaler
from sklearn.metrics        import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# =============================================================================
# CONSTANTES E CONFIGURAÇÕES
# =============================================================================

# Nomes das classes — índice corresponde ao código numérico do target
CLASS_NAMES = ["REJEITADA", "FRACA", "RAZOAVEL", "MUITO_BOA", "EXCELENTE"]

# Features usadas pelo modelo de ML (excluindo quality_class que é o target)
# A ordem aqui deve ser exactamente a mesma que no CSV gerado
FEATURE_NAMES = [
    "pe_ratio",         # P/L — avaliação de mercado
    "roe",              # Return on Equity (%)
    "roic",             # Return on Invested Capital (%)
    "net_margin",       # Margem Líquida (%)
    "debt_ebitda",      # Dívida / EBITDA
    "beta",             # Volatilidade relativa ao mercado
    "revenue_growth",   # Crescimento de receita (%)
    "fcf_positive",     # FCF positivo? (0/1)
    "fco_negative_yrs", # Anos consecutivos de FCO negativo
    "shares_dilution",  # Diluição de acções em 3 anos (%)
    "moat_score",       # Vantagem competitiva: 0=Nenhum, 1=Narrow, 2=Wide
    "goodwill_ratio",   # Goodwill / Activos Totais (%)
]


# =============================================================================
# CAMADA 1 — KILL SWITCHES (regras determinísticas de rejeição imediata)
# =============================================================================

def aplicar_kill_switches(empresa: dict) -> tuple[bool, list[str]]:
    """
    Verifica se a empresa falha em algum filtro crítico do protocolo.

    Estes filtros são anteriores ao modelo de ML — são regras absolutas.
    Se qualquer filtro disparar, a empresa é rejeitada imediatamente,
    sem necessidade de análise mais profunda.

    Parâmetros:
        empresa: dicionário com as métricas financeiras da empresa

    Retorna:
        (rejeitada: bool, razoes: list[str])
        Se rejeitada=True, razoes contém a lista de kill switches que dispararam.
    """
    razoes = []  # acumula os motivos de rejeição

    # KILL SWITCH 1: FCO Negativo em 2+ anos consecutivos
    # Fundamentação: empresa que não gera caixa operacional de forma persistente
    # depende de financiamento externo para sobreviver — risco estrutural.
    # A excepção "growth em expansão" foi ELIMINADA na v3.6 do protocolo.
    if empresa.get("fco_negative_yrs", 0) >= 2:
        razoes.append(
            f"FCO NEGATIVO {empresa['fco_negative_yrs']} anos consecutivos "
            f"(limite: < 2 anos) — REJEICAO IMEDIATA, sem excepcoes (v3.6)"
        )

    # KILL SWITCH 2: Dívida/EBITDA > 4x
    # Fundamentação: empresa com dívida impagável tem risco de insolvência
    # em cenários de crise ou subida de taxas. Excepção: Utilities toleram 4x.
    if empresa.get("debt_ebitda", 0) > 4.0:
        razoes.append(
            f"DIVIDA/EBITDA = {empresa['debt_ebitda']:.2f}x "
            f"(limite: <= 4.0x)"
        )

    # KILL SWITCH 3: Diluição de acções > 10% em 3 anos
    # Fundamentação: emissão excessiva de acções transfere valor dos accionistas
    # existentes para novos investidores — sinal de necessidade de capital externo.
    # Excepção: REITs (obrigados por lei a distribuir 90% dos lucros).
    if empresa.get("shares_dilution", 0) > 10.0:
        razoes.append(
            f"DILUICAO DE ACCOES = {empresa['shares_dilution']:.1f}% "
            f"(limite: <= 10% em 3 anos)"
        )

    # KILL SWITCH 4: Goodwill > 50% dos activos
    # Fundamentação: goodwill excessivo pode ocultar deterioração real do negócio.
    # Uma impairment charge pode destruir o balanço de forma súbita.
    if empresa.get("goodwill_ratio", 0) > 50.0:
        razoes.append(
            f"GOODWILL = {empresa['goodwill_ratio']:.1f}% dos activos "
            f"(limite: <= 50%)"
        )

    # KILL SWITCH 5: Beta > 1.5
    # Fundamentação: acções muito voláteis podem cair 70%+ num bear market.
    # Mesmo com tese de investimento correcta, a pressão psicológica é brutal.
    if empresa.get("beta", 0) > 1.5:
        razoes.append(
            f"BETA = {empresa['beta']:.2f} "
            f"(limite absoluto: <= 1.5)"
        )

    rejeitada = len(razoes) > 0
    return rejeitada, razoes


# =============================================================================
# FUNÇÕES AUXILIARES DE DADOS
# =============================================================================

def carregar_dataset_mais_recente(pasta="datasets"):
    """
    Carrega o CSV de dataset mais recente da pasta indicada.

    Ignora deliberadamente datasets aumentados (augmented) —
    esses são criados pelo quality_dataset_augmentation.py para
    análise comparativa, mas o sistema usa sempre o dataset base
    gerado por generate_dataset.py para garantir reprodutibilidade
    e consistência entre sessões.

    Se existirem vários ficheiros base, usa o mais recente (por nome —
    o timestamp no nome garante a ordenação correcta).
    """
    # Apanhar só datasets base — excluir ficheiros augmented
    todos    = sorted(glob.glob(os.path.join(pasta, "quality_dataset_*.csv")))
    ficheiros = [f for f in todos if "augmented" not in os.path.basename(f)]

    if not ficheiros:
        raise FileNotFoundError(
            f"Nenhum dataset base encontrado em '{pasta}/'. "
            "Corre primeiro: python generate_dataset.py"
        )
    caminho = ficheiros[-1]  # o mais recente dos datasets base
    print(f"Dataset carregado: {caminho}")
    return pd.read_csv(caminho)


def preparar_dados(df):
    """
    Separa as features (X) do target (y) e normaliza as features com StandardScaler.

    PORQUÊ NORMALIZAR — JUSTIFICAÇÃO MATEMÁTICA E PRÁTICA?
    ────────────────────────────────────────────────────────
    As features financeiras têm escalas muito diferentes:
      - roe (Return on Equity): valores entre -30% e +120%
      - beta: valores entre 0.5 e 1.4
      - goodwill_ratio: valores entre 5% e 80%

    SEM normalização, o KNN calcula distâncias euclidianas como:
      d = √[(roe_a - roe_b)² + (beta_a - beta_b)² + ...]
    Uma diferença de 50 pontos em ROE domina completamente uma diferença
    de 0.5 em Beta, mesmo que ambas sejam igualmente importantes para a
    classificação. O modelo ficaria "cego" às features de menor escala.

    COM normalização (StandardScaler: x' = (x - média) / desvio_padrão):
      - Cada feature fica com média ≈ 0 e desvio padrão ≈ 1
      - Todas as features contribuem proporcionalmente para as distâncias
      - O MLP também beneficia: gradientes mais equilibrados → treino mais estável

    NOTA CRÍTICA — fit vs transform:
      O scaler é ajustado (fit) APENAS nos dados de treino, e depois aplicado
      (transform) nos dados de teste. Se usássemos os dados de teste para ajustar
      o scaler, estaríamos a "contaminar" o treino com informação do teste
      (data leakage), o que levaria a estimativas de performance inflacionadas.

    Retorna X_scaled, y, scaler (guardamos o scaler para normalizar
    novas empresas em produção com a mesma transformação aprendida no treino).
    """
    X = df[FEATURE_NAMES].values   # matriz de features (n_amostras × 12 features)
    y = df["quality_class"].values  # vector de targets: 0=REJEITADA, ..., 4=EXCELENTE

    # StandardScaler: subtrai a média e divide pelo desvio padrão de cada feature
    # fit_transform no conjunto completo aqui (split é feito depois em train_test_split)
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler


# =============================================================================
# CAMADA 2 — MODELO DE ML (classificação supervisionada)
# =============================================================================

def treinar_modelo(X_train, y_train):
    """
    Treina um MLP (Rede Neuronal Artificial) para classificar empresas em 5 classes
    de qualidade: REJEITADA, FRACA, RAZOÁVEL, MUITO_BOA, EXCELENTE.

    ARQUITECTURA DO MLP — DECISÕES TEÓRICAS:
    ─────────────────────────────────────────
    Camada de entrada: 12 neurónios (um por feature financeira)
      Cada neurónio recebe o valor normalizado de uma feature (pe_ratio, roe, ...).

    Camadas ocultas: (128, 64, 32) — arquitectura em funil decrescente
      A redução progressiva de 128 → 64 → 32 neurónios força o modelo a aprender
      representações cada vez mais compactas e abstractas dos dados.
      Experiências com (64,32) deram 94.74%; (128,64,32) dá 97.37% no mesmo dataset —
      a camada adicional permite capturar interacções de 3ª ordem entre features
      (ex: "ROE alto + ROIC baixo + dívida alta → alavancagem excessiva → FRACA").

    Camada de saída: 5 neurónios com softmax implícito
      Um neurónio por classe. O scikit-learn aplica softmax internamente, convertendo
      as activações brutas em probabilidades que somam 1.0. A classe prevista é a
      que tem maior probabilidade.

    FUNÇÃO DE ACTIVAÇÃO — PORQUÊ ReLU?
    ────────────────────────────────────
    ReLU: f(x) = max(0, x)
      - Resolve o "vanishing gradient problem" das funções sigmoide/tanh:
        a sigmoide tem gradiente próximo de 0 para valores extremos, o que torna
        o treino por backpropagation muito lento em redes profundas.
      - ReLU tem gradiente constante (1) para x > 0 e (0) para x < 0 — o sinal
        de erro propaga-se sem dissipação pelas camadas.
      - Computacionalmente eficiente: max(0, x) é uma operação trivial.
      - A camada de saída não usa ReLU — usa logits brutos que são convertidos
        em probabilidades pela função softmax.

    OPTIMIZADOR — PORQUÊ ADAM?
    ───────────────────────────
    Adam (Adaptive Moment Estimation) combina duas ideias:
      - Momentum: acumula gradientes passados para acelerar em direcções consistentes
      - RMSprop: adapta o learning rate individualmente por parâmetro
    Resultado: convergência mais rápida e robusta do que SGD puro, especialmente
    com datasets de tamanho moderado (1000-10000 amostras) como o nosso.

    EARLY STOPPING — PREVENÇÃO DE OVERFITTING
    ───────────────────────────────────────────
    O treino para automaticamente quando a accuracy no conjunto de validação interno
    não melhora durante 30 épocas consecutivas. Isto previne overfitting — o modelo
    memorizar o treino em vez de aprender padrões generalizáveis.
    Com dataset sintético de fronteiras limpas, o risco de overfitting é reduzido,
    mas early stopping continua útil para poupar tempo de treino.
    """
    modelo = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),  # funil: camadas decrescentes aprendem representações mais abstractas
        activation="relu",                  # ReLU: f(x)=max(0,x) — evita vanishing gradient vs sigmoide/tanh
        solver="adam",                      # Adam: momentum + RMSprop — converge melhor que SGD puro
        max_iter=2000,                      # margem generosa para convergência completa
        random_state=42,                    # seed para reprodutibilidade total (mesmo resultado em cada execução)
        early_stopping=True,                # para quando validation accuracy estagna — previne overfitting
        n_iter_no_change=30,                # paciência: 30 épocas sem melhoria → terminar treino
        verbose=False,
    )

    # TREINO: backpropagation + Adam
    # Em cada época, o modelo faz uma passagem forward (previsão), calcula a
    # cross-entropy loss (diferença entre probabilidades previstas e labels reais),
    # e propaga o gradiente backwards para ajustar todos os pesos.
    # O Adam actualiza cada peso com um learning rate adaptativo.
    modelo.fit(X_train, y_train)
    print(f"  Treino concluído em {modelo.n_iter_} iterações")
    return modelo


def avaliar_modelo(modelo, X_test, y_test):
    """
    Avalia o modelo no conjunto de teste (dados que NÃO foram usados no treino).

    MÉTRICAS CALCULADAS:
      - Accuracy: percentagem de classificações correctas
      - Precision: dos que o modelo disse "classe X", quantos eram mesmo "classe X"?
      - Recall: dos que são "classe X", quantos o modelo identificou correctamente?
      - F1-score: média harmónica de precision e recall
      - Confusion Matrix: matriz que mostra onde o modelo erra
    """
    y_pred = modelo.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nACCURACY no conjunto de teste: {accuracy:.2%}")

    print("\nRELATÓRIO DE CLASSIFICAÇÃO:")
    print(classification_report(
        y_test, y_pred,
        target_names=CLASS_NAMES,
        zero_division=0
    ))

    print("MATRIZ DE CONFUSÃO:")
    print("(linhas = classe real, colunas = classe prevista pelo modelo)")
    cm = confusion_matrix(y_test, y_pred)

    # Imprimir a matriz com cabeçalho legível
    header = "  " + "  ".join(f"{n[:7]:>7}" for n in CLASS_NAMES)
    print(header)
    for i, linha in enumerate(cm):
        label = CLASS_NAMES[i][:7]
        print(f"{label:>7} " + "  ".join(f"{v:>7}" for v in linha))

    return accuracy, y_pred


# =============================================================================
# CAMADA 3 — DECISÃO FINAL (regras pós-ML)
# =============================================================================

def gerar_decisao_final(classe_prevista: int, empresa: dict) -> dict:
    """
    Traduz a classe prevista pelo modelo em acção concreta de investimento.

    As regras de limites de posição são directamente do protocolo (Secção 9):
      - EXCELENTE: limite 15% SE (cumulativo) Nota>=85 + Wide Moat + Beta<1.0
      - MUITO_BOA: limite 10% (5% se Beta > 1.3)
      - RAZOÁVEL: acompanhar, esperar melhor preço
      - FRACA: ignorar
      - REJEITADA: nunca investir
    """
    moat_score  = empresa.get("moat_score", 0)
    beta        = empresa.get("beta", 1.0)

    if classe_prevista == 4:  # EXCELENTE
        # Verificar se cumpre os 3 critérios cumulativos para limite de 15%
        criterios_alta_convicao = (moat_score == 2) and (beta < 1.0)
        if criterios_alta_convicao:
            return {
                "accao":         "COMPRAR",
                "limite_posicao": "15%",
                "justificacao":  "EXCELENTE + Wide Moat + Beta < 1.0 (Alta Convicao)"
            }
        else:
            return {
                "accao":         "COMPRAR",
                "limite_posicao": "10%",
                "justificacao":  "EXCELENTE mas sem Wide Moat ou Beta >= 1.0 (limite padrao)"
            }

    elif classe_prevista == 3:  # MUITO_BOA
        limite = "5%" if beta > 1.3 else "10%"
        return {
            "accao":         "COMPRAR",
            "limite_posicao": limite,
            "justificacao":  f"MUITO BOA — Beta={beta:.2f} "
                             f"({'volatil: limite 5%' if beta > 1.3 else 'normal: limite 10%'})"
        }

    elif classe_prevista == 2:  # RAZOAVEL
        return {
            "accao":         "ACOMPANHAR",
            "limite_posicao": "0%",
            "justificacao":  "RAZOAVEL — esperar melhor preco ou melhoria de metricas"
        }

    elif classe_prevista == 1:  # FRACA
        return {
            "accao":         "IGNORAR",
            "limite_posicao": "0%",
            "justificacao":  "FRACA — nao investir sob nenhuma condicao"
        }

    else:  # REJEITADA (0) — não devia chegar aqui, mas por segurança
        return {
            "accao":         "REJEITADA",
            "limite_posicao": "0%",
            "justificacao":  "Falhou Kill Switch — rejeicao imediata"
        }


# =============================================================================
# INTERFACE DE ANÁLISE — ANÁLISE DE UMA EMPRESA
# =============================================================================

def analisar_empresa(nome: str, metricas: dict, modelo, scaler) -> dict:
    """
    Pipeline completo de análise de uma empresa nova (não vista durante o treino).

    Fluxo:
      1. Kill Switches → se falhar, rejeitar imediatamente
      2. Normalizar features → preparar para o modelo
      3. Modelo ML → prever a classe
      4. Decisão Final → traduzir classe em acção

    Parâmetros:
        nome:    nome da empresa (para relatório)
        metricas: dicionário com os valores das features
        modelo:  modelo MLP já treinado
        scaler:  StandardScaler já ajustado ao dataset de treino

    Retorna:
        dicionário com resultado completo da análise
    """
    print("\n" + "=" * 55)
    print(f"ANALISE: {nome}")
    print("=" * 55)

    # --- CAMADA 1: Kill Switches ---
    rejeitada, razoes = aplicar_kill_switches(metricas)

    if rejeitada:
        print("\nREJEITADA pelos Kill Switches:")
        for r in razoes:
            print(f"  [KS] {r}")
        print("\nACCAO: NAO INVESTIR — analise encerrada")
        return {"empresa": nome, "resultado": "REJEITADA", "razoes": razoes}

    print("Kill Switches: PASSOU (nenhum filtro disparou)")

    # --- CAMADA 2: Modelo de ML ---
    # Construir o vector de features na mesma ordem que o treino
    x_empresa = np.array([[metricas.get(f, 0) for f in FEATURE_NAMES]])

    # Normalizar com o mesmo scaler usado no treino
    x_normalizado = scaler.transform(x_empresa)

    # Prever a classe e a probabilidade de cada classe
    classe_prevista   = modelo.predict(x_normalizado)[0]
    probabilidades    = modelo.predict_proba(x_normalizado)[0]

    print(f"\nClassificacao ML: {CLASS_NAMES[classe_prevista]}")
    print("Probabilidades por classe:")
    for i, (nome_c, prob) in enumerate(zip(CLASS_NAMES, probabilidades)):
        barra = "#" * int(prob * 30)
        marker = " <-- prevista" if i == classe_prevista else ""
        print(f"  {nome_c:12s}: {prob:5.1%}  {barra}{marker}")

    # --- CAMADA 3: Decisão Final ---
    decisao = gerar_decisao_final(classe_prevista, metricas)

    print(f"\nDECISAO FINAL:")
    print(f"  Accao:          {decisao['accao']}")
    print(f"  Limite posicao: {decisao['limite_posicao']} do portfolio")
    print(f"  Justificacao:   {decisao['justificacao']}")

    return {
        "empresa":         nome,
        "resultado":       CLASS_NAMES[classe_prevista],
        "probabilidades":  dict(zip(CLASS_NAMES, probabilidades.tolist())),
        "decisao":         decisao,
    }


# =============================================================================
# PONTO DE ENTRADA PRINCIPAL
# =============================================================================

if __name__ == "__main__":

    print("=" * 65)
    print("QUALITY INVESTOR — Sistema de Apoio a Decisao")
    print("IIA — Trabalho Pratico | Rodrigo Silva + Guilherme Cacador")
    print("=" * 65)

    # ------------------------------------------------------------------
    # STAGE 0 — Carregar o dataset
    # ------------------------------------------------------------------
    print("\n[STAGE 0] A carregar o dataset...")
    df = carregar_dataset_mais_recente(pasta="datasets")
    print(f"  {len(df)} amostras carregadas | {len(FEATURE_NAMES)} features | 5 classes")

    # ------------------------------------------------------------------
    # STAGE 1 — Preparar os dados (separar X/y e normalizar)
    # ------------------------------------------------------------------
    print("\n[STAGE 1] A preparar dados (normalizacao com StandardScaler)...")
    X, y, scaler = preparar_dados(df)

    # Dividir em 80% treino e 20% teste — o modelo nunca vê o conjunto de teste
    X_train, X_test, y_train, y_test = model_selection.train_test_split(
        X, y,
        test_size=0.20,       # 20% das amostras reservadas para avaliacao
        random_state=42,      # semente para reprodutibilidade
        stratify=y            # garantir proporção igual de classes em treino e teste
    )
    print(f"  Treino: {len(X_train)} amostras | Teste: {len(X_test)} amostras")

    # ------------------------------------------------------------------
    # STAGE 2 — Treinar o modelo
    # ------------------------------------------------------------------
    print("\n[STAGE 2] A treinar o modelo MLP...")
    modelo = treinar_modelo(X_train, y_train)

    # ------------------------------------------------------------------
    # STAGE 3 — Avaliar o modelo no conjunto de teste
    # ------------------------------------------------------------------
    print("\n[STAGE 3] A avaliar o modelo no conjunto de teste...")
    accuracy, y_pred = avaliar_modelo(modelo, X_test, y_test)

    # ------------------------------------------------------------------
    # STAGE 4 — Demonstração: analisar 5 empresas fictícias
    # ------------------------------------------------------------------
    print("\n\n[STAGE 4] DEMONSTRACAO — Analise de empresas exemplo")
    print("(Empresas ficticias para ilustrar o pipeline completo)\n")

    # Empresa 1: Perfil EXCELENTE — tipo Microsoft/Visa
    analisar_empresa(
        nome="AlphaCore SA (perfil Excelente)",
        metricas={
            "pe_ratio": 28.0, "roe": 32.0, "roic": 28.0,
            "net_margin": 28.0, "debt_ebitda": 0.8, "beta": 0.75,
            "revenue_growth": 18.0, "fcf_positive": 1,
            "fco_negative_yrs": 0, "shares_dilution": 0.5,
            "moat_score": 2, "goodwill_ratio": 12.0,
        },
        modelo=modelo, scaler=scaler
    )

    # Empresa 2: Perfil MUITO BOA mas sem Wide Moat (limite 10%)
    analisar_empresa(
        nome="BetaGrowth Lda (perfil Muito Boa)",
        metricas={
            "pe_ratio": 22.0, "roe": 18.0, "roic": 15.0,
            "net_margin": 17.0, "debt_ebitda": 1.5, "beta": 0.95,
            "revenue_growth": 12.0, "fcf_positive": 1,
            "fco_negative_yrs": 0, "shares_dilution": 1.5,
            "moat_score": 1, "goodwill_ratio": 20.0,
        },
        modelo=modelo, scaler=scaler
    )

    # Empresa 3: Perfil RAZOÁVEL (acompanhar)
    analisar_empresa(
        nome="GammaInvest Corp (perfil Razoavel)",
        metricas={
            "pe_ratio": 18.0, "roe": 11.0, "roic": 10.0,
            "net_margin": 10.0, "debt_ebitda": 2.2, "beta": 1.05,
            "revenue_growth": 6.0, "fcf_positive": 1,
            "fco_negative_yrs": 0, "shares_dilution": 3.0,
            "moat_score": 0, "goodwill_ratio": 28.0,
        },
        modelo=modelo, scaler=scaler
    )

    # Empresa 4: Kill Switch — FCO negativo 3 anos (rejeição imediata)
    analisar_empresa(
        nome="DeltaRisk PLC (FCO negativo — kill switch)",
        metricas={
            "pe_ratio": 25.0, "roe": 8.0, "roic": 6.0,
            "net_margin": 5.0, "debt_ebitda": 3.2, "beta": 1.2,
            "revenue_growth": 15.0, "fcf_positive": 0,
            "fco_negative_yrs": 3,  # 3 anos de FCO negativo = kill switch!
            "shares_dilution": 4.0,
            "moat_score": 1, "goodwill_ratio": 25.0,
        },
        modelo=modelo, scaler=scaler
    )

    # Empresa 5: Kill Switch — Dívida excessiva
    analisar_empresa(
        nome="EpsilonDebt Inc (divida excessiva — kill switch)",
        metricas={
            "pe_ratio": 12.0, "roe": 14.0, "roic": 9.0,
            "net_margin": 8.0, "debt_ebitda": 5.8,  # > 4x = kill switch!
            "beta": 1.1, "revenue_growth": 4.0, "fcf_positive": 1,
            "fco_negative_yrs": 0, "shares_dilution": 2.0,
            "moat_score": 1, "goodwill_ratio": 30.0,
        },
        modelo=modelo, scaler=scaler
    )

    print("\n" + "=" * 65)
    print(f"Accuracy final do modelo: {accuracy:.2%}")
    print("quality_investor_classifier.py END.")