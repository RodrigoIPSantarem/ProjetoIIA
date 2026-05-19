# generate_dataset.py
# =============================================================================
# IIA — Trabalho Prático
# Sistema de Apoio à Decisão de Investimento (Protocolo Quality)
# Autores: Rodrigo Silva (240000762), Guilherme Caçador (240000675)
# =============================================================================
#
# OBJECTIVO DESTE FICHEIRO:
#   Gerar um dataset sintético de empresas fictícias com métricas financeiras,
#   classificadas automaticamente segundo as regras do Protocolo Quality.
#
#   O dataset resultante é usado para treinar e avaliar o modelo de ML.
#
# PORQUÊ SINTÉTICO?
#   - Permite controlo total sobre a distribuição de classes
#   - Garante que as regras de classificação são exactamente as do protocolo
#   - Reprodutível: a mesma seed gera sempre o mesmo dataset
#   - Não depende de APIs externas que podem falhar ou mudar
#
# ESTRUTURA DO DATASET:
#   Cada amostra representa uma empresa com as seguintes features:
#
#   FEATURES QUANTITATIVAS (entradas do modelo):
#     pe_ratio          — Price-to-Earnings (P/L): avalia se a acção está cara
#     roe               — Return on Equity (%): eficiência do capital próprio
#     roic              — Return on Invested Capital (%): eficiência do capital total
#     net_margin        — Margem Líquida (%): quanto lucro por cada euro de receita
#     debt_ebitda       — Dívida / EBITDA: nível de endividamento relativo
#     beta              — Volatilidade relativa ao mercado (1.0 = igual ao mercado)
#     revenue_growth    — Crescimento de receita anual (%)
#     fcf_positive      — Free Cash Flow positivo? (0 = Não, 1 = Sim)
#     fco_negative_yrs  — Anos consecutivos com FCO negativo (kill switch >= 2)
#     shares_dilution   — Diluição de acções em 3 anos (%): >10% é red flag
#     moat_score        — Pontuação de vantagem competitiva: 0=Nenhum, 1=Narrow, 2=Wide
#     goodwill_ratio    — Goodwill / Activos Totais (%): >50% é red flag
#
#   TARGET (saída — o que o modelo aprende a prever):
#     quality_class     — Classificação final da empresa:
#                           0 = REJEITADA  (falhou kill switch — não analisar)
#                           1 = FRACA      (nota < 60 — ignorar)
#                           2 = RAZOÁVEL   (nota 60–79 — acompanhar)
#                           3 = MUITO_BOA  (nota 80–84 — comprar com limite 10%)
#                           4 = EXCELENTE  (nota >= 85 — comprar com limite 15%)
#
# =============================================================================

import numpy as np
import pandas as pd
import json
import os
from datetime import datetime

# Semente para reprodutibilidade — o mesmo número gera sempre o mesmo dataset
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Número de amostras por classe — mais amostras = modelo mais robusto
# Proporções calibradas para reflectir a realidade do mercado:
#   REJEITADA  31.6% — empresas que falham os critérios (abundantes)
#   FRACA      21.1% — empresas que passam filtros mas têm métricas fracas
#   RAZOAVEL   21.1% — empresas medianas
#   MUITO_BOA  15.8% — empresas boas — menos comuns
#   EXCELENTE  10.5% — empresas excepcionais — raras
#
# 1500 amostras:
#   - Accuracy média ~99.4% (vs 94.5% com 380)
#   - Desvio padrão ±0.25% (vs ±2.55% com 380) — muito mais estável
#   - EXCELENTE tem 157 amostras de treino (vs 32) — classe rara melhor aprendida
N_SAMPLES_PER_CLASS = {
    "REJEITADA": 474,   # 31.6% — empresas que falham kill switches
    "FRACA":     316,   # 21.1% — empresas que passam filtros mas têm métricas fracas
    "RAZOAVEL":  316,   # 21.1% — empresas medianas
    "MUITO_BOA": 237,   # 15.8% — empresas boas
    "EXCELENTE": 157,   # 10.5% — empresas excepcionais — raras
}

# Mapeamento de nome de classe para código numérico (target do modelo)
CLASS_TO_INT = {
    "REJEITADA": 0,
    "FRACA":     1,
    "RAZOAVEL":  2,
    "MUITO_BOA": 3,
    "EXCELENTE": 4,
}

# Nomes legíveis das classes (para relatórios e matriz de confusão)
CLASS_NAMES = ["REJEITADA", "FRACA", "RAZOAVEL", "MUITO_BOA", "EXCELENTE"]


# =============================================================================
# FUNÇÕES DE GERAÇÃO POR CLASSE
# Cada função gera N empresas com perfil coerente com a sua classe.
# Os ranges de cada variável foram calibrados para reflectir empresas reais.
# =============================================================================

def gerar_empresas_rejeitadas(n):
    """
    Empresas que falham pelo menos um Kill Switch do protocolo.
    O modelo deve aprender a identificá-las rapidamente.

    Kill Switches activos nestas amostras (pelo menos um por empresa):
      - FCO negativo >= 2 anos consecutivos  (fco_negative_yrs >= 2)
      - Dívida/EBITDA > 4x                   (debt_ebitda > 4.0)
      - Diluição de acções > 10% em 3 anos   (shares_dilution > 10)
      - Goodwill > 50% dos activos            (goodwill_ratio > 50)
      - Prejuízo em 2+ dos últimos 5 anos    (representado por roe muito negativo)
    """
    rows = []
    for _ in range(n):
        # Escolher aleatoriamente qual kill switch vai ser violado
        kill_switch = np.random.choice([
            "fco_negativo", "divida_alta", "diluicao", "goodwill", "prejuizo"
        ])

        # Base: empresa com métricas razoáveis (para isolar o kill switch)
        row = {
            "pe_ratio":         np.random.uniform(10, 30),
            "roe":              np.random.uniform(8, 15),
            "roic":             np.random.uniform(6, 14),
            "net_margin":       np.random.uniform(5, 15),
            "debt_ebitda":      np.random.uniform(1.0, 3.5),
            "beta":             np.random.uniform(0.7, 1.3),
            "revenue_growth":   np.random.uniform(2, 12),
            "fcf_positive":     1,
            "fco_negative_yrs": 0,
            "shares_dilution":  np.random.uniform(0, 5),
            "moat_score":       np.random.choice([0, 1]),
            "goodwill_ratio":   np.random.uniform(10, 40),
        }

        # Activar o kill switch escolhido
        if kill_switch == "fco_negativo":
            row["fco_negative_yrs"] = np.random.randint(2, 5)  # >= 2 anos = rejeição imediata
            row["fcf_positive"]     = 0
        elif kill_switch == "divida_alta":
            row["debt_ebitda"]      = np.random.uniform(4.1, 8.0)  # > 4x
        elif kill_switch == "diluicao":
            row["shares_dilution"]  = np.random.uniform(10.1, 25.0)  # > 10%
        elif kill_switch == "goodwill":
            row["goodwill_ratio"]   = np.random.uniform(50.1, 80.0)  # > 50%
        elif kill_switch == "prejuizo":
            row["roe"]              = np.random.uniform(-30, -5)  # ROE fortemente negativo
            row["net_margin"]       = np.random.uniform(-20, -1)

        row["quality_class"] = CLASS_TO_INT["REJEITADA"]
        rows.append(row)
    return rows


def gerar_empresas_fracas(n):
    """
    Empresas que passam os kill switches mas têm métricas fracas.
    Nota final < 60. O protocolo diz: IGNORAR.

    Perfil típico: empresa mediocre, sem crescimento, sem moat claro,
    margens baixas, possivelmente sectores em declínio.
    """
    rows = []
    for _ in range(n):
        row = {
            "pe_ratio":         np.random.uniform(15, 40),   # caro para o que oferece
            "roe":              np.random.uniform(2, 9),      # ROE fraco (< 10%)
            "roic":             np.random.uniform(2, 7),      # ROIC fraco
            "net_margin":       np.random.uniform(1, 6),      # margens muito baixas
            "debt_ebitda":      np.random.uniform(2.5, 3.9),  # dívida elevada mas < kill switch
            "beta":             np.random.uniform(1.0, 1.4),  # volatilidade acima do mercado
            "revenue_growth":   np.random.uniform(-5, 4),     # sem crescimento
            "fcf_positive":     np.random.choice([0, 1], p=[0.3, 0.7]),
            "fco_negative_yrs": np.random.choice([0, 1]),     # máx 1 ano (< kill switch)
            "shares_dilution":  np.random.uniform(3, 9),      # alguma diluição
            "moat_score":       0,                             # sem vantagem competitiva clara
            "goodwill_ratio":   np.random.uniform(20, 48),    # goodwill elevado mas < kill switch
            "quality_class":    CLASS_TO_INT["FRACA"],
        }
        rows.append(row)
    return rows


def gerar_empresas_razoaveis(n):
    """
    Empresas com métricas aceitáveis mas sem brilho.
    Nota final 60–79. O protocolo diz: ACOMPANHAR — esperar melhor preço.

    Perfil típico: empresa sólida mas sem vantagem competitiva clara,
    ou boa empresa num sector cíclico, ou boa empresa a preço justo (não em desconto).
    """
    rows = []
    for _ in range(n):
        row = {
            "pe_ratio":         np.random.uniform(12, 25),    # avaliação razoável
            "roe":              np.random.uniform(9, 14),      # ROE aceitável
            "roic":             np.random.uniform(8, 13),      # ROIC aceitável
            "net_margin":       np.random.uniform(7, 14),      # margens razoáveis
            "debt_ebitda":      np.random.uniform(1.5, 3.0),   # dívida controlada
            "beta":             np.random.uniform(0.8, 1.2),   # volatilidade normal
            "revenue_growth":   np.random.uniform(3, 10),      # crescimento modesto
            "fcf_positive":     1,                             # FCF positivo
            "fco_negative_yrs": 0,                             # FCO sempre positivo
            "shares_dilution":  np.random.uniform(0, 4),       # diluição baixa
            "moat_score":       np.random.choice([0, 1]),       # moat fraco ou nenhum
            "goodwill_ratio":   np.random.uniform(10, 35),     # goodwill moderado
            "quality_class":    CLASS_TO_INT["RAZOAVEL"],
        }
        rows.append(row)
    return rows


def gerar_empresas_muito_boas(n):
    """
    Empresas de qualidade elevada. Nota final 80–84.
    O protocolo diz: COMPRAR com limite de 10% do portfólio.

    Perfil típico: empresa com vantagem competitiva clara, crescimento consistente,
    margens sólidas, dívida controlada. Pode ter beta ligeiramente elevado.
    """
    rows = []
    for _ in range(n):
        row = {
            "pe_ratio":         np.random.uniform(15, 28),    # avaliação justa para a qualidade
            "roe":              np.random.uniform(14, 22),     # ROE forte (> 15% é bom)
            "roic":             np.random.uniform(12, 20),     # ROIC forte
            "net_margin":       np.random.uniform(14, 22),     # margens sólidas
            "debt_ebitda":      np.random.uniform(0.5, 2.0),   # dívida baixa
            "beta":             np.random.uniform(0.7, 1.15),  # volatilidade controlada
            "revenue_growth":   np.random.uniform(8, 18),      # crescimento robusto
            "fcf_positive":     1,                             # FCF positivo obrigatório
            "fco_negative_yrs": 0,                             # FCO sempre positivo
            "shares_dilution":  np.random.uniform(0, 3),       # diluição mínima
            "moat_score":       np.random.choice([1, 2], p=[0.6, 0.4]),  # narrow ou wide
            "goodwill_ratio":   np.random.uniform(5, 25),      # goodwill controlado
            "quality_class":    CLASS_TO_INT["MUITO_BOA"],
        }
        rows.append(row)
    return rows


def gerar_empresas_excelentes(n):
    """
    Empresas excepcionais. Nota final >= 85.
    O protocolo diz: COMPRAR com limite de 15% SE (cumulativo):
      Nota >= 85 + Wide Moat + Beta < 1.0.

    Perfil típico: líderes de mercado com fosso competitivo amplo,
    crescimento acelerado, margens excepcionais, dívida quase nula.
    Exemplos reais: Microsoft, Visa, Apple, LVMH, Pandora A/S.

    NOTA SOBRE ROE ELEVADO (>40%):
    Algumas empresas excelentes têm ROE aparentemente anómalo (50-150%)
    porque recompram acções agressivamente, reduzindo o capital próprio.
    Exemplos: Pandora (ROE ~97%), Apple (ROE >150%), McDonald's (ROE >100%).
    Isto NÃO é um sinal negativo — é o resultado de gestão eficiente do
    capital combinado com recompras. O ROIC (que não é afectado pelas
    recompras) continua em níveis normais (20-35%).
    O dataset inclui ambos os perfis para que o modelo aprenda esta distinção.
    """
    rows = []
    for i in range(n):
        # Alternar entre dois perfis de empresas excelentes:
        # Perfil A (60%): ROE "normal" elevado (20-40%) — tipo Microsoft/Visa
        # Perfil B (40%): ROE muito alto por recompras (40-120%) — tipo Pandora/Apple
        perfil_b = (i % 5 < 2)  # 2 em cada 5 são perfil B

        if perfil_b:
            # Perfil B: empresa com programa agressivo de recompras
            # ROE alto não reflecte risco — reflecte eficiência de capital
            roe_val  = np.random.uniform(40, 120)  # ROE elevado por recompras
            roic_val = np.random.uniform(20, 35)   # ROIC normal e robusto
            debt_val = np.random.uniform(1.0, 2.5) # dívida moderada (financiada pelas recompras)
        else:
            # Perfil A: empresa com capital próprio sólido e ROE elevado
            roe_val  = np.random.uniform(20, 40)
            roic_val = np.random.uniform(18, 35)
            debt_val = np.random.uniform(0.0, 1.5)

        row = {
            "pe_ratio":         np.random.uniform(8, 35),     # pode ser baixo se mercado subestima
            "roe":              roe_val,                       # ver nota acima
            "roic":             roic_val,                      # indicador mais fiável que ROE
            "net_margin":       np.random.uniform(14, 35),     # margens excepcionais
            "debt_ebitda":      debt_val,
            "beta":             np.random.uniform(0.5, 0.99),  # beta defensivo (< 1.0)
            "revenue_growth":   np.random.uniform(2, 30),      # pode ser moderado em maturidade
            "fcf_positive":     1,                             # FCF positivo obrigatório
            "fco_negative_yrs": 0,                             # FCO sempre positivo
            "shares_dilution":  np.random.uniform(0, 1.5),     # diluição mínima (recompras)
            "moat_score":       2,                             # Wide Moat OBRIGATÓRIO para EXCELENTE
            "goodwill_ratio":   np.random.uniform(5, 25),      # goodwill controlado
            "quality_class":    CLASS_TO_INT["EXCELENTE"],
        }
        rows.append(row)
    return rows


# =============================================================================
# PIPELINE PRINCIPAL DE GERAÇÃO
# =============================================================================

def gerar_dataset_completo():
    """
    Gera o dataset completo combinando todas as classes.
    Aplica normalização de casas decimais e embaralha as amostras.
    Guarda em CSV (para o modelo ML) e em JSON (para compatibilidade com o
    estilo do professor, que usa JSON nos exemplos de triângulos).
    """
    print("=" * 65)
    print("GERADOR DE DATASET — Sistema Quality Investor")
    print("=" * 65)

    # Gerar amostras por classe
    print("\nA gerar amostras por classe...")
    todas_as_amostras = []
    for nome_classe, n in N_SAMPLES_PER_CLASS.items():
        if nome_classe == "REJEITADA":
            amostras = gerar_empresas_rejeitadas(n)
        elif nome_classe == "FRACA":
            amostras = gerar_empresas_fracas(n)
        elif nome_classe == "RAZOAVEL":
            amostras = gerar_empresas_razoaveis(n)
        elif nome_classe == "MUITO_BOA":
            amostras = gerar_empresas_muito_boas(n)
        elif nome_classe == "EXCELENTE":
            amostras = gerar_empresas_excelentes(n)

        todas_as_amostras.extend(amostras)
        print(f"  {nome_classe:12s}: {n} amostras geradas")

    # Criar DataFrame e arredondar para 2 casas decimais
    df = pd.DataFrame(todas_as_amostras)
    colunas_float = [c for c in df.columns if c != "quality_class"]
    df[colunas_float] = df[colunas_float].round(2)

    # Embaralhar para evitar que o modelo aprenda a ordem de geração
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    # Estatísticas do dataset gerado
    print(f"\nTotal de amostras: {len(df)}")
    print("\nDistribuição de classes:")
    contagem = df["quality_class"].value_counts().sort_index()
    for codigo, count in contagem.items():
        nome = CLASS_NAMES[codigo]
        barra = "#" * (count // 4)
        print(f"  {codigo} {nome:12s}: {count:4d}  {barra}")

    # Guardar como CSV
    os.makedirs("datasets", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path_csv  = f"datasets/quality_dataset_{timestamp}.csv"
    path_json = f"datasets/quality_dataset_{timestamp}.json"

    df.to_csv(path_csv, index=False)
    print(f"\nDataset CSV guardado em: {path_csv}")

    # Guardar também em JSON (estilo compatível com o professor)
    dataset_dict = {
        "metadata": {
            "descricao": "Dataset sintético de empresas classificadas pelo Protocolo Quality",
            "autores": ["Rodrigo Silva 240000762", "Guilherme Caçador 240000675"],
            "data_geracao": timestamp,
            "random_seed": RANDOM_SEED,
            "total_amostras": len(df),
            "classes": CLASS_NAMES,
            "features": list(df.columns[:-1]),  # todas excepto quality_class
        },
        "amostras_por_classe": N_SAMPLES_PER_CLASS,
        "dados": df.to_dict(orient="records"),
    }
    with open(path_json, "w", encoding="utf-8") as f:
        json.dump(dataset_dict, f, ensure_ascii=False, indent=2)
    print(f"Dataset JSON guardado em: {path_json}")

    return df, path_csv, path_json


# =============================================================================
# PONTO DE ENTRADA
# =============================================================================

if __name__ == "__main__":
    df, path_csv, path_json = gerar_dataset_completo()

    # Mostrar as primeiras amostras de cada classe para verificação visual
    print("\n--- AMOSTRA: 2 empresas de cada classe ---")
    for codigo, nome in enumerate(CLASS_NAMES):
        amostra = df[df["quality_class"] == codigo].head(2)
        print(f"\n[{codigo}] {nome}")
        print(amostra[["pe_ratio", "roe", "beta", "debt_ebitda",
                        "moat_score", "fco_negative_yrs"]].to_string(index=False))

    print(f"\n{__name__} END.")