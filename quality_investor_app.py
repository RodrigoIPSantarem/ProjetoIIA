# quality_investor_app.py
# =============================================================================
# IIA — Trabalho Prático
# Sistema de Apoio à Decisão de Investimento (Protocolo Quality)
# Autores: Rodrigo Silva (240000762), Guilherme Caçador (240000675)
#
# FICHEIRO: Interface Interactiva
#
# COMO CORRER:
#   python quality_investor_app.py
#
# DEPENDÊNCIAS:
#   Corre primeiro generate_dataset.py para criar o dataset.
#   Este ficheiro treina o modelo automaticamente ao arrancar.
#
# O QUE FAZ:
#   Apresenta um menu com 4 opções:
#     [1] Analisar empresa (introduzir métricas manualmente)
#     [2] Analisar empresa a partir de ficheiro JSON
#     [3] Ver estatísticas do modelo
#     [4] Sair
#
#   Na opção 1, o utilizador introduz cada métrica uma a uma.
#   O sistema valida o input, aplica kill switches, corre o modelo
#   e apresenta a decisão final de forma clara e formatada.
# =============================================================================

import sys
import os
import numpy as np

# Importar tudo do classificador — evita duplicação de código
from quality_investor_classifier import (
    carregar_dataset_mais_recente,
    preparar_dados,
    treinar_modelo,
    avaliar_modelo,
    aplicar_kill_switches,
    gerar_decisao_final,
    CLASS_NAMES,
    FEATURE_NAMES,
)

from sklearn import model_selection


# =============================================================================
# CONFIGURAÇÃO DA INTERFACE — definição de cada campo de input
# =============================================================================

# Cada entrada define:
#   chave       → nome interno (deve coincidir com FEATURE_NAMES)
#   label       → texto apresentado ao utilizador
#   minimo      → valor mínimo aceite
#   maximo      → valor máximo aceite
#   tipo        → "float" ou "int"
#   ajuda       → explicação curta da métrica
CAMPOS_INPUT = [
    {
        "chave":  "pe_ratio",
        "label":  "P/L (Price-to-Earnings)",
        "minimo": 0.0, "maximo": 200.0, "tipo": "float",
        "ajuda":  "Rácio preço/lucro. Ex: 25.0  |  Tech: 15-30, Banca: 8-12, Utilities: 12-18",
    },
    {
        "chave":  "roe",
        "label":  "ROE — Return on Equity (%)",
        "minimo": -100.0, "maximo": 200.0, "tipo": "float",
        "ajuda":  "Rentabilidade do capital proprio. Ex: 18.5  |  Bom: >15%, Fraco: <8%",
    },
    {
        "chave":  "roic",
        "label":  "ROIC — Return on Invested Capital (%)",
        "minimo": -100.0, "maximo": 200.0, "tipo": "float",
        "ajuda":  "Rentabilidade do capital total. Ex: 14.0  |  Bom: >15%, Fraco: <8%",
    },
    {
        "chave":  "net_margin",
        "label":  "Margem Liquida (%)",
        "minimo": -100.0, "maximo": 100.0, "tipo": "float",
        "ajuda":  "Lucro por cada euro de receita. Ex: 22.0  |  Excelente: >20%, Fraca: <5%",
    },
    {
        "chave":  "debt_ebitda",
        "label":  "Divida / EBITDA (racio)",
        "minimo": 0.0, "maximo": 20.0, "tipo": "float",
        "ajuda":  "Nivel de endividamento. Ex: 1.5  |  Kill Switch: >4.0x  |  Utilities toleram 4x",
    },
    {
        "chave":  "beta",
        "label":  "Beta (volatilidade relativa ao mercado)",
        "minimo": 0.0, "maximo": 5.0, "tipo": "float",
        "ajuda":  "1.0 = igual ao mercado. Ex: 0.85  |  Kill Switch: >1.5  |  Alta convicao: <1.0",
    },
    {
        "chave":  "revenue_growth",
        "label":  "Crescimento de Receita anual (%)",
        "minimo": -50.0, "maximo": 200.0, "tipo": "float",
        "ajuda":  "Crescimento da facturacao no ultimo ano. Ex: 12.0  |  Negativo = empresa em declinio",
    },
    {
        "chave":  "fcf_positive",
        "label":  "Free Cash Flow positivo? (1=Sim, 0=Nao)",
        "minimo": 0, "maximo": 1, "tipo": "int",
        "ajuda":  "FCF = Caixa Operacional - CapEx. Obrigatorio positivo para tech sem lucro GAAP",
    },
    {
        "chave":  "fco_negative_yrs",
        "label":  "Anos consecutivos com FCO negativo",
        "minimo": 0, "maximo": 20, "tipo": "int",
        "ajuda":  "Fluxo de Caixa Operacional negativo. Kill Switch se >= 2 anos (sem excepcoes, v3.6)",
    },
    {
        "chave":  "shares_dilution",
        "label":  "Diluicao de accoes em 3 anos (%)",
        "minimo": -50.0, "maximo": 100.0, "tipo": "float",
        "ajuda":  "Aumento do numero de accoes em circulacao. Kill Switch: >10%  |  Negativo = recompras",
    },
    {
        "chave":  "moat_score",
        "label":  "Moat Score (0=Nenhum, 1=Narrow, 2=Wide)",
        "minimo": 0, "maximo": 2, "tipo": "int",
        "ajuda":  "Vantagem competitiva: Switching Costs, Network Effects, Intangibles, Cost Adv., Scale",
    },
    {
        "chave":  "goodwill_ratio",
        "label":  "Goodwill / Activos Totais (%)",
        "minimo": 0.0, "maximo": 100.0, "tipo": "float",
        "ajuda":  "Peso do goodwill no balanco. Kill Switch: >50%  |  Risco de impairment charge",
    },
]


# =============================================================================
# UTILITÁRIOS DE APRESENTAÇÃO
# =============================================================================

LARGURA = 60  # largura das linhas de separador


def linha(char="="):
    """Imprime uma linha de separação."""
    print(char * LARGURA)


def titulo(texto):
    """Imprime um cabeçalho centrado entre separadores."""
    linha()
    print(texto.center(LARGURA))
    linha()


def limpar_ecra():
    """Limpa o ecrã (funciona em Windows e Unix)."""
    os.system("cls" if os.name == "nt" else "clear")


def cor_classe(classe_nome):
    """
    Devolve um símbolo visual associado a cada classe.
    Não usa cores ANSI para garantir compatibilidade universal.
    """
    simbolos = {
        "REJEITADA": "[X]",
        "FRACA":     "[-]",
        "RAZOAVEL":  "[~]",
        "MUITO_BOA": "[+]",
        "EXCELENTE": "[*]",
    }
    return simbolos.get(classe_nome, "[ ]")


def barra_probabilidade(prob, largura=25):
    """Gera uma barra de texto representando uma probabilidade (0.0 a 1.0)."""
    preenchido = int(prob * largura)
    vazio      = largura - preenchido
    return "[" + "#" * preenchido + "." * vazio + "]"


# =============================================================================
# INPUT VALIDADO
# =============================================================================

def pedir_valor(campo):
    """
    Pede ao utilizador o valor de um campo, com validação de tipo e intervalo.
    Aceita 'q' para cancelar a análise a qualquer momento.
    Repete o pedido até receber um valor válido.

    Parâmetros:
        campo: dicionário com chave, label, minimo, maximo, tipo, ajuda

    Retorna:
        o valor validado (float ou int), ou None se o utilizador cancelar
    """
    while True:
        print(f"\n  {campo['label']}")
        print(f"  Ajuda : {campo['ajuda']}")
        print(f"  Limite: [{campo['minimo']} a {campo['maximo']}]", end="  ")

        entrada = input("Valor (ou 'q' para cancelar): ").strip()

        # Permitir cancelar em qualquer momento
        if entrada.lower() == "q":
            return None

        # Validar se é um número do tipo correcto
        try:
            if campo["tipo"] == "int":
                valor = int(entrada)
            else:
                valor = float(entrada.replace(",", "."))  # aceitar vírgula como decimal
        except ValueError:
            print(f"  [ERRO] Introduz um numero {campo['tipo']}. Tenta novamente.")
            continue

        # Validar se está dentro do intervalo permitido
        if not (campo["minimo"] <= valor <= campo["maximo"]):
            print(f"  [ERRO] Valor fora do intervalo [{campo['minimo']}, {campo['maximo']}].")
            continue

        return valor


def pedir_nome_empresa():
    """Pede o nome da empresa com validação básica (não pode ficar vazio)."""
    while True:
        nome = input("\n  Nome da empresa (ou 'q' para cancelar): ").strip()
        if nome.lower() == "q":
            return None
        if nome:
            return nome
        print("  [ERRO] O nome nao pode ser vazio.")


# =============================================================================
# APRESENTAÇÃO DE RESULTADOS
# =============================================================================

def apresentar_resultado(nome, metricas, resultado_ks, modelo, scaler):
    """
    Corre o pipeline completo (kill switches + ML + decisão) e imprime
    o resultado de forma clara e estruturada.
    """
    rejeitada, razoes = resultado_ks

    linha()
    print(f"  RESULTADO: {nome}")
    linha()

    # --- Secção 1: Kill Switches ---
    print("\n  CAMADA 1 — Kill Switches")
    linha("-")
    if rejeitada:
        print("  Estado : REPROVADA")
        for r in razoes:
            print(f"  [KS] {r}")
        print()
        linha()
        print("  ACCAO FINAL: NAO INVESTIR")
        print("  (rejeitada antes de chegar ao modelo ML)")
        linha()
        return

    print("  Estado : PASSOU (todos os filtros OK)")

    # --- Secção 2: Modelo ML ---
    print("\n  CAMADA 2 — Modelo de ML (MLP)")
    linha("-")

    # Construir vector de features e normalizar
    x = np.array([[metricas.get(f, 0) for f in FEATURE_NAMES]])
    x_norm = scaler.transform(x)

    classe_prevista = modelo.predict(x_norm)[0]
    probs           = modelo.predict_proba(x_norm)[0]

    nome_classe = CLASS_NAMES[classe_prevista]
    print(f"  Classificacao: {cor_classe(nome_classe)} {nome_classe}")
    print()
    print("  Distribuicao de probabilidades:")
    for i, (nc, p) in enumerate(zip(CLASS_NAMES, probs)):
        marcador = " <-- prevista" if i == classe_prevista else ""
        print(f"    {nc:12s} {barra_probabilidade(p)} {p:5.1%}{marcador}")

    # --- Secção 3: Decisão Final ---
    print("\n  CAMADA 3 — Decisao Final")
    linha("-")
    decisao = gerar_decisao_final(classe_prevista, metricas)

    print(f"  Accao           : {decisao['accao']}")
    print(f"  Limite posicao  : {decisao['limite_posicao']} do portfolio")
    print(f"  Justificacao    : {decisao['justificacao']}")

    # Nota adicional sobre margem de segurança (protocolo Secção 9)
    if decisao["accao"] == "COMPRAR":
        print()
        print("  LEMBRETE DO PROTOCOLO:")
        print("  Comprar apenas se Preco <= 75% do Preco Justo (margem 25%).")
        print("  Se nao houver oportunidade de preco, o capital vai para ETF Core.")

    linha()


# =============================================================================
# OPÇÕES DO MENU
# =============================================================================

def opcao_analisar_manual(modelo, scaler):
    """
    Opção 1 do menu: análise de uma empresa com input manual.
    O utilizador introduz cada métrica uma a uma, com explicação e validação.
    """
    limpar_ecra()
    titulo("  ANALISE MANUAL DE EMPRESA  ")

    print("\n  Introduz as metricas financeiras da empresa.")
    print("  Em qualquer campo, escreve 'q' para cancelar.\n")

    # Pedir o nome
    nome = pedir_nome_empresa()
    if nome is None:
        print("\n  Analise cancelada.")
        input("\n  Prima Enter para continuar...")
        return

    # Pedir cada métrica
    metricas = {}
    for campo in CAMPOS_INPUT:
        valor = pedir_valor(campo)
        if valor is None:
            print("\n  Analise cancelada.")
            input("\n  Prima Enter para continuar...")
            return
        metricas[campo["chave"]] = valor

    # Mostrar resumo das métricas introduzidas
    print("\n")
    linha("-")
    print("  RESUMO DAS METRICAS INTRODUZIDAS:")
    linha("-")
    for campo in CAMPOS_INPUT:
        chave = campo["chave"]
        print(f"  {campo['label']:40s}: {metricas[chave]}")

    input("\n  Prima Enter para analisar...")

    # Correr o pipeline
    resultado_ks = aplicar_kill_switches(metricas)
    apresentar_resultado(nome, metricas, resultado_ks, modelo, scaler)

    input("\n  Prima Enter para voltar ao menu...")


def listar_jsons_disponiveis():
    """
    Procura ficheiros JSON de empresas na pasta actual e em exemplos/.
    Devolve lista de dicionários com caminho, nome, ticker, data e versões.
    """
    import glob as _glob, json as _json
    candidatos = (
        _glob.glob("*.json") +
        _glob.glob("exemplos/*.json") +
        _glob.glob("exemplo_*.json")
    )
    candidatos = [f for f in sorted(set(candidatos))
                  if not os.path.basename(f).startswith("quality_dataset")]
    resultado = []
    for caminho in candidatos:
        try:
            with open(caminho, encoding="utf-8") as fh:
                dados = _json.load(fh)
            resultado.append({
                "caminho": caminho,
                "ticker":  dados.get("ticker", ""),
                "nome":    dados.get("nome", os.path.basename(caminho)),
                "data":    dados.get("data_extracao", ""),
                "versoes": len(dados.get("historico", [])),
            })
        except Exception:
            resultado.append({"caminho": caminho, "ticker": "",
                              "nome": os.path.basename(caminho), "data": "", "versoes": 0})
    return resultado


def opcao_analisar_json(modelo, scaler):
    """
    Opção 2 do menu: análise a partir de ficheiro JSON.

    Lista automaticamente os JSONs disponíveis na pasta — o utilizador
    escolhe pelo número, sem ter de escrever o caminho manualmente.

    Formato esperado do JSON:
    {
      "nome": "Microsoft Corp",
      "metricas": { "pe_ratio": 28.5, "roe": 38.0, ... }
    }
    """
    import json as _json

    while True:
        limpar_ecra()
        titulo("  ANALISE A PARTIR DE JSON  ")

        # Listar ficheiros disponíveis
        ficheiros = listar_jsons_disponiveis()

        if not ficheiros:
            print("\n  Nenhum ficheiro JSON encontrado na pasta actual.")
            print("  Corre primeiro: py gerar_enunciado_e_exemplos.py")
            input("\n  Prima Enter para voltar ao menu...")
            return

        print("\n  Empresas disponiveis:\n")
        for i, item in enumerate(ficheiros, start=1):
            tk   = f"[{item['ticker']}]" if item['ticker'] else "[---]"
            data = f"  {item['data']}" if item['data'] else ""
            vers = f" | {item['versoes']+1} versoes" if item['versoes'] > 0 else ""
            print(f"    [{i}] {tk:8s} {item['nome'][:38]:38s}{data}{vers}")

        print(f"\n    [0] Voltar ao menu")
        print(f"    [E] Extrair nova empresa de PDF/imagem")
        linha("-")

        entrada = input("  Escolhe um numero (ou E para extrair): ").strip()

        # Extrair nova empresa
        if entrada.lower() == "e":
            print("\n  Corre em separado: py extrair_financeiros.py")
            print("  Depois volta aqui e o JSON aparece automaticamente.")
            input("  Prima Enter para continuar...")
            continue

        # Voltar ao menu
        if entrada == "0" or entrada.lower() == "q":
            return

        # Validar que é um número dentro do intervalo
        try:
            escolha = int(entrada)
            if not (1 <= escolha <= len(ficheiros)):
                raise ValueError
        except ValueError:
            print(f"\n  [ERRO] Escolhe um numero entre 0 e {len(ficheiros)}.")
            input("  Prima Enter para tentar de novo...")
            continue

        caminho = ficheiros[escolha - 1]['caminho']

        # Carregar e validar o JSON
        try:
            with open(caminho, "r", encoding="utf-8") as fh:
                dados = _json.load(fh)

            nome     = dados.get("nome", "Empresa sem nome")
            metricas = dados.get("metricas", {})

            # Verificar se todas as features estão presentes
            features_em_falta = [f for f in FEATURE_NAMES if f not in metricas]
            if features_em_falta:
                print(f"\n  [AVISO] Features em falta: {features_em_falta}")
                print("  Valores em falta serao substituidos por 0.")
                input("\n  Prima Enter para continuar mesmo assim...")

        except (_json.JSONDecodeError, KeyError) as e:
            print(f"\n  [ERRO] JSON invalido: {e}")
            input("\n  Prima Enter para tentar de novo...")
            continue

        # Correr o pipeline e mostrar resultado
        resultado_ks = aplicar_kill_switches(metricas)
        apresentar_resultado(nome, metricas, resultado_ks, modelo, scaler)

        input("\n  Prima Enter para analisar outro ficheiro ou voltar ao menu...")
        # Volta ao topo do while — mostra a lista novamente


def opcao_estatisticas(modelo, X_test, y_test, accuracy):
    """
    Opção 3 do menu: mostra as estatísticas de desempenho do modelo.
    Apresenta accuracy, número de iterações de treino e a matriz de confusão
    de forma simplificada.
    """
    limpar_ecra()
    titulo("  ESTATISTICAS DO MODELO  ")

    print(f"\n  Modelo        : MLP (Multilayer Perceptron)")
    print(f"  Arquitectura  : 12 entradas -> (64, 32) ocultas -> 5 saidas")
    print(f"  Activacao     : ReLU")
    print(f"  Optimizador   : Adam")
    print(f"  Iteracoes     : {modelo.n_iter_}")
    print(f"  Accuracy      : {accuracy:.2%} no conjunto de teste")
    print(f"  Amostras teste: {len(y_test)}")

    print("\n  MATRIZ DE CONFUSAO:")
    print("  (linhas = classe real | colunas = classe prevista)\n")

    from sklearn.metrics import confusion_matrix
    y_pred = modelo.predict(X_test)
    cm     = confusion_matrix(y_test, y_pred)

    # Cabeçalho da matriz
    cabecalho = "             " + "  ".join(f"{n[:5]:>5}" for n in CLASS_NAMES)
    print(f"  {cabecalho}")
    linha("-")
    for i, linha_cm in enumerate(cm):
        label = CLASS_NAMES[i][:8]
        valores = "  ".join(f"{v:>5}" for v in linha_cm)
        print(f"  {label:10s}  {valores}")

    print("\n  INTERPRETACAO:")
    print("  Os valores na diagonal sao classificacoes correctas.")
    print("  Valores fora da diagonal sao erros do modelo.")
    print(f"  Um modelo perfeito teria apenas valores na diagonal.")

    input("\n  Prima Enter para voltar ao menu...")


# =============================================================================
# MENU PRINCIPAL
# =============================================================================

def menu_principal(modelo, scaler, X_test, y_test, accuracy):
    """
    Loop principal da aplicação. Apresenta o menu e despacha para a função
    correspondente à opção escolhida.
    """
    while True:
        limpar_ecra()
        titulo("  QUALITY INVESTOR — Apoio a Decisao  ")

        print(f"\n  Modelo treinado | Accuracy: {accuracy:.2%}")
        print()
        print("  [1] Analisar empresa (input manual)")
        print("  [2] Analisar empresa a partir de ficheiro JSON")
        print("  [3] Ver estatisticas do modelo")
        print("  [4] Sair")
        print()
        linha("-")

        opcao = input("  Escolhe uma opcao [1-4]: ").strip()

        if opcao == "1":
            opcao_analisar_manual(modelo, scaler)
        elif opcao == "2":
            opcao_analisar_json(modelo, scaler)
        elif opcao == "3":
            opcao_estatisticas(modelo, X_test, y_test, accuracy)
        elif opcao == "4":
            limpar_ecra()
            print("\n  Quality Investor encerrado.\n")
            sys.exit(0)
        else:
            print("\n  [ERRO] Opcao invalida. Escolhe entre 1 e 4.")
            input("  Prima Enter para continuar...")


# =============================================================================
# ARRANQUE DA APLICAÇÃO — treino automático ao iniciar
# =============================================================================

def arrancar():
    """
    Sequência de arranque:
      1. Carregar dataset
      2. Normalizar e dividir treino/teste
      3. Treinar o modelo MLP
      4. Avaliar o modelo
      5. Lançar o menu interactivo
    """
    limpar_ecra()
    titulo("  QUALITY INVESTOR — A ARRANCAR  ")
    print()

    # Carregar dataset
    print("  [1/4] A carregar dataset...")
    try:
        df = carregar_dataset_mais_recente(pasta="datasets")
    except FileNotFoundError as e:
        print(f"\n  [ERRO] {e}")
        print("  Corre primeiro: python generate_dataset.py")
        sys.exit(1)
    print(f"         {len(df)} amostras | {len(FEATURE_NAMES)} features | 5 classes")

    # Preparar dados
    print("  [2/4] A normalizar dados (StandardScaler)...")
    X, y, scaler = preparar_dados(df)
    X_train, X_test, y_train, y_test = model_selection.train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"         Treino: {len(X_train)} | Teste: {len(X_test)}")

    # Treinar modelo
    print("  [3/4] A treinar modelo MLP...")
    modelo = treinar_modelo(X_train, y_train)

    # Avaliar modelo
    print("  [4/4] A avaliar modelo...")
    from sklearn.metrics import accuracy_score
    y_pred   = modelo.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"         Accuracy: {accuracy:.2%}")

    print()
    linha()
    print("  Sistema pronto.".center(LARGURA))
    linha()
    input("\n  Prima Enter para entrar no menu...")

    # Lançar o menu interactivo
    menu_principal(modelo, scaler, X_test, y_test, accuracy)


# =============================================================================
# PONTO DE ENTRADA
# =============================================================================

if __name__ == "__main__":
    arrancar()
