# extrair_financeiros.py
# =============================================================================
# IIA — Trabalho Prático
# Módulo: Extracção Automática de Dados Financeiros
# Autores: Rodrigo Silva (240000762), Guilherme Caçador (240000675)
#
# COMO USAR:
#   py extrair_financeiros.py ficheiro1.pdf ficheiro2.pdf imagem.png ...
#   py extrair_financeiros.py                    (modo interactivo — pede os ficheiros)
#
# O QUE FAZ:
#   1. Lê todos os PDFs e imagens fornecidos (de uma mesma empresa)
#   2. Identifica automaticamente o ticker e o nome da empresa
#   3. Extrai as 12 métricas financeiras necessárias para o modelo
#   4. Guarda em exemplos/<TICKER>.json
#   5. Se já existir um JSON desse ticker, pergunta se quer actualizar
#      (útil para análise anual com dados novos)
#
# FORMATOS SUPORTADOS:
#   PDFs  — texto extraído directamente (sem OCR — mais fiável)
#   PNG / JPG / WEBP — OCR com Tesseract (requer instalação externa)
#
# CONCEITOS DE IIA APLICADOS:
#   - Processamento de linguagem natural (extracção de entidades por regex)
#   - Visão computacional (OCR para imagens)
#   - Pré-processamento de dados (limpeza e normalização de valores)
# =============================================================================

import os
import sys
import re
import json
import glob
from datetime import datetime
from pathlib import Path


# =============================================================================
# CONFIGURAÇÃO
# =============================================================================

PASTA_EXEMPLOS = "exemplos"   # onde os JSONs são guardados por ticker
FONTE_DADOS    = "stockanalysis.com"


# =============================================================================
# EXTRACÇÃO DE TEXTO
# =============================================================================

def extrair_texto_pdf(caminho):
    """
    Extrai texto de um PDF usando pdfplumber (sem OCR).
    PDFs digitais têm o texto embutido — é muito mais fiável que OCR.

    Instalar: pip install pdfplumber
    """
    try:
        import pdfplumber
        texto = ""
        with pdfplumber.open(caminho) as pdf:
            for pagina in pdf.pages:
                t = pagina.extract_text()
                if t:
                    texto += t + "\n"
        return texto
    except ImportError:
        # Fallback: tentar pypdf
        try:
            from pypdf import PdfReader
            reader = PdfReader(caminho)
            return "\n".join(
                p.extract_text() or "" for p in reader.pages
            )
        except ImportError:
            print("  [AVISO] Instala pdfplumber: pip install pdfplumber")
            return ""


def extrair_texto_imagem(caminho):
    """
    Extrai texto de uma imagem usando OCR (Tesseract).
    Menos fiável que PDF — usar só quando não há PDF disponível.

    Requer: pip install pytesseract pillow
    E: instalar Tesseract em https://github.com/tesseract-ocr/tesseract
    """
    try:
        import pytesseract
        from PIL import Image, ImageEnhance

        img = Image.open(caminho).convert("L")          # escala de cinzentos
        img = ImageEnhance.Contrast(img).enhance(2.0)   # aumentar contraste
        return pytesseract.image_to_string(img, config="--psm 6")
    except ImportError:
        print("  [AVISO] OCR não disponível. Instala: pip install pytesseract pillow")
        return ""
    except Exception as e:
        print(f"  [AVISO] Erro ao ler imagem {caminho}: {e}")
        return ""


def ler_ficheiros(caminhos):
    """
    Lê uma lista de ficheiros (PDFs e/ou imagens) e devolve
    o texto concatenado de todos eles.
    """
    texto_total = ""
    extensoes_imagem = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

    for caminho in caminhos:
        if not os.path.isfile(caminho):
            print(f"  [ERRO] Ficheiro não encontrado: {caminho}")
            continue

        ext = Path(caminho).suffix.lower()
        nome = os.path.basename(caminho)

        if ext == ".pdf":
            print(f"  [PDF] A ler: {nome}...")
            texto = extrair_texto_pdf(caminho)
        elif ext in extensoes_imagem:
            print(f"  [IMG] A ler (OCR): {nome}...")
            texto = extrair_texto_imagem(caminho)
        else:
            print(f"  [AVISO] Formato não suportado: {ext} — a ignorar {nome}")
            continue

        if texto.strip():
            texto_total += f"\n\n### {nome} ###\n" + texto
            print(f"         {len(texto)} caracteres extraídos")
        else:
            print(f"         [AVISO] Sem texto extraído")

    return texto_total


# =============================================================================
# IDENTIFICAÇÃO DO TICKER E EMPRESA
# =============================================================================

def identificar_empresa(texto):
    """
    Tenta identificar o ticker e o nome da empresa no texto extraído.

    Procura padrões como:
      - "Novo Nordisk A/S (NVO)"
      - "NYSE: NVO"
      - "CPH:PNDORA"
      - "Ticker Symbol: NVO"
    """
    nome   = None
    ticker = None

    # Padrão 1: "Nome da Empresa (TICKER)" — mais comum no stockanalysis.com
    m = re.search(
        r"([A-Z][A-Za-z\s&/,.']+(?:A/S|Inc|Corp|Ltd|PLC|SA|AG|SE)?)"
        r"\s*\((?:[A-Z]+:)?([A-Z]{1,6})\)",
        texto
    )
    if m:
        nome   = m.group(1).strip()
        ticker = m.group(2).strip()

    # Padrão 2: "NYSE: TICKER" ou "CPH:TICKER"
    if not ticker:
        m = re.search(r"(?:NYSE|NASDAQ|CPH|XETR|LSE)\s*[:\-]\s*([A-Z]{1,6})", texto)
        if m:
            ticker = m.group(1).strip()

    # Padrão 3: "Ticker Symbol\n  NVO"
    if not ticker:
        m = re.search(r"Ticker Symbol\s+([A-Z]{1,6})", texto)
        if m:
            ticker = m.group(1).strip()

    # Padrão 4: "Stock Exchange ... NYSE" + próximo ticker
    if not ticker:
        m = re.search(r"Ticker\s*[:\-]?\s*([A-Z]{2,6})", texto)
        if m:
            ticker = m.group(1)

    return nome, ticker


# =============================================================================
# EXTRACÇÃO DE MÉTRICAS FINANCEIRAS
# =============================================================================

def limpar_numero(texto_num):
    """
    Converte uma string como '14.06', '60.70%', '1,234.5' num float.
    Devolve None se não for possível converter.
    """
    if not texto_num:
        return None
    limpo = texto_num.replace(",", "").replace("%", "").strip()
    try:
        return float(limpo)
    except ValueError:
        return None


def procurar_valor(texto, padroes):
    """
    Tenta vários padrões regex e devolve o primeiro valor numérico encontrado.
    """
    for padrao in padroes:
        m = re.search(padrao, texto, re.IGNORECASE | re.MULTILINE)
        if m:
            val = limpar_numero(m.group(1))
            if val is not None:
                return val
    return None


def extrair_metricas(texto):
    """
    Extrai as 12 métricas do modelo a partir do texto financeiro.

    Cada métrica tem vários padrões alternativos para lidar com
    variações de formatação entre PDFs e resultados de OCR.

    Retorna dicionário com valores e dicionário de confiança por campo.
    """
    metricas   = {}
    confianca  = {}

    def extrair(chave, padroes, default=0.0, transformar=None):
        val = procurar_valor(texto, padroes)
        if val is not None and transformar:
            val = transformar(val)
        metricas[chave]  = val if val is not None else default
        confianca[chave] = "auto" if val is not None else "manual"

    # --- PE Ratio ---
    extrair("pe_ratio", [
        r"PE Ratio\s+[\d.]+\s+([\d.]+)",        # coluna FY mais recente
        r"PE Ratio\s+([\d.]+)",
        r"P/E Ratio[^\d]*([\d.]+)",
    ])

    # --- ROE ---
    extrair("roe", [
        r"Return on Equity \(ROE\)\s+[\d.]+%\s+([\d.]+)%",
        r"Return on Equity \(ROE\)\s+([\d.]+)%",
        r"ROE\s+([\d.]+)%",
    ])

    # --- ROIC ---
    extrair("roic", [
        r"Return on Invested Capital \(ROIC\)\s+[\d.]+%\s+([\d.]+)%",
        r"Return on Invested Capital \(ROIC\)\s+([\d.]+)%",
        r"ROIC\s+([\d.]+)%",
    ])

    # --- Margem Líquida ---
    extrair("net_margin", [
        r"Profit Margin\s+[\d.]+%\s+([\d.]+)%",
        r"Profit Margin\s+([\d.]+)%",
        r"Net Margin\s+([\d.]+)%",
    ])

    # --- Debt/EBITDA ---
    extrair("debt_ebitda", [
        r"Debt\s*/\s*EBITDA Ratio\s+[\d.]+\s+([\d.]+)",
        r"Debt\s*/\s*EBITDA Ratio\s+([\d.]+)",
        r"Net Debt\s*/\s*EBITDA Ratio\s+([\d.]+)",
    ])

    # --- Beta ---
    extrair("beta", [
        r"Beta\s+([\d.]+)",
        r"Beta\s*[:\-]\s*([\d.]+)",
    ])

    # --- Revenue Growth ---
    extrair("revenue_growth", [
        r"Revenue Growth \(YoY\)\s+[\d.]+%\s+([\d.]+)%",
        r"Revenue Growth \(YoY\)\s+([\d.]+)%",
        r"Revenue Growth[^\d]*([\d.]+)%",
    ])

    # --- FCF Positivo ---
    # Procurar o valor de FCF e ver se é positivo
    fcf_val = procurar_valor(texto, [
        r"Free Cash Flow\s+([\d,]+)\s+([\d,]+)",
        r"Free Cash Flow\s+([\d,]+)",
    ])
    metricas["fcf_positive"] = 1 if (fcf_val and fcf_val > 0) else 0
    confianca["fcf_positive"] = "auto" if fcf_val is not None else "manual"

    # --- FCO Negativo (anos consecutivos) ---
    # Procurar linha de Operating Cash Flow e contar negativos
    ocf_linha = re.search(
        r"Operating Cash Flow\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)",
        texto
    )
    if ocf_linha:
        anos_negativos = sum(
            1 for g in ocf_linha.groups()
            if limpar_numero(g) is not None and limpar_numero(g) < 0
        )
        metricas["fco_negative_yrs"] = anos_negativos
        confianca["fco_negative_yrs"] = "auto"
    else:
        metricas["fco_negative_yrs"] = 0
        confianca["fco_negative_yrs"] = "manual"

    # --- Diluição de Acções ---
    dilution = procurar_valor(texto, [
        r"Shares Change \(YoY\)\s+[-\d.]+%\s+([-\d.]+)%",
        r"Shares Change \(YoY\)\s+([-\d.]+)%",
        r"Buyback Yield / Dilution\s+[-\d.]+%\s+([-\d.]+)%",
    ])
    # Negativo = recompras = bom → tratar como 0 de diluição
    metricas["shares_dilution"] = max(0.0, dilution) if dilution is not None else 0.0
    confianca["shares_dilution"] = "auto" if dilution is not None else "manual"

    # --- Goodwill Ratio ---
    goodwill = procurar_valor(texto, [
        r"Goodwill\s+([\d,]+)\s+([\d,]+)",
        r"Goodwill\s+([\d,]+)",
    ])
    total_assets = procurar_valor(texto, [
        r"Total Assets\s+([\d,]+)\s+([\d,]+)",
        r"Total Assets\s+([\d,]+)",
    ])
    if goodwill and total_assets and total_assets > 0:
        metricas["goodwill_ratio"] = round((goodwill / total_assets) * 100, 2)
        confianca["goodwill_ratio"] = "auto"
    else:
        metricas["goodwill_ratio"] = 0.0
        confianca["goodwill_ratio"] = "manual"

    # --- Moat Score — não existe em dados financeiros, sempre manual ---
    metricas["moat_score"] = 0
    confianca["moat_score"] = "manual"

    return metricas, confianca


# =============================================================================
# GESTÃO DO JSON POR TICKER (criação e actualização)
# =============================================================================

def caminho_json(ticker):
    """Devolve o caminho do ficheiro JSON para um dado ticker."""
    os.makedirs(PASTA_EXEMPLOS, exist_ok=True)
    return os.path.join(PASTA_EXEMPLOS, f"{ticker.upper()}.json")


def carregar_json_existente(ticker):
    """
    Carrega o JSON existente para um ticker, se existir.
    Devolve None se não existir.
    """
    caminho = caminho_json(ticker)
    if os.path.isfile(caminho):
        with open(caminho, encoding="utf-8") as f:
            return json.load(f)
    return None


def guardar_json(ticker, nome, metricas, confianca, caminhos_fonte):
    """
    Guarda ou actualiza o JSON de um ticker.

    Se já existir um JSON para este ticker:
      - Guarda os dados antigos em 'historico' (lista de versões anteriores)
      - Actualiza com os novos valores
      - Preserva o moat_score se foi preenchido manualmente antes

    Isto permite comparar a evolução da empresa ao longo dos anos.
    """
    caminho = caminho_json(ticker)
    existente = carregar_json_existente(ticker)

    historico = []
    moat_anterior = 0  # preservar moat se já estava preenchido

    if existente:
        # Guardar versão anterior no histórico
        versao_anterior = {
            "data_extracao": existente.get("data_extracao", "desconhecida"),
            "metricas":      existente.get("metricas", {}),
        }
        historico = existente.get("historico", [])
        historico.append(versao_anterior)

        # Preservar moat_score se foi preenchido manualmente
        moat_anterior = existente.get("metricas", {}).get("moat_score", 0)
        if moat_anterior > 0 and metricas.get("moat_score", 0) == 0:
            metricas["moat_score"] = moat_anterior
            confianca["moat_score"] = "preservado"
            print(f"  [OK] Moat score preservado da versão anterior: {moat_anterior}")

    dados = {
        "ticker":         ticker.upper(),
        "nome":           nome or f"Empresa {ticker.upper()}",
        "data_extracao":  datetime.now().strftime("%Y-%m-%d"),
        "fonte":          FONTE_DADOS,
        "ficheiros_fonte": [os.path.basename(c) for c in caminhos_fonte],
        "_confianca":     confianca,
        "_nota": (
            "Campos com confianca='manual' devem ser verificados e preenchidos manualmente. "
            "moat_score: 0=Nenhum, 1=Narrow Moat, 2=Wide Moat."
        ),
        "metricas":       metricas,
        "historico":      historico,
    }

    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2)

    return caminho


# =============================================================================
# APRESENTAÇÃO DOS RESULTADOS DA EXTRACÇÃO
# =============================================================================

def apresentar_extracao(ticker, nome, metricas, confianca):
    """Mostra um resumo da extracção com indicação de confiança por campo."""
    print()
    print("=" * 60)
    print(f"  EMPRESA : {nome or '—'}")
    print(f"  TICKER  : {ticker or '—'}")
    print("=" * 60)
    print(f"  {'Campo':25s} {'Valor':>10}  {'Modo'}")
    print("  " + "-" * 48)

    campos_manuais = []
    for chave, valor in metricas.items():
        modo = confianca.get(chave, "manual")
        icone = {"auto": "[OK]", "manual": "[!] ", "preservado": "[~] "}.get(modo, "[?] ")
        print(f"  {icone} {chave:25s} {str(valor):>10}  {modo}")
        if modo == "manual":
            campos_manuais.append(chave)

    if campos_manuais:
        print()
        print(f"  [!] {len(campos_manuais)} campo(s) requerem verificação manual:")
        for c in campos_manuais:
            print(f"      - {c}")
    print()


def pedir_moat_interactivo():
    """
    Pede ao utilizador o moat score interactivamente.
    O moat não consta nos dados financeiros — é uma avaliação qualitativa.
    """
    print("  MOAT SCORE (vantagem competitiva):")
    print("    [0] Nenhum  — empresa sem fosso competitivo claro")
    print("    [1] Narrow  — vantagem competitiva limitada ou em risco")
    print("    [2] Wide    — fosso amplo e duradouro (marca, patentes, rede, escala)")
    while True:
        entrada = input("  Escolhe [0/1/2]: ").strip()
        if entrada in ("0", "1", "2"):
            return int(entrada)
        print("  [ERRO] Escolhe 0, 1 ou 2.")


# =============================================================================
# PIPELINE PRINCIPAL
# =============================================================================

def processar(caminhos_ficheiros, interactivo=True):
    """
    Pipeline completo:
      1. Ler todos os ficheiros (PDF + imagens)
      2. Identificar ticker e empresa
      3. Extrair métricas
      4. Gerir JSON (criar ou actualizar)
      5. Perguntar moat score
    """
    print()
    print("=" * 60)
    print("  EXTRACTOR FINANCEIRO — Quality Investor")
    print("=" * 60)
    print(f"\n  A processar {len(caminhos_ficheiros)} ficheiro(s)...")

    # Passo 1: ler texto de todos os ficheiros
    texto = ler_ficheiros(caminhos_ficheiros)
    if not texto.strip():
        print("\n  [ERRO] Não foi possível extrair texto dos ficheiros.")
        return None

    # Passo 2: identificar empresa
    print("\n  A identificar empresa...")
    nome, ticker = identificar_empresa(texto)

    if not ticker:
        print("  [AVISO] Ticker não identificado automaticamente.")
        if interactivo:
            ticker = input("  Introduz o ticker manualmente (ex: NVO): ").strip().upper()
        if not ticker:
            ticker = "DESCONHECIDO"

    if not nome and interactivo:
        nome = input(f"  Nome da empresa (Enter para usar ticker '{ticker}'): ").strip()
    if not nome:
        nome = ticker

    print(f"  Empresa identificada: {nome} ({ticker})")

    # Passo 3: extrair métricas
    print("\n  A extrair métricas financeiras...")
    metricas, confianca = extrair_metricas(texto)

    # Passo 4: verificar se já existe JSON para este ticker
    existente = carregar_json_existente(ticker)
    if existente:
        data_anterior = existente.get("data_extracao", "?")
        print(f"\n  [!] Já existe um JSON para {ticker} (data: {data_anterior})")
        if interactivo:
            resposta = input("  Actualizar com os novos dados? [s/n]: ").strip().lower()
            if resposta != "s":
                print("  Operação cancelada. JSON existente preservado.")
                return caminho_json(ticker)
        print(f"  A actualizar {ticker}.json com novos dados...")

    # Passo 5: moat score (sempre manual)
    if interactivo:
        print()
        metricas["moat_score"] = pedir_moat_interactivo()
        confianca["moat_score"] = "manual"

    # Apresentar resumo
    apresentar_extracao(ticker, nome, metricas, confianca)

    # Guardar JSON
    caminho = guardar_json(ticker, nome, metricas, confianca, caminhos_ficheiros)
    print(f"  JSON guardado: {caminho}")
    print()
    print("  Para analisar no sistema:")
    print(f"  py quality_investor_app.py  →  opcao [2]  →  {caminho}")
    print()

    return caminho


# =============================================================================
# MODO INTERACTIVO (sem argumentos)
# =============================================================================

def modo_interactivo():
    """
    Modo de uso sem argumentos na linha de comandos.
    Pede os ficheiros ao utilizador um a um.
    """
    print()
    print("=" * 60)
    print("  EXTRACTOR FINANCEIRO — Modo Interactivo")
    print("=" * 60)
    print()
    print("  Introduz os caminhos dos ficheiros (PDF ou imagem).")
    print("  Podes misturar PDFs de Income Statement, Balance Sheet,")
    print("  Cash Flow e Ratios da mesma empresa.")
    print("  Deixa uma linha em branco para terminar a lista.")
    print()

    caminhos = []
    while True:
        entrada = input(f"  Ficheiro {len(caminhos)+1} (Enter para terminar): ").strip()
        if not entrada:
            break
        if os.path.isfile(entrada):
            caminhos.append(entrada)
            print(f"  [OK] Adicionado: {os.path.basename(entrada)}")
        else:
            print(f"  [ERRO] Ficheiro não encontrado: {entrada}")

    if not caminhos:
        print("\n  Nenhum ficheiro introduzido. A sair.")
        return

    processar(caminhos, interactivo=True)


# =============================================================================
# LISTAR JSONs EXISTENTES (para a app)
# =============================================================================

def listar_tickers_disponiveis():
    """
    Lista todos os tickers com JSON guardado na pasta exemplos/.
    Chamado pela quality_investor_app.py para a opção [2].
    """
    ficheiros = glob.glob(os.path.join(PASTA_EXEMPLOS, "*.json"))
    resultado = []
    for f in sorted(ficheiros):
        try:
            with open(f, encoding="utf-8") as fh:
                dados = json.load(fh)
            ticker = dados.get("ticker", Path(f).stem)
            nome   = dados.get("nome", ticker)
            data   = dados.get("data_extracao", "?")
            n_vers = len(dados.get("historico", []))
            resultado.append({
                "caminho": f,
                "ticker":  ticker,
                "nome":    nome,
                "data":    data,
                "versoes": n_vers,
            })
        except Exception:
            pass
    return resultado


# =============================================================================
# PONTO DE ENTRADA
# =============================================================================

if __name__ == "__main__":
    # Instalar pdfplumber automaticamente se não estiver disponível
    try:
        import pdfplumber
    except ImportError:
        print("  A instalar pdfplumber...")
        os.system(f"{sys.executable} -m pip install pdfplumber -q")

    if len(sys.argv) > 1:
        # Argumentos passados na linha de comandos
        # Uso: py extrair_financeiros.py ficheiro1.pdf ficheiro2.pdf
        caminhos = sys.argv[1:]
        processar(caminhos, interactivo=True)
    else:
        # Sem argumentos — modo interactivo
        modo_interactivo()
