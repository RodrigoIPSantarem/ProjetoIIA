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
    Extrai texto de um PDF.

    Tenta dois métodos por ordem:
      1. pdfplumber — extracção directa de texto (PDFs digitais, muito fiável)
      2. OCR página a página — para PDFs de imagem (ex: "Print to PDF" do browser)

    PDFs digitais têm o texto embutido como caracteres.
    PDFs de imagem são essencialmente imagens dentro de um contentor PDF —
    o pdfplumber não encontra texto neles, por isso renderizamos cada página
    como imagem e aplicamos OCR com Tesseract.
    """
    texto = ""

    # --- Método 1: extracção directa (PDF digital) ---
    try:
        import pdfplumber
        with pdfplumber.open(caminho) as pdf:
            for pagina in pdf.pages:
                t = pagina.extract_text()
                if t:
                    texto += t + "\n"
    except ImportError:
        try:
            from pypdf import PdfReader
            for p in PdfReader(caminho).pages:
                texto += (p.extract_text() or "") + "\n"
        except ImportError:
            pass
    except Exception:
        pass

    # Se extraiu texto suficiente, devolver
    if len(texto.strip()) > 50:
        return texto

    # --- Método 2: OCR (PDF de imagem) ---
    # Renderizar cada página como imagem e aplicar Tesseract
    try:
        import pytesseract
        from PIL import Image
        import io

        _configurar_tesseract()

        # Fallback: usar pdfplumber para renderizar páginas como imagem
        try:
            import pdfplumber
            from PIL import ImageEnhance
            texto_ocr = ""
            with pdfplumber.open(caminho) as pdf:
                for pagina in pdf.pages:
                    img = pagina.to_image(resolution=200).original
                    img_cinza     = img.convert("L")
                    img_contraste = ImageEnhance.Contrast(img_cinza).enhance(2.0)
                    t = pytesseract.image_to_string(img_contraste, config="--psm 6")
                    if t:
                        texto_ocr += t + "\n"
            if texto_ocr.strip():
                return texto_ocr
        except Exception:
            pass

    except ImportError:
        pass

    return texto


def _configurar_tesseract():
    """
    Tenta localizar e configurar o Tesseract automaticamente.

    No Windows, o Tesseract é instalado em locais fixos mas frequentemente
    não é adicionado ao PATH. Esta função verifica os locais mais comuns
    e configura o pytesseract directamente, sem precisar de mexer no PATH.
    """
    import shutil
    try:
        import pytesseract
    except ImportError:
        return False

    # Se já está acessível pelo PATH, não fazer nada
    if shutil.which("tesseract"):
        return True

    # Caminhos comuns de instalação no Windows
    caminhos_windows = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\Users\rodri\AppData\Local\Programs\Tesseract-OCR\tesseract.exe",
        r"C:\Tesseract-OCR\tesseract.exe",
    ]

    for caminho in caminhos_windows:
        if os.path.isfile(caminho):
            pytesseract.pytesseract.tesseract_cmd = caminho
            return True

    return False


def extrair_texto_imagem(caminho):
    """
    Extrai texto de uma imagem usando OCR (Tesseract).
    Menos fiável que PDF — usar só quando não há PDF disponível.

    Configura automaticamente o caminho do Tesseract no Windows,
    mesmo que não esteja no PATH do sistema.

    Requer: pip install pytesseract pillow
    E: instalar Tesseract em https://github.com/UB-Mannheim/tesseract/wiki
    """
    try:
        import pytesseract
        from PIL import Image, ImageEnhance

        # Configurar Tesseract automaticamente se não estiver no PATH
        tesseract_ok = _configurar_tesseract()
        if not tesseract_ok:
            print("  [AVISO] Tesseract nao encontrado.")
            print("  Instala em: https://github.com/UB-Mannheim/tesseract/wiki")
            print("  Ou adiciona ao PATH: C:\\Program Files\\Tesseract-OCR")
            return ""

        img = Image.open(caminho).convert("L")          # escala de cinzentos
        img = ImageEnhance.Contrast(img).enhance(2.0)   # aumentar contraste
        return pytesseract.image_to_string(img, config="--psm 6")
    except ImportError:
        print("  [AVISO] Instala: pip install pytesseract pillow")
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

    Trata casos problemáticos do OCR do stockanalysis.com:
      1. Lixo de navegação antes do nome: "Log Out My Account Home NVO..."
      2. Formatos variados de ticker: (NVO), NYSE:NVO, CPH:PNDORA
    """
    nome   = None
    ticker = None

    # Palavras que nunca fazem parte de um nome de empresa
    LIXO_PREFIXO = {
        "Home", "Stocks", "IPOs", "ETFs", "News", "Trending", "Articles",
        "Login", "Market", "Movers", "Technical", "Chart", "Stock",
        "Analysis", "Compare", "Watchlist", "Full", "Screener", "By",
        "Industry", "Corporate", "Actions", "Top", "Analysts", "Lists",
        "Log", "Out", "My", "Account", "Accaunt", "isa",  # lixo OCR comum
        "SA", "Q", "Company", "symbol", "Upgrade",
    }

    # Padrão 1: "Nome da Empresa (EXCHANGE:TICKER)" ou "Nome (TICKER)"
    # IMPORTANTE: não cruzar newlines no nome — usar [^\n] em vez de .
    matches = list(re.finditer(
        r"([A-Z][A-Za-z &/,.\'-]{2,50}(?:A/S|Inc\.?|Corp\.?|Ltd|PLC|SA|AG|SE|AS)?)"
        r"\s*\((?:[A-Z]{2,6}:)?([A-Z]{1,6})\)",
        texto
    ))

    for m in matches:
        candidato_nome   = m.group(1).strip()
        candidato_ticker = m.group(2).strip()

        # Rejeitar se contém newline (nome não pode ter quebra de linha)
        if "\n" in candidato_nome:
            # Pegar só a última linha — é onde costuma estar o nome real
            candidato_nome = candidato_nome.split("\n")[-1].strip()

        # Rejeitar se começa com palavra de lixo
        palavras = candidato_nome.split()
        palavras_limpas = [p for i,p in enumerate(palavras)
                           if not (i == 0 and p in LIXO_PREFIXO)]

        # Se ficou vazio ou com menos de 2 palavras após limpeza, ignorar
        candidato_nome = " ".join(palavras_limpas).strip()
        if len(candidato_nome) < 3:
            continue

        # Rejeitar se o candidato ainda tem palavras de lixo no início
        primeira = candidato_nome.split()[0] if candidato_nome else ""
        if primeira in LIXO_PREFIXO:
            continue

        if candidato_nome and candidato_ticker:
            nome   = candidato_nome
            ticker = candidato_ticker
            break

    # Padrão 2: "NYSE: NVO" / "CPH:PNDORA"
    if not ticker:
        m = re.search(r"(?:NYSE|NASDAQ|CPH|XETR|LSE|EURONEXT)\s*[:\-]\s*([A-Z]{1,6})", texto)
        if m:
            ticker = m.group(1).strip()

    # Padrão 3: "Ticker Symbol  NVO"
    if not ticker:
        m = re.search(r"Ticker Symbol\s+([A-Z]{1,6})", texto)
        if m:
            ticker = m.group(1).strip()

    # Se ainda não temos o nome mas temos o ticker, tentar encontrar o nome
    # procurando linhas que contenham o ticker e pareçam um nome de empresa
    if ticker and not nome:
        for linha in texto.split("\n"):
            linha = linha.strip()
            if ticker in linha and len(linha) > len(ticker) + 3:
                # Remover o ticker e parênteses
                candidato = re.sub(r'\s*\([^)]*\)', '', linha).strip()
                palavras = candidato.split()
                palavras_limpas = [p for p in palavras if p not in LIXO_PREFIXO]
                if palavras_limpas and len(" ".join(palavras_limpas)) > 3:
                    nome = " ".join(palavras_limpas)
                    break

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

    Os padrões suportam dois formatos:
      - PDF digital: texto contínuo bem formatado
      - OCR de imagem: espaços e newlines inconsistentes, % pode ficar separado

    O OCR do stockanalysis.com tipicamente produz:
      "Return on Equity (ROE) 109.27% 97.15% 96.23%"
    ou com quebras de linha:
      "Return on Equity (ROE)\n109.27%\n97.15%"
    """
    metricas  = {}
    confianca = {}

    # Normalizar texto: colapsar múltiplos espaços/newlines em espaço único
    # mas preservar a estrutura para os padrões funcionarem
    texto_norm = re.sub(r'[ \t]+', ' ', texto)   # múltiplos espaços → 1 espaço
    texto_norm = re.sub(r'\n+', '\n', texto_norm) # múltiplos newlines → 1

    # Padrão genérico para número com % opcional, após espaço ou newline
    NUM   = r'[\d,.]+'        # número com vírgulas/pontos
    PCT   = r'[\d,.]+%?'      # número com % opcional
    SEP   = r'[\s\n]+'        # separador (espaço ou newline)

    def extrair(chave, padroes, default=0.0, transformar=None):
        """Tenta cada padrão e guarda o primeiro valor válido encontrado."""
        for padrao in padroes:
            for t in [texto, texto_norm]:
                m = re.search(padrao, t, re.IGNORECASE | re.MULTILINE)
                if m:
                    val = limpar_numero(m.group(1))
                    if val is not None:
                        if transformar:
                            val = transformar(val)
                        metricas[chave]  = val
                        confianca[chave] = "auto"
                        return
        metricas[chave]  = default
        confianca[chave] = "manual"

    # --- PE Ratio ---
    # OCR produz: "PE Ratio 8.07 10.42 20.39" ou "PE Ratio\n8.07"
    extrair("pe_ratio", [
        r"PE Ratio\s+([\d.]+)\s+([\d.]+)",   # TTM + FY: pegar FY (segundo)
        r"PE Ratio\s+([\d.]+)",
        r"P/E\s*Ratio[^\d]*([\d.]+)",
    ])

    # --- ROE ---
    # OCR: "Return on Equity (ROE) 109.27% 97.15%" → queremos FY (segundo valor)
    extrair("roe", [
        r"Return on Equity \(ROE\)\s+([\d.]+)%\s+([\d.]+)%",  # pega segundo (FY)
        r"Return on Equity \(ROE\)\s+([\d.]+)%",
        r"Return on Equity[^\d]*([\d.]+)%?",
        r"ROE\s+([\d.]+)%?",
    ])

    # --- ROIC ---
    extrair("roic", [
        r"Return on Invested Capital \(ROIC\)\s+([\d.]+)%\s+([\d.]+)%",
        r"Return on Invested Capital \(ROIC\)\s+([\d.]+)%",
        r"Return on Invested Capital[^\d]*([\d.]+)%?",
        r"ROIC\s+([\d.]+)%?",
    ])

    # --- Margem Líquida ---
    # OCR real: "Profit Margin a 15.73%" — o "a" é lixo de ícone de gráfico
    extrair("net_margin", [
        r"Profit Margin(?:\s+[a-z]{1,5})?\s+([\d.]+)%",
        r"Profit\s+Margin\s*\n\s*([\d.]+)%",
        r"Net Margin(?:\s+[a-z]{1,5})?\s+([\d.]+)%",
    ])

    # --- Debt/EBITDA ---
    # OCR real: "Debt / EBITDA Ratio fll 1.65 1.45"
    extrair("debt_ebitda", [
        r"Debt\s*/\s*EBITDA\s+Ratio(?:\s+[a-z]{1,5})?\s+([\d.]+)",
        r"Debt\s*/\s*EBITDA\s+Ratio\s*\n\s*([\d.]+)",
        r"Net Debt\s*/\s*EBITDA(?:\s+[a-z]{1,5})?\s+([\d.]+)",
    ])

    # --- Beta ---
    # OCR confunde frequentemente:
    #   "Beta 0.35" → "Bota 035" (perde o ponto E confunde e→o)
    #   "Beta 0.72" → "Beta 072"
    # Padrão robusto que aceita valores com ou sem ponto decimal
    def limpar_beta(texto_beta):
        """Converte '035' → 0.35, '072' → 0.72, '0.35' → 0.35"""
        s = texto_beta.replace(',', '').strip()
        try:
            v = float(s)
            # Se parece um inteiro > 10, provavelmente perdeu o ponto decimal
            if v > 10:
                v = v / 100.0
            return v
        except ValueError:
            return None

    beta_raw = procurar_valor(texto, [
        r"Beta\s+([\d.]+)",
        r"Bota\s+([\d.]+)",
        r"B[a-z]ta\s+([\d.]+)",
        r"\bBeta\b[^\d\n]*([\d.]+)",
    ])
    # Tentar também padrões sem ponto (OCR perdeu o ponto)
    if beta_raw is None or beta_raw > 5:
        for padrao in [r"B[o0e]ta\s+0?([\d]{2,3})\b", r"Beta\s+0?([\d]{2,3})\b"]:
            m = re.search(padrao, texto, re.IGNORECASE)
            if m:
                val_str = m.group(1)
                if len(val_str) == 2:
                    beta_raw = float("0." + val_str)
                elif len(val_str) == 3 and val_str[0] == '0':
                    beta_raw = float(val_str[0] + "." + val_str[1:])
                break

    metricas["beta"]  = beta_raw if beta_raw is not None and 0 < beta_raw <= 5 else 0.0
    confianca["beta"] = "auto" if beta_raw is not None and 0 < beta_raw <= 5 else "manual"

    # --- Revenue Growth ---
    # OCR: "Revenue Growth (YoY) 0.37% 2.74%" → queremos FY (segundo)
    extrair("revenue_growth", [
        r"Revenue Growth \(YoY\)\s+([-\d.]+)%\s+([-\d.]+)%",
        r"Revenue Growth \(YoY\)\s+([-\d.]+)%",
        r"Revenue Growth[^\d-]*([-\d.]+)%",
    ])

    # --- FCF Positivo ---
    # Suporta OCR (valor na linha seguinte) e PDF (valor na mesma linha)
    fcf_val = procurar_valor(texto, [
        r"Free\s+Cash\s+Flow\s*\n\s*([\d,]+)",   # OCR: newline
        r"Free Cash Flow(?:\s+[a-z]{1,5}(?:\})?)?\s+([\d,]+)",
        r"Free Cash Flow\s+([\d,]+)",
    ])
    metricas["fcf_positive"] = 1 if (fcf_val and fcf_val > 0) else 0
    confianca["fcf_positive"] = "auto" if fcf_val is not None else "manual"

    # --- FCO Negativo ---
    # Suporta OCR (newline) e PDF (mesma linha)
    ocf = (
        re.search(r"Operating Cash Flow(?:\s+[a-z]{1,5}(?:\})?)?\s+([-\d,]+)\s+([-\d,]+)\s+([-\d,]+)", texto, re.IGNORECASE)
        or
        re.search(r"Operating Cash Flow\s*\n\s*([-\d,]+)\s+([-\d,]+)\s+([-\d,]+)", texto, re.IGNORECASE)
        or re.search(r"Operating Cash Flow\s+([-\d,]+)\s+([-\d,]+)\s+([-\d,]+)", texto, re.IGNORECASE)
    )
    if ocf:
        anos_neg = sum(1 for g in ocf.groups()
                       if limpar_numero(g) is not None and limpar_numero(g) < 0)
        metricas["fco_negative_yrs"] = anos_neg
        confianca["fco_negative_yrs"] = "auto"
    else:
        metricas["fco_negative_yrs"] = 0
        confianca["fco_negative_yrs"] = "manual"

    # --- Diluição de Acções ---
    # Negativo = recompras (bom) → diluição = 0
    dilution = procurar_valor(texto, [
        r"Shares Change \(YoY\)\s*\n\s*([-\d.]+)%",   # OCR: newline
        r"Shares Change \(YoY\)(?:\s+[a-z]{1,5})?\s+([-\d.]+)%",
        r"Shares Change \(YoY\)\s+([-\d.]+)%",
        r"Buyback Yield / Dilution\s*\n\s*([-\d.]+)%",   # OCR: newline
        r"Buyback Yield / Dilution\s+([-\d.]+)%",
        r"Buyback\s+Yield\s*/\s*Dilution\s+([-\d.]+)%",
    ])
    metricas["shares_dilution"] = max(0.0, dilution) if dilution is not None else 0.0
    confianca["shares_dilution"] = "auto" if dilution is not None else "manual"

    # --- Goodwill Ratio ---
    # OCR real: "Goodwill fll 5,088 5,020" / "Total Assets fll 28,954"
    goodwill = procurar_valor(texto, [
        r"Goodwill(?:\s+[a-z]{1,5})?\s+([\d,]+)",
        r"Goodwill\s*\n\s*([\d,]+)",
    ])
    total_assets = procurar_valor(texto, [
        r"Total Assets(?:\s+[a-z]{1,5})?\s+([\d,]+)",
        r"Total Assets\s*\n\s*([\d,]+)",
    ])
    if goodwill and total_assets and total_assets > 0:
        metricas["goodwill_ratio"] = round((goodwill / total_assets) * 100, 2)
        confianca["goodwill_ratio"] = "auto"
    else:
        metricas["goodwill_ratio"] = 0.0
        confianca["goodwill_ratio"] = "manual"

    # --- Moat Score — sempre manual ---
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
