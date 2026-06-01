# extrair_financeiros.py

# IIA — Trabalho Prático
# Módulo: Extração Automática de Dados Financeiros
# Autores: Rodrigo Silva (240000762), Guilherme Caçador (240000675)
#
# COMO USAR:
#   py extrair_financeiros.py ficheiro1.pdf ficheiro2.pdf imagem.png ...
#   py extrair_financeiros.py                    (modo interativo — pede os ficheiros)
#
# O QUE FAZ:
#   1. Lê todos os PDFs e imagens fornecidos (de uma mesma empresa)
#   2. Identifica automaticamente o ticker e o nome da empresa
#   3. Extrai as 12 métricas financeiras necessárias para o modelo
#   4. Guarda em exemplos/<TICKER>.json
#   5. Se já existir um JSON desse ticker, pergunta se quer atualizar
#      (útil para análise anual com dados novos)
#
# FORMATOS SUPORTADOS:
#   PDFs  — texto extraído diretamente (sem OCR — mais fiável)
#   PNG / JPG / WEBP — OCR com Tesseract (requer instalação externa)
#
# CONCEITOS DE IIA APLICADOS:
#   - Processamento de linguagem natural (extração de entidades por regex)
#   - Visão computacional (OCR para imagens)
#   - Pré-processamento de dados (limpeza e normalização de valores)


import os
import sys
import re
import json
import glob
from datetime import datetime
from pathlib import Path



# CONFIGURAÇÃO


PASTA_EXEMPLOS = "exemplos"   # onde os JSONs são guardados por ticker
FONTE_DADOS    = "stockanalysis.com"



# EXTRAÇÃO DE TEXTO


def extrair_texto_pdf(caminho):
    """
    Extrai texto de um PDF.

    Tenta dois métodos por ordem:
      1. pdfplumber — extração direta de texto (PDFs digitais, muito fiável)
      2. OCR página a página — para PDFs de imagem (ex: "Print to PDF" do browser)

    PDFs digitais têm o texto embutido como carateres.
    PDFs de imagem são essencialmente imagens dentro de um contentor PDF —
    o pdfplumber não encontra texto neles, por isso renderizamos cada página
    como imagem e aplicamos OCR com Tesseract.
    """
    texto = ""

    # --- Método 1: extração direta (PDF digital) ---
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
    e configura o pytesseract diretamente, sem precisar de mexer no PATH.
    """
    import getpass
    import shutil
    try:
        import pytesseract
    except ImportError:
        return False
    
    # Se já está acessível pelo PATH, não fazer nada
    if shutil.which("tesseract"):
        return True
    
    # Nome de utilizador
    utilizador=getpass.getuser()
    
    # Caminhos comuns de instalação no Windows
    caminhos_windows = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        fr"C:\Users\{utilizador}\AppData\Local\Programs\Tesseract-OCR\tesseract.exe", # Para garantir que o código funcione em qualquer PC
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
            print("         [AVISO] Sem texto extraído")

    return texto_total



# IDENTIFICAÇÃO DO TICKER E EMPRESA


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



# EXTRACÇÃO DE MÉTRICAS FINANCEIRAS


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
    Versão melhorada para tentar extrair TUDO automaticamente.
    """
    metricas = {}
    confianca = {}

    # Normalizar texto
    texto_norm = re.sub(r'[ \t]+', ' ', texto)
    texto_norm = re.sub(r'\n+', ' ', texto_norm)  # colapsar newlines também

    # DEBUG (remove depois de testar)
    print("\n--- DEBUG: TEXTO OCR (primeiros 500 caracteres) ---")
    print(texto_norm[:500])
    print("--------------------------------------------------\n")

    def extrair(chave, padroes, default=0.0, transformar=None):
        """Tenta cada padrão e guarda o primeiro valor válido."""
        for padrao in padroes:
            for t in [texto, texto_norm]:
                m = re.search(padrao, t, re.IGNORECASE | re.MULTILINE | re.DOTALL)
                if m:
                    val = limpar_numero(m.group(1))
                    if val is not None:
                        if transformar:
                            val = transformar(val)
                        metricas[chave] = val
                        confianca[chave] = "auto"
                        print(f"  [DEBUG] {chave} encontrado: {val} (padrão: {padrao[:50]}...)")
                        return
        metricas[chave] = default
        confianca[chave] = "manual"
        print(f"  [DEBUG] {chave} NÃO encontrado, fica manual")

    # --- 1. PE Ratio ---
    extrair("pe_ratio", [
        r"PE\s*Ratio\s+([\d,]+(?:\.[\d]+)?)",
        r"P/E\s*Ratio\s+([\d,]+(?:\.[\d]+)?)",
    ], transformar=lambda x: x / 100 if x > 100 else x)

    # --- 2. ROE ---
    extrair("roe", [
        r"Return\s*on\s*Equity[^(]*\(ROE\)[^\d]*(\d[\d,.]+)\s*%",
        r"ROE[^\d]*(\d[\d,.]+)\s*%",
        r"Return\s*on\s*Equity[^\d]*(\d[\d,.]+)\s*%",
    ])

    # --- 3. ROIC ---
    extrair("roic", [
        r"Return\s*on\s*Invested\s*Capital[^(]*\(ROIC\)[^\d]*(\d[\d,.]+)\s*%",
        r"ROIC[^\d]*(\d[\d,.]+)\s*%",
        r"Return\s*on\s*Invested\s*Capital[^\d]*(\d[\d,.]+)\s*%",
    ])

    # --- 4. Net Margin (Melhorado) ---
    extrair("net_margin", [
        r"Profit\s*Margin[^\d]*(\d[\d,.]+)\s*%",
        r"Net\s*Profit\s*Margin[^\d]*(\d[\d,.]+)\s*%",
        r"Net\s*Margin[^\d]*(\d[\d,.]+)\s*%",
    ])

    # --- 5. Debt/EBITDA (Melhorado) ---
    extrair("debt_ebitda", [
        r"Debt\s*/\s*EBITDA[^\d]*(\d[\d,.]+)",
        r"Debt\s*\/\s*EBITDA\s*Ratio[^\d]*(\d[\d,.]+)",
        r"Net\s*Debt\s*/\s*EBITDA[^\d]*(\d[\d,.]+)",
    ])

    # --- 6. Beta (Melhorado) ---
    def corrigir_beta(val):
        if val > 10:
            return val / 100
        return val

    extrair("beta", [
        r"Beta[^\d]*(\d[\d.]*)",
        r"B[a-z]ta[^\d]*(\d{2,3})\b",
    ], transformar=corrigir_beta)

    # --- 7. Revenue Growth ---
    extrair("revenue_growth", [
        r"Revenue\s*Growth\s*\(YoY\)[^\d]*([-\d]+[\d.]*)\s*%",
        r"Revenue\s*Growth[^\d]*([-\d]+[\d.]*)\s*%",
    ])

    # --- 8. FCF Positive ---
    fcf_val = procurar_valor(texto, [
        r"Free\s*Cash\s*Flow[^\d]*(\d[\d,.]+)",
        r"Free\s*Cash\s*Flow\s*\n\s*(\d[\d,.]+)",
    ])
    metricas["fcf_positive"] = 1 if (fcf_val and fcf_val > 0) else 0
    confianca["fcf_positive"] = "auto" if fcf_val is not None else "manual"

    # --- 9. FCO Negative Years (Melhorado) ---
    # Procura pela linha de Operating Cash Flow e conta valores negativos
    ocf_pattern = r"Operating\s*Cash\s*Flow[^\d]*(-?\d[\d,.]+)[^\d]*(-?\d[\d,.]+)[^\d]*(-?\d[\d,.]+)"
    ocf_match = re.search(ocf_pattern, texto_norm, re.IGNORECASE)
    if ocf_match:
        anos_neg = 0
        for g in ocf_match.groups():
            val = limpar_numero(g)
            if val is not None and val < 0:
                anos_neg += 1
        metricas["fco_negative_yrs"] = anos_neg
        confianca["fco_negative_yrs"] = "auto"
    else:
        metricas["fco_negative_yrs"] = 0
        confianca["fco_negative_yrs"] = "manual"

    # --- 10. Shares Dilution (Melhorado) ---
    dilution = procurar_valor(texto, [
        r"Buyback\s*Yield\s*/\s*Dilution[^\d]*([-\d.]+)\s*%",
        r"Shares\s*Change\s*\(YoY\)[^\d]*([-\d.]+)\s*%",
    ])
    metricas["shares_dilution"] = max(0.0, dilution) if dilution is not None else 0.0
    confianca["shares_dilution"] = "auto" if dilution is not None else "manual"

    # --- 11. Goodwill Ratio (Melhorado) ---
    goodwill = procurar_valor(texto, [
        r"Goodwill[^\d]*(\d[\d,.]+)",
    ])
    total_assets = procurar_valor(texto, [
        r"Total\s*Assets[^\d]*(\d[\d,.]+)",
    ])
    if goodwill and total_assets and total_assets > 0:
        metricas["goodwill_ratio"] = round((goodwill / total_assets) * 100, 2)
        confianca["goodwill_ratio"] = "auto"
    else:
        metricas["goodwill_ratio"] = 0.0
        confianca["goodwill_ratio"] = "manual"

    # --- 12. Moat Score (Estimativa automática) ---
    # Regra: ROE > 20% e ROIC > 20% → Wide Moat (2)
    #        ROE > 15% e ROIC > 15% → Narrow Moat (1)
    #        senão → Nenhum (0)
    roe_val = metricas.get("roe", 0)
    roic_val = metricas.get("roic", 0)

    if roe_val > 20 and roic_val > 20:
        metricas["moat_score"] = 2
        confianca["moat_score"] = "auto_estimado"
        print(f"  [DEBUG] moat_score estimado: 2 (Wide) baseado em ROE={roe_val}, ROIC={roic_val}")
    elif roe_val > 15 and roic_val > 15:
        metricas["moat_score"] = 1
        confianca["moat_score"] = "auto_estimado"
        print(f"  [DEBUG] moat_score estimado: 1 (Narrow) baseado em ROE={roe_val}, ROIC={roic_val}")
    else:
        metricas["moat_score"] = 0
        confianca["moat_score"] = "auto_estimado"
        print(f"  [DEBUG] moat_score estimado: 0 (Nenhum) baseado em ROE={roe_val}, ROIC={roic_val}")

    return metricas, confianca



# GESTÃO DO JSON POR TICKER (criação e atualização)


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
    Guarda ou atualiza o JSON de um ticker.

    Se já existir um JSON para este ticker:
      - Guarda os dados antigos em 'historico' (lista de versões anteriores)
      - Atualiza com os novos valores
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



# APRESENTAÇÃO DOS RESULTADOS DA EXTRAÇÃO


def apresentar_extracao(ticker, nome, metricas, confianca):
    """Mostra um resumo da extração com indicação de confiança por campo."""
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



# PIPELINE PRINCIPAL


def processar(caminhos_ficheiros, interactivo=True):
    """
    Pipeline completo:
      1. Ler todos os ficheiros (PDF + imagens)
      2. Identificar ticker e empresa
      3. Extrair métricas
      4. Gerir JSON (criar ou atualizar)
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



# MODO INTERATIVO (sem argumentos)


def modo_interactivo():
    """
    Modo de uso sem argumentos na linha de comandos.
    Pede os ficheiros ao utilizador um a um.
    """
    print()
    print("=" * 60)
    print("  EXTRACTOR FINANCEIRO — Modo Interativo")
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



# LISTAR JSONs EXISTENTES (para a app)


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



# PONTO DE ENTRADA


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
        # Sem argumentos — modo interativo
        modo_interactivo()
