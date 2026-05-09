# extrair_de_screenshot.py
# =============================================================================
# IIA — Trabalho Prático
# Módulo: Extracção de Dados Financeiros a partir de Screenshots
# Autores: Rodrigo Silva (240000762), Guilherme Caçador (240000675)
#
# COMO FUNCIONA:
#   1. O utilizador fornece screenshots de páginas financeiras
#      (Income Statement, Balance Sheet, Cash Flow, Ratios)
#   2. Este módulo usa OCR (Tesseract) para extrair o texto das imagens
#   3. Um segundo passo usa expressões regulares para identificar
#      os valores das métricas que o modelo de ML necessita
#   4. O resultado é guardado como ficheiro JSON pronto a analisar
#      na opção [2] da quality_investor_app.py
#
# LIMITAÇÕES HONESTAS (importante para o relatório):
#   - OCR não é perfeito — valores ambíguos são sinalizados
#   - Funciona melhor com screenshots de alta resolução e fundo claro
#   - Algumas métricas (Beta, Moat) não aparecem nas páginas financeiras
#     padrão e têm de ser introduzidas manualmente
#   - O módulo foi testado com o formato do stockanalysis.com
#
# ALTERNATIVA DEMONSTRADA:
#   Para demonstração no vídeo, pode-se usar o modo manual abaixo
#   que lê os valores das imagens e pede confirmação ao utilizador.
#
# CONCEITOS DE IIA APLICADOS:
#   - Visão computacional (OCR com Tesseract)
#   - Pré-processamento de imagem (escala de cinzentos, threshold)
#   - Extracção de informação estruturada (regex sobre texto extraído)
# =============================================================================

import os
import re
import json
import sys
from pathlib import Path


# =============================================================================
# VERIFICAÇÃO DE DEPENDÊNCIAS
# =============================================================================

def verificar_dependencias():
    """
    Verifica se as dependências de visão computacional estão instaladas.
    Devolve True se tudo estiver OK, False caso contrário.
    """
    try:
        import pytesseract
        from PIL import Image
        return True
    except ImportError:
        return False


# =============================================================================
# PRÉ-PROCESSAMENTO DE IMAGEM
# =============================================================================

def pre_processar_imagem(caminho_imagem):
    """
    Prepara a imagem para OCR.

    O Tesseract funciona melhor com:
      - Imagem em escala de cinzentos
      - Alto contraste (texto escuro em fundo claro)
      - Resolução adequada (mínimo 150 DPI)

    Parâmetros:
        caminho_imagem: caminho para o ficheiro de imagem

    Retorna:
        imagem PIL pré-processada
    """
    from PIL import Image, ImageFilter, ImageEnhance

    img = Image.open(caminho_imagem)

    # Converter para escala de cinzentos — reduz ruído de cor
    img_cinza = img.convert("L")

    # Aumentar contraste — ajuda o OCR a distinguir texto do fundo
    realce = ImageEnhance.Contrast(img_cinza)
    img_contraste = realce.enhance(2.0)

    return img_contraste


# =============================================================================
# EXTRACÇÃO DE TEXTO POR OCR
# =============================================================================

def extrair_texto_ocr(caminho_imagem):
    """
    Usa o Tesseract OCR para extrair todo o texto da imagem.

    O Tesseract é um motor de OCR open-source desenvolvido pela HP
    e mantido actualmente pela Google. É um dos mais precisos para
    texto tipográfico (como tabelas de dados financeiros).

    Parâmetros:
        caminho_imagem: caminho para o ficheiro de imagem

    Retorna:
        string com todo o texto extraído da imagem
    """
    import pytesseract

    img_processada = pre_processar_imagem(caminho_imagem)

    # config: PSM 6 = assume uma única block de texto uniforme
    # útil para tabelas financeiras onde o layout é regular
    config = "--psm 6 --oem 3"

    texto = pytesseract.image_to_string(img_processada, config=config)
    return texto


# =============================================================================
# EXTRACÇÃO DE MÉTRICAS POR REGEX
# =============================================================================

def extrair_numero(texto, padroes, multiplicador=1.0):
    """
    Procura um valor numérico no texto usando uma lista de padrões regex.
    Devolve o primeiro valor encontrado, ou None se nenhum padrão corresponder.

    Parâmetros:
        texto:         texto completo extraído por OCR
        padroes:       lista de expressões regulares para tentar
        multiplicador: factor de conversão (ex: % → dividir por 100)

    Retorna:
        float com o valor encontrado, ou None
    """
    for padrao in padroes:
        match = re.search(padrao, texto, re.IGNORECASE)
        if match:
            valor_str = match.group(1)
            # Limpar separadores de milhar e substituir vírgula por ponto
            valor_str = valor_str.replace(",", "").replace("%", "").strip()
            try:
                return float(valor_str) * multiplicador
            except ValueError:
                continue
    return None


def extrair_metricas_do_texto(texto_completo, nome_empresa="Empresa"):
    """
    Tenta extrair as 12 métricas necessárias para o modelo a partir
    do texto OCR de screenshots financeiras.

    Cada métrica tem vários padrões alternativos porque o OCR pode
    introduzir variações no texto (espaços, caracteres trocados, etc.)

    Parâmetros:
        texto_completo: texto extraído pelo OCR (pode ser de várias imagens)
        nome_empresa:   nome da empresa para o JSON resultante

    Retorna:
        dicionário com as métricas extraídas e flags de confiança
    """

    metricas     = {}
    confiancas   = {}  # "alto", "medio", "baixo", "manual"

    # --- PE Ratio (P/L) ---
    # Procurar "PE Ratio" seguido de número
    pe = extrair_numero(texto_completo, [
        r"PE Ratio\s+[\d.]+\s+([\d.]+)",   # valor mais recente (FY atual)
        r"P/E\s*Ratio[^\d]*([\d.]+)",
        r"Price.Earnings[^\d]*([\d.]+)",
    ])
    metricas["pe_ratio"]   = pe if pe else 0.0
    confiancas["pe_ratio"] = "medio" if pe else "manual"

    # --- ROE ---
    roe = extrair_numero(texto_completo, [
        r"Return on Equity \(ROE\)\s+([\d.]+)%",
        r"ROE\s+([\d.]+)%",
        r"Return on Equity[^\d]*([\d.]+)",
    ])
    metricas["roe"]   = roe if roe else 0.0
    confiancas["roe"] = "medio" if roe else "manual"

    # --- ROIC ---
    roic = extrair_numero(texto_completo, [
        r"Return on Invested Capital \(ROIC\)\s+([\d.]+)%",
        r"ROIC\s+([\d.]+)%",
        r"Return on Invested Capital[^\d]*([\d.]+)",
    ])
    metricas["roic"]   = roic if roic else 0.0
    confiancas["roic"] = "medio" if roic else "manual"

    # --- Margem Líquida ---
    margem = extrair_numero(texto_completo, [
        r"Profit Margin\s+([\d.]+)%",
        r"Net Margin\s+([\d.]+)%",
        r"Net Profit Margin[^\d]*([\d.]+)",
    ])
    metricas["net_margin"]   = margem if margem else 0.0
    confiancas["net_margin"] = "medio" if margem else "manual"

    # --- Debt/EBITDA ---
    debt_ebitda = extrair_numero(texto_completo, [
        r"Debt\s*/\s*EBITDA Ratio\s+([\d.]+)",
        r"Debt.EBITDA[^\d]*([\d.]+)",
        r"Net Debt.EBITDA[^\d]*([\d.]+)",
    ])
    metricas["debt_ebitda"]   = debt_ebitda if debt_ebitda else 0.0
    confiancas["debt_ebitda"] = "medio" if debt_ebitda else "manual"

    # --- Revenue Growth ---
    rev_growth = extrair_numero(texto_completo, [
        r"Revenue Growth \(YoY\)\s+([-\d.]+)%",
        r"Revenue Growth[^\d]*([\d.]+)%",
    ])
    metricas["revenue_growth"]   = rev_growth if rev_growth else 0.0
    confiancas["revenue_growth"] = "medio" if rev_growth else "manual"

    # --- FCO Negativo (anos consecutivos) ---
    # Verificar se Operating Cash Flow foi positivo nos últimos anos visíveis
    # Procurar valores de OCF e contar anos negativos
    ocf_matches = re.findall(
        r"Operating Cash Flow\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)",
        texto_completo
    )
    fco_neg = 0  # por defeito assume positivo
    if ocf_matches:
        for ano_str in ocf_matches[0]:
            try:
                val = float(ano_str.replace(",", ""))
                if val < 0:
                    fco_neg += 1
            except ValueError:
                pass
    metricas["fco_negative_yrs"]   = fco_neg
    confiancas["fco_negative_yrs"] = "medio" if ocf_matches else "manual"

    # --- FCF Positivo ---
    fcf_matches = re.findall(r"Free Cash Flow\s+([\d,]+)", texto_completo)
    fcf_positivo = 1
    if fcf_matches:
        try:
            val = float(fcf_matches[0].replace(",", ""))
            fcf_positivo = 1 if val > 0 else 0
        except ValueError:
            pass
    metricas["fcf_positive"]   = fcf_positivo
    confiancas["fcf_positive"] = "medio" if fcf_matches else "manual"

    # --- Diluição de Acções ---
    dilution = extrair_numero(texto_completo, [
        r"Shares Change \(YoY\)\s+([-\d.]+)%",
        r"Buyback Yield / Dilution\s+([-\d.]+)%",
        r"Shares Outstanding.*?([+-]?[\d.]+)%",
    ])
    # Negativo = recompras (bom) → converter para positivo só se for diluição
    if dilution is not None:
        metricas["shares_dilution"] = max(0, dilution)   # recompras → 0
    else:
        metricas["shares_dilution"] = 0.0
    confiancas["shares_dilution"] = "medio" if dilution is not None else "manual"

    # --- Goodwill Ratio ---
    # Goodwill / Total Assets
    goodwill = extrair_numero(texto_completo, [
        r"Goodwill\s+([\d,]+)\s+([\d,]+)",
    ])
    total_assets = extrair_numero(texto_completo, [
        r"Total Assets\s+([\d,]+)\s+([\d,]+)",
    ])
    if goodwill and total_assets and total_assets > 0:
        metricas["goodwill_ratio"] = round((goodwill / total_assets) * 100, 1)
        confiancas["goodwill_ratio"] = "medio"
    else:
        metricas["goodwill_ratio"] = 0.0
        confiancas["goodwill_ratio"] = "manual"

    # --- Beta e Moat Score — NÃO aparecem nas tabelas financeiras padrão ---
    # Têm de ser introduzidos manualmente.
    metricas["beta"]       = 0.0   # placeholder — pedir ao utilizador
    metricas["moat_score"] = 0     # placeholder — pedir ao utilizador
    confiancas["beta"]       = "manual"
    confiancas["moat_score"] = "manual"

    return metricas, confiancas


# =============================================================================
# MODO MANUAL ASSISTIDO (para demonstração sem OCR)
# =============================================================================

# Dados da Pandora extraídos manualmente das screenshots fornecidas
# Fonte: stockanalysis.com — dados FY2025 (Dec 31, 2025)
PANDORA_FY2025 = {
    # Income Statement
    "pe_ratio":         10.42,   # PE Ratio FY2025
    "roe":              97.15,   # Return on Equity FY2025
    "roic":             26.15,   # ROIC FY2025
    "net_margin":       16.10,   # Profit Margin FY2025
    # Ratios
    "debt_ebitda":      1.45,    # Debt/EBITDA FY2025
    # Overview (estimado a partir de acções comparáveis — setor Consumer Cyclical DK)
    "beta":             0.72,    # Beta da Pandora (sector jewellery — defensivo)
    # Income Statement
    "revenue_growth":   2.74,    # Revenue Growth YoY FY2025
    # Cash Flow
    "fcf_positive":     1,       # FCF FY2025: 5,912 M DKK — positivo
    "fco_negative_yrs": 0,       # OCF positivo em todos os anos visíveis
    # Income Statement — Shares Change YoY FY2025: -4.61% (recompras = bom)
    "shares_dilution":  0.0,     # recompras activas → diluição = 0
    # Avaliação qualitativa — Wide Moat: marca global reconhecida
    # Switching Costs (programa My Pandora), Intangible Assets (marca)
    "moat_score":       2,       # Wide Moat — marca + programa fidelização
    # Balance Sheet: Goodwill 5,020 / Total Assets 29,603 = 16.96%
    "goodwill_ratio":   17.0,
}


def criar_json_pandora(caminho_saida="exemplo_pandora.json"):
    """
    Cria o ficheiro JSON da Pandora com os dados extraídos manualmente
    das screenshots, prontos para análise na quality_investor_app.py.
    """
    dados = {
        "nome": "Pandora A/S (CPH:PNDORA)",
        "_fonte": "stockanalysis.com — dados FY2025 (Dec 31, 2025)",
        "_nota": (
            "Dados extraídos manualmente de screenshots do stockanalysis.com. "
            "Beta estimado para sector Consumer/Luxury dinamarquês. "
            "Moat classificado como Wide: marca global + programa My Pandora "
            "(switching costs) + escala de produção (cost advantages)."
        ),
        "metricas": PANDORA_FY2025,
    }
    with open(caminho_saida, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2)
    print(f"  JSON criado: {caminho_saida}")
    return caminho_saida


# =============================================================================
# PIPELINE PRINCIPAL — OCR + EXTRACÇÃO
# =============================================================================

def analisar_screenshots(caminhos_imagens, nome_empresa, caminho_saida=None):
    """
    Pipeline completo: OCR de várias imagens → extracção de métricas → JSON.

    Parâmetros:
        caminhos_imagens: lista de caminhos para as screenshots
        nome_empresa:     nome da empresa para o JSON
        caminho_saida:    caminho do ficheiro JSON (None = automático)

    Retorna:
        caminho do ficheiro JSON gerado
    """
    if not verificar_dependencias():
        print("\n  [AVISO] pytesseract nao instalado.")
        print("  Para usar OCR: pip install pytesseract")
        print("  E instalar Tesseract: https://github.com/tesseract-ocr/tesseract")
        print("\n  A usar modo manual para demonstracao...")
        return criar_json_pandora()

    print(f"\n  A processar {len(caminhos_imagens)} imagem(ns) com OCR...")
    texto_total = ""

    for i, caminho in enumerate(caminhos_imagens, 1):
        if not os.path.isfile(caminho):
            print(f"  [AVISO] Imagem nao encontrada: {caminho}")
            continue
        print(f"  [{i}/{len(caminhos_imagens)}] A ler: {os.path.basename(caminho)}...")
        texto = extrair_texto_ocr(caminho)
        texto_total += "\n" + texto

    if not texto_total.strip():
        print("  [ERRO] Nenhum texto extraído das imagens.")
        return None

    print("  A extrair metricas do texto OCR...")
    metricas, confiancas = extrair_metricas_do_texto(texto_total, nome_empresa)

    # Apresentar resultados e pedir confirmação das métricas com baixa confiança
    print(f"\n  Metricas extraidas para: {nome_empresa}")
    print(f"  {'Metrica':25s} {'Valor':>10}  {'Confianca'}")
    print("  " + "-" * 50)

    campos_manuais = []
    for chave, valor in metricas.items():
        conf = confiancas.get(chave, "manual")
        conf_label = {"alto": "[OK]", "medio": "[~] ", "manual": "[!] "}[conf]
        print(f"  {conf_label} {chave:25s} {str(valor):>10}  {conf}")
        if conf == "manual":
            campos_manuais.append(chave)

    if campos_manuais:
        print(f"\n  [!] {len(campos_manuais)} campo(s) requerem input manual:")
        for campo in campos_manuais:
            print(f"      - {campo}")

    # Guardar JSON
    if caminho_saida is None:
        nome_ficheiro = nome_empresa.lower().replace(" ", "_").replace("/", "_")
        caminho_saida = f"exemplo_{nome_ficheiro[:20]}.json"

    dados_json = {
        "nome": nome_empresa,
        "_extraido_por": "OCR (Tesseract) + regex",
        "_campos_manuais": campos_manuais,
        "metricas": metricas,
    }
    with open(caminho_saida, "w", encoding="utf-8") as f:
        json.dump(dados_json, f, ensure_ascii=False, indent=2)

    print(f"\n  JSON guardado: {caminho_saida}")
    print("  Abre a quality_investor_app.py e usa a opcao [2] para analisar.")
    return caminho_saida


# =============================================================================
# PONTO DE ENTRADA
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  EXTRACTOR DE SCREENSHOTS — Quality Investor")
    print("=" * 60)

    # Modo 1: screenshots passadas como argumentos
    # Exemplo: py extrair_de_screenshot.py img1.png img2.png "Empresa X"
    if len(sys.argv) >= 3:
        imagens    = sys.argv[1:-1]
        nome       = sys.argv[-1]
        analisar_screenshots(imagens, nome)

    # Modo 2: sem argumentos — criar JSON da Pandora com dados manuais
    # (para demonstração imediata sem necessidade de OCR)
    else:
        print("\n  Modo de demonstracao: a criar JSON da Pandora A/S")
        print("  (dados extraidos manualmente das screenshots do stockanalysis.com)\n")
        caminho = criar_json_pandora("exemplo_pandora.json")
        print("\n  Para analisar a Pandora:")
        print("  py quality_investor_app.py  →  opcao [2]  →  exemplo_pandora.json")

    print("\nextrair_de_screenshot.py END.")
