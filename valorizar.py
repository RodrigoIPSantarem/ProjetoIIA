# valorizar.py
# =============================================================================
# IIA — Trabalho Prático (módulo de suporte pessoal — fora do âmbito da UC)
# Módulo de Valorização — Protocolo Quality v3.8
# Autores: Rodrigo Silva (240000762), Guilherme Caçador (240000675)
#
# FUNCIONALIDADES:
#   - Carrega dados de valorização já guardados no JSON da empresa
#   - Extrai automaticamente do PDF: LPA, VPA, FCF/acção, dividendo, P/L médio
#   - Pede apenas o que faltar (não repete perguntas já respondidas)
#   - Guarda tudo no JSON para próxima utilização
#   - Implementa os métodos do Protocolo Secção 8 completos
# =============================================================================

import math
import json
import os
import re
import glob


# =============================================================================
# WACC DINÂMICO
# =============================================================================

PREMIOS_RISCO = {
    "defensivo":   4.0,
    "normal":      5.5,
    "tech_growth": 7.0,
}
WACC_MINIMO    = 7.0
G_TERM_MAX     = 2.5


def calcular_wacc(us10y, tipo="normal"):
    return round(max(us10y + PREMIOS_RISCO.get(tipo, 5.5), WACC_MINIMO), 2)


# =============================================================================
# ETAPA A — CÁLCULO
# =============================================================================

def graham_modificado(lpa, g, us10y):
    if lpa <= 0: return None
    g = min(g, 20)
    return round(lpa * (8.5 + 2*g) * (4.4/us10y) * 0.7, 2)


def dcf_simplificado(fcf, g_curto, g_term, wacc, anos=10):
    if fcf <= 0: return None
    g  = g_curto / 100
    gt = min(g_term, G_TERM_MAX) / 100
    r  = wacc / 100
    if gt >= r: gt = r - 0.01
    vp = 0
    f  = fcf
    for a in range(1, anos+1):
        f  *= (1+g)
        vp += f / (1+r)**a
    vt = f*(1+gt)/(r-gt) / (1+r)**anos
    return round(vp+vt, 2)


def ddm_gordon(div, k, g):
    if k <= g: return None
    return round(div*(1+g/100) / (k/100 - g/100), 2)


# =============================================================================
# ETAPA B — VALIDAÇÃO
# =============================================================================

def numero_graham(lpa, vpa):
    if lpa<=0 or vpa<=0: return None
    return round(math.sqrt(22.5*lpa*vpa), 2)

def reversao_media(lpa, pl_medio):
    if lpa<=0: return None
    return round(lpa*pl_medio, 2)

def epv_dinamico(lpa, wacc):
    if lpa<=0 or wacc<=0: return None
    return round(lpa/(wacc/100), 2)

def multiplos_sector(lpa, pl_sector):
    if lpa<=0: return None
    return round(lpa*pl_sector, 2)


# =============================================================================
# MARGEM DE SEGURANÇA
# =============================================================================

def preco_justo_agregado(va, vb):
    la = [v for v in va.values() if v and v>0]
    lb = [v for v in vb.values() if v and v>0]
    if not la: return None
    ma = sum(la)/len(la)
    mb = sum(lb)/len(lb) if lb else None
    div = abs(ma-mb)/ma*100 if mb else None
    return {
        "preco_justo":   round(ma, 2),
        "media_a":       round(ma, 2),
        "media_b":       round(mb, 2) if mb else None,
        "divergencia":   round(div, 1) if div else None,
        "red_flag":      div>20 if div else False,
        "componentes_a": {k:v for k,v in va.items() if v},
        "componentes_b": {k:v for k,v in vb.items() if v},
    }


def margem_seguranca(preco_atual, preco_justo):
    if not preco_justo or preco_justo<=0: return None
    alvo  = round(preco_justo*0.75, 2)
    marg  = (preco_justo-preco_atual)/preco_justo*100
    delta = round(preco_atual-alvo, 2)
    if preco_atual <= alvo:       rec = "COMPRAR JA"
    elif preco_atual <= preco_justo: rec = "AGUARDAR"
    else:                         rec = "SOBREVALORIZADA"
    return {
        "preco_atual": preco_atual, "preco_justo": preco_justo,
        "preco_alvo":  alvo, "margem_pct": round(marg,1),
        "delta":       delta, "recomendacao": rec,
    }


# =============================================================================
# EXTRACÇÃO AUTOMÁTICA DE DADOS DE VALORIZAÇÃO DO TEXTO DOS PDFs
# =============================================================================

def _num(s):
    """Converte string numérica para float, ignorando vírgulas e %."""
    try: return float(str(s).replace(",","").replace("%","").strip())
    except: return None


def extrair_dados_valorizacao_de_texto(texto):
    """
    Extrai do texto (PDF/OCR) os dados necessários para valorização:
    LPA, VPA, FCF por acção, dividendo por acção, P/L actual.

    Retorna dicionário com os valores encontrados (None se não encontrado).
    """
    dados = {}

    # LPA — EPS Basic TTM ou FY mais recente
    for padrao in [
        r"EPS \(Basic\)\s+(\d[\d,.]+)\s+(\d[\d,.]+)",   # TTM + FY
        r"EPS \(Basic\)\s+(\d[\d,.]+)",
        r"EPS\s*\(Basic\)[^\d]*(\d[\d,.]+)",
        r"Earnings Per Share[^\d]*(\d[\d,.]+)",
    ]:
        m = re.search(padrao, texto, re.IGNORECASE)
        if m:
            v = _num(m.group(1))
            if v and v > 0:
                dados["lpa"] = v
                break

    # VPA — Book Value Per Share
    for padrao in [
        r"Book Value Per Share\s+(\d[\d,.]+)\s+(\d[\d,.]+)",
        r"Book Value Per Share[^\d]*(\d[\d,.]+)",
    ]:
        m = re.search(padrao, texto, re.IGNORECASE)
        if m:
            v = _num(m.group(1))
            if v and v > 0:
                dados["vpa"] = v
                break

    # FCF por acção
    for padrao in [
        r"Free Cash Flow Per Share\s+(\d[\d,.]+)\s+(\d[\d,.]+)",
        r"Free Cash Flow Per Share[^\d]*(\d[\d,.]+)",
        r"FCF Per Share[^\d]*(\d[\d,.]+)",
    ]:
        m = re.search(padrao, texto, re.IGNORECASE)
        if m:
            v = _num(m.group(1))
            if v and v > 0:
                dados["fcf_share"] = v
                break

    # Dividendo por acção
    for padrao in [
        r"Dividends Per Share\s+(\d[\d,.]+)\s+(\d[\d,.]+)",
        r"Dividends Per Share[^\d]*(\d[\d,.]+)",
        r"Dividend Per Share[^\d]*(\d[\d,.]+)",
    ]:
        m = re.search(padrao, texto, re.IGNORECASE)
        if m:
            v = _num(m.group(1))
            if v is not None and v >= 0:
                dados["div_anual"] = v
                break

    # P/L actual (para referência)
    for padrao in [
        r"PE Ratio\s+(\d[\d,.]+)\s+(\d[\d,.]+)",
        r"PE Ratio[^\d]*(\d[\d,.]+)",
        r"P/E Ratio[^\d]*(\d[\d,.]+)",
    ]:
        m = re.search(padrao, texto, re.IGNORECASE)
        if m:
            v = _num(m.group(1))
            if v and 1 < v < 500:
                dados["pl_atual"] = v
                break

    # Crescimento de dividendo (para DDM)
    for padrao in [
        r"Dividend Growth\s+[\d.]+%\s+([\d.]+)%",
        r"Dividend Growth[^\d]*([\d.]+)%",
    ]:
        m = re.search(padrao, texto, re.IGNORECASE)
        if m:
            v = _num(m.group(1))
            if v is not None:
                dados["g_div"] = v
                break

    return dados



def _configurar_tesseract():
    """Localiza e configura o Tesseract automaticamente no Windows."""
    import shutil
    try:
        import pytesseract
    except ImportError:
        return False
    if shutil.which("tesseract"):
        return True
    for p in [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\Tesseract-OCR\tesseract.exe",
    ]:
        if os.path.isfile(p):
            pytesseract.pytesseract.tesseract_cmd = p
            return True
    return False

def extrair_dados_valorizacao_de_pdfs(caminhos_pdf):
    """
    Lê uma lista de PDFs e extrai os dados de valorização de todos.
    Combina os resultados (o primeiro valor válido encontrado prevalece).
    """
    dados_combinados = {}
    for caminho in caminhos_pdf:
        if not os.path.isfile(caminho): continue
        texto = ""
        ext = os.path.splitext(caminho)[1].lower()
        try:
            if ext == ".pdf":
                try:
                    import pdfplumber
                    with pdfplumber.open(caminho) as pdf:
                        for p in pdf.pages:
                            t = p.extract_text()
                            if t: texto += t + "\n"
                except ImportError:
                    try:
                        from pypdf import PdfReader
                        for p in PdfReader(caminho).pages:
                            texto += (p.extract_text() or "") + "\n"
                    except ImportError:
                        pass
            elif ext in {".png",".jpg",".jpeg",".webp"}:
                try:
                    import pytesseract
                    from PIL import Image, ImageEnhance
                    img = Image.open(caminho).convert("L")
                    img = ImageEnhance.Contrast(img).enhance(2.0)
                    texto = pytesseract.image_to_string(img, config="--psm 6")
                except ImportError:
                    pass
        except Exception:
            pass

        if texto:
            encontrados = extrair_dados_valorizacao_de_texto(texto)
            for k, v in encontrados.items():
                if k not in dados_combinados:   # primeiro valor encontrado prevalece
                    dados_combinados[k] = v

    return dados_combinados


# =============================================================================
# PERSISTÊNCIA — GUARDAR E CARREGAR DADOS DE VALORIZAÇÃO NO JSON
# =============================================================================

def _encontrar_json_empresa(nome_empresa):
    """
    Procura o ficheiro JSON desta empresa nas pastas conhecidas.
    Compara pelo campo 'nome' ou pelo ticker no nome do ficheiro.
    """
    candidatos = (
        glob.glob("*.json") +
        glob.glob("exemplos/*.json") +
        glob.glob("exemplo_*.json")
    )
    nome_lower = nome_empresa.lower()
    for c in candidatos:
        if c.endswith("quality_dataset") or "quality_dataset" in c:
            continue
        try:
            with open(c, encoding="utf-8") as f:
                d = json.load(f)
            if d.get("nome","").lower() == nome_lower:
                return c
            # Tentar pelo ticker no nome da empresa
            ticker = d.get("ticker","")
            if ticker and ticker.lower() in nome_lower:
                return c
        except Exception:
            pass
    return None


def carregar_dados_valorizacao(nome_empresa):
    """
    Carrega os dados de valorização previamente guardados no JSON.
    Retorna dicionário vazio se não existirem.
    """
    caminho = _encontrar_json_empresa(nome_empresa)
    if not caminho:
        return {}
    try:
        with open(caminho, encoding="utf-8") as f:
            d = json.load(f)
        return d.get("valorizacao", {})
    except Exception:
        return {}


def guardar_dados_valorizacao(nome_empresa, dados_val, resultado_val=None):
    """
    Guarda os dados de valorização no JSON existente da empresa.
    Se não existir JSON, cria um novo em exemplos/<ticker>.json.
    """
    caminho = _encontrar_json_empresa(nome_empresa)

    if caminho:
        try:
            with open(caminho, encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            d = {"nome": nome_empresa}
    else:
        os.makedirs("exemplos", exist_ok=True)
        ticker = nome_empresa.split("(")[-1].replace(")","").strip()[:6].upper()
        caminho = f"exemplos/{ticker}.json"
        d = {"nome": nome_empresa, "ticker": ticker, "metricas": {}}

    # Guardar dados de input (para não voltar a perguntar)
    d["valorizacao"] = dados_val

    # Guardar resultado da última valorização
    if resultado_val:
        from datetime import datetime
        d["ultima_valorizacao"] = {
            "data":        datetime.now().strftime("%Y-%m-%d"),
            "preco_justo": resultado_val.get("preco_justo"),
            "recomendacao":resultado_val.get("recomendacao"),
            "preco_alvo":  resultado_val.get("preco_alvo"),
            "margem_pct":  resultado_val.get("margem_pct"),
        }

    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)

    return caminho


# =============================================================================
# INPUT INTERACTIVO COM MEMÓRIA
# =============================================================================

def pedir(label, guardado=None, default=None, minimo=None, maximo=None, ajuda=None):
    """
    Pede um valor ao utilizador.
    Se já existir um valor guardado, mostra-o como default e permite confirmá-lo
    com Enter — sem ter de o reescrever.
    """
    valor_default = guardado if guardado is not None else default
    while True:
        if ajuda:
            print(f"  Ajuda : {ajuda}")
        sufixo = f" [{valor_default}]" if valor_default is not None else ""
        entrada = input(f"  {label}{sufixo}: ").strip()

        if not entrada and valor_default is not None:
            return valor_default   # confirmar valor guardado

        if not entrada:
            print("  [ERRO] Valor obrigatorio."); continue

        try:
            val = float(entrada.replace(",","."))
        except ValueError:
            print("  [ERRO] Numero invalido."); continue

        if minimo is not None and val < minimo:
            print(f"  [ERRO] Minimo: {minimo}"); continue
        if maximo is not None and val > maximo:
            print(f"  [ERRO] Maximo: {maximo}"); continue
        return val


# =============================================================================
# MENU PRINCIPAL DE VALORIZAÇÃO
# =============================================================================

def menu_valorizar(nome_empresa, preco_atual=None, caminhos_pdf=None):
    """
    Interface completa de valorização.

    Fluxo:
      1. Carregar dados guardados do JSON desta empresa
      2. Tentar extrair dados em falta dos PDFs (se fornecidos)
      3. Pedir ao utilizador apenas o que ainda falta
      4. Calcular preço justo e margem de segurança
      5. Guardar tudo no JSON para próxima utilização
    """
    print()
    print("=" * 62)
    print(f"  VALORIZAÇÃO: {nome_empresa}".center(62))
    print("=" * 62)

    # --- 1. Carregar dados guardados ---
    guardado = carregar_dados_valorizacao(nome_empresa)
    if guardado:
        n_guard = sum(1 for v in guardado.values() if v is not None)
        print(f"\n  [OK] {n_guard} dados de valorizacao carregados do JSON.")
        print("  Confirma com Enter ou escreve novo valor para actualizar.\n")
    else:
        print("\n  Nenhum dado de valorização guardado. A pedir tudo.\n")

    # --- 2. Extrair dos PDFs o que faltar ---
    extraido = {}
    if caminhos_pdf:
        print("  A extrair dados de valorização dos PDFs...")
        extraido = extrair_dados_valorizacao_de_pdfs(caminhos_pdf)
        if extraido:
            print(f"  Extraídos automaticamente: {list(extraido.keys())}\n")

    # Combinar: guardado > extraído de PDF (guardado tem prioridade)
    def val(chave):
        """Retorna o valor guardado ou extraído para uma chave, ou None."""
        return guardado.get(chave) or extraido.get(chave)

    # --- 3. Recolher dados (mostrando defaults quando disponíveis) ---
    print("  DADOS BASE\n" + "-"*62)

    lpa = pedir(
        "LPA — Lucro Por Accao (EPS Basic TTM)",
        guardado=val("lpa"),
        ajuda="Income Statement: EPS (Basic) TTM"
    )
    vpa = pedir(
        "VPA — Book Value Por Accao",
        guardado=val("vpa"),
        ajuda="Balance Sheet: Book Value Per Share"
    )
    pl_medio_5a = pedir(
        "P/L Medio 5 anos",
        guardado=val("pl_medio_5a"),
        ajuda="Gurufocus/Macrotrends: PE Ratio 5Y Average"
    )
    us10y = pedir(
        "US 10Y Treasury (%)",
        guardado=val("us10y"),
        default=4.3,
        ajuda="fred.stlouisfed.org"
    )

    tipo_guard = guardado.get("tipo_empresa", "2")
    print(f"  Tipo de empresa (guardado: {tipo_guard})")
    print("    [1] Defensivo  [2] Normal  [3] Tech/Growth")
    tipo_inp = input(f"  Tipo [{tipo_guard}]: ").strip() or tipo_guard
    tipo_map  = {"1":"defensivo","2":"normal","3":"tech_growth"}
    tipo_emp  = tipo_map.get(tipo_inp, "normal")
    wacc      = calcular_wacc(us10y, tipo_emp)
    print(f"\n  WACC: {wacc:.2f}%  ({tipo_emp}, US10Y={us10y}%)")

    print("\n  ETAPA A — Projecções\n" + "-"*62)

    g_graham = pedir(
        "Crescimento Graham (%/ano, 5-7a)",
        guardado=val("g_graham"),
        ajuda="Crescimento histórico de EPS (conservador)"
    )
    pj_graham = graham_modificado(lpa, g_graham, us10y)

    g_dcf = pedir(
        "Crescimento FCF para DCF (%/ano, 10a)",
        guardado=val("g_dcf"),
        ajuda="Crescimento histórico de FCF"
    )
    fcf_share = pedir(
        "FCF por accao actual",
        guardado=val("fcf_share"),
        ajuda="Cash Flow Statement: Free Cash Flow Per Share (TTM)"
    )
    g_term = pedir(
        "Crescimento terminal (%)",
        guardado=val("g_term"),
        default=2.5,
        maximo=G_TERM_MAX,
        ajuda=f"Protocolo: maximo {G_TERM_MAX}%"
    )
    pj_dcf = dcf_simplificado(fcf_share, g_dcf, g_term, wacc)

    div_anual = pedir(
        "Dividendo anual por accao (0 se nao paga)",
        guardado=val("div_anual"),
        default=0.0
    )
    pj_ddm = None
    g_div  = val("g_div") or 0.0
    if div_anual > 0:
        g_div = pedir(
            "Crescimento do dividendo (%/ano)",
            guardado=val("g_div"),
            ajuda="Histórico dos últimos 5 anos"
        )
        pj_ddm = ddm_gordon(div_anual, wacc, g_div)

    va = {"Graham Modificado": pj_graham,
          "DCF Simplificado":  pj_dcf,
          "DDM Gordon":        pj_ddm}

    print("\n  ETAPA B — Validação\n" + "-"*62)

    pj_ng  = numero_graham(lpa, vpa)
    pj_rev = reversao_media(lpa, pl_medio_5a)
    pj_epv = epv_dinamico(lpa, wacc)

    pl_sector = pedir(
        "P/L Medio do Sector",
        guardado=val("pl_sector"),
        ajuda="Morningstar/Macrotrends: sector PE ratio"
    )
    pj_mult = multiplos_sector(lpa, pl_sector)

    vb = {"Numero Graham":    pj_ng,
          "Reversao Media":   pj_rev,
          "EPV Dinamico":     pj_epv,
          "Multiplos Sector": pj_mult}

    # Preço actual
    if preco_atual is None:
        preco_atual = pedir(
            "Preco actual da accao",
            guardado=val("preco_atual"),
            ajuda="Yahoo Finance / stockanalysis.com"
        )

    # --- 4. Calcular ---
    res = preco_justo_agregado(va, vb)
    ms  = margem_seguranca(preco_atual, res["preco_justo"]) if res else None

    # --- 5. Guardar dados no JSON ---
    dados_para_guardar = {
        "lpa": lpa, "vpa": vpa, "pl_medio_5a": pl_medio_5a,
        "us10y": us10y, "tipo_empresa": tipo_inp,
        "g_graham": g_graham, "g_dcf": g_dcf,
        "fcf_share": fcf_share, "g_term": g_term,
        "div_anual": div_anual, "g_div": g_div,
        "pl_sector": pl_sector, "preco_atual": preco_atual,
    }
    caminho_json = guardar_dados_valorizacao(
        nome_empresa, dados_para_guardar, ms
    )

    # --- Relatório ---
    print()
    print("=" * 62)
    print(f"  RELATÓRIO DE VALORIZAÇÃO: {nome_empresa}")
    print("=" * 62)
    print(f"\n  WACC  : {wacc:.2f}%  |  LPA: {lpa}  |  VPA: {vpa}")

    print(f"\n  ETAPA A — Cálculos:")
    for k,v in va.items():
        print(f"    {k:25s}: {v:8.2f}" if v else f"    {k:25s}: N/A")

    print(f"\n  ETAPA B — Validação:")
    for k,v in vb.items():
        print(f"    {k:25s}: {v:8.2f}" if v else f"    {k:25s}: N/A")

    if res:
        print(f"\n  Média Etapa A    : {res['media_a']:.2f}")
        if res['media_b']:
            print(f"  Média Etapa B    : {res['media_b']:.2f}")
        if res['divergencia']:
            flag = "  [RED FLAG!]" if res['red_flag'] else "  [OK]"
            print(f"  Divergência A/B  : {res['divergencia']:.1f}%{flag}")

        print()
        print("-" * 62)
        print(f"  PREÇO JUSTO      : {res['preco_justo']:.2f}")
        print("-" * 62)

    if ms:
        print(f"\n  Preço actual     : {ms['preco_atual']:.2f}")
        print(f"  Preço alvo (75%) : {ms['preco_alvo']:.2f}")
        print(f"  Margem actual    : {ms['margem_pct']:+.1f}%")
        print()
        if ms["recomendacao"] == "COMPRAR JA":
            print(f"  [*] COMPRAR JA — abaixo do preço alvo de 75%")
            print(f"      Desconto actual: {abs(ms['delta']):.2f} abaixo do alvo")
        elif ms["recomendacao"] == "AGUARDAR":
            print(f"  [~] AGUARDAR — empresa boa, acima do preço alvo")
            print(f"      Faltam {ms['delta']:.2f} de queda para atingir {ms['preco_alvo']:.2f}")
            print(f"      Enquanto espera: capital vai para ETF Core (Protocolo Secção 5)")
        else:
            print(f"  [-] SOBREVALORIZADA — acima do preço justo")
            print(f"      Faltam {ms['delta']:.2f} de queda. Aguardar correção.")

    print()
    print(f"  Dados guardados em: {caminho_json}")
    print("  (Na próxima análise os valores aparecem preenchidos)")
    print("=" * 62)

    return res, ms


# =============================================================================
# PONTO DE ENTRADA STANDALONE
# =============================================================================

if __name__ == "__main__":
    print("=" * 62)
    print("  MÓDULO DE VALORIZAÇÃO — Quality Investor")
    print("  Usa pelo app: opcao [1] -> analisar -> valorizar")
    print("=" * 62)
    print()

    # Demo com NVO — simula dados já guardados
    guardado_demo = {
        "lpa": 23.03, "vpa": 43.63, "pl_medio_5a": 30.0,
        "us10y": 4.3, "tipo_empresa": "1",
        "g_graham": 10.0, "g_dcf": 12.0,
        "fcf_share": 13.26, "g_term": 2.5,
        "div_anual": 11.70, "g_div": 10.0,
        "pl_sector": 25.0, "preco_atual": 50.88,
    }

    wacc = calcular_wacc(guardado_demo["us10y"], "defensivo")
    lpa, vpa = guardado_demo["lpa"], guardado_demo["vpa"]

    va = {
        "Graham Modificado": graham_modificado(lpa, guardado_demo["g_graham"], guardado_demo["us10y"]),
        "DCF Simplificado":  dcf_simplificado(guardado_demo["fcf_share"], guardado_demo["g_dcf"], guardado_demo["g_term"], wacc),
        "DDM Gordon":        ddm_gordon(guardado_demo["div_anual"], wacc, guardado_demo["g_div"]),
    }
    vb = {
        "Numero Graham":    numero_graham(lpa, vpa),
        "Reversao Media":   reversao_media(lpa, guardado_demo["pl_medio_5a"]),
        "EPV Dinamico":     epv_dinamico(lpa, wacc),
        "Multiplos Sector": multiplos_sector(lpa, guardado_demo["pl_sector"]),
    }

    res = preco_justo_agregado(va, vb)
    ms  = margem_seguranca(guardado_demo["preco_atual"], res["preco_justo"])

    print(f"  Demo NVO — WACC: {wacc}%")
    print(f"  Etapa A: {va}")
    print(f"  Etapa B: {vb}")
    print(f"  Preco Justo: {res['preco_justo']}")
    print(f"  Divergencia: {res['divergencia']}%  Red Flag: {res['red_flag']}")
    if ms:
        print(f"  Margem: {ms['margem_pct']:+.1f}%  Recomendacao: {ms['recomendacao']}")
        print(f"  Preco alvo (75%): {ms['preco_alvo']}")
    print("\nvalorizar.py END.")
