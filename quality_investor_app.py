# quality_investor_app.py

# IIA — Trabalho Prático | Ponto de Entrada Único do Sistema
# Autores: Rodrigo Silva (240000762), Guilherme Caçador (240000675)
#
# COMO CORRER:  py quality_investor_app.py
#
# MENU PRINCIPAL:
#   [1] ANALISAR EMPRESA
#         [1.1] Input manual  [1.2] Selecionar JSON  [1.3] Extrair de PDF/imagem
#   [2] GERIR DATASET
#         [2.1] Gerar novo dataset  [2.2] Ver estatísticas
#   [3] MODELOS DE ML
#         [3.1] Estatísticas MLP   [3.2] Comparação KNN vs MLP
#   [4] SAIR


import sys, os, json, glob
import numpy as np
from sklearn import model_selection
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier

from quality_investor_classifier import (
    carregar_dataset_mais_recente, preparar_dados, normalizar_dados, treinar_modelo, # ← faltava normalizar_dados
    aplicar_kill_switches, gerar_decisao_final,
    CLASS_NAMES, FEATURE_NAMES,
)


# ESTADO GLOBAL DA SESSÃO

class Estado:
    modelo=None; scaler=None; X_test=None; y_test=None; accuracy=None; df=None
E = Estado()


# UTILITÁRIOS DE APRESENTAÇÃO

L = 62
def sep(c="="): print(c*L)
def tit(t):
    sep(); print(t.center(L)); sep()
def cab(t):
    os.system("cls" if os.name=="nt" else "clear"); tit(f"  {t}  ")
def pausa(m="\n  Prima Enter para continuar..."): input(m)
def barra(p,w=24): return "["+"#"*int(p*w)+"."*(w-int(p*w))+"]"
def sim_cls(n): return {"REJEITADA":"[X]","FRACA":"[-]","RAZOAVEL":"[~]",
                         "MUITO_BOA":"[+]","EXCELENTE":"[*]"}.get(n,"[ ]")


# CAMPOS DE INPUT

CAMPOS = [
    {"k":"pe_ratio",        "l":"P/L (Price-to-Earnings)",              "mn":0.0,  "mx":200.0,"t":"float","a":"Ex: 25.0  |  Tech:15-30  Banca:8-12"},
    {"k":"roe",             "l":"ROE — Return on Equity (%)",            "mn":-100.,"mx":200.0,"t":"float","a":"Ex: 18.5  |  Bom:>15%  Fraco:<8%"},
    {"k":"roic",            "l":"ROIC — Return on Invested Capital (%)","mn":-100.,"mx":200.0,"t":"float","a":"Ex: 14.0  |  Bom:>15%  Fraco:<8%"},
    {"k":"net_margin",      "l":"Margem Liquida (%)",                    "mn":-100.,"mx":100.0,"t":"float","a":"Ex: 22.0  |  Excelente:>20%  Fraca:<5%"},
    {"k":"debt_ebitda",     "l":"Divida / EBITDA",                       "mn":0.0,  "mx":20.0, "t":"float","a":"Ex: 1.5  |  Kill Switch: >4.0x"},
    {"k":"beta",            "l":"Beta (volatilidade vs mercado)",         "mn":0.0,  "mx":5.0,  "t":"float","a":"Ex: 0.85  |  Kill Switch:>1.5  Alta Convicao:<1.0"},
    {"k":"revenue_growth",  "l":"Crescimento de Receita anual (%)",       "mn":-50.0,"mx":200.0,"t":"float","a":"Ex: 12.0  |  Negativo = empresa em declinio"},
    {"k":"fcf_positive",    "l":"Free Cash Flow positivo? (1=Sim 0=Nao)","mn":0,    "mx":1,    "t":"int",  "a":"FCF = Caixa Operacional - CapEx"},
    {"k":"fco_negative_yrs","l":"Anos consecutivos de FCO negativo",      "mn":0,    "mx":20,   "t":"int",  "a":"Kill Switch se >= 2 anos (v3.6)"},
    {"k":"shares_dilution", "l":"Diluicao de acoes em 3 anos (%)",       "mn":-50.0,"mx":100.0,"t":"float","a":"Kill Switch:>10%  Negativo=recompras(bom)"},
    {"k":"moat_score",      "l":"Moat Score (0=Nenhum 1=Narrow 2=Wide)", "mn":0,    "mx":2,    "t":"int",  "a":"Switching/Network/Intangibles/CostAdv/Scale"},
    {"k":"goodwill_ratio",  "l":"Goodwill / Ativos Totais (%)",          "mn":0.0,  "mx":100.0,"t":"float","a":"Kill Switch:>50%  Risco de impairment"},
]

def pedir_val(c):
    while True:
        print(f"\n  {c['l']}")
        print(f"  Ajuda : {c['a']}")
        print(f"  Limite: [{c['mn']} a {c['mx']}]", end="  ")
        e = input("Valor (ou 'q'): ").strip()
        if e.lower()=="q": return None
        try:
            v = int(e) if c["t"]=="int" else float(e.replace(",","."))
        except ValueError:
            print(f"  [ERRO] Numero {c['t']} obrigatorio."); continue
        if not (c["mn"]<=v<=c["mx"]):
            print(f"  [ERRO] Fora do intervalo [{c['mn']},{c['mx']}]."); continue
        return v

def pedir_nome():
    while True:
        n = input("\n  Nome da empresa (ou 'q'): ").strip()
        if n.lower()=="q": return None
        if n: return n
        print("  [ERRO] Nome vazio.")


# APRESENTAÇÃO DE RESULTADO

def _interpretar_metrica(chave, valor):
    """Devolve uma nota interpretativa para cada métrica financeira."""
    notas = {
        "pe_ratio":        lambda v: "sem informacao" if v <= 0 else ("baixo — potencialmente subavaliada" if v < 15 else ("razoavel" if v < 25 else ("elevado" if v < 40 else "muito elevado — cuidado"))),
        "roe":             lambda v: "negativo — empresa destroi valor" if v < 0 else ("fraco (<9%)" if v < 9 else ("razoavel (9-14%)" if v < 15 else ("bom (15-20%)" if v < 20 else ("excelente (>20%)" if v < 60 else "muito alto — verificar recompras")))),
        "roic":            lambda v: "negativo" if v < 0 else ("fraco (<8%)" if v < 8 else ("razoavel (8-15%)" if v < 15 else "bom (>15%) — boa alocacao de capital")),
        "net_margin":      lambda v: "negativo — empresa com prejuizo" if v < 0 else ("fraca (<5%)" if v < 5 else ("razoavel (5-15%)" if v < 15 else "boa (>15%)")),
        "debt_ebitda":     lambda v: "excelente — quase sem divida" if v < 1 else ("saudavel (<2x)" if v < 2 else ("aceitavel (2-3x)" if v < 3 else ("elevado (3-4x)" if v < 4 else "KILL SWITCH: >4x — divida excessiva"))),
        "beta":            lambda v: "muito baixa volatilidade (<0.7)" if v < 0.7 else ("baixa volatilidade — alta convicao" if v < 1.0 else ("mercado (=1.0)" if v < 1.2 else ("acima do mercado" if v < 1.5 else "KILL SWITCH: >1.5 — muito volatil"))),
        "revenue_growth":  lambda v: "negativo — empresa a encolher" if v < 0 else ("estagnado (<2%)" if v < 2 else ("moderado (2-10%)" if v < 10 else "forte (>10%)")),
        "fcf_positive":    lambda v: "SIM — gera caixa livre" if v >= 1 else "NAO — nao gera caixa livre",
        "fco_negative_yrs":lambda v: "zero anos — FCO sempre positivo" if v == 0 else ("1 ano negativo — atencao" if v == 1 else ("KILL SWITCH: >= 2 anos consecutivos negativos" if v >= 2 else "")),
        "shares_dilution": lambda v: "recompras — sinal positivo para accionistas" if v < 0 else ("diluicao minima (<3%)" if v < 3 else ("diluicao moderada (3-10%)" if v < 10 else "KILL SWITCH: >10% — diluicao excessiva")),
        "moat_score":      lambda v: "Sem Moat — sem vantagem competitiva" if v == 0 else ("Narrow Moat — vantagem moderada" if v == 1 else "Wide Moat — vantagem competitiva forte e duradoura"),
        "goodwill_ratio":  lambda v: "baixo (<20%) — balanco solido" if v < 20 else ("moderado (20-50%)" if v < 50 else "KILL SWITCH: >50% — risco de imparidade"),
    }
    fn = notas.get(chave)
    return fn(valor) if fn else ""

def mostrar_resultado(nome, metricas):
    rej, razoes = aplicar_kill_switches(metricas)
    sep(); print(f"  RESULTADO: {nome}"); sep()

    # ── DADOS ANALISADOS ────────────────────────────────────────────
    print("\n  DADOS ANALISADOS")
    sep("-")
    labels = {
        "pe_ratio":         "PE Ratio              ",
        "roe":              "ROE                   ",
        "roic":             "ROIC                  ",
        "net_margin":       "Margem Liquida        ",
        "debt_ebitda":      "Divida / EBITDA       ",
        "beta":             "Beta                  ",
        "revenue_growth":   "Crescimento Receita   ",
        "fcf_positive":     "FCF Positivo          ",
        "fco_negative_yrs": "FCO Neg. Consecutivos ",
        "shares_dilution":  "Diluicao Acoes (3a)  ",
        "moat_score":       "Moat Score            ",
        "goodwill_ratio":   "Goodwill / Ativos    ",
    }
    unidades = {
        "pe_ratio": "x", "roe": "%", "roic": "%", "net_margin": "%",
        "debt_ebitda": "x", "beta": "", "revenue_growth": "%",
        "fcf_positive": "", "fco_negative_yrs": " anos",
        "shares_dilution": "%", "moat_score": "", "goodwill_ratio": "%",
    }
    for chave in FEATURE_NAMES:
        val   = metricas.get(chave, 0)
        label = labels.get(chave, chave)
        uni   = unidades.get(chave, "")
        nota  = _interpretar_metrica(chave, val)
        # Formatar valor
        if isinstance(val, float):
            val_str = f"{val:>8.2f}{uni}"
        else:
            val_str = f"{val:>8}{uni}"
        # Destacar kill switches
        ks_flag = "  [!]" if "KILL SWITCH" in nota else "     "
        print(f"  {label}: {val_str}   {nota}{ks_flag}")
    sep("-")

    # ── CAMADA 1 ─────────────────────────────────────────────────────
    print("\n  CAMADA 1 — Kill Switches")
    sep("-")
    if rej:
        print("  Estado : REPROVADA")
        for r in razoes: print(f"  [KS] {r}")
        print(); sep()
        print("  ACAO FINAL: NAO INVESTIR"); sep(); return

    print("  Estado : PASSOU (todos os 5 kill switches OK)")

    # ── CAMADA 2 ─────────────────────────────────────────────────────
    print("\n  CAMADA 2 — Modelo ML (MLP)")
    sep("-")
    x      = np.array([[metricas.get(f,0) for f in FEATURE_NAMES]])
    xn     = E.scaler.transform(x)
    cl     = E.modelo.predict(xn)[0]
    probs  = E.modelo.predict_proba(xn)[0]
    nc     = CLASS_NAMES[cl]
    print(f"  Classificacao: {sim_cls(nc)} {nc}\n")
    for i,(n2,p) in enumerate(zip(CLASS_NAMES,probs)):
        m = " <-- prevista" if i==cl else ""
        print(f"    {n2:12s} {barra(p)} {p:5.1%}{m}")

    # ── CAMADA 3 ─────────────────────────────────────────────────────
    print("\n  CAMADA 3 — Decisao Final")
    sep("-")
    d = gerar_decisao_final(cl, metricas)
    print(f"  Acao         : {d['accao']}")
    print(f"  Limite posicao: {d['limite_posicao']} do portfolio")
    print(f"  Justificacao  : {d['justificacao']}")
    if d["acAWao"]=="COMPRAR":
        print("\n  Para calcular o Preco Justo: menu [4] -> Valorizar empresa.")
    sep()


# LISTAR JSONs

def listar_jsons():
    cands = glob.glob("*.json")+glob.glob("exemplos/*.json")+glob.glob("exemplo_*.json")
    res = []
    for c in sorted(set(cands)):
        if os.path.basename(c).startswith("quality_dataset"): continue
        try:
            with open(c,encoding="utf-8") as f: d=json.load(f)
            res.append({"c":c,"tk":d.get("ticker",""),"nm":d.get("nome",c),
                        "dt":d.get("data_extracao",""),"v":len(d.get("historico",[]))})
        except: res.append({"c":c,"tk":"","nm":os.path.basename(c),"dt":"","v":0})
    return res


# MENU 1 — ANALISAR EMPRESA
def menu_analisar():
    while True:
        cab("ANALISAR EMPRESA")
        print("\n  [1] Input manual (campo a campo)")
        print("  [2] Selecionar empresa (JSON)")
        print("  [3] Extrair dados de PDF ou imagem")
        print("  [0] Voltar\n"); sep("-")
        op = input("  Opcao: ").strip()
        if op=="1": analisar_manual()
        elif op=="2": analisar_json()
        elif op=="3": extrair_ficheiros()
        elif op=="0": return

def analisar_manual():
    cab("ANALISE MANUAL")
    print("\n  Escreve 'q' em qualquer campo para cancelar.\n")
    nome = pedir_nome()
    if not nome: return
    m = {}
    for c in CAMPOS:
        v = pedir_val(c)
        if v is None: return
        m[c["k"]] = v
    print("\n"); sep("-"); print("  RESUMO:"); sep("-")
    for c in CAMPOS: print(f"  {c['l']:42s}: {m[c['k']]}")
    pausa("\n  Prima Enter para analisar...")
    mostrar_resultado(nome, m)
    pausa()

def analisar_json():
    while True:
        cab("SELECCIONAR JSON")
        js = listar_jsons()
        if not js:
            print("\n  Nenhum JSON encontrado.")
            print("  Usa a opcao [3] para extrair dados de PDFs.")
            pausa(); return
        print("\n  Empresas disponiveis:\n")
        for i,item in enumerate(js,1):
            tk  = f"[{item['tk']}]" if item['tk'] else "[---]"
            dt  = f"  {item['dt']}" if item['dt'] else ""
            vs  = f" | v{item['v']+1}" if item['v']>0 else ""
            print(f"    [{i}] {tk:8s} {item['nm'][:38]:38s}{dt}{vs}")
        print(f"\n    [0] Voltar"); sep("-")
        e = input("  Escolhe: ").strip()
        if e in("0","q"): return
        try:
            idx = int(e)
            if not (1<=idx<=len(js)): raise ValueError
        except ValueError:
            print(f"  [ERRO] Numero entre 0 e {len(js)}."); pausa(); continue
        try:
            with open(js[idx-1]["c"],encoding="utf-8") as f: d=json.load(f)
            nome_e = d.get("nome","Empresa")
            mostrar_resultado(nome_e, d.get("metricas",{}))
        except Exception as ex:
            print(f"\n  [ERRO] {ex}")
        pausa("\n  Prima Enter para analisar outro ou voltar...")

# Pasta raiz onde o utilizador coloca os dados brutos das empresas
PASTA_DADOS = "DadosEmpresasBrutos"
EXTS_SUPORTADAS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp"}



def _configurar_tesseract_ocr():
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

def _ler_texto_ficheiro(caminho):
    """
    Lê o texto de um PDF ou imagem.
    Retorna string vazia se não conseguir extrair.
    """
    ext = os.path.splitext(caminho)[1].lower()
    texto = ""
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
        elif ext in {".png",".jpg",".jpeg",".webp",".bmp"}:
            try:
                import pytesseract
                from PIL import Image, ImageEnhance
                _configurar_tesseract_ocr()
                img = Image.open(caminho).convert("L")
                img = ImageEnhance.Contrast(img).enhance(2.0)
                texto = pytesseract.image_to_string(img, config="--psm 6")
            except ImportError:
                pass
    except Exception:
        pass
    return texto


def _identificar_ticker_do_conteudo(texto):
    """
    Lê o conteúdo de um PDF/imagem e tenta identificar o ticker e nome
    da empresa a partir do texto extraído.

    Procura padrões comuns do stockanalysis.com e outros sites financeiros.
    Devolve (ticker, nome) ou (None, None) se não encontrar.
    """
    import re
    ticker, nome = None, None

    # Padrão 1: "Nome da Empresa (NYSE:NVO)" ou "Nome (NVO)"
    m = re.search(
        r"([A-Z][A-Za-z\s&/,.'-]+(?:A/S|Inc|Corp|Ltd|PLC|SA|AG|SE|AS)?)"
        r"\s*\((?:[A-Z]{2,6}:)?([A-Z]{1,6})\)",
        texto
    )
    if m:
        nome   = m.group(1).strip()
        ticker = m.group(2).strip()

    # Padrão 2: "NYSE: NVO" / "CPH:PNDORA" / "NASDAQ: MSFT"
    if not ticker:
        m = re.search(
            r"(?:NYSE|NASDAQ|CPH|XETR|LSE|EURONEXT)\s*[:\-]\s*([A-Z]{1,6})",
            texto
        )
        if m: ticker = m.group(1).strip()

    # Padrão 3: "Ticker Symbol  NVO" (stockanalysis.com profile)
    if not ticker:
        m = re.search(r"Ticker Symbol\s+([A-Z]{1,6})", texto)
        if m: ticker = m.group(1).strip()

    # Padrão 4: nome da empresa no topo (primeira linha não vazia)
    if not nome and ticker:
        linhas = [l.strip() for l in texto.split("\n") if l.strip()]
        if linhas:
            nome = linhas[0][:60]

    return ticker, nome


def listar_empresas_em_pasta():
    """
    Varre DadosEmpresasBrutos e agrupa ficheiros por empresa.

    Prioridade de identificação:
      1. Subpastas com nome do ticker  → DadosEmpresasBrutos/NVO/
      2. Prefixo no nome do ficheiro   → NVO_ratios.pdf
      3. Conteúdo do ficheiro          → lê o PDF/imagem e extrai o ticker

    Ficheiros da mesma empresa (mesmo ticker) são agrupados juntos,
    independentemente do nome do ficheiro.
    """
    if not os.path.isdir(PASTA_DADOS):
        return []

    empresas = {}   # ticker → {"ticker", "nome", "ficheiros", "fonte"}

    # --- Estrutura A: subpastas ---
    for item in sorted(os.listdir(PASTA_DADOS)):
        caminho_item = os.path.join(PASTA_DADOS, item)
        if not os.path.isdir(caminho_item): continue
        ticker = item.upper()
        ficheiros = [
            os.path.join(caminho_item, f)
            for f in sorted(os.listdir(caminho_item))
            if os.path.splitext(f)[1].lower() in EXTS_SUPORTADAS
        ]
        if ficheiros:
            empresas[ticker] = {
                "ticker": ticker, "nome": ticker,
                "ficheiros": ficheiros, "fonte": "subpasta"
            }

    # --- Estrutura B e C: ficheiros na raiz ---
    ficheiros_raiz = [
        os.path.join(PASTA_DADOS, f)
        for f in sorted(os.listdir(PASTA_DADOS))
        if os.path.isfile(os.path.join(PASTA_DADOS, f))
        and os.path.splitext(f)[1].lower() in EXTS_SUPORTADAS
    ]

    for caminho_f in ficheiros_raiz:
        nome_f = os.path.basename(caminho_f)
        ext    = os.path.splitext(nome_f)[1].lower()

        # Tentar pelo nome primeiro (prefixo antes de _ ou -)
        # Ignorar se o prefixo parece um GUID (comprimento > 10 ou tem só hex)
        import re as _re
        nome_sem_ext = os.path.splitext(nome_f)[0]

        ticker_encontrado = None
        nome_encontrado   = None

        # --- Estratégia 1: ticker no nome do ficheiro ---
        # Procurar padrões como: quote-cph-PNDORA, quote-NVO, -NVO-, _NVO_
        # Tickers: 1-6 letras maiúsculas, opcionalmente precedidas de exchange

        # Padrão A: stockanalysis.com usa "quote-EXCHANGE-TICKER" ou "quote-TICKER"
        # Ex: quote-cph-PNDORA, quote-NVO, quote-nyse-NVO
        m = _re.search(r"quote-(?:[a-z]{2,6}-)?([A-Za-z]{1,6})", nome_sem_ext)
        if m:
            candidato = m.group(1).upper()
            nao_tickers = {"FINANCIALS","INCOME","BALANCE","CASH","RATIOS",
                           "STATS","QUOTE","STOCKANALYSIS","SCREENCAPTURE"}
            if candidato not in nao_tickers:
                ticker_encontrado = candidato

        # Padrão B: ticker no início do nome (ex: nvo1, nvo2, NVO_ratios, PNDORA_cashflow)
        # Apanha: prefixo de letras antes de dígitos ou separadores
        if not ticker_encontrado:
            m_prefixo = _re.match(r"^([A-Za-z]{2,6})(?:\d|[-_ ]|$)", nome_sem_ext)
            if m_prefixo:
                candidato = m_prefixo.group(1).upper()
                palavras_excluir = {
                    "PDF","PNG","JPG","IMG","DOC","TTM","FY","YOY","EPS",
                    "PE","PB","ROE","ROA","FCF","ETF","SXR","DKK","USD",
                    "CPH","NYSE","AM","PM","CET","EDT","SCREEN","CAPTURE",
                }
                if candidato not in palavras_excluir:
                    ticker_encontrado = candidato

        # Padrão C: ticker entre separadores (ex: _NVO_, -NVO-)
        if not ticker_encontrado:
            partes = _re.split(r"[-_]", nome_sem_ext)
            for parte in partes:
                if _re.match(r"^[A-Z]{2,6}$", parte.upper()) and 2 <= len(parte) <= 6:
                    palavras_excluir = {
                        "PDF","PNG","JPG","IMG","DOC","TTM","FY","YOY","EPS",
                        "PE","PB","ROE","ROA","FCF","ETF","SXR","DKK","USD",
                        "CPH","NYSE","AM","PM","CET","EDT",
                    }
                    if parte.upper() not in palavras_excluir:
                        ticker_encontrado = parte.upper()
                        break

        # --- Estratégia 2: GUID real (só hex, 8+ chars) → ler conteúdo ---
        eh_guid_real = bool(_re.match(
            r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
            nome_sem_ext, _re.IGNORECASE
        ))

        if not ticker_encontrado:
            print(f"  [~] A identificar empresa em {nome_f}...")
            texto = _ler_texto_ficheiro(caminho_f)
            if texto:
                ticker_encontrado, nome_encontrado = _identificar_ticker_do_conteudo(texto)

        if not ticker_encontrado:
            ticker_encontrado = f"SEM_TICKER_{len(empresas)}"

        if ticker_encontrado not in empresas:
            empresas[ticker_encontrado] = {
                "ticker":    ticker_encontrado,
                "nome":      nome_encontrado or ticker_encontrado,
                "ficheiros": [],
                "fonte":     "conteudo" if eh_guid_real else "nome"
            }
        elif nome_encontrado and empresas[ticker_encontrado]["nome"] == ticker_encontrado:
            empresas[ticker_encontrado]["nome"] = nome_encontrado

        empresas[ticker_encontrado]["ficheiros"].append(caminho_f)

    return list(empresas.values())


def extrair_ficheiros():
    while True:
        cab("EXTRAIR DE PDF / IMAGEM")

        # Verificar se a pasta existe
        if not os.path.isdir(PASTA_DADOS):
            print(f"\n  Pasta '{PASTA_DADOS}' nao encontrada.")
            print(f"  Cria a pasta em:")
            print(f"  {os.path.abspath(PASTA_DADOS)}")
            print()
            print("  Estrutura recomendada:")
            print(f"  {PASTA_DADOS}/")
            print(f"    NVO/          <- subpasta com o ticker")
            print(f"      ratios.pdf")
            print(f"      cashflow.pdf")
            print(f"      income.pdf")
            print(f"    PNDORA/")
            print(f"      ...")
            print()
            print("  Ou coloca os ficheiros directamente em DadosEmpresasBrutos/")
            print("  com o ticker como prefixo do nome: NVO_ratios.pdf")
            if input("\n  Criar a pasta agora? [s/n]: ").strip().lower() == "s":
                os.makedirs(PASTA_DADOS)
                # Criar subpasta de exemplo
                os.makedirs(os.path.join(PASTA_DADOS, "EXEMPLO"), exist_ok=True)
                print(f"  Pasta criada: {os.path.abspath(PASTA_DADOS)}")
                print("  Coloca os teus PDFs/imagens e volta a esta opcao.")
            pausa(); return

        # Listar empresas disponíveis
        empresas = listar_empresas_em_pasta()

        if not empresas:
            print(f"\n  Nenhum ficheiro encontrado em '{PASTA_DADOS}'.")
            print(f"  Formatos suportados: PDF, PNG, JPG, JPEG, WEBP")
            print()
            print("  Estrutura esperada (escolhe uma):")
            print(f"  A) {PASTA_DADOS}/NVO/ratios.pdf  (subpasta por ticker)")
            print(f"  B) {PASTA_DADOS}/NVO_ratios.pdf  (ticker como prefixo)")
            pausa(); return

        print(f"\n  Empresas encontradas em '{PASTA_DADOS}':\n")
        for i, emp in enumerate(empresas, 1):
            n_fich = len(emp["ficheiros"])
            fonte  = f"({emp['fonte']})"
            print(f"    [{i}] {emp['ticker']:10s} — {n_fich} ficheiro(s)  {fonte}")
            for f in emp["ficheiros"]:
                print(f"         {os.path.basename(f)}")

        print(f"\n    [0] Voltar")
        print(f"    [T] Introduzir caminho manualmente")
        sep("-")
        entrada = input("  Escolhe empresa ou opcao: ").strip()

        if entrada in ("0", "q"):
            return

        # Modo manual — introduzir caminhos um a um
        if entrada.upper() == "T":
            print("\n  Introduz os caminhos (linha em branco para terminar):\n")
            caminhos = []
            while True:
                e = input(f"  Ficheiro {len(caminhos)+1}: ").strip()
                if not e: break
                if os.path.isfile(e):
                    caminhos.append(e)
                    print(f"  [OK] {os.path.basename(e)}")
                else:
                    print(f"  [ERRO] Nao encontrado: {e}")
            if not caminhos:
                print("  Nenhum ficheiro."); pausa(); continue
            _processar_e_analisar(caminhos)
            continue

        # Seleccionar empresa da lista
        try:
            idx = int(entrada)
            if not (1 <= idx <= len(empresas)):
                raise ValueError
        except ValueError:
            print(f"  [ERRO] Opcao invalida."); pausa(); continue

        emp = empresas[idx - 1]
        print(f"\n  A processar {len(emp['ficheiros'])} ficheiro(s) de {emp['ticker']}...")
        _processar_e_analisar(emp["ficheiros"])


def _processar_e_analisar(caminhos):
    """Chama o extractor e oferece análise imediata do resultado."""
    try:
        from extrair_financeiros import processar
        cj = processar(caminhos, interactivo=True)
        if cj:
            print(f"\n  JSON guardado: {cj}")
            if input("  Analisar agora? [s/n]: ").strip().lower() == "s":
                with open(cj, encoding="utf-8") as f:
                    d = json.load(f)
                nome_e = d.get("nome", "Empresa")
                mostrar_resultado(nome_e, d.get("metricas", {}))
    except ImportError:
        print("\n  [ERRO] extrair_financeiros.py nao encontrado.")
    pausa()


# VALORIZAÇÃO (módulo de suporte pessoal)


def _oferecer_valorizacao(nome_empresa):
    """
    Após análise de qualidade, oferece calcular o preço justo.
    Só faz sentido se a empresa passou os kill switches e foi classificada
    como RAZOAVEL, MUITO_BOA ou EXCELENTE.
    """
    print()
    resp = input("  Calcular Preco Justo e Margem de Seguranca? [s/n]: ").strip().lower()
    if resp != "s":
        return
    try:
        from valorizar import menu_valorizar
        menu_valorizar(nome_empresa)
    except ImportError:
        print("  [ERRO] valorizar.txt.py nao encontrado na pasta do projecto.")
    except KeyboardInterrupt:
        print("\n  Valorizacao cancelada.")



# MENU 2 — GERIR DATASET

def menu_dataset_completo():
    while True:
        cab("DATASET")
        print(f"\n  Dataset actual: {len(E.df)} amostras\n")
        print("  [1] Gerar novo dataset")
        print("  [2] Analise de qualidade (distribuicao, outliers, correlacoes)")
        print("  [3] Data augmentation (Gaussian Noise, Jitter, Mixup)")
        print("  [0] Voltar\n"); sep("-")
        op = input("  Opcao: ").strip()
        if op=="1": gerar_dataset()
        elif op=="2": analise_qualidade()
        elif op=="3": data_augmentation()
        elif op=="0": return

def gerar_dataset():
    cab("GERAR DATASET")
    print("\n  Gera 1500 empresas sinteticas e re-treina o modelo.")
    if input("\n  Confirmas? [s/n]: ").strip().lower()!="s": return
    try:
        import generate_dataset as gd, importlib; importlib.reload(gd)
        df2,_,_ = gd.gerar_dataset_completo()
        print("\n  A re-treinar o modelo...")
        re_treinar(df2)
        print(f"  Novo modelo | Accuracy: {E.accuracy:.2%}")
    except Exception as ex: print(f"\n  [ERRO] {ex}")
    pausa()

def stats_dataset():
    cab("ESTATISTICAS DO DATASET")
    df = E.df
    print(f"\n  Amostras : {len(df)}")
    print(f"  Features : {len(FEATURE_NAMES)}")
    print(f"  Classes  : {len(CLASS_NAMES)}\n")
    print("  Distribuicao de classes:")
    for i,cn in enumerate(CLASS_NAMES):
        n   = len(df[df["quality_class"]==i])
        pct = n/len(df)*100
        bar = "#"*(n//4)
        print(f"    {cn:12s}: {n:4d} ({pct:5.1f}%)  {bar}")
    print(f"\n  {'Feature':25s} {'Min':>8} {'Media':>8} {'Max':>8}")
    sep("-")
    desc = df[FEATURE_NAMES].describe()
    for ft in FEATURE_NAMES:
        print(f"  {ft:25s} {desc.loc['min',ft]:8.2f} {desc.loc['mean',ft]:8.2f} {desc.loc['max',ft]:8.2f}")
    pausa()


# MENU 3 — MODELOS DE ML

def menu_modelos_completo():
    while True:
        cab("MODELOS DE ML")
        print(f"\n  Modelo activo: MLP | Accuracy: {E.accuracy:.2%}\n")
        print("  [1] Estatisticas do MLP (arquitectura, accuracy, matriz confusao)")
        print("  [2] Comparacao KNN vs MLP (mesmo dataset, mesmos conjuntos)")
        print("  [3] KNN — metricas de distancia (Euclidiana, Manhattan, Chebyshev)")
        print("  [0] Voltar\n"); sep("-")
        op = input("  Opcao: ").strip()
        if op=="1": stats_mlp()
        elif op=="2": knn_vs_mlp()
        elif op=="3": knn_distancias_rapido()
        elif op=="0": return

def stats_mlp():
    cab("ESTATISTICAS DO MLP")
    m = E.modelo
    print(f"\n  Arquitetura  : 12 entradas -> (128,64,32) -> 5 saidas")
    print(f"  Ativacao     : ReLU")
    print(f"  Otimizador   : Adam")
    print(f"  Iteracoes     : {m.n_iter_}")
    print(f"  Accuracy      : {E.accuracy:.2%}")
    print(f"  Amostras teste: {len(E.y_test)}")
    print("\n  MATRIZ DE CONFUSAO (linhas=real | colunas=prevista)\n")
    cm = confusion_matrix(E.y_test, m.predict(E.X_test))
    _cm(cm)
    print("\n  Diagonal = classificacoes correctas.")
    print("  Fora da diagonal = erros do modelo.")
    pausa()

def knn_vs_mlp():
    cab("KNN vs MLP")
    print("\n  A treinar KNN com varios valores de k...\n")
    X, y, _ = preparar_dados(E.df)
    # SPLIT ANTES DA NORMALIZAÇÃO
    Xtr_raw, Xte_raw, ytr, yte = model_selection.train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    # NORMALIZAR APÓS O SPLIT
    Xtr, Xte, _ = normalizar_dados(Xtr_raw, Xte_raw)

    res_knn = {}
    for k in [1,3,5,7,9]:
        knn = KNeighborsClassifier(n_neighbors=k,metric="minkowski",p=2)
        knn.fit(Xtr,ytr)
        yp  = knn.predict(Xte)
        acc = accuracy_score(yte,yp)
        res_knn[k] = {"yp":yp,"acc":acc}
        print(f"  KNN k={k}: {acc:.2%}")

    mk   = max(res_knn, key=lambda k: res_knn[k]["acc"])
    best = res_knn[mk]
    yp_mlp = E.modelo.predict(Xte)
    acc_mlp = accuracy_score(yte, yp_mlp)

    print(f"\n  {'Modelo':<20} {'Accuracy':>10}  {'Erros':>6}")
    sep("-")
    ek = sum(best["yp"]!=yte); em = sum(yp_mlp!=yte)
    print(f"  {'KNN (k='+str(mk)+')' :<20} {best['acc']:>10.2%}  {ek:>6}")
    print(f"  {'MLP':<20} {acc_mlp:>10.2%}  {em:>6}")
    venc = "MLP" if acc_mlp>=best["acc"] else f"KNN (k={mk})"
    print(f"\n  Vencedor: {venc}")

    ik = set(np.where(best["yp"]!=yte)[0])
    im = set(np.where(yp_mlp!=yte)[0])
    ambos = ik & im
    print(f"\n  Erros partilhados: {len(ambos)}")
    print(f"  So KNN erra      : {len(ik-im)}")
    print(f"  So MLP erra      : {len(im-ik)}")
    if ambos:
        print(f"\n  Casos dificeis para ambos:")
        print(f"  {'Real':12s}  {'KNN':12s}  {'MLP':12s}"); sep("-")
        for i in sorted(ambos):
            print(f"  {CLASS_NAMES[yte[i]]:12s}  {CLASS_NAMES[best['yp'][i]]:12s}  {CLASS_NAMES[yp_mlp[i]]:12s}")

    print(f"\n  MATRIZ DE CONFUSAO — KNN (k={mk}):")
    _cm(confusion_matrix(yte, best["yp"]))
    print(f"\n  MATRIZ DE CONFUSAO — MLP:")
    _cm(confusion_matrix(yte, yp_mlp))
    print(f"""
  CONCLUSAO:
  KNN: intuitivo, bom com classes bem separadas, lento na previsao.
  MLP: aprende relacoes nao-lineares, generaliza melhor com mais dados.
  O {venc} e mais adequado para este dataset.
  Com dados reais e ruidosos, o MLP tende a ser superior a longo prazo.
    """)
    pausa()

def _cm(cm):
    cab2 = "             "+"  ".join(f"{n[:5]:>5}" for n in CLASS_NAMES)
    print(f"  {cab2}")
    for i,row in enumerate(cm):
        print(f"  {CLASS_NAMES[i][:8]:10s}  "+"  ".join(f"{v:>5}" for v in row))


# MENU 4 — EXTRAS (fora do âmbito da UC)


def menu_extras():
    while True:
        cab("EXTRAS — fora do ambito da UC")
        print()
        print("  Estas funcionalidades nao fazem parte do programa de IIA.")
        print("  Sao ferramentas pessoais de apoio ao investimento.\n")
        print("  [1] Valorizar empresa (Graham, DCF, DDM, margem de seguranca)")
        print("  [2] Extrair dados de PDF ou imagem (OCR)")
        print("  [0] Voltar\n"); sep("-")
        op = input("  Opcao: ").strip()
        if op=="1": _valorizar_do_menu()
        elif op=="2": extrair_ficheiros()
        elif op=="0": return

def _valorizar_do_menu():
    """Valorizar uma empresa seleccionando primeiro o JSON."""
    cab("VALORIZAR EMPRESA")
    js = listar_jsons()
    if not js:
        print("\n  Nenhuma empresa carregada. Analisa primeiro na opcao [1].")
        pausa(); return
    print("\n  Selecciona a empresa a valorizar.txt:\n")
    for i,item in enumerate(js,1):
        tk = f"[{item['tk']}]" if item['tk'] else "[---]"
        print(f"    [{i}] {tk:8s} {item['nm'][:40]}")
    print(f"\n    [0] Voltar"); sep("-")
    e = input("  Escolhe: ").strip()
    if e in("0","q"): return
    try:
        idx = int(e)
        if not (1<=idx<=len(js)): raise ValueError
    except ValueError:
        print("  [ERRO] Opcao invalida."); pausa(); return
    try:
        with open(js[idx-1]["c"], encoding="utf-8") as f:
            d = json.load(f)
        from valorizar import menu_valorizar
        menu_valorizar(d.get("nome","Empresa"))
    except ImportError:
        print("  [ERRO] valorizar.txt.py nao encontrado.")
    except KeyboardInterrupt:
        print("\n  Cancelado.")
    pausa()



# FUNÇÕES DE ANÁLISE DE DATASET E AUGMENTATION (chamadas pelo menu [3])


def analise_qualidade():
    """Corre o script de análise de qualidade do dataset."""
    cab("ANALISE DE QUALIDADE DO DATASET")
    print()
    print("  A correr quality_dataset_analysis.py...")
    print("  (prima Ctrl+C para interromper)\n")
    sep("-")
    try:
        import quality_dataset_analysis  # importar e correr
    except KeyboardInterrupt:
        print("\n  Interrompido.")
    except Exception as ex:
        print(f"\n  [ERRO] {ex}")
        print("  Verifica se quality_dataset_analysis.py esta na pasta.")
    pausa()


def data_augmentation():
    """Corre o script de data augmentation."""
    cab("DATA AUGMENTATION")
    print()
    print("  A correr quality_dataset_augmentation.py...")
    print("  Gera variacoes realistas das amostras existentes.")
    print("  (prima Ctrl+C para interromper)\n")
    sep("-")
    try:
        import quality_dataset_augmentation
    except KeyboardInterrupt:
        print("\n  Interrompido.")
    except Exception as ex:
        print(f"\n  [ERRO] {ex}")
        print("  Verifica se quality_dataset_augmentation.py esta na pasta.")
    pausa()


def knn_distancias_rapido():
    """Resumo das métricas de distância KNN sem correr o script completo."""
    cab("KNN — METRICAS DE DISTANCIA")
    print()
    print("  A comparar metricas de distancia no conjunto de teste actual...\n")
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics   import accuracy_score
    from sklearn           import model_selection

    X, y, _ = preparar_dados(E.df)
    Xtr_raw, Xte_raw, ytr, yte = model_selection.train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    Xtr, Xte, _ = normalizar_dados(Xtr_raw, Xte_raw)

    configs = [
        ("Euclidiana k=1",  1, "minkowski", 2, "uniform"),
        ("Euclidiana k=3",  3, "minkowski", 2, "uniform"),
        ("Euclidiana k=5",  5, "minkowski", 2, "uniform"),
        ("Manhattan  k=5",  5, "minkowski", 1, "uniform"),
        ("Chebyshev  k=5",  5, "chebyshev", 2, "uniform"),
        ("Eucl. Weighted k=5", 5, "minkowski", 2, "distance"),
    ]

    print(f"  {'Configuracao':25s} {'Accuracy':>10}  {'Erros':>6}")
    sep("-")
    melhor_acc = 0
    melhor_nome = ""
    for nome, k, metric, p, weights in configs:
        params = {"n_neighbors":k,"metric":metric,"weights":weights,"algorithm":"auto"}
        if metric == "minkowski": params["p"] = p
        knn = KNeighborsClassifier(**params)
        knn.fit(Xtr,ytr)
        yp  = knn.predict(Xte)
        acc = accuracy_score(yte,yp)
        err = sum(yp!=yte)
        print(f"  {nome:25s} {acc:10.2%}  {err:6d}")
        if acc > melhor_acc:
            melhor_acc = acc; melhor_nome = nome

    print()
    print(f"  Melhor: {melhor_nome} ({melhor_acc:.2%})")
    print()
    print("  Para analise completa: py quality_knn_distancias.py")
    pausa()


# ARRANQUE

def re_treinar(df=None):
    if df is None:
        df = carregar_dataset_mais_recente(pasta="datasets")
    E.df = df
    X, y, _ = preparar_dados(df)
    Xtr, Xte, ytr, yte = model_selection.train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    Xtr, Xte, scaler = normalizar_dados(Xtr, Xte)  # ← 'scaler', não 'sc'
    mod = treinar_modelo(Xtr, ytr)
    E.modelo = mod
    E.scaler = scaler           # ← usar 'scaler'
    E.X_test = Xte
    E.y_test = yte
    E.accuracy = accuracy_score(yte, mod.predict(Xte))

def arrancar():
    os.system("cls" if os.name=="nt" else "clear")
    tit("  QUALITY INVESTOR — A ARRANCAR  ")
    print()
    print("  [1/3] A carregar dataset...")
    try:
        df = carregar_dataset_mais_recente(pasta="datasets")
    except FileNotFoundError:
        print("  Dataset nao encontrado. A gerar automaticamente...")
        import generate_dataset as gd
        df,_,_ = gd.gerar_dataset_completo()
    print(f"         {len(df)} amostras | {len(FEATURE_NAMES)} features")
    print("  [2/3] A normalizar e dividir treino/teste...")
    print("  [3/3] A treinar modelo MLP...")
    re_treinar(df)
    print(f"         Accuracy: {E.accuracy:.2%}")
    print(); sep()
    print("  Sistema pronto.".center(L)); sep()
    pausa("\n  Prima Enter para entrar no menu...")


# MENU PRINCIPAL

def menu_principal():
    while True:
        os.system("cls" if os.name=="nt" else "clear")
        tit("  QUALITY INVESTOR — Sistema de Apoio a Decisao  ")
        print(f"\n  Modelo MLP activo | Accuracy: {E.accuracy:.2%}\n")
        print("  --- MODELOS DE MACHINE LEARNING ---")
        print("  [1] Analisar empresa (classificacao ML)")
        print("      Kill switches + KNN/MLP + decisao final\n")
        print("  [2] Modelos de ML")
        print("      Estatisticas MLP | Comparacao KNN vs MLP | Distancias\n")
        print("  [3] Dataset")
        print("      Gerar | Analise de qualidade | Data augmentation\n")
        print("  [4] Extras (fora do ambito da UC)")
        print("      Valorizar empresa | Extrair dados de PDF/imagem\n")
        print("  [5] Sair\n"); sep("-")
        op = input("  Opcao [1-5]: ").strip()
        if op=="1": menu_analisar()
        elif op=="2": menu_modelos_completo()
        elif op=="3": menu_dataset_completo()
        elif op=="4": menu_extras()
        elif op=="5": os.system("cls" if os.name=="nt" else "clear"); print("\n  Quality Investor encerrado.\n"); sys.exit(0)
        else: print("\n  [ERRO] Opcao invalida."); pausa()

if __name__=="__main__":
    arrancar()
    menu_principal()