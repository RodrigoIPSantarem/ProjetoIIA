# gerar_enunciado_e_exemplos.py
# Gera o enunciado PDF do trabalho e os ficheiros JSON de demonstração.
# Corre este ficheiro uma vez — não faz parte do sistema de investimento.

import json
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak
)
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT

# =============================================================================
# ESTILOS
# =============================================================================

def criar_estilos():
    base = getSampleStyleSheet()

    titulo_principal = ParagraphStyle(
        "TituloPrincipal",
        parent=base["Title"],
        fontSize=20,
        spaceAfter=6,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#1a1a2e"),
    )
    subtitulo = ParagraphStyle(
        "Subtitulo",
        parent=base["Normal"],
        fontSize=11,
        spaceAfter=4,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#444444"),
    )
    secao = ParagraphStyle(
        "Secao",
        parent=base["Heading1"],
        fontSize=13,
        spaceBefore=16,
        spaceAfter=6,
        textColor=colors.HexColor("#1a1a2e"),
        borderPad=2,
    )
    subsecao = ParagraphStyle(
        "Subsecao",
        parent=base["Heading2"],
        fontSize=11,
        spaceBefore=10,
        spaceAfter=4,
        textColor=colors.HexColor("#2d4059"),
    )
    corpo = ParagraphStyle(
        "Corpo",
        parent=base["Normal"],
        fontSize=10,
        leading=15,
        spaceAfter=6,
        alignment=TA_JUSTIFY,
    )
    item = ParagraphStyle(
        "Item",
        parent=base["Normal"],
        fontSize=10,
        leading=14,
        leftIndent=16,
        spaceAfter=3,
    )
    codigo = ParagraphStyle(
        "Codigo",
        parent=base["Code"],
        fontSize=9,
        leading=13,
        leftIndent=20,
        backColor=colors.HexColor("#f4f4f4"),
        spaceAfter=6,
    )
    rodape = ParagraphStyle(
        "Rodape",
        parent=base["Normal"],
        fontSize=8,
        alignment=TA_CENTER,
        textColor=colors.grey,
    )
    return {
        "titulo": titulo_principal,
        "subtitulo": subtitulo,
        "secao": secao,
        "subsecao": subsecao,
        "corpo": corpo,
        "item": item,
        "codigo": codigo,
        "rodape": rodape,
    }


# =============================================================================
# CONTEÚDO DO ENUNCIADO
# =============================================================================

def construir_conteudo(s):
    """Monta todos os elementos do documento numa lista para o reportlab."""
    doc = []

    # --- Cabeçalho ---
    doc.append(Spacer(1, 0.5 * cm))
    doc.append(Paragraph("Introdução à Inteligência Artificial", s["subtitulo"]))
    doc.append(Paragraph("Licenciatura em Engenharia Informática — ESGTS / IPS", s["subtitulo"]))
    doc.append(Spacer(1, 0.3 * cm))
    doc.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor("#1a1a2e")))
    doc.append(Spacer(1, 0.4 * cm))

    doc.append(Paragraph(
        "Sistema de Apoio à Decisão de Investimento",
        s["titulo"]
    ))
    doc.append(Paragraph("Protocolo Quality — Classificação de Activos por ML", s["subtitulo"]))
    doc.append(Spacer(1, 0.3 * cm))
    doc.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cccccc")))
    doc.append(Spacer(1, 0.5 * cm))

    # Tabela de autores e metadados
    dados_meta = [
        ["Autores",    "Rodrigo Silva (240000762)   |   Guilherme Caçador (240000675)"],
        ["Docente",    "Prof. Artur Marques"],
        ["Disciplina", "Introdução à Inteligência Artificial (IIA)"],
        ["Ano lectivo","2025 / 2026"],
        ["Data",       "Maio de 2026"],
    ]
    tabela_meta = Table(dados_meta, colWidths=[3.5 * cm, 13 * cm])
    tabela_meta.setStyle(TableStyle([
        ("FONTNAME",    (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME",    (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE",    (0, 0), (-1, -1), 10),
        ("TEXTCOLOR",   (0, 0), (0, -1), colors.HexColor("#1a1a2e")),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
        ("TOPPADDING",  (0, 0), (-1, -1), 4),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1),
         [colors.HexColor("#f0f4ff"), colors.white]),
    ]))
    doc.append(tabela_meta)
    doc.append(Spacer(1, 0.6 * cm))

    # --- 1. Descrição ---
    doc.append(Paragraph("1. Descrição do Trabalho", s["secao"]))
    doc.append(Paragraph(
        "Este trabalho desenvolve um sistema de apoio à decisão de investimento em acções, "
        "baseado em técnicas de Inteligência Artificial. O sistema classifica empresas segundo "
        "um protocolo de qualidade rigoroso, combinando lógica determinística (sistemas baseados "
        "em regras) com aprendizagem automática supervisionada (redes neuronais artificiais).",
        s["corpo"]
    ))
    doc.append(Paragraph(
        "O sistema não visa prever preços de mercado — objectivo frágil e especulativo. "
        "Visa antes avaliar a qualidade fundamental de uma empresa e recomendar uma acção "
        "concreta: comprar, acompanhar ou ignorar, com o respectivo limite de posição no "
        "portfólio.",
        s["corpo"]
    ))

    # --- 2. Objectivos ---
    doc.append(Paragraph("2. Objectivos", s["secao"]))

    doc.append(Paragraph("2.1 Objectivo Principal", s["subsecao"]))
    doc.append(Paragraph(
        "Construir uma ferramenta que, dado um conjunto de métricas financeiras de uma empresa, "
        "determine automaticamente se essa empresa é candidata a investimento e em que condições.",
        s["corpo"]
    ))

    doc.append(Paragraph("2.2 Objectivos Específicos", s["subsecao"]))
    for obj in [
        "Implementar um sistema de kill switches (filtros de rejeição imediata) baseado em regras "
        "determinísticas, que identifica empresas com riscos estruturais antes de qualquer análise ML.",
        "Gerar um dataset sintético de empresas fictícias, classificadas segundo o protocolo Quality, "
        "adequado ao treino de um classificador supervisionado.",
        "Treinar e avaliar um MLP (Multilayer Perceptron) para classificar empresas em cinco categorias: "
        "Rejeitada, Fraca, Razoável, Muito Boa e Excelente.",
        "Traduzir a classificação do modelo numa decisão concreta de gestão de portfólio, incluindo o "
        "limite máximo de posição.",
        "Disponibilizar uma interface interactiva em linha de comandos que permite ao utilizador "
        "analisar qualquer empresa introduzindo as suas métricas.",
    ]:
        doc.append(Paragraph(f"• {obj}", s["item"]))

    # --- 3. Dimensões do trabalho ---
    doc.append(Paragraph("3. Dimensões do Trabalho", s["secao"]))

    doc.append(Paragraph("3.1 Dimensão Teórica", s["subsecao"]))
    doc.append(Paragraph(
        "O trabalho aplica os seguintes conceitos estudados na disciplina:",
        s["corpo"]
    ))
    conceitos = [
        ("Aprendizagem supervisionada", "Classificação multiclasse com labels definidos pelo protocolo Quality."),
        ("Redes neuronais artificiais", "MLPClassifier com duas camadas ocultas (64, 32), activação ReLU, optimizador Adam."),
        ("Pré-processamento de dados", "Normalização com StandardScaler; divisão treino/teste com estratificação por classe."),
        ("Avaliação de modelos", "Accuracy, precision, recall, F1-score e matriz de confusão."),
        ("Sistemas baseados em regras", "Kill switches determinísticos que funcionam como pré-filtro antes do modelo ML."),
        ("Qualidade de dados", "Dataset sintético gerado com distribuição controlada e seed reprodutível."),
    ]
    tabela_conceitos = Table(
        [["Conceito", "Aplicação"]] + [[c, a] for c, a in conceitos],
        colWidths=[5 * cm, 11.5 * cm]
    )
    tabela_conceitos.setStyle(TableStyle([
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",      (0, 0), (-1, -1), 9),
        ("BACKGROUND",    (0, 0), (-1, 0),  colors.HexColor("#1a1a2e")),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  colors.white),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [colors.HexColor("#f0f4ff"), colors.white]),
        ("GRID",          (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
    ]))
    doc.append(tabela_conceitos)

    doc.append(Paragraph("3.2 Dimensão Técnica", s["subsecao"]))
    doc.append(Paragraph(
        "O sistema é composto por três ficheiros Python com responsabilidades distintas:",
        s["corpo"]
    ))
    ficheiros = [
        ("generate_dataset.py",
         "Gerador do dataset sintético. Cria 380 empresas fictícias em 5 classes com "
         "distribuição calibrada. Guarda em CSV e JSON."),
        ("quality_investor_classifier.py",
         "Pipeline completo: kill switches, normalização, treino do MLP, avaliação "
         "(accuracy, classification report, matriz de confusão) e análise de empresas."),
        ("quality_investor_app.py",
         "Interface interactiva em linha de comandos com menu, input validado campo a campo, "
         "análise por JSON e visualização de estatísticas do modelo."),
    ]
    for nome, desc in ficheiros:
        doc.append(Paragraph(f"<b>{nome}</b> — {desc}", s["item"]))
        doc.append(Spacer(1, 2))

    doc.append(Paragraph(
        "Dependências: Python 3.10+, scikit-learn, pandas, numpy. "
        "Instalação: <font name='Courier'>pip install scikit-learn pandas numpy</font>",
        s["corpo"]
    ))

    doc.append(Paragraph("3.3 Dimensão Pedagógica", s["subsecao"]))
    doc.append(Paragraph(
        "Todo o código é comentado linha a linha, com secções delimitadas por separadores "
        "visuais (stage 0, 1, 2...) no estilo adoptado nas aulas. Cada função inclui "
        "docstring explicando o seu propósito, parâmetros e valor de retorno. "
        "Os comentários explicam não apenas o <i>quê</i> mas o <i>porquê</i> de cada decisão, "
        "ligando o código aos conceitos teóricos da disciplina.",
        s["corpo"]
    ))

    # --- 4. Arquitectura ---
    doc.append(Paragraph("4. Arquitectura do Sistema", s["secao"]))
    doc.append(Paragraph(
        "O pipeline de análise de uma empresa segue três camadas sequenciais:",
        s["corpo"]
    ))

    arq = [
        ["Camada", "Nome", "Tipo", "Função"],
        ["1", "Kill Switches", "Rule-based AI",
         "5 filtros de rejeição imediata. Se qualquer filtro disparar, a empresa é "
         "rejeitada sem chegar ao modelo ML."],
        ["2", "Modelo MLP", "ML supervisionado",
         "Classifica a empresa em 5 categorias. Treinado com 304 amostras, "
         "avaliado em 76. Accuracy: 98.7%."],
        ["3", "Decisão Final", "Rule-based",
         "Traduz a classe em acção concreta (comprar / acompanhar / ignorar) "
         "e limite de posição no portfólio."],
    ]
    tabela_arq = Table(arq, colWidths=[1.2*cm, 3.5*cm, 3.5*cm, 8.3*cm])
    tabela_arq.setStyle(TableStyle([
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",      (0, 0), (-1, -1), 9),
        ("BACKGROUND",    (0, 0), (-1, 0),  colors.HexColor("#1a1a2e")),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  colors.white),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [colors.HexColor("#f0f4ff"), colors.white]),
        ("GRID",          (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
        ("ALIGN",         (0, 0), (0, -1),  "CENTER"),
    ]))
    doc.append(tabela_arq)

    # --- 5. Dataset ---
    doc.append(Paragraph("5. Dataset", s["secao"]))
    doc.append(Paragraph(
        "O dataset é gerado sinteticamente por <i>generate_dataset.py</i> com seed reprodutível "
        "(numpy seed=42). Cada empresa é descrita por 12 features financeiras e classificada "
        "numa de 5 classes:",
        s["corpo"]
    ))
    classes = [
        ["Código", "Classe", "N.", "Perfil típico"],
        ["0", "REJEITADA",  "120", "Falha pelo menos 1 kill switch (FCO negativo, dívida excessiva, etc.)"],
        ["1", "FRACA",      "80",  "Passa os filtros mas tem métricas fracas — ROE < 9%, sem moat"],
        ["2", "RAZOÁVEL",   "80",  "Métricas aceitáveis mas sem brilho — ROE 9-14%, moat fraco"],
        ["3", "MUITO BOA",  "60",  "Qualidade elevada — ROE > 14%, moat narrow ou wide"],
        ["4", "EXCELENTE",  "40",  "Excepcional — ROE > 20%, Wide Moat, Beta < 1.0 (tipo Microsoft, Visa)"],
    ]
    tabela_classes = Table(classes, colWidths=[1.5*cm, 3*cm, 1.2*cm, 10.8*cm])
    tabela_classes.setStyle(TableStyle([
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",      (0, 0), (-1, -1), 9),
        ("BACKGROUND",    (0, 0), (-1, 0),  colors.HexColor("#1a1a2e")),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  colors.white),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [colors.HexColor("#f0f4ff"), colors.white]),
        ("GRID",          (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("ALIGN",         (0, 0), (1, -1),  "CENTER"),
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
    ]))
    doc.append(tabela_classes)

    # --- 6. Como correr ---
    doc.append(Paragraph("6. Como Correr o Sistema", s["secao"]))
    passos = [
        ("Instalar dependências",
         "pip install scikit-learn pandas numpy"),
        ("Gerar o dataset (uma vez)",
         "python generate_dataset.py"),
        ("Lançar a interface interactiva",
         "python quality_investor_app.py"),
        ("Alternativa: pipeline completo com demonstração",
         "python quality_investor_classifier.py"),
    ]
    for titulo_passo, cmd in passos:
        doc.append(Paragraph(f"<b>{titulo_passo}:</b>", s["item"]))
        doc.append(Paragraph(
            f'<font name="Courier" size="9" backColor="#f4f4f4">  {cmd}</font>',
            s["item"]
        ))
        doc.append(Spacer(1, 2))

    # --- Rodapé final ---
    doc.append(Spacer(1, 1 * cm))
    doc.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cccccc")))
    doc.append(Spacer(1, 0.3 * cm))
    doc.append(Paragraph(
        "IIA — Trabalho Prático 2025/2026  |  "
        "Rodrigo Silva 240000762  |  Guilherme Caçador 240000675  |  ESGTS / IPS",
        s["rodape"]
    ))

    return doc


# =============================================================================
# GERAR FICHEIROS JSON DE DEMONSTRAÇÃO
# =============================================================================

EXEMPLOS_JSON = {
    "exemplo_microsoft.json": {
        "nome": "Microsoft Corporation (MSFT)",
        "metricas": {
            "pe_ratio": 32.0, "roe": 38.5, "roic": 30.0,
            "net_margin": 34.0, "debt_ebitda": 0.6, "beta": 0.88,
            "revenue_growth": 16.0, "fcf_positive": 1,
            "fco_negative_yrs": 0, "shares_dilution": 0.3,
            "moat_score": 2, "goodwill_ratio": 18.0,
        },
        "_descricao": "Perfil EXCELENTE — Wide Moat, Beta < 1, ROE excepcional",
    },
    "exemplo_empresa_boa.json": {
        "nome": "RegionalBank AG (perfil Muito Boa)",
        "metricas": {
            "pe_ratio": 19.0, "roe": 17.0, "roic": 14.0,
            "net_margin": 16.0, "debt_ebitda": 1.2, "beta": 0.95,
            "revenue_growth": 10.0, "fcf_positive": 1,
            "fco_negative_yrs": 0, "shares_dilution": 1.8,
            "moat_score": 1, "goodwill_ratio": 22.0,
        },
        "_descricao": "Perfil MUITO BOA — Narrow Moat, Beta normal, limite 10%",
    },
    "exemplo_empresa_razoavel.json": {
        "nome": "GenericRetail SA (perfil Razoavel)",
        "metricas": {
            "pe_ratio": 17.0, "roe": 11.0, "roic": 9.0,
            "net_margin": 9.0, "debt_ebitda": 2.4, "beta": 1.08,
            "revenue_growth": 5.0, "fcf_positive": 1,
            "fco_negative_yrs": 0, "shares_dilution": 4.0,
            "moat_score": 0, "goodwill_ratio": 30.0,
        },
        "_descricao": "Perfil RAZOAVEL — sem moat, crescimento modesto, acompanhar",
    },
    "exemplo_kill_switch_fco.json": {
        "nome": "BurnRate Tech PLC (kill switch: FCO negativo)",
        "metricas": {
            "pe_ratio": 45.0, "roe": 3.0, "roic": 2.0,
            "net_margin": -4.0, "debt_ebitda": 3.2, "beta": 1.35,
            "revenue_growth": 22.0, "fcf_positive": 0,
            "fco_negative_yrs": 3, "shares_dilution": 7.0,
            "moat_score": 0, "goodwill_ratio": 28.0,
        },
        "_descricao": "REJEITADA — FCO negativo 3 anos consecutivos (kill switch v3.6)",
    },
    "exemplo_kill_switch_divida.json": {
        "nome": "HeavyDebt Industries (kill switch: divida/EBITDA > 4x)",
        "metricas": {
            "pe_ratio": 11.0, "roe": 13.0, "roic": 8.0,
            "net_margin": 7.0, "debt_ebitda": 5.8, "beta": 1.1,
            "revenue_growth": 3.0, "fcf_positive": 1,
            "fco_negative_yrs": 0, "shares_dilution": 2.0,
            "moat_score": 1, "goodwill_ratio": 35.0,
        },
        "_descricao": "REJEITADA — Divida/EBITDA = 5.8x (limite: <= 4.0x)",
    },
}


# =============================================================================
# PONTO DE ENTRADA
# =============================================================================

if __name__ == "__main__":
    os.makedirs("datasets", exist_ok=True)

    # --- Gerar JSONs de demonstração ---
    print("A gerar ficheiros JSON de demonstracao...")
    for nome_ficheiro, conteudo in EXEMPLOS_JSON.items():
        with open(nome_ficheiro, "w", encoding="utf-8") as f:
            json.dump(conteudo, f, ensure_ascii=False, indent=2)
        descricao = conteudo.get("_descricao", "")
        print(f"  {nome_ficheiro:45s} {descricao}")

    # --- Gerar enunciado PDF ---
    print("\nA gerar enunciado PDF...")
    caminho_pdf = "enunciado.pdf"

    doc = SimpleDocTemplate(
        caminho_pdf,
        pagesize=A4,
        leftMargin=2.5 * cm,
        rightMargin=2.5 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm,
    )

    estilos  = criar_estilos()
    conteudo = construir_conteudo(estilos)
    doc.build(conteudo)

    print(f"  Enunciado guardado em: {caminho_pdf}")
    print("\nConcluido.")
