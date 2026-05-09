# debug_ocr.py
# Corre este ficheiro para ver exactamente o que o OCR extrai das imagens.
# Usa: py debug_ocr.py
# Depois mostra o output ao Claude para afinar os padrões.

import os, sys, glob

# Configurar Tesseract
def configurar_tesseract():
    import shutil
    try:
        import pytesseract
    except ImportError:
        print("Instala: pip install pytesseract"); return False
    if shutil.which("tesseract"): return True
    for p in [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]:
        if os.path.isfile(p):
            pytesseract.pytesseract.tesseract_cmd = p
            return True
    return False

def ler_imagem(caminho):
    import pytesseract
    from PIL import Image, ImageEnhance
    configurar_tesseract()
    img = Image.open(caminho).convert("L")
    img = ImageEnhance.Contrast(img).enhance(2.0)
    return pytesseract.image_to_string(img, config="--psm 6")

def ler_pdf(caminho):
    try:
        import pdfplumber
        from PIL import ImageEnhance
        import pytesseract
        configurar_tesseract()
        texto = ""
        with pdfplumber.open(caminho) as pdf:
            for i, pagina in enumerate(pdf.pages):
                # Tentar texto directo primeiro
                t = pagina.extract_text()
                if t and len(t.strip()) > 20:
                    texto += t + "\n"
                else:
                    # OCR da página renderizada
                    img = pagina.to_image(resolution=200).original
                    img = img.convert("L")
                    img = ImageEnhance.Contrast(img).enhance(2.0)
                    t = pytesseract.image_to_string(img, config="--psm 6")
                    texto += t + "\n"
        return texto
    except Exception as e:
        return f"[ERRO: {e}]"

# Listar ficheiros na pasta DadosEmpresasBrutos
pasta = "DadosEmpresasBrutos"
if not os.path.isdir(pasta):
    print(f"Pasta '{pasta}' não encontrada.")
    sys.exit(1)

ficheiros = [
    os.path.join(pasta, f)
    for f in sorted(os.listdir(pasta))
    if os.path.splitext(f)[1].lower() in {".pdf",".png",".jpg",".jpeg",".webp"}
]

if not ficheiros:
    print("Nenhum ficheiro encontrado.")
    sys.exit(1)

print(f"Encontrados {len(ficheiros)} ficheiro(s). Escolhe qual analisar:\n")
for i, f in enumerate(ficheiros, 1):
    print(f"  [{i}] {os.path.basename(f)}")

escolha = input("\nNúmero (ou 'todos'): ").strip()

if escolha.lower() == "todos":
    para_ler = ficheiros
else:
    try:
        para_ler = [ficheiros[int(escolha)-1]]
    except (ValueError, IndexError):
        print("Opção inválida.")
        sys.exit(1)

for caminho in para_ler:
    ext = os.path.splitext(caminho)[1].lower()
    nome = os.path.basename(caminho)
    print(f"\n{'='*60}")
    print(f"FICHEIRO: {nome}")
    print('='*60)

    if ext == ".pdf":
        texto = ler_pdf(caminho)
    else:
        texto = ler_imagem(caminho)

    print(texto)
    print(f"\n[{len(texto)} caracteres extraídos]")
    input("\nPrima Enter para continuar...")
