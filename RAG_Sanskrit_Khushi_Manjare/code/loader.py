from pypdf import PdfReader

def load_document(path):
    if path.endswith(".txt"):
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    elif path.endswith(".pdf"):
        reader = PdfReader(path)
        return " ".join([p.extract_text() for p in reader.pages])
