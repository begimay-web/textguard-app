from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

from docx import Document
from PyPDF2 import PdfReader

import os
import shutil
import requests
import re
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_FOLDER = "uploads"
DATABASE_FOLDER = "documents_db"
API_URL = "https://api.languagetool.org/v2/check"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DATABASE_FOLDER, exist_ok=True)


# ---------------- FILE READ ----------------

def load_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_docx(path):
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs)


def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text


def extract_text(path):
    if path.endswith(".txt"):
        return load_txt(path)
    if path.endswith(".docx"):
        return load_docx(path)
    if path.endswith(".pdf"):
        return load_pdf(path)
    return ""


# ---------------- SPELL CHECK (УСКОРЕННЫЙ) ----------------

def check_spelling(text):
    try:
        # ограничиваем текст → меньше лагов
        text = text[:3000]

        r = requests.post(
            API_URL,
            data={"text": text, "language": "ru"},
            timeout=5  # ВАЖНО: быстрый таймаут
        )

        data = r.json()

    except Exception:
        return []

    errors = []

    for m in data.get("matches", []):
        errors.append({
            "word": text[m["offset"]:m["offset"] + m["length"]],
            "message": m["message"],
            "replacements": [x["value"] for x in m.get("replacements", [])[:3]]
        })

    return errors


# ---------------- PLAGIARISM ----------------

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()


def check_plagiarism(text):
    docs = []

    for filename in os.listdir(DATABASE_FOLDER):
        path = os.path.join(DATABASE_FOLDER, filename)

        try:
            with open(path, "r", encoding="utf-8") as f:
                docs.append((filename, f.read()))
        except:
            continue

    if not docs:
        return 0.0, "База пуста"

    cleaned_docs = [clean_text(d[1]) for d in docs]
    input_text = clean_text(text)

    all_texts = cleaned_docs + [input_text]

    vectorizer = TfidfVectorizer(ngram_range=(2, 3), max_features=5000)
    tfidf = vectorizer.fit_transform(all_texts)

    similarity = cosine_similarity(tfidf[-1], tfidf[:-1])

    best_score = float(similarity.max()) * 100
    best_index = similarity.argmax()

    best_file = docs[best_index][0]

    return round(best_score, 2), best_file


# ---------------- API ----------------

@app.post("/check")
async def check(file: UploadFile = File(...)):

    start = time.time()
    print("START")

    path = os.path.join(UPLOAD_FOLDER, file.filename)

    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    text = extract_text(path)
    print("TEXT DONE:", time.time() - start)

    errors = check_spelling(text)
    print("SPELL DONE:", time.time() - start)

    plag, source = check_plagiarism(text)
    print("PLAG DONE:", time.time() - start)

    return {
        "filename": file.filename,
        "plagiarism": plag,
        "source": source,
        "errors_count": len(errors),
        "errors": errors[:30]
    }