import time
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

load_dotenv()
client = genai.Client()
EMBED_MODEL = "gemini-embedding-001"

DOCS_DIR = Path(__file__).parent / "docs"
CHUNK_WORDS = 80
OVERLAP_WORDS = 15
BATCH_SIZE = 50


def load_pages(path: Path) -> list[tuple[int, str]]:
    """Return a list of (page_number, text) for a PDF or text file."""
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(path)
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    return [(1, path.read_text(encoding="utf-8"))]


def chunk_text(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    """Split text into chunks of about `size` words, each overlapping the previous by `overlap` words."""
    words = text.split()
    chunks = []
    step = size - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + size])
        if chunk:
            chunks.append(chunk)
        if start + size >= len(words):
            break
    return chunks


def embed(texts: list[str]) -> list[list[float]]:
    """Embed texts in batches to stay within API limits."""
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        result = client.models.embed_content(
            model=EMBED_MODEL, 
            contents=batch,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT"
            ),
        )
        vectors.extend(e.values for e in result.embeddings)
        print(f"  embedded {min(i + BATCH_SIZE, len(texts))}/{len(texts)} chunks")
        time.sleep(1)   # small pause to be gentle with the free tier
    return vectors


def main() -> None:
    ids, texts, metadatas = [], [], []

    for path in sorted(DOCS_DIR.iterdir()):
        if path.suffix.lower() not in (".pdf", ".txt"):
            continue
        for page_num, page_text in load_pages(path):
            for i, chunk in enumerate(chunk_text(page_text)):
                ids.append(f"{path.name}-p{page_num}-c{i}")
                texts.append(chunk)
                metadatas.append({"source": path.name, "page": page_num})
        print(f"Loaded {path.name}")

    print(f"\nTotal chunks: {len(texts)}")
    if not texts:
        print("No documents found. Put PDF or .txt files in the docs folder.")
        return

    db = chromadb.PersistentClient(path="./db")
    try:
        db.delete_collection("docs")      # rebuild from scratch each time
    except Exception:
        pass
    collection = db.create_collection(name="docs", metadata={"hnsw:space": "cosine"})

    print("Embedding...")
    collection.add(ids=ids, documents=texts, embeddings=embed(texts), metadatas=metadatas)
    print(f"\nDone. Stored {collection.count()} chunks.")


if __name__ == "__main__":
    main()