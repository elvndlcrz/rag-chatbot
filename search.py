"""Hybrid search: vector (meaning) + BM25 (keyboards), merged with RRF."""
import re

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi


load_dotenv()
client = genai.Client()

chroma = chromadb.PersistentClient(path="db")
collection = chroma.get_collection("docs")

TOP_K = 3       # chunks returned after merging
CANDIDATES = 10 # chunks each method finds before merging
RRF_K = 60      # standard RRF constant


# --- Build the keyword index from what's already stored in Chroma ---
_stored = collection.get(include=["documents", "metadatas"])
ALL_IDS = _stored["ids"]
BY_ID = {
    chunk_id: (doc, meta)
    for chunk_id, doc, meta in zip(ALL_IDS, _stored["documents"], _stored["metadatas"])
}


STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "was", "be", "do", "does", "did",
    "i", "me", "my", "you", "your", "we", "our", "it", "its",
    "what", "when", "where", "who", "how", "which", "why",
    "can", "will", "should", "of", "to", "in", "on", "at", "for",
    "and", "or", "with", "from", "by", "get",
}


def tokenize(text: str) -> list[str]:
    """Lowercase, split into words, and drop filler words."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


bm25 = BM25Okapi([tokenize(BY_ID[i][0]) for i in ALL_IDS])


def embed_query(question: str) -> list[float]:
    """Turn the question into a vector, tuned for searching."""
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=[question],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    return result.embeddings[0].values


def vector_search(question: str, n: int) -> list[str]:
    """Return chunk ids ranked by meaning (closest fist)."""
    result = collection.query(query_embeddings=[embed_query(question)], n_results=n)
    return result["ids"][0]


def keyword_search(question: str, n: int) -> list[str]:
    """Return chunk ids ranked by BM25 keyword score. Skips chunks with no matching words."""
    scores = bm25.get_scores(tokenize(question))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [ALL_IDS[i] for i in ranked[:n] if scores[i] > 0]


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Merge several ranked lists. Each appearance adds 1/(k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def rank_of(chunk_id: str, ranking: list[str]) -> int | None:
    """Position of a chunk in a ranked list (1-based), or None if absent."""
    return ranking.index(chunk_id) + 1 if chunk_id in ranking else None


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    """Return the top k chunks from hybrid search, with debug info."""
    vec_ids = vector_search(question, CANDIDATES)
    kw_ids = keyword_search(question, CANDIDATES)
    chunks = []
    for chunk_id, score in rrf([vec_ids, kw_ids])[:k]:
        doc, meta = BY_ID[chunk_id]
        chunks.append({
            "text": doc,
            "source": meta["source"],
            "page": meta["page"],
            "score": score,
            "vector_rank": rank_of(chunk_id, vec_ids),
            "keyword_rank": rank_of(chunk_id, kw_ids),
        })
    return chunks


def main() -> None:
    print(f"Hybrid search over {len(ALL_IDS)} chunks. Type 'quit' to stop.")
    while True:
        question = input("\nQuestion: ").strip()
        if not question:
            continue
        if question.lower() == "quit":
            break
        for rank, c in enumerate(retrieve(question), start=1):
            v = c["vector_rank"] or "-"
            kw = c["keyword_rank"] or "-"
            print(f"\n#{rank}   rrf={c['score']:.4f}    vec#{v} kw#{kw} [{c['source']}, page {c['page']}]")
            print(" " + c["text"][:200].replace("\n", " ") + "...")


if __name__ == "__main__":
    main()