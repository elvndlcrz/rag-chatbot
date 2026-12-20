"""Search the ingested documents. Shows which chunks match a question."""
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv()
client = genai.Client()

chroma = chromadb.PersistentClient(path="db")
collection = chroma.get_collection("docs")

TOP_K = 3   # how many chunks to show per question


def embed_query(question: str) -> list[float]:
    """Turn the question into a vector, the same way ingest.py did for chunks."""
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=[question],
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY"
        ),
    )
    return result.embeddings[0].values


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    """Return the k closest chunks as dicts: text, source, page, score."""
    results = collection.query(
        query_embeddings=[embed_query(question)],
        n_results=k,
    )
    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        chunks.append({
            "text": doc,
            "source": meta["source"],
            "page": meta["page"],
            "score": 1 - dist,
        })
    return chunks


def main() -> None:
    print(f"Searching {collection.count()} chunks. Type 'quit' to stop.")
    while True:
        question = input("\nQuestion: ").strip()
        if not question:
            continue
        if question.lower() == "quit":
            break
        for rank, c in enumerate(retrieve(question), start=1):
            print(f"\n#{rank}   {c['score']:.3f}    [{c['source']}, page {c['page']}]")
            print(" " + c["text"][:200].replace("\n", " ") + "...")


if __name__ == "__main__":
    main()