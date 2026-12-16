from dotenv import load_dotenv
from google import genai
import chromadb

load_dotenv()
client = genai.Client()
EMBED_MODEL = "gemini-embedding-001"


def embed(texts: list[str]) -> list[list[float]]:
    """Turn a list of texts into embedding vectors."""
    result = client.models.embed_content(model=EMBED_MODEL, contents=texts)
    return [e.values for e in result.embeddings]


# 1. Connect to a database saved in the ./db folder
db = chromadb.PersistentClient(path="./db")
collection = db.get_or_create_collection(
    name="faq",
    metadata={"hnsw:space": "cosine"},
)


# 2. Add documents only if the collection is empty
if collection.count() == 0:
    docs = [
        ("faq-1", "Refunds are allowed within 30 days of purchase.", "refunds"),
        ("faq-2", "Shipping takes 5 to 7 business days.", "shipping"),
        ("faq-3", "Our office is open Monday to Friday, 9 AM to 6 PM.", "hours"),
        ("faq-4", "You can reset your password from the login page.", "account"),
        ("faq-5", "We accept GCash, credit cards, and bank transfers.", "payments"),
        ("faq-6", "Express shipping arrives in 1 to 2 business days for an extra fee.", "shipping"),
    ]
    ids = [d[0] for d in docs]
    texts =[d[1] for d in docs]
    metadatas = [{"source": "faq.txt", "topic": d[2]} for d in docs]

    collection.add(ids=ids, documents=texts, embeddings=embed(texts), metadatas=metadatas)
    print(f"Stored {collection.count()} documents.")
else:
    print(f"Database already has {collection.count()} documents, skipping embedding.")


# 3. Ask questions
while True:
    question = input("\nQuestion (or quit): ").strip()
    if question.lower() == "quit":
        break

    results = collection.query(query_embeddings=embed([question]), n_results=3)

    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        similarity = 1 - dist
        print(f"{similarity:.3f} [{meta['topic']}] {doc}")