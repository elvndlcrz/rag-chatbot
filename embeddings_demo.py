import math
from dotenv import load_dotenv
from google import genai


load_dotenv()
client = genai.Client()
EMBED_MODEL = "gemini-embedding-001"


def embed(texts: list[str]) -> list[list[float]]:
    """Turn a list of texts into embedding vectors."""
    result = client.models.embed_content(model=EMBED_MODEL, contents=texts)
    return [e.values for e in result.embeddings]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """How similar two vectors are: 1 = same direction, 0 = unrelated."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


sentences = [
    "Refunds are allowed within 30 days of purchase.",
    "Shipping takes 5 to 7 business days.",
    "Our office is open Monday to Friday, 9 AM to 6 PM",
    "You can reset your password from the login page.",
    "We accept GCash, credit cards, and bank transfers.",
    "The weather in Manila is hot and humid.",
]

question = input("You:")

vectors = embed(sentences + [question])
question_vec = vectors[-1]
sentence_vecs = vectors[:-1]

print(f"Each embedding has {len(question_vec)} numbers. \n")
print(f"Question: {question}\n")

scores = [(cosine_similarity(question_vec, v), s) for v, s in zip(sentence_vecs, sentences)]
for score, sentence in sorted(scores, reverse=True):
    print(f"{score:.3f} {sentence}")