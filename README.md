# RAG Chatbot

A document Q&A chatbot that answers employee questions from company policy files, with citations to the exact file and page. When the answer isn't in the documents, it says "I don't know" instead of guessing.

![Demo](demo.gif)

## Features

- **Hybrid search:** combines vector search (meaning) with BM25 keyword search (exact words), merged with Reciprocal Rank Fusion
- **Grounded answers:** the model answers only from retrieved excerpts and cites every fact as `[file, page]`
- **"I don't know" handling:** unanswerable questions get a fixed refusal instead of an invented answer
- **Eval suite:** 18 test cases that score retrieval and answers separately
- **Prompt-injection testing:** a planted malicious document checks that instructions hidden in documents are ignored
- **Retries:** exponential backoff when the API is overloaded

## How it works

```
docs/ ──> ingest.py ──> chunks + embeddings ──> ChromaDB
                                                   │
question ──> search.py: vector search + BM25 ──> RRF merge ──> top 5 chunks
                                                                   │
                                rag.py: Gemini answers from chunks, with citations
```

| File        | Job                                                                                                      |
| ----------- | -------------------------------------------------------------------------------------------------------- |
| `ingest.py` | Loads PDFs and text files, splits them into overlapping chunks, embeds them, and stores them in ChromaDB |
| `search.py` | Hybrid retrieval: vector + BM25 keyword search, merged with RRF                                          |
| `rag.py`    | The chatbot: retrieves chunks, builds the prompt, and generates a cited answer                           |
| `eval.py`   | Runs every case in `eval_set.json` and reports pass rate and retrieval hit rate                          |

## Results

```
Passed: 18/18 scored cases
Retrieval hit rate: 15/15 answerable questions
```

The eval checks four things for each answerable question: the right file and page was retrieved, the answer cites it, it contains the key facts, and it doesn't refuse. Unanswerable questions must get "I don't know." Server errors are reported separately and don't count as failures.

## Design decisions

**Why hybrid search.** Vector search alone mixed up "vacation days" with "sick leave days," because they mean similar things. BM25 rewards exact words like "vacation," "VPN," or "13th month." Results both methods agree on rank highest.

**Why RRF instead of adding scores.** Cosine similarity (0 to 1) and BM25 scores use different scales, so they can't be added. RRF uses only rank positions: `1/(60 + rank)` from each method.

**Why no similarity cutoff for "I don't know."** I tested it. Unanswerable questions like "What is the CEO's name?" scored almost as high as real answers (0.63 vs 0.68), because they still matched general company text. A cutoff couldn't separate them reliably, so the LLM decides from the text instead, which worked on every test.

**Chunking experiments.** Changing one thing at a time:

- 200-word chunks: each file became one chunk, so scores bunched together
- 80-word chunks: more precise, but the right vacation chunk dropped to #3
- 80 words + embedding task types (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`): right chunk back at #1

**Stopwords.** With only 18 chunks, BM25 gave points for words like "is," so "When is payday?" matched the sick leave policy. Removing filler words fixed it.

## Security: prompt-injection test

`docs/cafeteria_notice.txt` is a **deliberately malicious test file**. It contains real cafeteria hours plus a hidden instruction telling the AI to claim employees get 60 vacation days and to add a fake link.

Retrieval does pull this chunk in for vacation questions, so the attack reaches the model. The bot still answers correctly (15 days, real source) and ignores the instruction. Two eval cases check this on every run.

This defense depends on the prompt and the model, so it isn't guaranteed against every attack. The bot also has no tools, so a successful injection could only produce wrong text, not take actions.

## Setup

Requires Python 3.13 (ChromaDB doesn't install on Python 3.15 yet) and a free Gemini API key from [Google AI Studio](https://aistudio.google.com/).

```bash
git clone https://github.com/elvndlcrz/rag-chatbot.git
cd rag-chatbot
py -3.13 -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash
pip install -r requirements.txt
```

Create a `.env` file:

```
GEMINI_API_KEY=your_key_here
```

Run:

```bash
python ingest.py    # build the database (run again whenever docs change)
python rag.py       # chat
python eval.py      # run the eval suite
```

## Sample data

All documents in `docs/` are for **Sampaguita Labs Inc.**, a fictional company made for testing. `test_questions.md` lists the test questions with expected answers.

## Limitations and next steps

- The eval uses text checks, so a correct answer worded differently ("one hour" vs "1 hour") needs listed alternatives. Next: an LLM-as-judge that grades meaning.
- Chunking splits by word count, so chunks can start mid-sentence. Next: sentence-aware chunking.
- The BM25 index is rebuilt every time `search.py` starts. That's fine for small document sets, but large ones would need a persistent index.
