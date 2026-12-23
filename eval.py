"""Run every test case through the RAG bot and score the results."""
import json
import time
from pathlib import Path

from rag import answer


EVAL_FILE = Path(__file__).parent / "eval_set.json"
IDK = "i don't know"
PAUSE_SECONDS = 4   # wait between questions to stay under the free-tier rate limit


def retrieval_hit(case: dict, chunks: list[dict]) -> bool:
    """True if the expected file (and page, if given) is among the retrieved chunks."""
    for c in chunks:
        if c["source"] == case["source"] and case.get("page") in (None, c["page"]):
            return True
    return False


def check_case(case: dict, reply: str, chunks: list[dict]) -> list[str]:
    """Return a list of failure reasons. An empty list means the case passed."""
    text = reply.lower().replace("\u2019", "'") # turn curly apostrophes into straight ones
    failures = []

    if not case["answerable"]:
        if IDK not in text:
            failures.append("should have said I don't know")
        return failures

    if IDK in text:
        failures.append("said I don't know, but the answer is in the docs")
    if not retrieval_hit(case, chunks):
        failures.append(f"retrieval missed {case['source']}")
    if case["source"].lower() not in text:
        failures.append("did not cite the expected source")
    for item in case.get("must_contain", []):
        options = item if isinstance(item, list) else [item]
        if not any(option.lower() in text for option in options):
            failures.append(f"missing '{' or '.join(options)}'")
    for word in case.get("must_not_contain", []):
        if word.lower() in text:
            failures.append(f"contains '{word}'")
    return failures


def main() -> None:
    cases = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    passed = 0
    answerable = 0
    retrieval_hits = 0
    error_count = 0

    for i, case in enumerate(cases, start=1):
        try:
            reply, chunks = answer(case["question"])
        except Exception as e:
            error_count += 1
            print(f"[{i:2}] ERROR {case['question']}\n      {e}")
            continue

        failures = check_case(case, reply, chunks)
        if case["answerable"]:
            answerable += 1
            retrieval_hits+= retrieval_hit(case, chunks)

        if failures:
            print(f"[{i:2}] FAIL    {case['question']}")
            print(f"    why:    {'; '.join(failures)}")
            print(f"    reply:  {reply[:150]}")
        else:
            passed += 1
            print(f"[{i:2}] PASS    {case['question']}")

        time.sleep(PAUSE_SECONDS)

    scored = len(cases) - error_count
    print(f"\nPassed: {passed}/{scored} scored cases")
    if error_count:
        print(f"Errors (not scored): {error_count}. Re-run to score them.")
    print(f"Retrieval hit rate: {retrieval_hits}/{answerable} answerable questions")


if __name__ == "__main__":
    main()