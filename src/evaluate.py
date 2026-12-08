"""
evaluate.py — measures how well the RAG system works, with NUMBERS.

Run it from the project root (after ingesting the documents the questions are about):
    python -m src.evaluate

WHY EVALUATE?
    "It seems to work when I try it" is not evidence. A fixed test set lets you
    measure quality, and re-run the same test after every change (chunk size,
    embedding model, prompt, LLM) to see whether the change helped or hurt.

WHAT IT MEASURES (each question in eval/eval_set.json has hand-written expectations):
    1. RETRIEVAL HIT RATE  — did the retrieved chunks contain the evidence needed
                             to answer? (Tests steps 1-3: chunking, embeddings, retrieval.)
    2. ANSWER ACCURACY     — does the final answer contain the expected facts,
                             without refusing? (Tests the whole pipeline end to end.)
    3. REFUSAL ACCURACY    — for questions the documents CANNOT answer, does the
                             system correctly say "I don't know" instead of inventing
                             something? (Tests the anti-hallucination behaviour.)

Measuring retrieval and answers SEPARATELY matters: when an answer is wrong, you
can tell whether retrieval missed the evidence or the LLM misused good evidence.

Scoring is deliberately simple and transparent: keyword matching. Each expected
answer is a list of groups, and every group must match at least one alternative,
e.g. [["Sunday"], ["5:00", "5 PM"]] needs "Sunday" AND ("5:00" or "5 PM").
(A more advanced option is "LLM-as-a-judge", where a strong model grades answers.)
"""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

from src import config
from src.rag import ask

EVAL_FILE = config.PROJECT_ROOT / "eval" / "eval_set.json"
RESULTS_FILE = config.PROJECT_ROOT / "eval" / "results.json"
REFUSAL = "i don't know based on the provided documents"


def normalize(text: str) -> str:
    """Lower-case, unify apostrophes, and squeeze whitespace so matching isn't fooled by formatting."""
    text = text.replace("’", "'").lower()
    return re.sub(r"\s+", " ", text)


def contains(text: str, phrase: str) -> bool:
    """True if `phrase` appears in `text` as a whole word/phrase (so "no" doesn't match "know")."""
    return re.search(r"(?<!\w)" + re.escape(normalize(phrase)) + r"(?!\w)", normalize(text)) is not None


def all_groups_match(text: str, groups: list[list[str]]) -> bool:
    """Every group must match at least one of its alternatives."""
    return all(any(contains(text, alt) for alt in group) for group in groups)


def ask_with_retry(question: str, attempts: int = 4) -> dict:
    """Call ask(), waiting and retrying if the API says we're sending requests too fast.

    Free API tiers limit requests per minute (Gemini free tier: 15/min per model).
    A "429 RESOURCE_EXHAUSTED" error means "slow down", not "broken", so the right
    response is RETRY WITH BACKOFF: wait, then try again.
    """
    for attempt in range(1, attempts + 1):
        try:
            return ask(question)
        except Exception as e:
            if "RESOURCE_EXHAUSTED" not in str(e) or attempt == attempts:
                raise
            time.sleep(45)  # the per-minute window resets; Google suggested ~40s


def evaluate_one(item: dict) -> dict:
    """Run one question through the full pipeline and score it."""
    start = time.time()
    try:
        result = ask_with_retry(item["question"])
        answer, sources = result["answer"], result["sources"]
    except Exception as e:  # record any remaining error rather than crash the whole run
        answer, sources = f"ERROR: {e}", []
    retrieved_text = " ".join(d.page_content for d in sources)
    refused = REFUSAL in normalize(answer)

    if item["type"] == "unanswerable":
        retrieval_hit, correct = None, refused  # correct = it refused
    else:
        retrieval_hit = all_groups_match(retrieved_text, item["evidence"])
        correct = (not refused) and all_groups_match(answer, item["answer"])

    return {"id": item["id"], "type": item["type"], "question": item["question"],
            "retrieval_hit": retrieval_hit, "correct": correct, "refused": refused,
            "answer": answer, "chunks": len(sources), "seconds": round(time.time() - start, 1)}


def pct(values: list[bool]) -> str:
    return f"{sum(values)}/{len(values)} = {100 * sum(values) / len(values):.0f}%" if values else "n/a"


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline on eval/eval_set.json")
    parser.add_argument("--only", help="comma-separated question ids to re-run, merged into the saved results")
    args = parser.parse_args()

    items = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    previous = {}
    if args.only:
        wanted = {int(x) for x in args.only.split(",")}
        if RESULTS_FILE.exists():
            previous = {r["id"]: r for r in json.loads(RESULTS_FILE.read_text(encoding="utf-8"))}
        items = [it for it in items if it["id"] in wanted]

    print(f"Evaluating {len(items)} questions | LLM: {config.LLM_PROVIDER} | "
          f"embeddings: {config.EMBEDDING_PROVIDER} | multi-query: {config.MULTI_QUERY} | "
          f"neighbours: {config.NEIGHBOR_CHUNKS}\n")

    # Two questions at a time in parallel: faster, but gentle on API rate limits.
    with ThreadPoolExecutor(max_workers=2) as pool:
        fresh = list(pool.map(evaluate_one, items))
    previous.update({r["id"]: r for r in fresh})
    results = sorted(previous.values(), key=lambda r: r["id"])

    for r in results:
        hit = "-" if r["retrieval_hit"] is None else ("hit " if r["retrieval_hit"] else "MISS")
        mark = "PASS" if r["correct"] else "FAIL"
        print(f"[{mark}] #{r['id']:<2} {r['type']:<12} retrieval:{hit:<4} | {r['question'][:70]}")
        if not r["correct"]:
            print(f"        answer: {r['answer'][:150]!r}")

    answerable = [r for r in results if r["type"] != "unanswerable"]
    unanswerable = [r for r in results if r["type"] == "unanswerable"]
    print("\n================ SUMMARY ================")
    print(f"Retrieval hit rate : {pct([r['retrieval_hit'] for r in answerable])}  (answerable questions)")
    print(f"Answer accuracy    : {pct([r['correct'] for r in answerable])}  (answerable questions)")
    print(f"Refusal accuracy   : {pct([r['correct'] for r in unanswerable])}  (unanswerable questions)")
    print(f"Overall            : {pct([r['correct'] for r in results])}")

    RESULTS_FILE.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFull results saved to {RESULTS_FILE.relative_to(config.PROJECT_ROOT)}")
