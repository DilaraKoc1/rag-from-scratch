import json
from pathlib import Path

from rag.chunking import paragraph_chunks
from rag.embedding import embed
from rag.retrieval import retrieve
from rag.generation import ask_llm, build_prompt, PROMPTS
from rag.config import CHAT_MODEL



def load_goldset(path="eval/goldset.jsonl"):
    """Load the test questions, one JSON object per line.

    relevant_ids: chunks that contain the answer, empty if the handbook has none.
    answer: reference answer for humans, not used by the code.
    keywords: strings that must all appear in a correct answer.
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def evaluate_retrieval(goldset, chunks, chunk_vectors, k=3):
    """Print results per question and return (Hit@k, Recall@k).

    Hit@k: share of questions with at least one relevant chunk in the top k.
    Recall@k: average share of the relevant chunks found in the top k.
    Unanswerable questions are skipped because they have no relevant chunk.
    """
    answerable = [item for item in goldset if item["relevant_ids"]]
    hits = 0
    recall_sum = 0
    for item in answerable:
        results = retrieve(item["question"], chunks, chunk_vectors, k=k)
        found_ids = [chunk.id for chunk, score in results]
        relevant = item["relevant_ids"]

        found = sum(rid in found_ids for rid in relevant)
        hit = found > 0
        recall = found / len(relevant)

        hits += hit
        recall_sum += recall

        label = "HIT " if recall == 1 else "PART" if hit else "MISS"
        print(f"{label} {item['question']}")
        print(f"     expected {relevant}, got {found_ids}  (recall {recall:.0%})")

    n = len(answerable)
    return hits / n, recall_sum / n


def normalize(text):
    """Lowercase and unify apostrophes, so "I Don’t" matches "don't"."""
    return text.lower().replace("’", "'")


def missing_keywords(answer, keywords):
    """Return the keywords that do not appear in the answer."""
    normalized = normalize(answer)
    return [kw for kw in keywords if kw.lower() not in normalized]


def is_refusal(answer):
    """Check whether the answer contains "don't know", even if more text follows."""
    return "don't know" in normalize(answer)


def evaluate_generation(goldset, chunks, chunk_vectors, k=3, variant="baseline", model=CHAT_MODEL):
    """Print answers and error counts, return the keyword accuracy.

    False refusals: answerable questions where the model says it doesn't know.
    Invented: unanswerable questions where the model does not refuse. Wrong answers
    to answerable questions are not counted here, they only show up as FAIL.
    """
    passed = 0
    false_refusals = 0
    invented = 0
    for item in goldset:
        retrieved = retrieve(item["question"], chunks, chunk_vectors, k=k)
        answer = ask_llm(build_prompt(item["question"], retrieved, variant), model)
        missing = missing_keywords(answer, item["keywords"])
        ok = not missing
        passed += ok

        answerable = bool(item["relevant_ids"])
        refused = is_refusal(answer)
        false_refusals += answerable and refused
        invented += not answerable and not refused

        print(f"{'PASS' if ok else 'FAIL'} {item['question']}")
        print(f"     answer: {answer.strip().replace(chr(10), ' ')}")
        if missing:
            print(f"     missing: {missing}")

    n_answerable = sum(bool(item["relevant_ids"]) for item in goldset)
    n_unanswerable = len(goldset) - n_answerable
    print(f"False refusals: {false_refusals}/{n_answerable}")
    print(f"Invented:       {invented}/{n_unanswerable}")
    return passed / len(goldset)


if __name__ == "__main__":
    chunks = paragraph_chunks()
    chunk_vectors = embed([c.text for c in chunks])
    goldset = load_goldset()
    MODELS = ["qwen3:4b-instruct", "llama3.1:8b", "qwen2.5:14b"]
    for k in (1, 3):
        print(f"\n--- k={k} ---")
        hit_rate, recall = evaluate_retrieval(goldset, chunks, chunk_vectors, k=k)
        print(f"Hit@{k}:    {hit_rate:.0%}")
        print(f"Recall@{k}: {recall:.0%}")
    print("\n--- generation (k=3) ---")
    for model in MODELS:
        for variant in PROMPTS:
            print(f"\n--- {model} | {variant} ---")
            accuracy = evaluate_generation(goldset, chunks, chunk_vectors, k=3, variant=variant, model=model)
            print(f"Keyword accuracy: {accuracy:.0%}")
