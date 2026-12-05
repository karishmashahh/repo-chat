# ============================================================
# eval_retrieval.py: measure how often search finds the right code
#
# For each question in eval_set.json, retrieve the top 5 chunks and
# check whether any of them overlaps the line range that holds the
# answer. This script makes no model calls, only embedding calls.
# ============================================================

import json
import chromadb

# retrieve_repo comes from repo_chat.py. That file must keep its question
# loop under `if __name__ == "__main__":`, otherwise importing it would
# start the chat instead of just loading the function.
from repo_chat import retrieve_repo

TOP_K = 5

def overlaps(a_start, a_end, b_start, b_end):
    """True if the line ranges [a_start, a_end] and [b_start, b_end] share
    at least one line. They do NOT overlap only when one range ends
    before the other begins."""
    return not (a_end < b_start or b_end < a_start)


def find_rank(results, item):
    """Rank (1 to TOP_K) of the first retrieved chunk that is in the right
    file and overlaps any acceptable region, or None if none does."""
    # Entries with "regions" list several acceptable places. Older entries
    # have a single path/start/end, which is wrapped into the same shape.
    regions = item.get("regions") or [
        {"path": item["path"], "start": item["start"], "end": item["end"]}]
    for rank, r in enumerate(results, start=1):
        for reg in regions:
            if r["path"] == reg["path"] and overlaps(
                    r["start_line"], r["end_line"], reg["start"], reg["end"]):
                return rank
    return None


def main():
    with open("eval_set.json", encoding="utf-8") as f:
        items = json.load(f)

    client = chromadb.PersistentClient(path="./chroma_db")
    collections = {}   # one open collection per repo name

    ranks = []         # rank of the first hit for each scored question
    misses = []        # questions where nothing in the top 5 was a hit
    skipped = 0

    for item in items:
        # Questions with no answer in the repo can't be scored by
        # retrieval. They test the refusal behaviour of the chatbot instead.
        if not (item.get("regions") or item.get("path")):
            skipped += 1
            continue

        # The "repo" field is optional. It defaults to micrograd.
        repo = item.get("repo", "micrograd")
        if repo not in collections:
            collections[repo] = client.get_or_create_collection(name=repo)

        results = retrieve_repo(collections[repo], item["question"], top_k=TOP_K)
        rank = find_rank(results, item)
        ranks.append(rank)

        if rank is None:
            misses.append((item, results))

    total = len(ranks)
    print(f"scored {total} questions, skipped {skipped} with no answer in the repo\n")

    # hit@k: the share of questions whose first hit was at rank k or better
    for k in (1, 3, 5):
        hits = sum(1 for r in ranks if r is not None and r <= k)
        print(f"hit@{k}: {hits}/{total} = {hits / total:.0%}")

    # For each miss, show what was retrieved so you can see why it failed
    if misses:
        print("\nMISSES")
        for item, results in misses:
            print(f"\n  question: {item['question']}")
            regions = item.get("regions") or [{"path": item["path"], "start": item["start"], "end": item["end"]}]
            print("  wanted:   " + "  |  ".join(f"{g['path']}:{g['start']}-{g['end']}" for g in regions))
            for r in results:
                print(f"    got {r['path']}:{r['start_line']}-{r['end_line']}  {r['name']}")


if __name__ == "__main__":
    main()