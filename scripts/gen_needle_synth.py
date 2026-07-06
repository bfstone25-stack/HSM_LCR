#!/usr/bin/env python3
"""Needle-in-a-Haystack synthetic generator (Titans++ benchmark: Needle@1M scaled down).

Plants K needle facts ("The secret code for <name> is <token>.") at controlled depths
inside filler text, emits retrieval questions with gold answers + needle positions.
Used for Titans LTM-mechanism proxy: retrieval (Milvus/BM25 over chunks) vs truncated
-context baseline; metric = retrieval accuracy vs depth (paper's Needle heatmap analogue).

Usage: python3 gen_needle_synth.py --out DIR [--n 200] [--len-words 24000]
"""
import argparse, json, os, random, string

TOPICS = ["harbor logistics", "orchard maintenance", "glass kiln operations",
          "survey triangulation", "canal dredging schedules", "archive indexing",
          "beacon relay protocols", "granary inventories", "aqueduct repairs"]

def filler_sent(rng):
    t = rng.choice(TOPICS)
    n = rng.randint(3, 9)
    return f"The committee reviewed {n} reports concerning {t} and postponed further deliberation."

def needle(rng, i):
    name = "".join(rng.choices(string.ascii_uppercase, k=4))
    code = "".join(rng.choices(string.digits, k=6))
    return f"The secret code for project {name} is {code}.", name, code

def make_doc(rng, doc_id, len_words, k_needles):
    sents, words = [], 0
    while words < len_words:
        s = filler_sent(rng)
        sents.append(s); words += len(s.split())
    positions = sorted(rng.sample(range(len(sents)), k_needles))
    qa = []
    for j, pos in enumerate(positions):
        ntext, name, code = needle(rng, j)
        sents.insert(pos + j, ntext)
        depth = (pos + j) / len(sents)
        qa.append({"question": f"What is the secret code for project {name}?",
                   "answer": code, "depth": round(depth, 3), "sent_idx": pos + j})
    return {"id": doc_id, "text": " ".join(sents), "n_words": words, "qa": qa}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--len-words", type=int, default=24000)
    ap.add_argument("--needles", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(2025)
    path = os.path.join(args.out, f"needle_{args.len_words//1000}k.jsonl")
    with open(path, "w") as f:
        for i in range(args.n):
            f.write(json.dumps(make_doc(rng, f"needle-{i:04d}", args.len_words, args.needles)) + "\n")
    print(f"{args.n} docs x ~{args.len_words} words, {args.needles} needles each -> {path}")

if __name__ == "__main__":
    main()
