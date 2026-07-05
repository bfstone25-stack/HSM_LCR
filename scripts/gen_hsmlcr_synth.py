#!/usr/bin/env python3
"""Synthetic hierarchical multi-hop dataset generator for HSM-LCR reproduction.

Follows the paper's Sec 3.1 recipe (Task family 1: Multi-hop Reasoning):
  - documents organized chapter -> paragraph -> sentence
  - 3-8 hop chains of atomic facts planted as supporting sentences
  - distractors keep lexical overlap with the chain but break entailment
  - answer types: entity lookup / counting / boolean
  - generation-time gold: full hop chain, evidence sentence ids + level ids
    (needed to compute the paper's LIR / LCC / HCS metrics)

Scaled-down defaults vs paper (50k/5k/5k, avg 38k tok): we generate
5k/500/500 at ~8-32k tokens so retrieval-based eval fits our stack.
Seeds follow the paper: 2025 (train), 2026 (dev), 2027 (test).

Usage:
  python3 gen_hsmlcr_synth.py --out /tmp/hsmlcr_synth --split mini   # 1k/100/100
  python3 gen_hsmlcr_synth.py --out /tmp/hsmlcr_synth --split full   # 5k/500/500
"""
import argparse, json, os, random

FIRST = ["Aline","Boris","Chen","Dara","Emil","Farid","Grace","Hana","Ivo","Jules",
         "Kira","Lars","Mina","Nico","Odett","Pavel","Quinn","Rosa","Sten","Tara"]
CITIES = ["Arden","Brix","Corva","Dellum","Estra","Fenwick","Gorlan","Hestia",
          "Ilium","Jarrow","Kelmont","Lurent","Marrow","Nolava","Ostia","Pellam"]
ITEMS = ["ledger","compass","serum","manuscript","prism","relay","cipher","beacon"]
ORGS  = ["Meridian Lab","Halcyon Group","Vireo Institute","Northgate Guild",
         "Solstice Bureau","Atlas Consortium","Ember Society","Cobalt Union"]
REL = [
    ("works_for",   "{a} works for {b}."),
    ("based_in",    "{a} is based in {b}."),
    ("mentors",     "{a} mentors {b}."),
    ("custodian_of","{a} is the custodian of the {b}."),
    ("stored_in",   "The {a} is stored in {b}."),
    ("founded",     "{a} founded {b}."),
]
FILLER_TOPICS = ["harvest logistics","archive maintenance","river navigation",
    "glasswork traditions","seasonal migration","postal reform","bridge repair",
    "cartography methods","textile dyes","astronomy records","irrigation law"]

def sent_filler(rng):
    t = rng.choice(FILLER_TOPICS)
    return f"The committee reviewed notes on {t} and deferred further discussion to the next session."

def gen_chain(rng, hops):
    """Build a hop chain: person -> org -> city -> item ... alternating relations."""
    people = rng.sample(FIRST, hops + 2)
    orgs = rng.sample(ORGS, min(len(ORGS), hops + 1))
    cities = rng.sample(CITIES, min(len(CITIES), hops + 1))
    item = rng.choice(ITEMS)
    facts, ents = [], []
    a = people[0]; ents.append(a)
    for h in range(hops):
        kind = h % 3
        if kind == 0:
            b = orgs[h // 3 % len(orgs)]
            facts.append((f"{a} works for {b}.", a, b))
        elif kind == 1:
            b = cities[h // 3 % len(cities)]
            facts.append((f"{ents[-1] if isinstance(ents[-1],str) else a} is based in {b}."
                          .replace(ents[-1], facts[-1][2] if facts else a, 1)
                          if False else f"{facts[-1][2]} is based in {b}.", facts[-1][2], b))
        else:
            b = people[h // 3 + 1]
            facts.append((f"{b} is stationed at {facts[-1][2]}.", facts[-1][2], b))
        ents.append(facts[-1][2])
        a = facts[-1][2] if isinstance(facts[-1][2], str) else a
    # terminal fact ties the last entity to the item
    facts.append((f"The {item} is kept by {facts[-1][2]}.", facts[-1][2], item))
    return facts, item

def distractor_for(rng, fact_text):
    """Lexical overlap, broken entailment: swap one entity for an unused one."""
    words = fact_text.rstrip(".").split()
    swaps = [w for w in words if w in FIRST + CITIES + ORGS or w in [o.split()[0] for o in ORGS]]
    if not swaps:
        return None
    tgt = rng.choice(swaps)
    pool = [x for x in FIRST + CITIES if x != tgt and x not in fact_text]
    repl = rng.choice(pool)
    return fact_text.replace(tgt, repl, 1).rstrip(".") + ", according to an unverified marginal note that was later retracted."

def build_doc(rng, n_chapters, paras_per_ch, sents_per_para, chain_facts):
    """Assemble hierarchy; plant chain facts at random (ch,para,sent) slots; return doc + evidence map."""
    slots = [(c, p, s) for c in range(n_chapters) for p in range(paras_per_ch) for s in range(sents_per_para)]
    ev_slots = sorted(rng.sample(slots, len(chain_facts)))
    ev_map = {}  # slot -> fact idx
    for i, sl in enumerate(ev_slots):
        ev_map[sl] = i
    # distractors: 2 per fact, placed elsewhere
    d_texts = []
    for f, _, _ in chain_facts:
        for _ in range(2):
            d = distractor_for(rng, f)
            if d: d_texts.append(d)
    free = [sl for sl in slots if sl not in ev_map]
    d_slots = set(rng.sample(free, min(len(d_texts), len(free))))
    d_iter = iter(d_texts)
    chapters, evidence = [], []
    for c in range(n_chapters):
        paras = []
        for p in range(paras_per_ch):
            sents = []
            for s in range(sents_per_para):
                sl = (c, p, s)
                if sl in ev_map:
                    idx = ev_map[sl]
                    sents.append(chain_facts[idx][0])
                    evidence.append({"hop": idx, "chapter": c, "paragraph": p, "sentence": s,
                                     "text": chain_facts[idx][0]})
                elif sl in d_slots:
                    try: sents.append(next(d_iter))
                    except StopIteration: sents.append(sent_filler(rng))
                else:
                    sents.append(sent_filler(rng))
            paras.append(" ".join(sents))
        chapters.append({"title": f"Chapter {c+1}", "paragraphs": paras})
    return chapters, sorted(evidence, key=lambda e: e["hop"])

def make_example(rng, doc_id, scale):
    hops = rng.randint(3, 8)
    facts, item = gen_chain(rng, hops)
    n_ch = rng.randint(*scale["chapters"])
    ppc = rng.randint(*scale["paras"])
    spp = rng.randint(*scale["sents"])
    chapters, evidence = build_doc(rng, n_ch, ppc, spp, facts)
    start_entity = facts[0][1]
    qtype = rng.choice(["entity", "count", "bool"])
    if qtype == "entity":
        q = f"Starting from {start_entity}, follow the chain of affiliations and custody. Who or what ultimately keeps the {item}?"
        gold = facts[-1][1]
    elif qtype == "count":
        q = f"How many distinct steps (facts) link {start_entity} to the {item}?"
        gold = str(len(facts))
    else:
        truth = rng.random() < 0.5
        claim_holder = facts[-1][1] if truth else rng.choice([f for f in FIRST if f != facts[-1][1]])
        q = f"True or false: the {item} is kept by {claim_holder}."
        gold = "true" if truth else "false"
    return {
        "id": doc_id, "question": q, "answer": gold, "answer_type": qtype,
        "n_hops": len(facts), "chain": [f[0] for f in facts],
        "evidence": evidence,   # gold (hop, chapter, paragraph, sentence) for LIR/LCC/HCS
        "document": chapters,
    }

SCALES = {
    "mini": {"chapters": (4, 8),  "paras": (6, 10), "sents": (8, 14),
             "splits": {"train": (1000, 2025), "dev": (100, 2026), "test": (100, 2027)}},
    "full": {"chapters": (8, 16), "paras": (8, 14), "sents": (10, 18),
             "splits": {"train": (5000, 2025), "dev": (500, 2026), "test": (500, 2027)}},
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=["mini", "full"], default="mini")
    args = ap.parse_args()
    scale = SCALES[args.split]
    os.makedirs(args.out, exist_ok=True)
    for name, (n, seed) in scale["splits"].items():
        rng = random.Random(seed)
        path = os.path.join(args.out, f"multihop_{args.split}_{name}.jsonl")
        tok_est = 0
        with open(path, "w") as f:
            for i in range(n):
                ex = make_example(rng, f"{args.split}-{name}-{i:05d}", scale)
                tok_est += sum(len(p.split()) for ch in ex["document"] for p in ch["paragraphs"])
                f.write(json.dumps(ex) + "\n")
        print(f"{name}: {n} docs -> {path}  (~{tok_est//max(n,1)} words/doc avg)")

if __name__ == "__main__":
    main()
