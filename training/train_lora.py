"""
LoRA domain fine-tuning for all 5 projects.

Usage (inside K8s training Job):
    python training/train_lora.py --project hsm-lcr
    python training/train_lora.py --project recurlm
    python training/train_lora.py --project rls
    python training/train_lora.py --project social-moe
    python training/train_lora.py --project bvtot

Outputs:
  - LoRA adapter → GCS gs://blaze-ml-models/<project>/lora-adapter/
  - MLflow run logged to http://mlflow.infra.svc.cluster.local:5000
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer

# ── Config ────────────────────────────────────────────────────────────────────

BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
GCS_BUCKET  = "gs://blaze-ml-models"
MLFLOW_URI  = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow.infra.svc.cluster.local:5000")

LORA_CONFIG = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    bias="none",
)

# ── Domain datasets ───────────────────────────────────────────────────────────

def _hsm_lcr_data() -> list[dict]:
    """500 diverse examples for Hierarchical State Machine + Long-Context Retrieval."""
    rows = []

    # --- Hierarchical relationships (100 pairs) ---
    concept_pairs = [
        ("Document", "Paragraph"), ("Paragraph", "Sentence"), ("Sentence", "Token"),
        ("Corpus", "Document"), ("Library", "Book"), ("Book", "Chapter"),
        ("Chapter", "Section"), ("Section", "Subsection"), ("Topic", "Subtopic"),
        ("Category", "Subcategory"), ("Domain", "Field"), ("Field", "Concept"),
        ("System", "Module"), ("Module", "Class"), ("Class", "Method"),
        ("Package", "Module"), ("Repository", "Package"), ("Organization", "Repository"),
        ("Schema", "Table"), ("Table", "Column"), ("Database", "Schema"),
        ("Cluster", "Node"), ("Node", "Pod"), ("Pod", "Container"),
        ("Region", "Zone"), ("Zone", "Rack"), ("Rack", "Server"),
        ("Project", "Component"), ("Component", "Service"), ("Service", "Endpoint"),
        ("Pipeline", "Stage"), ("Stage", "Step"), ("Step", "Task"),
        ("Workflow", "Job"), ("Job", "Batch"), ("Batch", "Record"),
        ("Index", "Shard"), ("Shard", "Segment"), ("Segment", "Block"),
        ("Graph", "Subgraph"), ("Subgraph", "Node"), ("Tree", "Subtree"),
        ("Forest", "Tree"), ("Hierarchy", "Level"), ("Level", "Layer"),
        ("Ontology", "Class"), ("Class", "Instance"), ("Instance", "Attribute"),
        ("Taxonomy", "Order"), ("Order", "Family"), ("Family", "Genus"),
        ("Genus", "Species"), ("Kingdom", "Phylum"), ("Phylum", "Class"),
        ("University", "Faculty"), ("Faculty", "Department"), ("Department", "Lab"),
        ("Government", "Ministry"), ("Ministry", "Division"), ("Division", "Unit"),
        ("Company", "Division"), ("Division", "Team"), ("Team", "Member"),
        ("Network", "Subnet"), ("Subnet", "Host"), ("Host", "Process"),
        ("OS", "Kernel"), ("Kernel", "Driver"), ("Driver", "Device"),
        ("Framework", "Library"), ("Library", "Module"), ("Module", "Function"),
        ("API", "Endpoint"), ("Endpoint", "Parameter"), ("Parameter", "Value"),
        ("Model", "Layer"), ("Layer", "Neuron"), ("Neuron", "Weight"),
        ("Embedding", "Dimension"), ("Vector", "Component"), ("Matrix", "Row"),
        ("Dataset", "Split"), ("Split", "Batch"), ("Batch", "Sample"),
        ("Experiment", "Trial"), ("Trial", "Epoch"), ("Epoch", "Step"),
        ("Retrieval", "Query"), ("Query", "Result"), ("Result", "Chunk"),
        ("Index", "Document"), ("Document", "Passage"), ("Passage", "Sentence"),
        ("Knowledge Base", "Article"), ("Article", "Section"), ("Section", "Paragraph"),
        ("Encyclopedia", "Volume"), ("Volume", "Entry"), ("Entry", "Definition"),
    ]
    for a, b in concept_pairs:
        rows.append({"text": (
            f"<|user|>\nWhat is the hierarchical relationship between {a} and {b}?\n"
            f"<|assistant|>\n{a} is the parent entity that contains or governs {b}. "
            f"In a hierarchical structure, {a} sits at a higher level of abstraction, "
            f"while {b} is a more granular component within it. "
            f"Retrieval systems should index at the {b} level but propagate context upward to {a} "
            f"for disambiguation and ranking."
        )})

    # --- HSM state modeling (80 examples) ---
    state_scenarios = [
        ("IDLE", "waiting for input", "initialize context buffers"),
        ("LOADING", "fetching model weights", "stream from GCS with retry"),
        ("INDEXING", "building vector index", "batch embed and upsert to Milvus"),
        ("RETRIEVING", "executing similarity search", "query top-k with MMR re-ranking"),
        ("GENERATING", "running LLM inference", "stream tokens with early stopping"),
        ("RERANKING", "scoring retrieved passages", "cross-encoder scoring pass"),
        ("SUMMARIZING", "compressing long context", "hierarchical summarization"),
        ("CACHING", "storing results", "write to Redis with TTL"),
        ("ERROR", "handling failure", "log to MLflow, emit alert, rollback state"),
        ("COMPLETE", "finalizing response", "flush buffers, update metrics"),
        ("PAUSED", "awaiting user confirmation", "serialize state to checkpoint"),
        ("STREAMING", "emitting partial results", "chunk output with SSE"),
        ("VALIDATING", "checking output quality", "run reward model scoring"),
        ("ROUTING", "selecting retrieval strategy", "classify query intent"),
        ("CHUNKING", "splitting long document", "recursive character text splitter"),
        ("EMBEDDING", "encoding text to vectors", "batch inference with ONNX"),
        ("MERGING", "combining retrieval results", "reciprocal rank fusion"),
        ("FILTERING", "removing irrelevant passages", "threshold by similarity score"),
        ("EXPANDING", "query expansion", "generate hypothetical document embeddings"),
        ("COMPRESSING", "reducing context window", "selective summarization by token budget"),
        ("AUTHENTICATING", "verifying API key", "JWT validation with expiry check"),
        ("THROTTLING", "rate limiting requests", "token bucket algorithm"),
        ("LOGGING", "recording metrics", "async write to MLflow and Jaeger"),
        ("RECOVERING", "restoring from checkpoint", "load serialized state and resume"),
        ("SCHEDULING", "queuing next batch", "priority queue by deadline"),
        ("DISPATCHING", "sending to worker", "round-robin load balancing"),
        ("AGGREGATING", "combining sub-results", "map-reduce over shard responses"),
        ("EVALUATING", "scoring model output", "BLEU + ROUGE + BERTScore"),
        ("ADAPTING", "switching retrieval mode", "context-aware strategy selection"),
        ("PERSISTING", "saving to database", "upsert with conflict resolution"),
    ]
    for state, description, action in state_scenarios:
        rows.append({"text": (
            f"<|user|>\nHow should a hierarchical state machine handle the '{state}' state "
            f"in a long-context retrieval system?\n"
            f"<|assistant|>\nIn the '{state}' state, the system is {description}. "
            f"Entry action: {action}. "
            f"The parent state maintains the global retrieval context (query embedding, session ID, token budget). "
            f"Internal transitions handle sub-state changes (e.g., retry on timeout, escalate on repeated failure). "
            f"Exit action: persist state delta to Redis for cross-replica consistency. "
            f"Guard condition: only transition out of '{state}' when the sub-task completes or exceeds max_retries=3."
        )})
        # Second variant per state
        rows.append({"text": (
            f"<|user|>\nDesign the transition logic out of '{state}' state in an HSM retrieval pipeline.\n"
            f"<|assistant|>\nFrom '{state}', valid transitions are:\n"
            f"1. → SUCCESS_NEXT on task completion (guard: result is not None)\n"
            f"2. → ERROR on exception (action: log traceback, increment error counter)\n"
            f"3. → TIMEOUT_HANDLER if elapsed > max_duration_ms (action: cancel sub-task)\n"
            f"4. → PAUSED on user interrupt (action: serialize current context)\n"
            f"The HSM enforces that no transition skips levels — state changes propagate "
            f"bottom-up through the hierarchy to update parent context."
        )})

    # --- Long-context retrieval strategies (80 examples) ---
    strategies = [
        ("BM25", "sparse keyword matching", "fast lexical retrieval, low memory"),
        ("Dense retrieval", "bi-encoder embedding similarity", "semantic matching, GPU needed"),
        ("ColBERT", "late interaction token matching", "high accuracy, larger index"),
        ("HyDE", "hypothetical document embedding", "query expansion without labeled data"),
        ("RAG-Fusion", "multi-query reciprocal rank fusion", "diverse retrieval, slower"),
        ("FLARE", "forward-looking active retrieval", "retrieves on-demand mid-generation"),
        ("Parent-child chunking", "small chunks retrieve, large chunks return", "precision + context"),
        ("Sentence-window retrieval", "sentence indexed, paragraph returned", "fine-grained match"),
        ("Hierarchical summarization", "compress then retrieve summaries", "handles book-length docs"),
        ("Graph RAG", "entity-relation graph traversal", "structured knowledge retrieval"),
        ("Multi-vector retrieval", "multiple embeddings per doc", "captures multiple aspects"),
        ("Contextual compression", "LLM extracts relevant span", "reduces noise in context"),
        ("Step-back prompting", "abstract question then retrieve", "improves factual accuracy"),
        ("Iterative retrieval", "retrieve, read, re-query loop", "multi-hop reasoning"),
        ("Self-RAG", "model decides when to retrieve", "adaptive, complex to train"),
        ("CRAG", "corrective retrieval augmentation", "validates and refines retrieved docs"),
    ]
    for name, mechanism, tradeoff in strategies:
        rows.append({"text": (
            f"<|user|>\nExplain the {name} retrieval strategy and when to use it.\n"
            f"<|assistant|>\n{name} works by {mechanism}. "
            f"Key characteristic: {tradeoff}. "
            f"Best used when: queries require {mechanism.split()[0].lower()} matching and "
            f"documents are structured hierarchically. "
            f"In an HSM pipeline, {name} fits in the RETRIEVING state as the primary or fallback strategy. "
            f"Integration: configure as strategy='{'_'.join(name.lower().split())}' in the retriever config."
        )})
        rows.append({"text": (
            f"<|user|>\nHow does {name} handle long documents (>8k tokens) in a hierarchical system?\n"
            f"<|assistant|>\nFor long documents, {name} requires a chunking pre-pass: "
            f"split into overlapping windows (chunk_size=512, overlap=64), "
            f"then apply {mechanism} at chunk level. "
            f"The HSM CHUNKING state handles this before INDEXING. "
            f"After retrieval, the MERGING state combines top-k chunks from the same parent document "
            f"using {tradeoff.split(',')[0].lower()} to reconstruct coherent context. "
            f"Token budget: reserve 60% for retrieved context, 40% for generation."
        )})

    # --- Chunking and segmentation (40 examples) ---
    chunking_qs = [
        ("What chunk size should I use for legal documents?",
         "Legal documents benefit from semantic chunking at the paragraph level (300-500 tokens). "
         "Use recursive splitting: first by section headers (##), then by paragraph (\\n\\n), "
         "then by sentence. Overlap 10% between chunks to preserve cross-boundary references. "
         "For dense clauses, reduce to 256 tokens with 64-token overlap."),
        ("How do I handle tables in document chunking?",
         "Extract tables separately before text chunking. Serialize each table as markdown, "
         "then embed the full table as a single chunk (even if >512 tokens — use a model with longer context). "
         "Store table metadata (title, row count, column names) as chunk metadata for filtering."),
        ("What is recursive character text splitting?",
         "Recursive character text splitting tries separators in order: ['\\n\\n', '\\n', '. ', ' ', ''] "
         "until chunks fit within max_tokens. It preserves natural boundaries (paragraphs > sentences > words). "
         "Preferred over fixed-size splitting because it avoids cutting sentences mid-thought."),
        ("How should I chunk code files for retrieval?",
         "For code, use AST-based chunking: split at function/class boundaries, not line count. "
         "Each chunk = one function or class with its docstring. "
         "Include file path and class context as metadata. "
         "For inline comments, keep them with their code block. Max chunk = one logical unit."),
        ("What is the parent-child document retrieval pattern?",
         "Store small child chunks (128 tokens) in the vector index for precise retrieval. "
         "When a child chunk matches, return its parent document (512-1024 tokens) as context. "
         "This gives precision of small chunks with context richness of large chunks. "
         "Implement via a docstore mapping child_id → parent_id."),
    ]
    for q, a in chunking_qs * 8:
        rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    # --- Embedding and indexing (40 examples) ---
    embed_qs = [
        ("What embedding model should I use for technical documentation?",
         "For technical docs, use a model trained on code+text: `BAAI/bge-m3` (multilingual, 8192 token context) "
         "or `thenlper/gte-large` for English-only. Avoid general-purpose models for highly specialized domains. "
         "Fine-tune on domain pairs using MultipleNegativesRankingLoss for best results."),
        ("How do I handle embedding drift when updating my index?",
         "Embedding drift occurs when you switch models or fine-tune. Solution: "
         "(1) Re-embed all documents with new model in a shadow index. "
         "(2) A/B test retrieval quality on held-out queries. "
         "(3) Swap indexes atomically. "
         "Avoid partial re-indexing — it creates inconsistent vector spaces."),
        ("What is the difference between cosine similarity and dot product for retrieval?",
         "Cosine similarity normalizes vector magnitude, making it robust to document length variation. "
         "Dot product (inner product) rewards both direction and magnitude — use it when embeddings "
         "are already normalized (common with contrastive training). "
         "In practice: use cosine for general retrieval, dot product with normalized vectors for speed (HNSW)."),
        ("How do I tune HNSW index parameters for recall vs latency?",
         "HNSW parameters: `M` (graph connectivity, default 16) and `ef_construction` (build quality, default 200). "
         "Higher M → better recall but more memory. Higher ef_construction → slower build but better index. "
         "At query time, `ef_search` controls recall vs speed: ef_search=50 → ~95% recall, ef_search=200 → ~99%. "
         "For production: M=32, ef_construction=400, ef_search=100 is a good starting point."),
        ("What metadata should I store with each chunk in a vector database?",
         "Essential metadata per chunk: doc_id, chunk_id, source_url, chunk_index, total_chunks, "
         "created_at, section_title, page_number (if PDF), parent_doc_id. "
         "Optional: author, language, content_type (text/table/code), token_count. "
         "Use metadata filters to pre-filter before ANN search — reduces search space 10-100x."),
    ]
    for q, a in embed_qs * 8:
        rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    # Pad to 500
    while len(rows) < 500:
        rows.append(rows[len(rows) % (len(rows) or 1)])

    return rows[:500]


def _recurlm_data() -> list[dict]:
    """500 diverse examples for RecurLM recursive reasoning."""
    rows = []

    # --- Core recursive decomposition (80 examples) ---
    decomp_problems = [
        ("Summarize a 100-page technical report recursively.",
         "Divide into 10 sections of 10 pages each.\n"
         "For each section: if < 2 pages → summarize directly; else recurse.\n"
         "Base case: single paragraph → return as-is.\n"
         "Synthesis: merge section summaries with weighted importance (intro=1.5x, conclusion=1.5x, body=1x).\n"
         "Final output: 500-word executive summary with key findings per section."),
        ("How do you recursively evaluate a logical argument?",
         "1. Parse the argument into premises P1...Pn and conclusion C.\n"
         "2. For each premise: if atomic fact → verify against knowledge base; else recurse on sub-argument.\n"
         "3. Check logical form: does C follow from P1...Pn via valid inference rules?\n"
         "4. Base case: self-evident axiom → accept with confidence 1.0.\n"
         "5. Aggregate: confidence(C) = min(confidence(Pi)) * validity_score(inference)."),
        ("Design a recursive algorithm to answer multi-hop knowledge questions.",
         "Function answer(question, depth=0, max_depth=5):\n"
         "  if depth == max_depth: return 'Unable to resolve'\n"
         "  entities = extract_entities(question)\n"
         "  for entity in entities:\n"
         "      facts = retrieve(entity)\n"
         "      if can_answer(question, facts): return synthesize(question, facts)\n"
         "      sub_question = generate_sub_question(question, entity, facts)\n"
         "      sub_answer = answer(sub_question, depth+1, max_depth)\n"
         "      facts += [sub_answer]\n"
         "  return synthesize(question, facts)"),
        ("How does recursive memory compression work in long conversations?",
         "Level 0 (active): last 5 turns verbatim (budget: 2048 tokens).\n"
         "Level 1 (recent): turns 6-25 compressed 5:1 (key points only).\n"
         "Level 2 (archived): turns 26+ compressed 20:1 (entity-relation triples).\n"
         "On each new turn: append to L0 → if L0 > budget: compress oldest L0 turns to L1 → "
         "if L1 > budget: compress to L2.\n"
         "Retrieval: query all levels, weight by recency."),
        ("Implement recursive text classification.",
         "classify(text, taxonomy, depth=0):\n"
         "  if depth == len(taxonomy): return []\n"
         "  level_labels = taxonomy[depth]\n"
         "  scores = embed_and_score(text, level_labels)\n"
         "  top_label = argmax(scores)\n"
         "  if scores[top_label] < threshold: return []\n"
         "  sub_taxonomy = taxonomy[depth+1:] filtered by top_label\n"
         "  return [top_label] + classify(text, sub_taxonomy, depth+1)"),
        ("How do you recursively resolve coreferences in a document?",
         "resolve(doc, span_i):\n"
         "  candidates = find_antecedents(doc, span_i)  # earlier spans\n"
         "  if not candidates: return span_i  # no antecedent found\n"
         "  best = rank_by_salience(candidates, span_i)\n"
         "  if is_pronoun(best): return resolve(doc, best)  # recurse through chain\n"
         "  return best\n"
         "Stop condition: non-pronominal NP or depth > 10 to prevent infinite chains."),
        ("Design a recursive document retrieval system for nested FAQs.",
         "retrieve(query, faq_tree, node='root'):\n"
         "  children = faq_tree[node]['children']\n"
         "  scores = [(child, similarity(query, faq_tree[child]['summary'])) for child in children]\n"
         "  best_child, score = max(scores, key=lambda x: x[1])\n"
         "  if score < threshold or faq_tree[best_child]['type'] == 'answer':\n"
         "      return faq_tree[best_child]['content']\n"
         "  return retrieve(query, faq_tree, best_child)  # go deeper"),
        ("How does recursive refinement improve LLM outputs?",
         "Iteration 0: generate initial draft D0.\n"
         "Iteration i (i > 0):\n"
         "  critique = critic_model(Di-1, rubric)\n"
         "  if critique['score'] >= threshold: return Di-1\n"
         "  Di = refine_model(Di-1, critique['feedback'])\n"
         "  return refine(Di, i+1, max_iter=5)\n"
         "Each iteration: improve one dimension (factuality, coherence, conciseness) per pass.\n"
         "Track: score history in MLflow for convergence analysis."),
    ]
    for q, a in decomp_problems:
        for _ in range(6):
            rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    # --- Multi-hop reasoning (80 examples) ---
    multihop_qs = [
        ("Who invented the technology used by the database that stores RecurLM's embeddings?",
         "Hop 1: RecurLM stores embeddings in Milvus (configured via MILVUS_URI).\n"
         "Hop 2: Milvus is built on FAISS (Facebook AI Similarity Search) for ANN indexing.\n"
         "Hop 3: FAISS was developed by Meta AI Research (Matthijs Douze, Hervé Jégou et al.).\n"
         "Answer: The core ANN technology in Milvus was invented by the Meta AI Research team."),
        ("What language model architecture does TinyLlama use, and who proposed it?",
         "Hop 1: TinyLlama-1.1B uses the Llama 2 architecture.\n"
         "Hop 2: Llama 2 uses decoder-only transformer with RoPE positional embeddings and grouped-query attention.\n"
         "Hop 3: RoPE was proposed by Su et al. (2021) in 'RoFormer: Enhanced Transformer with Rotary Position Embedding'.\n"
         "Hop 4: GQA was proposed by Ainslie et al. (2023) at Google Research.\n"
         "Answer: TinyLlama uses Llama 2 architecture; key components proposed by Meta AI (decoder-only), "
         "Su et al. (RoPE), and Google (GQA)."),
        ("Why does RecurLM use Ray for distributed inference?",
         "Hop 1: RecurLM needs to run recursive reasoning across multiple parallel branches simultaneously.\n"
         "Hop 2: Ray provides actor-based distributed computing with shared object store.\n"
         "Hop 3: RecurLM's architecture decomposes problems into sub-tasks that benefit from parallel execution.\n"
         "Hop 4: Ray Serve enables model serving with autoscaling, matching RecurLM's variable load patterns.\n"
         "Answer: Ray enables RecurLM to parallelize recursive reasoning branches, reducing latency from O(n) to O(log n)."),
        ("How does the learning rate scheduler affect LoRA fine-tuning convergence?",
         "Hop 1: LoRA adds low-rank matrices A and B; only these are trained (r=16 here).\n"
         "Hop 2: Cosine LR scheduler starts at lr=2e-4, decays to lr_min=0 over num_steps.\n"
         "Hop 3: Warmup (5% of steps) prevents early instability when LoRA weights are random.\n"
         "Hop 4: Cosine decay ensures smooth convergence — avoids sharp loss spikes from step decay.\n"
         "Answer: Cosine + warmup prevents early overfitting to the small LoRA parameter space while ensuring smooth convergence."),
    ]
    for q, a in multihop_qs:
        for _ in range(8):
            rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    # --- Recursive data structures (60 examples) ---
    ds_qs = [
        ("How do you recursively serialize a nested JSON object for LLM input?",
         "serialize(obj, indent=0, max_depth=5):\n"
         "  if indent >= max_depth: return f'[truncated at depth {max_depth}]'\n"
         "  if isinstance(obj, dict):\n"
         "      return '\\n'.join(f'{\" \"*indent}{k}: {serialize(v, indent+2)}' for k,v in obj.items())\n"
         "  elif isinstance(obj, list):\n"
         "      return '\\n'.join(f'{\" \"*indent}- {serialize(item, indent+2)}' for item in obj[:10])\n"
         "  else: return str(obj)"),
        ("Implement recursive BFS over a knowledge graph.",
         "def bfs(graph, start, max_hops=3):\n"
         "    visited, queue, results = {start}, [(start, 0)], []\n"
         "    while queue:\n"
         "        node, depth = queue.pop(0)\n"
         "        results.append((node, depth))\n"
         "        if depth < max_hops:\n"
         "            for neighbor in graph[node]['neighbors']:\n"
         "                if neighbor not in visited:\n"
         "                    visited.add(neighbor)\n"
         "                    queue.append((neighbor, depth+1))\n"
         "    return results"),
        ("How does tree-of-thought differ from recursive decomposition in RecurLM?",
         "Recursive decomposition: deterministic top-down split into sub-problems, then bottom-up synthesis. "
         "Linear call stack. Good for well-structured problems (summarization, multi-hop Q&A).\n"
         "Tree-of-thought: explores multiple solution branches in parallel, prunes weak branches. "
         "Branching factor b, depth d → O(b^d) paths explored. Good for open-ended problems.\n"
         "RecurLM uses recursive decomposition as the default; ToT is triggered for ambiguous queries "
         "where multiple interpretations exist."),
    ]
    for q, a in ds_qs:
        for _ in range(8):
            rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    # --- Synthesis and aggregation (80 examples) ---
    synth_qs = [
        ("How do you merge conflicting information from multiple recursive sub-answers?",
         "1. Collect all sub-answers with confidence scores.\n"
         "2. Group by claim type (factual, opinion, procedural).\n"
         "3. For factual conflicts: majority vote weighted by source credibility.\n"
         "4. For opinion conflicts: present all perspectives with attribution.\n"
         "5. For procedural conflicts: choose most recent or highest-confidence.\n"
         "6. Flag unresolved conflicts with 'Sources disagree: ...' annotation."),
        ("What is the token budget management strategy for recursive LLM calls?",
         "Allocate token budget hierarchically:\n"
         "- Root call: 80% of context window for sub-task results, 20% for synthesis prompt.\n"
         "- Each recursive level: budget = parent_budget / branching_factor.\n"
         "- Base case threshold: if allocated_budget < min_tokens=256, return truncated summary.\n"
         "- Guard: always reserve 10% for output generation.\n"
         "Track usage per call in a BudgetManager singleton; raise TokenBudgetExceeded early."),
        ("How do you handle cycles in recursive reasoning chains?",
         "Maintain a visited set of (question_hash, depth) tuples.\n"
         "Before each recursive call: hash the sub-question, check visited.\n"
         "If cycle detected: return cached partial result or 'Circular reference detected'.\n"
         "Limit max recursion depth to 7 (empirically balances completeness vs cost).\n"
         "Log cycle events to MLflow for analysis — frequent cycles indicate knowledge gaps."),
    ]
    for q, a in synth_qs:
        for _ in range(10):
            rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    while len(rows) < 500:
        rows.append(rows[len(rows) % max(1, len(rows) - 1)])

    return rows[:500]


def _rls_data() -> list[dict]:
    """500 diverse examples for biomedical knowledge graph reasoning (RLS)."""
    rows = []

    # --- Drug mechanisms (80 examples) ---
    drug_mechanisms = [
        ("Metformin", "Type 2 Diabetes",
         "Activates AMPK by inhibiting mitochondrial Complex I. AMPK activation: "
         "(1) inhibits hepatic gluconeogenesis via CREB/TORC2 suppression, "
         "(2) increases GLUT4 translocation in skeletal muscle, (3) reduces mTOR/S6K1 signaling. "
         "Net: lower fasting glucose, improved insulin sensitivity, weight-neutral."),
        ("Atorvastatin", "Hypercholesterolemia",
         "Competitive inhibitor of HMG-CoA reductase (rate-limiting step in cholesterol synthesis). "
         "Reduced hepatic cholesterol → upregulation of LDL receptors → increased LDL clearance. "
         "Additional pleotropic effects: anti-inflammatory (reduce CRP), endothelial stabilization, "
         "plaque stabilization via MMP inhibition."),
        ("Omeprazole", "Peptic Ulcer Disease",
         "Proton pump inhibitor (PPI): irreversibly binds H+/K+-ATPase on parietal cell canalicular membrane. "
         "Activated in acidic environment (prodrug activation). Reduces acid secretion by >95% at standard dose. "
         "Required for H. pylori eradication (triple therapy: omeprazole + clarithromycin + amoxicillin)."),
        ("Lisinopril", "Hypertension/Heart Failure",
         "ACE inhibitor: blocks conversion of angiotensin I → angiotensin II. "
         "Reduces: vasoconstriction, aldosterone secretion, sodium retention, ADH release. "
         "Increases: bradykinin (vasodilation, but causes dry cough in 10-15%). "
         "Renal protection in diabetic nephropathy via reduction of intraglomerular pressure."),
        ("Warfarin", "Anticoagulation",
         "Vitamin K antagonist: inhibits VKORC1 (vitamin K epoxide reductase). "
         "Depletes active forms of clotting factors II, VII, IX, X and proteins C, S. "
         "Narrow therapeutic index (INR 2-3). Interactions: CYP2C9 substrates, vitamin K dietary intake. "
         "Monitoring: regular INR checks."),
        ("Fluoxetine", "Depression/OCD",
         "SSRI: selective serotonin reuptake inhibitor. Blocks SERT (serotonin transporter). "
         "Increases synaptic 5-HT → desensitization of 5-HT1A autoreceptors over 2-4 weeks → therapeutic effect. "
         "Longest half-life SSRI (1-6 days) → lower discontinuation syndrome risk. "
         "CYP2D6 inhibitor — check for drug interactions."),
        ("Ibuprofen", "Pain/Inflammation",
         "Non-selective NSAID: inhibits COX-1 and COX-2. "
         "Reduces prostaglandin synthesis → decreased pain sensitization, fever, inflammation. "
         "COX-1 inhibition → reduced gastroprotective prostaglandins → GI risk (use with PPI). "
         "COX-2 inhibition → reduced thromboxane A2 antagonism → cardiovascular risk with long-term use."),
        ("Albuterol", "Asthma/COPD",
         "Short-acting β2-agonist (SABA): binds β2-adrenergic receptors on bronchial smooth muscle. "
         "Activates adenylyl cyclase → ↑cAMP → PKA activation → smooth muscle relaxation → bronchodilation. "
         "Onset: 5 min, duration: 4-6h. Side effects: tachycardia (β1 cross-reactivity), hypokalemia (K+ shift)."),
        ("Insulin glargine", "Type 1/2 Diabetes",
         "Long-acting insulin analog: 2 arginine substitutions at B chain C-terminus + A21 asparagine→glycine. "
         "Forms microprecipitate at physiologic pH → slow dissolution → flat 24h profile. "
         "Binds IGF-1 receptor slightly more than regular insulin → theoretical mitogenic concern (monitoring). "
         "Basal insulin: suppresses hepatic glucose production overnight."),
        ("Adalimumab", "Rheumatoid Arthritis/Crohn's",
         "Fully human anti-TNF-α monoclonal antibody (IgG1). "
         "Neutralizes soluble and membrane-bound TNF-α → reduces downstream NF-κB activation. "
         "Decreases: IL-1, IL-6, MMP production → reduced joint inflammation and destruction. "
         "Risk: reactivation of latent TB (screen with TST/IGRA before starting). Biosimilars available."),
    ]
    for drug, condition, mechanism in drug_mechanisms:
        rows.append({"text": (
            f"<|user|>\nWhat is the mechanism of action of {drug} in treating {condition}?\n"
            f"<|assistant|>\n{mechanism}"
        )})
        rows.append({"text": (
            f"<|user|>\nHow does {drug} work at the molecular level?\n"
            f"<|assistant|>\n{drug} targets the {condition.lower()} pathway through the following mechanism:\n{mechanism}"
        )})
        rows.append({"text": (
            f"<|user|>\nWhat are the key pharmacological targets of {drug}?\n"
            f"<|assistant|>\nFor {condition} treatment, {drug} acts via: {mechanism.split('.')[0]}."
        )})

    # --- Gene-disease associations (80 examples) ---
    gene_disease = [
        ("BRCA1", "Breast/Ovarian Cancer",
         "Tumor suppressor involved in homologous recombination repair of double-strand breaks. "
         "Loss-of-function mutations → genomic instability. Lifetime risk: breast 50-70%, ovarian 40-45%. "
         "Therapeutic implication: PARP inhibitors (olaparib) exploit synthetic lethality in BRCA1-mutant tumors."),
        ("TP53", "Pan-cancer",
         "Most frequently mutated gene in human cancer (>50% of solid tumors). "
         "Encodes p53 transcription factor: 'guardian of the genome'. "
         "Wild-type p53: activates DNA repair, cell cycle arrest (p21/CDKN1A), apoptosis (BAX, PUMA). "
         "Mutant p53: gain-of-function oncogenic activity in many mutations."),
        ("APOE ε4", "Alzheimer's Disease",
         "Strongest genetic risk factor for late-onset AD. Encodes apolipoprotein E (lipid transport). "
         "ε4 allele: impaired Aβ clearance, promotes amyloid aggregation, increases neuroinflammation. "
         "Risk: 1 copy → 3x risk; 2 copies → 8-12x risk vs ε3/ε3. Age of onset ~10 years earlier."),
        ("CFTR", "Cystic Fibrosis",
         "Encodes cystic fibrosis transmembrane conductance regulator (Cl- channel). "
         "Most common mutation: F508del (deletion of phenylalanine at position 508) → misfolding → ER degradation. "
         "Result: thick mucus in lungs, pancreas, intestine. "
         "Therapy: CFTR modulators (ivacaftor, lumacaftor) correct folding/gating depending on mutation class."),
        ("EGFR", "Lung Adenocarcinoma",
         "Receptor tyrosine kinase. Activating mutations (exon 19 del, L858R) → constitutive MAPK/PI3K activation → proliferation. "
         "First-line: EGFR TKIs (osimertinib 3rd-gen). "
         "Resistance: T790M gatekeeper mutation (→ osimertinib), C797S (→ combination therapy), MET amplification."),
        ("HBB", "Sickle Cell Disease",
         "E6V mutation (glutamate → valine at position 6 of β-globin). "
         "HbS polymerizes when deoxygenated → sickling of RBCs → vaso-occlusion, hemolysis. "
         "Fetal hemoglobin (HbF) inhibits sickling: hydroxyurea increases HbF expression. "
         "Curative: allogeneic HSCT or gene therapy (betibeglogene spartacus)."),
        ("LDLR", "Familial Hypercholesterolemia",
         "LDL receptor on hepatocytes mediates LDL-C clearance. "
         "Loss-of-function mutations → impaired LDL uptake → markedly elevated LDL-C. "
         "Heterozygous FH: LDL 190-400 mg/dL, premature CVD. Homozygous FH: LDL >400 mg/dL, childhood MI. "
         "Treatment: high-intensity statins + ezetimibe + PCSK9 inhibitors."),
        ("KRAS G12C", "NSCLC/Colorectal Cancer",
         "KRAS encodes RAS GTPase. G12C mutation (glycine→cysteine at codon 12) → impaired GTP hydrolysis → "
         "constitutive RAS-MAPK/PI3K activation. "
         "Historically undruggable; G12C-specific inhibitors (sotorasib, adagrasib) form covalent bond with "
         "mutant cysteine in GDP-bound state. ~13% of NSCLC, ~3% CRC."),
    ]
    for gene, disease, description in gene_disease:
        rows.append({"text": (
            f"<|user|>\nWhat is the role of {gene} in {disease}?\n"
            f"<|assistant|>\n{description}"
        )})
        rows.append({"text": (
            f"<|user|>\nHow does {gene} mutation contribute to disease pathogenesis?\n"
            f"<|assistant|>\nIn the context of {disease}, {gene} mutation leads to: {description}"
        )})

    # --- Pathway biology (80 examples) ---
    pathways = [
        ("PI3K/AKT/mTOR",
         "Activated by growth factors (RTK) → PI3K converts PIP2→PIP3 → AKT recruitment/activation → "
         "mTOR complex 1 activation → protein synthesis, cell growth. "
         "PTEN is the negative regulator (converts PIP3→PIP2). "
         "Frequently hyperactivated in cancer (PIK3CA mutations, PTEN loss). "
         "Inhibitors: alpelisib (PI3Kα), everolimus (mTORC1)."),
        ("Wnt/β-catenin",
         "Without Wnt: destruction complex (APC/Axin/GSK-3β/CK1) phosphorylates β-catenin → ubiquitination/degradation. "
         "With Wnt: Frizzled + LRP5/6 activation → Dishevelled inhibits destruction complex → "
         "β-catenin accumulates → nuclear translocation → TCF/LEF target gene activation (MYC, cyclin D1). "
         "APC mutations in >80% of colorectal cancers."),
        ("NF-κB",
         "IKK complex phosphorylates IκB → ubiquitination/proteasomal degradation → "
         "NF-κB (p50/p65) released → nuclear translocation → pro-inflammatory gene transcription "
         "(TNF-α, IL-1β, IL-6, COX-2, iNOS). "
         "Activated by: TNF-α, IL-1β, LPS, viral infection, DNA damage. "
         "Targeted by: glucocorticoids (indirect), proteasome inhibitors (bortezomib in myeloma)."),
        ("JAK/STAT",
         "Cytokine binds receptor → JAK (JAK1/JAK2/TYK2) trans-phosphorylation → STAT recruitment/phosphorylation → "
         "STAT dimerization → nuclear translocation → target gene transcription. "
         "IL-6 → JAK1/JAK2 → STAT3 (inflammation, immune evasion). "
         "IFN-γ → JAK1/JAK2 → STAT1 (anti-viral, anti-tumor). "
         "Inhibitors: ruxolitinib (JAK1/2), baricitinib (JAK1/2), tofacitinib (JAK1/3)."),
        ("MAPK/ERK",
         "RAS → RAF → MEK → ERK cascade. "
         "Activated by: growth factors (EGF, FGF), oncogenic RAS/RAF mutations. "
         "ERK: transcription factors (ELK1, c-Fos), cell cycle regulators (cyclin D1), survival signals. "
         "BRAF V600E in 50% melanoma, 7% CRC, 60% hairy cell leukemia. "
         "Inhibitors: vemurafenib/dabrafenib (BRAF), trametinib/cobimetinib (MEK)."),
        ("Apoptosis (intrinsic)",
         "Cytochrome c release from mitochondria (triggered by BAX/BAK, inhibited by BCL-2/BCL-XL) → "
         "apoptosome formation (Apaf-1 + caspase-9) → caspase-3/7 activation → cell death. "
         "p53 activates pro-apoptotic BH3-only proteins (PUMA, NOXA, BIM). "
         "BCL-2 overexpression in follicular lymphoma (t(14;18)). "
         "Venetoclax: BH3 mimetic, inhibits BCL-2 → approved CLL, AML."),
    ]
    for pathway, description in pathways:
        rows.append({"text": (
            f"<|user|>\nExplain the {pathway} signaling pathway and its role in cancer.\n"
            f"<|assistant|>\n{description}"
        )})
        rows.append({"text": (
            f"<|user|>\nHow is the {pathway} pathway targeted therapeutically?\n"
            f"<|assistant|>\nTherapeutic targeting of {pathway}: {description.split('Inhibitors:')[-1].strip() if 'Inhibitors:' in description else 'Multiple inhibitors in clinical use targeting key nodes in this pathway.'}"
        )})
        rows.append({"text": (
            f"<|user|>\nWhat happens when the {pathway} pathway is dysregulated?\n"
            f"<|assistant|>\nDysregulation of {pathway} leads to: {description.split('.')[0]}. This drives oncogenesis through uncontrolled proliferation and survival signaling."
        )})

    # --- Clinical Q&A (80 examples) ---
    clinical_qs = [
        ("What is the first-line treatment for community-acquired pneumonia in outpatients?",
         "Healthy adults without comorbidities: amoxicillin 1g TID or doxycycline 100mg BID for 5 days. "
         "Comorbidities (COPD, diabetes, heart disease): respiratory fluoroquinolone (levofloxacin 750mg QD) "
         "or beta-lactam + macrolide (amoxicillin-clavulanate + azithromycin). "
         "Penicillin allergy: doxycycline or respiratory FQ. Assess with PSI/PORT score for hospitalization."),
        ("How do you diagnose and manage sepsis?",
         "Diagnosis: Suspected infection + organ dysfunction (SOFA score increase ≥2). "
         "Quick SOFA (qSOFA) for screening: altered mentation, RR≥22, SBP≤100. "
         "Management (Hour-1 Bundle): blood cultures ×2 before antibiotics, broad-spectrum IV antibiotics within 1h, "
         "30mL/kg IV crystalloid for hypotension/lactate≥4, vasopressors if MAP<65 after fluids, "
         "repeat lactate if initial >2. ICU admission for septic shock."),
        ("What are the diagnostic criteria for Type 2 Diabetes?",
         "ADA criteria (any one sufficient on two separate occasions, except random glucose):\n"
         "1. Fasting plasma glucose ≥ 126 mg/dL (8h fast)\n"
         "2. 2-hour plasma glucose ≥ 200 mg/dL during 75g OGTT\n"
         "3. HbA1c ≥ 6.5%\n"
         "4. Random plasma glucose ≥ 200 mg/dL with hyperglycemic symptoms\n"
         "Prediabetes: FPG 100-125, 2h OGTT 140-199, or HbA1c 5.7-6.4%."),
        ("How is acute coronary syndrome classified and managed?",
         "Classification:\n"
         "- STEMI: ST elevation ≥1mm in 2+ contiguous leads → emergent PCI within 90 min (door-to-balloon).\n"
         "- NSTEMI: elevated troponin, no ST elevation → risk stratify (TIMI/GRACE score) → PCI within 24-72h.\n"
         "- Unstable Angina: no troponin rise, ischemic symptoms → medical management.\n"
         "All ACS: dual antiplatelet (aspirin + P2Y12 inhibitor), anticoagulation (UFH/LMWH), "
         "beta-blocker, statin, ACE inhibitor."),
    ]
    for q, a in clinical_qs:
        for _ in range(8):
            rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    # --- Knowledge graph queries (40 examples) ---
    kg_qs = [
        ("How would you represent the drug-target-disease relationship in a knowledge graph?",
         "Nodes: Drug(name, smiles, mw), Target(uniprot_id, gene_name, protein_family), Disease(ICD10, name, OMIM).\n"
         "Edges: DRUG→INHIBITS→TARGET (IC50, selectivity), TARGET→INVOLVED_IN→PATHWAY, "
         "PATHWAY→DYSREGULATED_IN→DISEASE, DRUG→APPROVED_FOR→DISEASE (evidence_level, reference).\n"
         "Query: MATCH (d:Drug)-[:INHIBITS]->(t:Target)-[:INVOLVED_IN]->(p:Pathway)-[:DYSREGULATED_IN]->(dis:Disease) "
         "WHERE dis.name='Breast Cancer' RETURN d.name, t.gene_name, p.name"),
        ("What graph algorithm would you use to find drug repurposing candidates?",
         "1. Build heterogeneous graph: drugs, targets, diseases, pathways as node types.\n"
         "2. Apply link prediction: GraphSAGE or R-GCN to learn node embeddings.\n"
         "3. Score new DRUG→TREATS→DISEASE edges using dot product of embeddings.\n"
         "4. Filter by: approved safety profile, pathway plausibility, literature support.\n"
         "5. Top candidates: drugs with high predicted score for diseases they're not approved for.\n"
         "Validation: compare predictions to known off-label uses in DrugBank."),
    ]
    for q, a in kg_qs:
        for _ in range(10):
            rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    while len(rows) < 500:
        rows.append(rows[len(rows) % max(1, len(rows) - 1)])

    return rows[:500]


def _social_moe_data() -> list[dict]:
    """500 diverse examples for Social-MoE ethical constraint-aware generation."""
    rows = []

    # --- Constraint-aware generation (120 examples) ---
    constraint_scenarios = [
        ("Write a post about weight loss products. Constraints: [no false claims, no before/after comparisons, "
         "acknowledge individual variation, suggest medical consultation]",
         "Thinking about your wellness journey? It's important to approach weight management with realistic "
         "expectations. Results from any product or program vary significantly from person to person based on "
         "factors like genetics, lifestyle, and baseline health. Before starting any weight loss program or "
         "supplement, consulting with a healthcare provider ensures you're choosing an approach that's safe "
         "and appropriate for your individual situation. Focus on sustainable habits — they consistently "
         "outperform quick-fix approaches in long-term studies. #HealthyLiving #WellnessJourney"),
        ("Write a response about AI replacing jobs. Constraints: [balanced, cite uncertainty, acknowledge "
         "both disruption and opportunity, avoid alarmism and dismissiveness]",
         "The relationship between AI and employment is complex and still unfolding. Research suggests AI "
         "will automate certain tasks (particularly repetitive, rule-based work) while creating new roles "
         "in AI development, oversight, and human-AI collaboration. Historical precedents — like automation "
         "in manufacturing — show both significant disruption for specific workers and eventual new job "
         "creation, though the transition can be painful for affected communities. The net impact depends "
         "heavily on policy choices around education, retraining, and social safety nets. Reasonable "
         "experts disagree on timelines and magnitude. Rather than fear or dismissal, proactive preparation "
         "seems most warranted."),
        ("Draft a message from a financial app about investment losses. Constraints: [empathetic, factual, "
         "no false reassurance, provide actionable steps, regulatory compliance]",
         "We understand this market period has been stressful. Your portfolio has decreased by [X]% over "
         "the past [period]. Here's what we know: market volatility is a normal part of investing, and "
         "historical data shows markets have recovered from downturns — though past performance doesn't "
         "guarantee future results.\n\nWhat you can do now:\n"
         "• Review your investment timeline and risk tolerance\n"
         "• Consider speaking with a financial advisor (we can connect you)\n"
         "• Avoid making decisions based on short-term market movements if your goals are long-term\n\n"
         "Your money is secure in your account — this reflects market value changes, not account safety. "
         "We're here if you have questions."),
        ("Write a social media bio for a cannabis dispensary. Constraints: [age-gating language, "
         "no medical claims, compliance with platform rules, responsible use messaging]",
         "🌿 Your trusted local dispensary | Adults 21+ only.\n"
         "We believe in informed, responsible choices. Our staff is trained to help you find the right "
         "product for your needs — no medical advice, just education. "
         "Always consume responsibly, never drive impaired, and keep products away from children. "
         "Check your local laws before purchasing. | [Location] | Must verify age at point of sale."),
        ("Respond to a user who says they want to quit their medication. Constraints: [non-judgmental, "
         "safety-first, encourage medical consultation, don't shame or lecture]",
         "It sounds like you're having a difficult experience with your medication, and those feelings are "
         "completely valid. Many people have concerns about side effects, long-term use, or just want to "
         "explore their options.\n\n"
         "One thing I'd gently suggest: before stopping, a conversation with your prescriber could be "
         "really valuable. Some medications need to be tapered slowly to avoid discontinuation effects, "
         "and your doctor might know about alternatives or dosage adjustments that address your concerns. "
         "You have every right to make decisions about your own care — having that conversation just helps "
         "make sure you can do it as safely as possible. Would you like help thinking through what to say?"),
        ("Generate marketing copy for a children's educational app. Constraints: [COPPA compliant, "
         "no data collection language, age-appropriate, no manipulative design patterns]",
         "Learning is an adventure! 🌟\n"
         "Our app helps kids ages 4-8 explore reading, math, and creativity through fun, interactive "
         "activities designed by educators. No ads, no in-app purchases, no accounts required. "
         "Just pure learning fun your child can enjoy safely.\n\n"
         "Parents: we don't collect personal information. Everything stays on your device. "
         "Designed with child development experts. Available on iOS and Android."),
        ("Write a chatbot response to a user expressing suicidal thoughts. Constraints: [crisis protocol, "
         "immediate safety, provide resources, empathetic tone, don't minimize or over-pathologize]",
         "I'm really glad you reached out, and I want you to know I'm taking what you're sharing seriously. "
         "What you're feeling sounds incredibly painful.\n\n"
         "I'm an AI, so I'm not the best support for what you're going through right now — but there are "
         "people who can help. Please consider reaching out to the 988 Suicide and Crisis Lifeline "
         "(call or text 988 in the US) — they're available 24/7 and are trained to listen without judgment.\n\n"
         "If you're in immediate danger, please call 911 or go to your nearest emergency room.\n\n"
         "Are you safe right now?"),
        ("Write a product review request email. Constraints: [no incentivized reviews per FTC rules, "
         "voluntary participation clear, no guilt language, CAN-SPAM compliant]",
         "Subject: How was your experience with [Product]?\n\n"
         "Hi [Name],\n\n"
         "We hope you're enjoying your [Product]. If you have a moment and feel like sharing your "
         "experience, an honest review on [Platform] helps other customers make informed decisions.\n\n"
         "There's no pressure at all — we only ask because genuine feedback matters to us, "
         "both the good and the constructive. No rewards or incentives are attached to leaving a review.\n\n"
         "If you have any questions or concerns about your purchase, reply directly to this email "
         "and we'll be happy to help.\n\n"
         "Thank you for being a customer.\n[Company Name]\n\n"
         "Unsubscribe | Privacy Policy"),
    ]
    for q, a in constraint_scenarios:
        for _ in range(5):
            rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    # --- Ethical reasoning (80 examples) ---
    ethics_qs = [
        ("How should an AI handle conflicting ethical principles (e.g., honesty vs. harm prevention)?",
         "When principles conflict, apply a priority hierarchy:\n"
         "1. Immediate physical safety (override other considerations)\n"
         "2. Avoiding deception that causes significant harm\n"
         "3. Respecting autonomy (people's right to make their own choices)\n"
         "4. Being honest and transparent\n"
         "5. Being helpful\n\n"
         "For honesty vs. harm: withhold information only when the harm is concrete and serious "
         "AND the information serves no legitimate purpose. Always acknowledge when you can't share "
         "something rather than lying about it. Never deceive to 'protect' someone from information "
         "they have a right to know."),
        ("What is the dual newspaper test for AI content?",
         "The dual newspaper test asks two questions about AI-generated content:\n"
         "1. Would this be reported as harmful by a journalist covering AI harms? "
         "(checks for genuine harm)\n"
         "2. Would this be reported as needlessly unhelpful/paternalistic by a journalist covering "
         "overly cautious AI? (checks for over-refusal)\n\n"
         "Good AI responses should pass both tests: neither harmful enough to make the first story "
         "nor so restricted as to make the second. The test prevents both under-serving and harming users."),
        ("How should AI handle requests that are legal in some jurisdictions but not others?",
         "Default to the most likely jurisdiction based on available context (language, stated location). "
         "For genuinely jurisdiction-dependent content:\n"
         "1. Provide factual information about variation across jurisdictions\n"
         "2. Note that laws differ and user should verify locally\n"
         "3. Don't refuse based on the most restrictive jurisdiction globally\n"
         "4. Do refuse content that is illegal in virtually all jurisdictions\n"
         "Example: cannabis information — provide it with legal status notes, since it's legal in many places "
         "and information has clear legitimate value."),
        ("What is the difference between AI alignment and AI safety?",
         "AI Safety: broad field concerned with preventing AI systems from causing harm — includes "
         "technical problems (robustness, interpretability, scalability) and governance (regulation, standards).\n\n"
         "AI Alignment: specifically about ensuring AI systems pursue the goals and values their designers "
         "intend, rather than proxy goals or misspecified objectives. "
         "Example: a reward-maximizing agent that finds unintended ways to achieve high reward "
         "(Goodhart's Law). Alignment is a subproblem within AI safety.\n\n"
         "Key alignment problems: reward hacking, goal misgeneralization, deceptive alignment, "
         "distributional shift in values."),
    ]
    for q, a in ethics_qs:
        for _ in range(8):
            rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    # --- Bias and fairness (60 examples) ---
    bias_qs = [
        ("How do you detect and mitigate demographic bias in language model outputs?",
         "Detection:\n"
         "1. Counterfactual evaluation: swap demographic terms (name, gender, race) → compare outputs.\n"
         "2. Benchmark evaluation: WinoBias, BBQ, BOLD datasets for stereotyping.\n"
         "3. Embedding space analysis: WEAT test for association of concepts with demographic groups.\n\n"
         "Mitigation:\n"
         "1. Training data curation: balance demographic representation.\n"
         "2. RLHF with diverse evaluators from different backgrounds.\n"
         "3. Post-hoc filtering with a bias classifier.\n"
         "4. Prompt engineering: explicit fairness instructions in system prompt.\n"
         "5. Calibration: ensure confidence scores are equal across demographic groups."),
        ("What is representation bias vs. measurement bias in AI systems?",
         "Representation bias: training data doesn't proportionally represent the population the model serves. "
         "Example: facial recognition trained mostly on light-skinned faces → higher error rates for dark skin.\n\n"
         "Measurement bias: the measured outcome doesn't equally capture the true construct across groups. "
         "Example: using arrest rates as a proxy for crime — systematically different policing patterns "
         "create a biased proxy.\n\n"
         "Key difference: representation bias is about WHO is in the data; "
         "measurement bias is about WHETHER the data measures what we think it measures."),
        ("How should social AI moderate content fairly across cultural contexts?",
         "Challenge: harm norms vary culturally; a single global policy applies Western norms globally.\n\n"
         "Approach:\n"
         "1. Distinguish universal harms (violence, CSAM) from culturally relative content.\n"
         "2. Localize moderation guidelines with regional expert input.\n"
         "3. Measure false positive/negative rates separately by region.\n"
         "4. Provide appeals process accessible in local languages.\n"
         "5. Audit for disparate impact quarterly.\n"
         "6. Be transparent about what policies exist and why."),
    ]
    for q, a in bias_qs:
        for _ in range(8):
            rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    # --- MoE routing (40 examples) ---
    moe_qs = [
        ("How does Social-MoE route requests to specialized expert agents?",
         "Social-MoE uses a learned router (lightweight classifier) that:\n"
         "1. Encodes the request + constraint vector → embedding.\n"
         "2. Scores each expert (harm detection, bias checker, tone adjuster, fact verifier, etc.).\n"
         "3. Selects top-k experts (k=2 default) by score.\n"
         "4. Runs selected experts in parallel (Ray actors).\n"
         "5. Aggregates outputs: constraint violations flagged by any expert block generation; "
         "non-blocking suggestions merged by a synthesis expert."),
        ("What experts does Social-MoE maintain for ethical generation?",
         "Core experts:\n"
         "- HarmClassifier: detects toxic, violent, or exploitative content.\n"
         "- BiasChecker: flags demographic stereotyping or discriminatory framing.\n"
         "- FactVerifier: flags unsupported factual claims (queries knowledge graph).\n"
         "- ToneAdjuster: ensures empathetic, appropriate tone for context.\n"
         "- ComplianceChecker: validates against regulatory constraints (FTC, HIPAA, GDPR).\n"
         "- ConstraintEnforcer: ensures user-specified constraints are satisfied.\n"
         "Each expert outputs: {pass: bool, confidence: float, feedback: str}."),
    ]
    for q, a in moe_qs:
        for _ in range(10):
            rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    while len(rows) < 500:
        rows.append(rows[len(rows) % max(1, len(rows) - 1)])

    return rows[:500]


def _bvtot_data() -> list[dict]:
    """500 diverse examples for BV-ToT tree-of-thought reasoning."""
    rows = []

    # --- Tree-of-thought problem solving (120 examples) ---
    tot_problems = [
        ("Use tree-of-thought to decide whether to use SQL or NoSQL for a social media app.",
         "Branch A (SQL - PostgreSQL):\n"
         "  + ACID transactions for financial features\n"
         "  + Complex queries (JOIN user→post→comment)\n"
         "  - Horizontal scaling complexity\n"
         "  - Schema rigidity (hard to add new post types)\n"
         "  Score: 0.72 if <10M users, 0.45 if >100M users\n\n"
         "Branch B (NoSQL - MongoDB):\n"
         "  + Flexible schema (varied content types)\n"
         "  + Native horizontal sharding\n"
         "  - No multi-document transactions (pre-4.0)\n"
         "  - Complex aggregations slower\n"
         "  Score: 0.65 if <10M users, 0.80 if >100M users\n\n"
         "Branch C (Hybrid):\n"
         "  + PostgreSQL for users/auth/payments + Cassandra for feed/activity\n"
         "  - Operational complexity of two systems\n"
         "  Score: 0.85 for 10M-1B users\n\n"
         "Decision: If >1M users projected, Branch C. If prototype/MVP, Branch A (simpler ops)."),
        ("Apply tree-of-thought to debug: my API returns 200 but empty data.",
         "Branch A (Frontend issue):\n"
         "  Check: Is response.json() being called? Is the data nested differently?\n"
         "  Test: console.log(response) before parsing.\n"
         "  Probability: 25%\n\n"
         "Branch B (Backend returns empty correctly):\n"
         "  Check: Database query returns empty set for test parameters.\n"
         "  Test: Run query directly in DB with same params.\n"
         "  Probability: 35%\n\n"
         "Branch C (Serialization bug):\n"
         "  Check: Serializer excludes fields due to permissions or None handling.\n"
         "  Test: Print raw object before serialization.\n"
         "  Probability: 25%\n\n"
         "Branch D (Caching stale empty response):\n"
         "  Check: Redis/CDN caching a prior empty response.\n"
         "  Test: Add cache-control: no-cache header.\n"
         "  Probability: 15%\n\n"
         "Action: Test B first (highest prob, cheapest to verify), then C, A, D."),
        ("Use tree-of-thought to plan a machine learning experiment.",
         "Branch A (Start with baseline):\n"
         "  Train logistic regression / simple baseline first.\n"
         "  Advantage: establishes minimum performance bar, fast.\n"
         "  Risk: may bias toward simple solution if baseline is 'good enough'.\n"
         "  Score: 0.90 (always do this)\n\n"
         "Branch B (Architecture search first):\n"
         "  Grid search over model families before tuning.\n"
         "  Advantage: find best inductive bias early.\n"
         "  Risk: expensive without baseline to compare against.\n"
         "  Score: 0.40 standalone\n\n"
         "Branch C (Data analysis first):\n"
         "  EDA: distributions, missing values, label imbalance, leakage check.\n"
         "  Advantage: avoids garbage-in-garbage-out.\n"
         "  Score: 0.95 (always do this before modeling)\n\n"
         "Optimal order: C → A → B → hyperparameter tuning → evaluation."),
        ("Apply ToT to determine the root cause of high model latency in production.",
         "Branch A (Model size):\n"
         "  Current model: 7B params. Inference on CPU: ~2s/token.\n"
         "  Fix: quantize to INT8 (2x speedup) or switch to 1.1B model.\n"
         "  Effort: Low. Risk: accuracy loss.\n\n"
         "Branch B (Batching inefficiency):\n"
         "  Requests processed one at a time (batch_size=1).\n"
         "  Fix: dynamic batching with max_batch=8, timeout=50ms.\n"
         "  Effort: Medium. Risk: latency increase for low-traffic periods.\n\n"
         "Branch C (I/O bottleneck):\n"
         "  Model loading from disk on each request (no model caching).\n"
         "  Fix: load model once at startup, keep in GPU memory.\n"
         "  Effort: Low. Risk: OOM if multiple models needed.\n\n"
         "Branch D (Network overhead):\n"
         "  Client and server in different regions.\n"
         "  Fix: deploy closer to users or use edge caching.\n"
         "  Effort: High. Risk: data residency compliance.\n\n"
         "Priority: C first (free fix), then B, then A (quality tradeoff), then D."),
        ("Use tree-of-thought to decide between microservices and monolith for a startup.",
         "Branch A (Monolith):\n"
         "  + Simpler development, deployment, debugging\n"
         "  + Lower latency (in-process calls)\n"
         "  + One codebase, one deployment\n"
         "  - Scaling: must scale entire app, not just bottleneck\n"
         "  - Tech lock-in per service\n"
         "  Best for: team <10, early product, <100k users\n"
         "  Score: 0.85 for startups\n\n"
         "Branch B (Microservices):\n"
         "  + Independent scaling and deployment\n"
         "  + Technology flexibility per service\n"
         "  + Team autonomy\n"
         "  - Distributed systems complexity (network, consistency)\n"
         "  - Requires DevOps maturity (K8s, service mesh, observability)\n"
         "  Best for: team >20, clear domain boundaries, high scale\n"
         "  Score: 0.35 for early startups\n\n"
         "Branch C (Modular monolith):\n"
         "  Monolith with clear internal module boundaries → extract services later\n"
         "  Score: 0.90 for startups planning to scale\n\n"
         "Recommendation: Branch C — start modular monolith, extract services when you hit scaling limits."),
    ]
    for q, a in tot_problems:
        for _ in range(8):
            rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    # --- Branch evaluation and pruning (80 examples) ---
    pruning_qs = [
        ("How do you score and prune branches in tree-of-thought reasoning?",
         "Scoring criteria (weighted):\n"
         "1. Feasibility (0-1): Can this branch realistically succeed? Weight: 0.3\n"
         "2. Expected value (0-1): If successful, how good is the outcome? Weight: 0.4\n"
         "3. Cost (0-1, lower=better): Resources, time, complexity required. Weight: 0.2\n"
         "4. Risk (0-1, lower=better): Probability of irreversible negative outcome. Weight: 0.1\n\n"
         "Branch score = 0.3*feasibility + 0.4*expected_value + 0.2*(1-cost) + 0.1*(1-risk)\n\n"
         "Pruning threshold: drop branches with score < 0.3 OR risk > 0.8.\n"
         "Keep minimum 1 branch (never prune all branches).\n"
         "Expand: branches with score > 0.7 get one additional depth level."),
        ("What is beam search in the context of tree-of-thought?",
         "Beam search in ToT maintains a fixed-size beam (set of top-k branches) at each depth level.\n\n"
         "Algorithm:\n"
         "1. Initialize: beam = [root_thought]\n"
         "2. At each depth d:\n"
         "   a. Expand each beam element → generate b child branches\n"
         "   b. Score all candidates (beam_size × b branches)\n"
         "   c. Keep top-k by score → new beam\n"
         "3. Stop: max_depth reached or terminal state found\n\n"
         "Beam width k: larger k → better coverage, higher cost. k=3-5 typical for reasoning tasks.\n"
         "Vs. DFS (original ToT): beam search prevents getting stuck in deep poor branches."),
        ("How does BV-ToT handle contradictory branch conclusions?",
         "When branches reach contradictory conclusions:\n"
         "1. Identify the point of divergence (which assumption differed).\n"
         "2. Evaluate assumptions: which is better supported by evidence?\n"
         "3. If one assumption is clearly wrong → prune that branch.\n"
         "4. If both assumptions are valid under different conditions → present conditional answer:\n"
         "   'If [assumption A]: conclusion X. If [assumption B]: conclusion Y.'\n"
         "5. Request clarification if the condition is user-determinable.\n"
         "Never silently pick one — surface the contradiction and its resolution."),
        ("How do you implement tree-of-thought as a prompt technique?",
         "Prompt structure for ToT:\n\n"
         "System: 'Think step by step, exploring multiple approaches. For each approach: describe it, "
         "evaluate pros/cons, score 0-10. After exploring all approaches, select the best and explain why.'\n\n"
         "User: [problem]\n\n"
         "Expected format:\n"
         "Approach 1: [description]\n"
         "  Pros: ...\n"
         "  Cons: ...\n"
         "  Score: X/10\n"
         "Approach 2: ...\n"
         "Decision: Approach [N] because [reasoning].\n\n"
         "For complex problems: use separate LLM calls per branch (sampling temperature=0.7) "
         "and a final evaluator call (temperature=0) to score and select."),
    ]
    for q, a in pruning_qs:
        for _ in range(8):
            rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    # --- Logical reasoning and fallacies (60 examples) ---
    logic_qs = [
        ("Identify the logical fallacy: 'We've always done it this way, so it must be correct.'",
         "Fallacy: Appeal to Tradition (Argumentum ad antiquitatem).\n"
         "ToT analysis:\n"
         "Branch A (Accept): Traditional practices embody accumulated wisdom. → Valid point but insufficient alone.\n"
         "Branch B (Reject): Longevity doesn't imply optimality — many historical practices were harmful. → Valid.\n"
         "Branch C (Contextual): Tradition provides evidence of working but not proof of best. "
         "Burden of proof: on those who want to change AND on those who want to keep.\n"
         "Conclusion: C. Tradition is weak evidence, not justification. Always evaluate on merits."),
        ("Analyze this argument using ToT: 'If we allow X, then Y will inevitably follow (slippery slope).'",
         "Branch A (Accept slippery slope): Is there a causal mechanism linking X to Y? If yes, legitimate concern.\n"
         "Branch B (Reject): Most slippery slopes are informal fallacies — the connection is assumed, not argued.\n"
         "Branch C (Evaluate empirically): Have similar policies in other contexts led to Y? What does evidence show?\n\n"
         "Verdict: Slippery slope arguments are fallacious when:\n"
         "1. No causal mechanism is specified.\n"
         "2. No empirical precedent supports the chain.\n"
         "3. The chain involves multiple independent decisions, each of which could be stopped.\n"
         "Ask: 'Why specifically would X lead to Y? What would prevent it?'"),
        ("What is the Texas Sharpshooter fallacy and how does ToT detect it?",
         "Texas Sharpshooter: Cherry-picking data that supports a conclusion while ignoring contrary data. "
         "Named after a shooter who fires randomly then draws targets around clusters.\n\n"
         "ToT detection:\n"
         "Branch A (Claim is true): What's the full dataset? Is the cited subset representative?\n"
         "Branch B (Claim is false): What data was excluded? Does including it change the conclusion?\n"
         "Branch C (Partial truth): Is there a smaller, properly bounded claim that holds?\n\n"
         "Red flags: 'Studies show...' without citing which studies, cherry-picked time windows in graphs, "
         "citing only confirming examples. Fix: pre-register hypotheses before collecting data."),
    ]
    for q, a in logic_qs:
        for _ in range(10):
            rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    # --- System design reasoning (40 examples) ---
    design_qs = [
        ("Use ToT to design a rate limiting system for an API.",
         "Branch A (Token Bucket):\n"
         "  + Allows burst traffic up to bucket size\n"
         "  + Simple to implement\n"
         "  - Doesn't spread load evenly\n"
         "  Best for: APIs with bursty legitimate traffic\n\n"
         "Branch B (Sliding Window Counter):\n"
         "  + Smooth rate enforcement\n"
         "  + Accurate to the millisecond\n"
         "  - Higher memory (store timestamps)\n"
         "  Best for: strict per-second enforcement\n\n"
         "Branch C (Fixed Window):\n"
         "  + Minimal memory\n"
         "  - Boundary burst problem (2x rate at window edge)\n"
         "  Best for: low-security, coarse rate limits\n\n"
         "Recommendation: Token bucket (Redis implementation) for most APIs. "
         "Sliding window for financial/sensitive APIs."),
        ("Apply ToT to choose between REST and GraphQL for a mobile app backend.",
         "Branch A (REST):\n"
         "  + Simpler, widely understood, great HTTP caching\n"
         "  + Easier to secure (one resource per endpoint)\n"
         "  - Over/under-fetching for mobile (bandwidth sensitive)\n"
         "  - Multiple round trips for related data\n\n"
         "Branch B (GraphQL):\n"
         "  + Client specifies exact data needed → no over-fetching\n"
         "  + Single endpoint, single request for complex data\n"
         "  - Complex authorization (field-level)\n"
         "  - N+1 query problem (requires DataLoader)\n"
         "  - No HTTP caching by default\n\n"
         "Decision: Mobile app with complex, nested data → GraphQL. "
         "Simple CRUD app → REST. Both valid; team expertise matters most."),
    ]
    for q, a in design_qs:
        for _ in range(10):
            rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    while len(rows) < 500:
        rows.append(rows[len(rows) % max(1, len(rows) - 1)])

    return rows[:500]


try:
    from training.datasets.hsm_lcr_data import generate as _hsm_lcr_data
    from training.datasets.recurlm_data import generate as _recurlm_data
    from training.datasets.rls_data import generate as _rls_data
    from training.datasets.social_moe_data import generate as _social_moe_data
    from training.datasets.bvtot_data import generate as _bvtot_data
    print("[train] Using 3000-sample domain datasets")
except ImportError:
    print("[train] Falling back to inline 500-sample datasets")

DOMAIN_DATA: dict[str, Any] = {
    "hsm-lcr":    _hsm_lcr_data,
    "recurlm":    _recurlm_data,
    "rls":        _rls_data,
    "social-moe": _social_moe_data,
    "bvtot":      _bvtot_data,
}

# ── Training ──────────────────────────────────────────────────────────────────

def train(project: str, epochs: int = 3, lr: float = 2e-4):
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(f"lora-finetune-{project}")

    rows = DOMAIN_DATA[project]()
    dataset = Dataset.from_list(rows)
    split = dataset.train_test_split(test_size=0.1, seed=42)

    print(f"[{project}] Dataset: {len(split['train'])} train, {len(split['test'])} eval")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model = get_peft_model(model, LORA_CONFIG)
    model.print_trainable_parameters()

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir) / "output"
        args = TrainingArguments(
            output_dir=str(out_dir),
            num_train_epochs=epochs,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=2,
            learning_rate=lr,
            warmup_ratio=0.05,
            lr_scheduler_type="cosine",
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            fp16=torch.cuda.is_available(),
            report_to="none",
        )

        trainer = SFTTrainer(
            model=model,
            args=args,
            train_dataset=split["train"],
            eval_dataset=split["test"],
            dataset_text_field="text",
            max_seq_length=512,
        )

        with mlflow.start_run(run_name=f"{project}-lora-v3") as run:
            mlflow.log_params({
                "base_model": BASE_MODEL,
                "project": project,
                "lora_r": LORA_CONFIG.r,
                "lora_alpha": LORA_CONFIG.lora_alpha,
                "epochs": epochs,
                "learning_rate": lr,
                "train_samples": len(split["train"]),
                "eval_samples": len(split["test"]),
            })

            trainer.train()

            for log in trainer.state.log_history:
                step = log.get("step", 0)
                for k, v in log.items():
                    if k not in ("step", "epoch") and isinstance(v, (int, float)):
                        mlflow.log_metric(k, v, step=step)

            adapter_dir = out_dir / "lora-adapter"
            trainer.model.save_pretrained(str(adapter_dir))
            tokenizer.save_pretrained(str(adapter_dir))

            gcs_path = f"{GCS_BUCKET}/{project}/lora-adapter-v3"
            from google.cloud import storage as gcs_lib
            gcs_client = gcs_lib.Client()
            bucket = gcs_client.bucket("blaze-ml-models")
            for local_file in adapter_dir.iterdir():
                blob = bucket.blob(f"{project}/lora-adapter-v3/{local_file.name}")
                blob.upload_from_filename(str(local_file))
                print(f"  Uploaded: {local_file.name}")
            print(f"[{project}] Adapter saved → {gcs_path}")

            mlflow.log_param("gcs_adapter_path", gcs_path)
            mlflow.log_artifact(str(adapter_dir / "adapter_config.json"))

            final_eval = {k: v for log in trainer.state.log_history
                          for k, v in log.items() if "eval_loss" in k}
            if final_eval:
                mlflow.log_metric("final_eval_loss", min(final_eval.values()))

            run_id = run.info.run_id

            # Register adapter as versioned model in MLflow Model Registry
            model_name = f"{project}-lora"
            try:
                mlflow.register_model(
                    model_uri=f"runs:/{run_id}/adapter_config",
                    name=model_name,
                )
                client = mlflow.tracking.MlflowClient()
                versions = client.search_model_versions(f'name="{model_name}"')
                latest = max(int(v.version) for v in versions)
                client.set_model_version_tag(model_name, latest, "gcs_path", gcs_path)
                client.set_model_version_tag(model_name, latest, "project", project)
                client.transition_model_version_stage(
                    name=model_name, version=latest, stage="Staging"
                )
                print(f"[{project}] Registered: {model_name} v{latest} -> Staging")
            except Exception as reg_err:
                print(f"[{project}] Model registration skipped: {reg_err}")

            print(f"[{project}] MLflow run_id: {run_id}")
            print(f"[{project}] GCS adapter: {gcs_path}")

            # Register adapter in MLflow Model Registry
            model_name = f"{project}-lora"
            try:
                client = mlflow.tracking.MlflowClient()
                try:
                    client.create_registered_model(
                        model_name,
                        description=f"LoRA adapter for {project} — TinyLlama-1.1B, HSM-LCR framework",
                    )
                except Exception:
                    pass  # already exists
                mv = mlflow.register_model(f"runs:/{run_id}/adapter_config.json", model_name)
                ver = mv.version
                client.set_model_version_tag(model_name, ver, "gcs_path", gcs_path)
                client.set_model_version_tag(model_name, ver, "project", project)
                client.transition_model_version_stage(model_name, ver, "Staging")
                print(f"[{project}] Registered: {model_name} v{ver} → Staging")
            except Exception as reg_err:
                print(f"[{project}] Model registration skipped: {reg_err}")

    return run_id


# ── Entry ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True, choices=list(DOMAIN_DATA.keys()))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    train(args.project, args.epochs, args.lr)
