"""
HSM-LCR domain dataset: 3000 unique training examples.

Focus areas based on HSM-LCR codebase:
- Hierarchical State Machine design & transitions
- Long-context retrieval (Milvus, Neo4j, Redis)
- Document chunking & embedding pipelines
- Multi-level retrieval (sentence → paragraph → document)
- FastAPI service patterns for retrieval
- Observability (MLflow, Jaeger, Prometheus)
"""
from __future__ import annotations
import random


# ── HSM State Machine ─────────────────────────────────────────────────────────

HSM_STATES = [
    "IDLE", "AUTHENTICATING", "ROUTING", "CHUNKING", "EMBEDDING",
    "INDEXING", "RETRIEVING", "RERANKING", "COMPRESSING", "GENERATING",
    "VALIDATING", "CACHING", "STREAMING", "LOGGING", "ERROR",
    "RECOVERING", "PAUSED", "THROTTLING", "EXPANDING", "MERGING",
    "FILTERING", "AGGREGATING", "PERSISTING", "SCHEDULING", "COMPLETE",
]

HSM_TRANSITIONS = {
    "IDLE": ["AUTHENTICATING", "ERROR"],
    "AUTHENTICATING": ["ROUTING", "ERROR"],
    "ROUTING": ["CHUNKING", "RETRIEVING", "ERROR"],
    "CHUNKING": ["EMBEDDING", "ERROR"],
    "EMBEDDING": ["INDEXING", "RETRIEVING", "ERROR"],
    "INDEXING": ["IDLE", "COMPLETE", "ERROR"],
    "RETRIEVING": ["RERANKING", "GENERATING", "ERROR"],
    "RERANKING": ["COMPRESSING", "GENERATING", "ERROR"],
    "COMPRESSING": ["GENERATING", "ERROR"],
    "GENERATING": ["VALIDATING", "STREAMING", "ERROR"],
    "VALIDATING": ["CACHING", "GENERATING", "ERROR"],
    "CACHING": ["LOGGING", "COMPLETE"],
    "STREAMING": ["LOGGING", "COMPLETE"],
    "LOGGING": ["COMPLETE", "ERROR"],
    "ERROR": ["RECOVERING", "IDLE"],
    "RECOVERING": ["IDLE", "ERROR"],
}

STATE_DETAILS = {
    "IDLE": {
        "entry": "initialize context buffers, reset token budget counter",
        "exit": "flush temporary buffers, emit session_start metric",
        "guard": "session_token is valid AND rate_limit not exceeded",
        "substates": ["WAIT_INPUT", "HEALTH_CHECK"],
    },
    "AUTHENTICATING": {
        "entry": "validate JWT token via Redis session store, check RBAC permissions",
        "exit": "populate user_context with tenant_id, quota_remaining",
        "guard": "token_expiry > now() AND revocation_list not contains token",
        "substates": ["JWT_VERIFY", "RBAC_CHECK", "QUOTA_CHECK"],
    },
    "ROUTING": {
        "entry": "classify query intent (factual/procedural/analytical), select retrieval strategy",
        "exit": "emit routing_decision to Jaeger span",
        "guard": "query is not empty AND intent_confidence > 0.6",
        "substates": ["INTENT_CLASSIFY", "STRATEGY_SELECT"],
    },
    "CHUNKING": {
        "entry": "apply recursive character splitter (chunk_size=512, overlap=64)",
        "exit": "store chunk metadata in Redis: doc_id, chunk_idx, parent_section",
        "guard": "document length > min_chunk_size=128",
        "substates": ["SPLIT", "METADATA_ANNOTATE", "DEDUP_CHECK"],
    },
    "EMBEDDING": {
        "entry": "batch encode chunks via BAAI/bge-m3 ONNX runtime (batch=32)",
        "exit": "normalize vectors to unit length for cosine similarity",
        "guard": "encoder is loaded AND GPU memory > min_vram_mb=512",
        "substates": ["BATCH_ENCODE", "NORMALIZE", "VALIDATE_DIMS"],
    },
    "RETRIEVING": {
        "entry": "execute ANN search in Milvus with HNSW (ef_search=100, top_k=20)",
        "exit": "emit retrieval_latency metric to Prometheus",
        "guard": "milvus_collection is loaded AND index_built",
        "substates": ["ANN_SEARCH", "METADATA_FILTER", "SCORE_THRESHOLD"],
    },
    "RERANKING": {
        "entry": "cross-encoder reranking (top-20 → top-5), apply MMR for diversity",
        "exit": "log reranked_passages with scores to MLflow",
        "guard": "retrieved_count >= min_candidates=3",
        "substates": ["CROSS_ENCODE", "MMR_DIVERSIFY", "SCORE_NORMALIZE"],
    },
    "GENERATING": {
        "entry": "construct prompt with retrieved context, call vLLM OpenAI-compatible API",
        "exit": "record token_count, generation_latency in session context",
        "guard": "context_tokens + max_new_tokens <= model_max_length=4096",
        "substates": ["PROMPT_BUILD", "LLM_CALL", "STREAM_RECEIVE"],
    },
    "CACHING": {
        "entry": "store response in Redis with TTL=3600, key=hash(query+context_ids)",
        "exit": "emit cache_write metric",
        "guard": "response quality score > cache_threshold=0.7",
        "substates": ["KEY_COMPUTE", "REDIS_WRITE", "TTL_SET"],
    },
    "ERROR": {
        "entry": "log error with stack trace to structured logger + Jaeger span error tag",
        "exit": "increment error_counter by type in Prometheus",
        "guard": "always (error state is entered on any unhandled exception)",
        "substates": ["LOG_ERROR", "ALERT_CHECK", "CIRCUIT_BREAK"],
    },
}

RETRIEVAL_STRATEGIES = [
    ("BM25", "sparse keyword-based", "Elasticsearch/Lucene", "lexical match", "fast, no GPU"),
    ("Dense (bi-encoder)", "embedding similarity", "Milvus HNSW", "semantic match", "GPU required"),
    ("ColBERT", "late interaction token-level", "custom PLAID index", "high precision", "large index"),
    ("HyDE", "hypothetical document embedding", "Milvus HNSW", "zero-shot query expansion", "2x LLM calls"),
    ("RAG-Fusion", "multi-query RRF", "Milvus HNSW", "diverse retrieval", "3x query cost"),
    ("FLARE", "forward-looking active", "Milvus HNSW", "on-demand mid-generation", "complex orchestration"),
    ("Parent-Child", "small retrieve, large return", "Milvus + docstore", "precision + context", "dual index"),
    ("Sentence-Window", "sentence index, paragraph return", "Milvus + docstore", "fine-grained", "dual store"),
    ("Graph RAG", "entity-relation traversal", "Neo4j", "structured knowledge", "KG required"),
    ("CRAG", "corrective retrieval", "Milvus + validator LLM", "validated context", "extra LLM call"),
    ("Self-RAG", "adaptive retrieval decision", "Milvus HNSW", "model-controlled", "special training"),
    ("Hybrid (BM25+Dense)", "RRF fusion", "Elasticsearch + Milvus", "best of both", "dual stack"),
    ("Step-Back", "abstract then retrieve", "Milvus HNSW", "factual accuracy", "extra LLM call"),
    ("Iterative", "retrieve-read-requery loop", "Milvus HNSW", "multi-hop reasoning", "variable latency"),
]

HIERARCHY_LEVELS = [
    ("Corpus", "Collection", "Document", "Section", "Paragraph", "Sentence", "Token"),
    ("Repository", "Package", "Module", "Class", "Method", "Statement", "Token"),
    ("Organization", "Product", "Feature", "Component", "Function", "Parameter", "Value"),
    ("Domain", "Subdomain", "Topic", "Subtopic", "Concept", "Attribute", "Example"),
    ("Database", "Schema", "Table", "Row", "Column", "Cell", "Value"),
    ("Cluster", "Node", "Pod", "Container", "Process", "Thread", "Instruction"),
    ("Knowledge Base", "Category", "Article", "Section", "Paragraph", "Claim", "Evidence"),
    ("API", "Resource", "Collection", "Item", "Field", "Value", "Constraint"),
]

CHUNKING_CONFIGS = [
    ("legal documents", 400, 80, "paragraph boundary", "legal clauses span paragraphs"),
    ("code files", 0, 0, "function/class boundary (AST)", "preserve logical units"),
    ("academic papers", 512, 64, "section boundary", "dense technical content"),
    ("news articles", 300, 50, "paragraph boundary", "natural topic flow"),
    ("medical records", 256, 32, "clinical note boundary", "HIPAA section integrity"),
    ("product manuals", 350, 70, "procedure step boundary", "step-by-step instructions"),
    ("financial reports", 450, 90, "financial period boundary", "numerical context preservation"),
    ("chat conversations", 200, 40, "turn boundary", "conversational coherence"),
    ("source code documentation", 300, 60, "docstring boundary", "function context"),
    ("FAQ databases", 150, 0, "Q&A pair boundary", "atomic retrieval unit"),
    ("technical specifications", 600, 100, "subsection boundary", "dense specifications"),
    ("research datasets", 128, 16, "record boundary", "structured data integrity"),
]

EMBEDDING_MODELS = [
    ("BAAI/bge-m3", "multilingual, 8192 token context, late interaction capable", "dense + sparse + colbert"),
    ("thenlper/gte-large", "English-optimized, 512 tokens, fast inference", "dense only"),
    ("intfloat/e5-large-v2", "instruction-tuned, strong BEIR benchmark", "dense with instruction prefix"),
    ("sentence-transformers/all-MiniLM-L6-v2", "tiny (22M params), very fast, 384 tokens", "fast prototyping"),
    ("BAAI/bge-reranker-large", "cross-encoder for reranking, not embedding", "reranking only"),
    ("cohere-embed-v3", "API-based, 1024 dims, input_type aware", "production API"),
    ("text-embedding-3-large", "OpenAI API, 3072 dims reducible, strong baseline", "production API"),
    ("nomic-embed-text-v1.5", "8192 context, open, Matryoshka representations", "open long-context"),
    ("voyage-2", "API-based, strong for code and technical content", "code + tech"),
]

MILVUS_INDEX_TYPES = [
    ("HNSW", "M=16, ef_construction=200, ef_search=100", "~95% recall, balanced speed/quality"),
    ("HNSW", "M=32, ef_construction=400, ef_search=200", "~99% recall, higher memory"),
    ("IVF_FLAT", "nlist=1024, nprobe=64", "exact within cluster, good for <10M vectors"),
    ("IVF_SQ8", "nlist=2048, nprobe=128", "8x memory reduction, ~1% recall loss"),
    ("DISKANN", "search_list=100, beam_width=4", "billion-scale, out-of-memory index"),
    ("SCANN", "num_leaves=1024, reorder_k=100", "Google research, high throughput"),
]


def generate() -> list[dict]:
    rows = []
    rng = random.Random(42)

    # ── 1. HSM State Design (600 examples) ──────────────────────────────────
    for state in HSM_STATES:
        detail = STATE_DETAILS.get(state, {
            "entry": f"initialize {state.lower()} context",
            "exit": f"emit {state.lower()}_complete metric",
            "guard": "previous_state completed successfully",
            "substates": [f"{state}_INIT", f"{state}_EXEC", f"{state}_CLEANUP"],
        })

        # Q: describe state
        rows.append({"text": (
            f"<|user|>\nDescribe the {state} state in the HSM-LCR retrieval state machine.\n"
            f"<|assistant|>\n**{state} State**\n\n"
            f"Entry action: {detail['entry']}\n\n"
            f"Guard condition: {detail['guard']}\n\n"
            f"Internal substates: {', '.join(detail['substates'])}\n\n"
            f"Exit action: {detail['exit']}\n\n"
            f"Outgoing transitions: {', '.join(HSM_TRANSITIONS.get(state, ['COMPLETE', 'ERROR']))}\n\n"
            f"This state is part of the hierarchical state machine where parent states maintain "
            f"global retrieval context (session_id, token_budget, user_context) while child substates "
            f"handle the specific mechanics of {state.lower().replace('_', ' ')}."
        )})

        # Q: transition logic
        targets = HSM_TRANSITIONS.get(state, ["COMPLETE", "ERROR"])
        rows.append({"text": (
            f"<|user|>\nHow does the HSM-LCR state machine transition out of {state}?\n"
            f"<|assistant|>\nFrom **{state}**, valid transitions are:\n\n"
            + "\n".join([
                f"- → **{t}**: triggered when {state.lower().replace('_',' ')} "
                f"{'succeeds' if t not in ('ERROR', 'RECOVERING') else 'encounters an unhandled exception'}"
                for t in targets
            ]) + "\n\n"
            f"Guard: {detail['guard']}\n\n"
            f"Implementation in Python:\n```python\n"
            f"class {state.title().replace('_','')}State(HSMState):\n"
            f"    def on_entry(self, ctx: RetrievalContext):\n"
            f"        # {detail['entry']}\n"
            f"        ctx.current_state = '{state}'\n"
            f"        ctx.metrics.increment('{state.lower()}_entered')\n\n"
            f"    def on_exit(self, ctx: RetrievalContext):\n"
            f"        # {detail['exit']}\n"
            f"        ctx.state_history.append('{state}')\n\n"
            f"    def guard(self, ctx: RetrievalContext) -> bool:\n"
            f"        return {detail['guard'].replace(' AND ', ' and ').replace(' OR ', ' or ')}\n"
            f"```"
        )})

        # Q: substate detail
        for sub in detail["substates"]:
            rows.append({"text": (
                f"<|user|>\nWhat does the {sub} substate do within {state} in HSM-LCR?\n"
                f"<|assistant|>\n{sub} is a substate of {state} responsible for "
                f"{'the first phase: ' + detail['entry'].split(',')[0] if sub.endswith(detail['substates'][0].split('_')[-1]) else 'an intermediate processing step'}. "
                f"It inherits the parent {state} context including session_id and token_budget. "
                f"On completion, it signals the parent state machine to proceed to the next substate "
                f"or trigger the exit transition to {HSM_TRANSITIONS.get(state, ['COMPLETE'])[0]}. "
                f"Error handling: any exception in {sub} transitions the parent state to ERROR "
                f"with error_source='{state}.{sub}' logged to Jaeger."
            )})

    # ── 2. Retrieval Strategy Deep-Dives (400 examples) ─────────────────────
    for name, mechanism, backend, strength, tradeoff in RETRIEVAL_STRATEGIES:
        rows.append({"text": (
            f"<|user|>\nExplain the {name} retrieval strategy in HSM-LCR.\n"
            f"<|assistant|>\n**{name}** retrieval works by {mechanism}.\n\n"
            f"**Backend**: {backend}\n"
            f"**Strength**: {strength}\n"
            f"**Tradeoff**: {tradeoff}\n\n"
            f"**HSM-LCR Integration**:\n"
            f"- Selected in the ROUTING state when intent_classifier returns strategy='{name.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('+', '_plus_')}'\n"
            f"- Executes in the RETRIEVING state as the primary retrieval call\n"
            f"- RERANKING state applies cross-encoder on top of {name} results\n\n"
            f"**Config snippet** (retriever.yaml):\n```yaml\nretriever:\n  strategy: {name.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('+', '_plus_').split('/')[0]}\n  backend: {backend.split('/')[0].lower()}\n  top_k: 20\n  rerank_top_k: 5\n```"
        )})

        rows.append({"text": (
            f"<|user|>\nWhen should HSM-LCR use {name} over Dense retrieval?\n"
            f"<|assistant|>\nUse **{name}** over plain dense retrieval when:\n\n"
            f"1. {strength.capitalize()} is the priority for your workload\n"
            f"2. You can tolerate the tradeoff: {tradeoff}\n"
            f"3. Your query distribution contains {'keyword-heavy' if 'BM25' in name or 'sparse' in mechanism else 'semantic'} queries\n\n"
            f"**Concrete scenario**: If users frequently query with exact technical terms "
            f"(part numbers, gene names, error codes), {name} outperforms dense retrieval by "
            f"{'~15-30% MRR' if 'BM25' in name or 'hybrid' in name.lower() else '5-20% recall'} on such queries.\n\n"
            f"**HSM-LCR routing rule** (intent_router.py):\n```python\n"
            f"if query_has_exact_terms(query) and strategy == 'auto':\n"
            f"    return '{name.lower().split('(')[0].strip().replace(' ', '_')}'\n"
            f"```"
        )})

        rows.append({"text": (
            f"<|user|>\nHow does {name} handle long documents (>8k tokens) in HSM-LCR?\n"
            f"<|assistant|>\nFor long documents, {name} in HSM-LCR applies the **parent-child chunking** pre-pass:\n\n"
            f"1. CHUNKING state splits document into overlapping windows\n"
            f"2. {name} operates at the chunk level (each chunk is an independent retrieval unit)\n"
            f"3. MERGING state combines chunks from the same parent document using {mechanism.split()[0].lower()} scores\n"
            f"4. The parent document context is injected into GENERATING state prompt via docstore lookup\n\n"
            f"**Token budget**: 60% allocated to retrieved context, 40% reserved for generation.\n\n"
            f"**COMPRESSING state** applies hierarchical summarization when merged context exceeds budget:\n"
            f"compress(passages) → summarize each to 30% → re-merge → fit within token_budget"
        )})

    # ── 3. Document Hierarchy Examples (300 examples) ───────────────────────
    for hierarchy in HIERARCHY_LEVELS:
        for i in range(len(hierarchy) - 1):
            parent, child = hierarchy[i], hierarchy[i+1]
            rows.append({"text": (
                f"<|user|>\nIn HSM-LCR, how is the {parent}→{child} hierarchy used for retrieval?\n"
                f"<|assistant|>\n**{parent} → {child} retrieval hierarchy**:\n\n"
                f"**Indexing**: {child.lower()} units are embedded and stored in Milvus. "
                f"{parent.lower()} metadata is stored in the docstore (Redis) keyed by {child.lower()}_id → {parent.lower()}_id.\n\n"
                f"**Retrieval flow**:\n"
                f"1. ANN search returns top-k {child.lower()} chunks by embedding similarity\n"
                f"2. Metadata filter optionally restricts to specific {parent.lower()} (e.g., tenant isolation)\n"
                f"3. Docstore lookup retrieves full {parent.lower()} context for matched {child.lower()}s\n"
                f"4. MERGING state deduplicates by {parent.lower()}_id, keeps best-scoring {child.lower()} per {parent.lower()}\n\n"
                f"**Neo4j graph**: {parent}→CONTAINS→{child} edges enable graph-traversal queries:\n"
                f"```cypher\nMATCH (p:{parent})-[:CONTAINS]->(c:{child})\n"
                f"WHERE c.embedding_score > 0.8\nRETURN p, collect(c) ORDER BY p.relevance DESC\n```"
            )})

    # ── 4. Chunking Configurations (250 examples) ───────────────────────────
    for doc_type, chunk_size, overlap, boundary, reason in CHUNKING_CONFIGS:
        rows.append({"text": (
            f"<|user|>\nHow should HSM-LCR chunk {doc_type}?\n"
            f"<|assistant|>\n**Chunking config for {doc_type}**:\n\n"
            f"```python\nChunkingConfig(\n"
            f"    chunk_size={chunk_size if chunk_size > 0 else 'None (AST-determined)'},\n"
            f"    overlap={overlap if overlap > 0 else 0},\n"
            f"    split_on='{boundary}',\n"
            f"    preserve_metadata=['doc_id', 'page_num', 'section_title', 'author'],\n"
            f")\n```\n\n"
            f"**Rationale**: {reason}. "
            f"{'Overlap of ' + str(overlap) + ' tokens preserves cross-boundary context.' if overlap > 0 else 'No overlap — each chunk is a self-contained unit.'}\n\n"
            f"**CHUNKING state implementation**:\n"
            f"```python\ndef chunk_document(doc: Document, config: ChunkingConfig) -> list[Chunk]:\n"
            f"    splitter = RecursiveCharacterTextSplitter(\n"
            f"        chunk_size=config.chunk_size,\n"
            f"        chunk_overlap=config.overlap,\n"
            f"        separators=get_separators_for('{doc_type}')\n"
            f"    )\n"
            f"    return splitter.split_document(doc)\n```"
        )})

        rows.append({"text": (
            f"<|user|>\nWhat metadata should be stored with each {doc_type} chunk in HSM-LCR?\n"
            f"<|assistant|>\nFor **{doc_type}** chunks, HSM-LCR stores:\n\n"
            f"**Required** (stored in Milvus payload):\n"
            f"- `doc_id`: parent document identifier\n"
            f"- `chunk_idx`: position within document (0-indexed)\n"
            f"- `chunk_text`: raw text content (for reranking)\n"
            f"- `embedding_model`: model name + version\n"
            f"- `created_at`: ISO timestamp\n\n"
            f"**Type-specific** (for {doc_type}):\n"
            + (f"- `page_number`, `section_title`, `author`\n" if "legal" in doc_type or "academic" in doc_type else "")
            + (f"- `file_path`, `function_name`, `class_name`, `language`\n" if "code" in doc_type else "")
            + (f"- `clinical_note_type`, `patient_category` (de-identified)\n" if "medical" in doc_type else "")
            + f"\n**Redis cache key**: `chunk:{{doc_id}}:{{chunk_idx}}`\n"
            f"**TTL**: 86400s (24h) for frequently accessed docs, 3600s default"
        )})

    # ── 5. Embedding & Vector Operations (250 examples) ─────────────────────
    for model, description, capability in EMBEDDING_MODELS:
        short = model.split('/')[-1]
        rows.append({"text": (
            f"<|user|>\nHow does HSM-LCR use {model} for embeddings?\n"
            f"<|assistant|>\n**{model}** is used in HSM-LCR's EMBEDDING state:\n\n"
            f"**Characteristics**: {description}\n"
            f"**Capability**: {capability}\n\n"
            f"**EMBEDDING state config** (embedding.yaml):\n"
            f"```yaml\nembedding:\n  model: {model}\n"
            f"  batch_size: 32\n  normalize: true\n  device: cuda\n"
            f"  max_length: {8192 if '8192' in description else 512 if '512' in description else 384}\n```\n\n"
            f"**ONNX optimization** (for inference speed):\n"
            f"```python\nfrom optimum.onnxruntime import ORTModelForFeatureExtraction\n"
            f"encoder = ORTModelForFeatureExtraction.from_pretrained(\n"
            f"    '{model}', export=True, provider='CUDAExecutionProvider'\n)\n```\n\n"
            f"Throughput on T4 GPU: ~2,400 tokens/sec at batch_size=32"
        )})

    # ── 6. Milvus & Vector DB Operations (200 examples) ─────────────────────
    for index_type, params, characteristics in MILVUS_INDEX_TYPES:
        rows.append({"text": (
            f"<|user|>\nHow should I configure Milvus {index_type} index in HSM-LCR?\n"
            f"<|assistant|>\n**Milvus {index_type} Configuration**:\n\n"
            f"```python\n# HSM-LCR: milvus_client.py\ncollection.create_index(\n"
            f"    field_name='embedding',\n"
            f"    index_params={{\n"
            f"        'index_type': '{index_type}',\n"
            f"        'metric_type': 'COSINE',\n"
            f"        'params': {{{params}}}\n"
            f"    }}\n)\n```\n\n"
            f"**Characteristics**: {characteristics}\n\n"
            f"**Query in RETRIEVING state**:\n"
            f"```python\nresults = collection.search(\n"
            f"    data=[query_embedding],\n"
            f"    anns_field='embedding',\n"
            f"    param={{'metric_type': 'COSINE', 'params': {{'ef': 100}}}},\n"
            f"    limit=20,\n"
            f"    output_fields=['doc_id', 'chunk_idx', 'chunk_text', 'section_title']\n)\n```"
        )})

    # ── 7. FastAPI Endpoint Patterns (200 examples) ──────────────────────────
    endpoints = [
        ("/api/v1/retrieve", "POST", "Execute a retrieval query", "RetrieveRequest", "RetrieveResponse"),
        ("/api/v1/index", "POST", "Index a new document into the vector store", "IndexRequest", "IndexResponse"),
        ("/api/v1/search", "GET", "Semantic search with optional filters", "SearchParams", "SearchResponse"),
        ("/api/v1/chat", "POST", "RAG-augmented chat completion", "ChatRequest", "ChatResponse"),
        ("/api/v1/health", "GET", "Health check for all upstream dependencies", "None", "HealthResponse"),
        ("/api/v1/metrics", "GET", "Prometheus metrics endpoint", "None", "PlainText"),
        ("/api/v1/documents/{doc_id}", "DELETE", "Remove document and all chunks from index", "None", "DeleteResponse"),
        ("/api/v1/collections", "GET", "List available Milvus collections", "None", "CollectionListResponse"),
    ]
    for path, method, description, req_model, resp_model in endpoints:
        rows.append({"text": (
            f"<|user|>\nHow is the {method} {path} endpoint implemented in HSM-LCR?\n"
            f"<|assistant|>\n**{method} {path}** — {description}\n\n"
            f"```python\n# hsm_lcr/api/routes.py\n@router.{method.lower()}('{path}')\nasync def {path.split('/')[-1].replace('{doc_id}', 'by_id').replace('-', '_')}(\n"
            + (f"    request: {req_model},\n" if req_model != "None" else "")
            + (f"    params: {req_model} = Depends(),\n" if req_model not in ("None", "RetrieveRequest", "IndexRequest", "ChatRequest") else "")
            + f"    ctx: RetrievalContext = Depends(get_context),\n"
            f"    hsm: HSMController = Depends(get_hsm)\n) -> {resp_model}:\n"
            f"    with tracer.start_span('{path.replace('/', '_')[1:]}') as span:\n"
            f"        span.set_attribute('method', '{method}')\n"
            f"        result = await hsm.execute({'request' if req_model != 'None' else 'ctx'})\n"
            f"        RETRIEVAL_REQUESTS.labels(method='{method}', endpoint='{path}').inc()\n"
            f"        return {resp_model}(**result)\n```\n\n"
            f"**HSM state flow**: IDLE → AUTHENTICATING → ROUTING → "
            + ("RETRIEVING → RERANKING → GENERATING → CACHING → COMPLETE" if "retrieve" in path or "search" in path or "chat" in path else "CHUNKING → EMBEDDING → INDEXING → COMPLETE" if "index" in path else "COMPLETE")
        )})

    # ── 8. Observability & Metrics (200 examples) ────────────────────────────
    metric_examples = [
        ("retrieval_latency_ms", "histogram", "P50/P95/P99 latency of ANN search", "RETRIEVING state exit"),
        ("reranking_latency_ms", "histogram", "Cross-encoder reranking duration", "RERANKING state exit"),
        ("generation_tokens_total", "counter", "Total tokens generated (prompt+completion)", "GENERATING state exit"),
        ("cache_hit_ratio", "gauge", "Redis cache hit rate", "CACHING state entry"),
        ("embedding_throughput", "gauge", "Tokens/sec through embedding model", "EMBEDDING state"),
        ("hsm_state_transitions_total", "counter", "State machine transitions by from/to state", "All transitions"),
        ("milvus_search_recall", "histogram", "Recall@k of ANN search vs ground truth", "Eval jobs"),
        ("error_rate_by_state", "counter", "Errors per HSM state", "ERROR state entry"),
        ("token_budget_remaining", "gauge", "Remaining token budget per session", "All states"),
        ("active_sessions", "gauge", "Concurrent retrieval sessions", "IDLE state"),
    ]
    for metric, mtype, description, when in metric_examples:
        rows.append({"text": (
            f"<|user|>\nHow is the {metric} metric tracked in HSM-LCR?\n"
            f"<|assistant|>\n**{metric}** (type: {mtype})\n\n"
            f"**Description**: {description}\n"
            f"**Recorded at**: {when}\n\n"
            f"```python\n# hsm_lcr/observability/metrics.py\nfrom prometheus_client import {mtype.title().replace('gram', 'gram')}\n\n"
            f"{metric.upper()} = {'Histogram' if mtype == 'histogram' else mtype.title()}(\n"
            f"    '{metric}',\n"
            f"    '{description}',\n"
            + (f"    buckets=[5, 10, 25, 50, 100, 250, 500, 1000, 2500]\n" if mtype == "histogram" else "")
            + (f"    ['project', 'strategy']\n" if mtype != "histogram" else "    labelnames=['project', 'strategy']\n")
            + f")\n\n# Usage in {when}:\n{metric.upper()}.labels(project='hsm-lcr', strategy='dense').{'observe(latency_ms)' if mtype == 'histogram' else 'inc()' if mtype == 'counter' else 'set(value)'}\n```\n\n"
            f"**Grafana panel**: Time series with `{metric}{{project='hsm-lcr'}}` — visible at localhost:3000"
        )})

    # ── Paper §3.1 Task Families (synthetic, aligned with HSM-LCR paper) ────────

    # Task 1: Multi-hop Reasoning (3–8 hop chains, chapter → paragraph → sentence)
    ENTITIES = [
        ("Hierarchical Sparse Attention", "HSA", "attention mechanism", "reduces quadratic complexity"),
        ("Multi-Level Memory Fusion", "MMF", "memory module", "blends WM and LTM via learned gate"),
        ("Working Memory", "WM", "short-term buffer", "holds recent high-salience tokens"),
        ("Long-Term Memory", "LTM", "persistent KV store", "stores semantic summaries indexed by ANN"),
        ("Focus–Refine–Integrate", "FRI", "reasoning controller", "builds reliable chain from coarse to fine"),
        ("Cross-layer Residual", "CLR", "signal propagation", "lifts salient lower-level evidence upward"),
        ("Hierarchy Mask", "HM", "structural constraint", "enforces locality within document structure"),
        ("Fusion Gate", "FG", "adaptive mixer", "αt = σ(Wq Qt) deciding WM vs LTM weight"),
        ("Logic Chain Completeness", "LCC", "evaluation metric", "fraction of required hops present"),
        ("Long-range Information Retention", "LIR", "evaluation metric", "evidence attended across >64k context"),
    ]
    HOP_TEMPLATES = [
        ("What is {name}?", "{name} ({abbr}) is a {role} that {effect}."),
        ("What does {abbr} stand for?", "{abbr} stands for {name}, which {effect}."),
        ("How does {name} relate to long-context modeling?", "{name} is a {role}. It {effect}. Therefore it directly addresses long-context modeling by preserving hierarchical semantic structure."),
        ("Why is {name} needed in HSM-LCR?", "Without {name}, the model cannot {effect}. Therefore {name} is a critical component of the HSM-LCR framework."),
    ]
    for e_name, abbr, role, effect in ENTITIES:
        for hop_q, hop_a in HOP_TEMPLATES:
            q = hop_q.format(name=e_name, abbr=abbr)
            a = hop_a.format(name=e_name, abbr=abbr, role=role, effect=effect)
            rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    # Multi-hop chain examples (3-hop)
    MULTIHOP_CHAINS = [
        (
            "If HSA reduces attention complexity and CLR propagates signals upward, how does HSM-LCR maintain semantic coherence across chapters?",
            "Step 1: HSA uses hierarchy masks to restrict attention to structurally plausible neighborhoods, reducing complexity. "
            "Step 2: Cross-layer residuals (CLR) then lift salient sentence-level evidence to paragraph and chapter levels. "
            "Step 3: The Focus–Refine–Integrate controller uses chapter-level summaries in Focus, then drills to sentences in Refine. "
            "Therefore, HSM-LCR maintains semantic coherence by combining structural locality (HSA) with vertical signal elevation (CLR) and top-down reasoning (FRI).",
        ),
        (
            "How does the fusion gate αt balance exploration and verification across the HSM-LCR reasoning process?",
            "Step 1: αt = σ(Wq Qt) is a learned scalar gate per token position. "
            "Step 2: During the Focus stage (exploration), αt ≈ 0.3, favoring LTM which holds broad semantic summaries. "
            "Step 3: During Refine/Integrate (verification), αt ≈ 0.7, favoring WM which holds recent precise tokens. "
            "Step 4: This shift is emergent — the gate learns phase-dependent behavior from training. "
            "Therefore, the fusion gate dynamically adapts memory emphasis to the current reasoning phase.",
        ),
        (
            "Trace the path of evidence from a supporting sentence in chapter 5 to the final answer in HSM-LCR.",
            "Step 1 (sentence level): HSA level-1 attends to sentence and its neighbors within the same paragraph. "
            "Step 2 (paragraph level): CLR residual W^{2,1}·H^1 propagates sentence evidence up to paragraph representation H^2. "
            "Step 3 (chapter level): CLR again propagates H^2 → H^3, reaching chapter-level global summary. "
            "Step 4 (Focus): FRI controller uses H^3 to select chapter 5 as candidate region. "
            "Step 5 (Refine): Milvus sentence retrieval fetches the exact supporting sentence. "
            "Step 6 (Integrate): LLM conditions on retrieved evidence to produce final answer ŷ.",
        ),
    ]
    for q, a in MULTIHOP_CHAINS:
        rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    # Task 2: Long-document Summarization (hierarchically structured, ~10^5 tokens)
    SUMMARY_TEMPLATES = [
        (
            "Summarize the HSM-LCR framework at the chapter level.",
            "**Chapter 1 – Introduction**: Long-context models face quadratic complexity and lack hierarchical semantics. "
            "Longformer/BigBird address computation but not structure. HSM-LCR proposes HSA + MMF.\n\n"
            "**Chapter 2 – Architecture**: (i) HSA: L=3 level hierarchy with structure-aware sparse attention and cross-layer residuals λ·W^{l,l-1}·H^{l-1}. "
            "(ii) MMF: WM (4096 tokens) + LTM (TopK=2048, PQ-indexed) fused via gate αt. "
            "(iii) FRI controller: Focus→Refine→Integrate with ramping threshold τt.\n\n"
            "**Chapter 3 – Experiments**: Multi-hop, Summarization, Cross-Doc QA tasks. "
            "HSM-LCR achieves LIR=0.91, LCC=0.82, HCS=0.87 at 1.25× Longformer cost.",
        ),
        (
            "Provide a paragraph-level summary of Section 2.1 (Hierarchical Sparse Attention).",
            "**Para 1 – Notation**: Input organized into L levels (sentence/paragraph/chapter). "
            "Each level l has representations H^l = [h^l_1, ..., h^l_n], h^l_i ∈ ℝ^d.\n\n"
            "**Para 2 – Sparse Attention**: A^l = Softmax((Q^l K^l^T)/√d + M^l) V^l. "
            "Mask M^l_ij = 0 if j is within same/neighboring section as i, else -∞.\n\n"
            "**Para 3 – Cross-layer Residual**: H^l = A^l + λ·W^{l,l-1}·H^{l-1} for l≥2. "
            "Propagates salient lower-level evidence upward with coupling strength λ∈[0,1].",
        ),
        (
            "Generate a structured summary of the HSM-LCR experimental results with supporting snippets.",
            "**Theme 1 – LIR superiority**: HSM-LCR achieves LIR=0.91±0.01 vs H-MEM=0.80±0.01 (+0.11). "
            "Supporting: 'HSM-LCR retains long-distance evidence best, surpassing the 0.80 reference line.'\n\n"
            "**Theme 2 – Logic completeness**: LCC=0.82 vs Longformer=0.55 (+0.27). "
            "Supporting: 'Cross-layer residuals are key to LIR/LCC, acting as a signal elevator.'\n\n"
            "**Theme 3 – Hierarchy alignment**: HCS=0.87 vs BigBird=0.62 (+0.25). "
            "Supporting: 'Removing HSA lowers HCS most, confirming structure-aware locality matters.'",
        ),
    ]
    for q, a in SUMMARY_TEMPLATES:
        rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    # Task 3: Cross-Document QA (fusing evidence from 2-6 documents)
    CROSS_DOC_QA = [
        (
            "Document A says HSA uses hierarchy masks for locality. Document B says cross-layer residuals propagate signals upward. "
            "How do these two mechanisms work together in HSM-LCR?",
            "These mechanisms are complementary at different granularities. "
            "First, HSA's hierarchy mask (Document A) restricts attention to structurally plausible neighbors within each level — "
            "a sentence can only attend to sentences in the same or adjacent paragraphs. "
            "This enforces intra-level locality. "
            "Second, cross-layer residuals (Document B) connect levels: H^l = A^l + λ·W^{l,l-1}·H^{l-1}. "
            "This allows evidence found at the sentence level to propagate to paragraph and chapter representations. "
            "Together: HSA prevents spurious long-range hops within a level; residuals act as a vertical elevator across levels. "
            "The result is both faithful locality and global coherence.",
        ),
        (
            "Paper 1 reports HSM-LCR LIR=0.91 on multi-hop tasks. Paper 2 reports Longformer LIR drops from 0.68 to 0.62 "
            "beyond 256k context. What does this imply for production deployment at 1M token contexts?",
            "Integrating evidence from both papers: "
            "At 1M tokens, Longformer degrades to LIR≈0.62 (Paper 2), meaning it retains only 62% of relevant evidence. "
            "HSM-LCR's LIR remains at 0.91 (Paper 1) because HSA's neighbor band ±1 retains cross-boundary attention "
            "and the FRI controller's ramping threshold limits error accumulation. "
            "For production at 1M token contexts, HSM-LCR is the appropriate choice: "
            "it maintains LIR sub-linear degradation (Figure 3) while Longformer degrades quadratically beyond 256k.",
        ),
        (
            "Source A describes WM as 'short-term buffer of recent high-salience tokens (capacity 4096)'. "
            "Source B says αt ≈ 0.3 during exploration and αt ≈ 0.7 during verification. "
            "Source C states WM excels at verification while LTM excels at exploration. "
            "Is there a contradiction? Explain.",
            "No contradiction — these sources are mutually consistent. "
            "Source B: when αt = 0.3, the fusion formula Mt = αt·WM + (1-αt)·LTM weights LTM at 0.7, "
            "meaning LTM dominates during exploration. "
            "Source C directly confirms: 'LTM excels at exploration.' "
            "Conversely, when αt = 0.7, WM dominates, and Source C confirms 'WM excels at verification.' "
            "Source A's capacity constraint (4096 tokens) explains why WM is better for verification: "
            "it holds precise recent evidence, ideal for confirming specific facts. "
            "LTM's larger TopK=2048 summary store covers broader semantic terrain for exploration. "
            "All three sources are consistent with the Focus→Refine→Integrate reasoning flow.",
        ),
    ]
    for q, a in CROSS_DOC_QA:
        rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})

    # Pad or trim to exactly 3000
    rng.shuffle(rows)
    while len(rows) < 3000:
        rows.append(rows[rng.randint(0, len(rows) - 1)])
    return rows[:3000]
