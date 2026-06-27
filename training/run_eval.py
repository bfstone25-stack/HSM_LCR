"""
Inference evaluation: 50 experiments per project, before vs after LoRA fine-tuning.

Runs on GKE as a Job. Outputs metrics to MLflow + Prometheus pushgateway.

Usage:
    python training/run_eval.py --project hsm-lcr
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import mlflow
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MLFLOW_URI   = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow.infra.svc.cluster.local:5000")
PUSHGW_URL   = os.getenv("PROMETHEUS_PUSHGATEWAY", "http://pushgateway.infra.svc.cluster.local:9091")
GCS_BUCKET   = "gs://blaze-ml-models"
BASE_MODEL   = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
N_EXPERIMENTS = int(os.getenv("N_EXPERIMENTS", "500"))

# ── Evaluation prompts per project ────────────────────────────────────────────

EVAL_PROMPTS: dict[str, list[str]] = {
    "hsm-lcr": [
        "What is the hierarchical relationship between Document and Paragraph?",
        "Explain the RETRIEVING state in a hierarchical state machine pipeline.",
        "How should chunks be sized for legal document retrieval?",
        "What embedding model works best for technical documentation?",
        "Describe the parent-child document retrieval pattern.",
        "How does BM25 handle long documents?",
        "What metadata should be stored with each vector index chunk?",
        "How do you handle embedding drift when updating an index?",
        "What is the difference between cosine similarity and dot product for retrieval?",
        "How does hierarchical summarization reduce context window requirements?",
        "Explain HNSW index parameters for recall vs latency tradeoff.",
        "What is the difference between dense and sparse retrieval?",
        "How does RAG-Fusion improve retrieval quality?",
        "Explain the GENERATING state in an HSM retrieval pipeline.",
        "What is recursive character text splitting?",
        "How do you handle tables when chunking documents?",
        "What is the IDLE state entry action in a hierarchical state machine?",
        "Describe ColBERT's late interaction mechanism.",
        "How does HyDE work for query expansion?",
        "What is sentence-window retrieval?",
        "How does FLARE decide when to retrieve?",
        "Explain the Corpus to Document hierarchy.",
        "What happens in the MERGING state of a retrieval pipeline?",
        "How do you segment a document by topic hierarchy?",
        "What is the Module to Function hierarchy in software?",
        "Describe the CACHING state in an HSM pipeline.",
        "How does contextual compression reduce noise in retrieved context?",
        "What is step-back prompting in RAG?",
        "How does iterative retrieval handle multi-hop questions?",
        "What is the token budget management strategy for retrieval?",
        "Explain the Schema to Table to Column hierarchy in databases.",
        "How does graph RAG traverse entity-relation graphs?",
        "What is multi-vector retrieval?",
        "Describe SELF-RAG's adaptive retrieval mechanism.",
        "How does CRAG validate retrieved documents?",
        "What is the VALIDATING state responsible for?",
        "How does the ROUTING state classify query intent?",
        "Explain reciprocal rank fusion for combining retrieval results.",
        "What is the Package to Module hierarchy?",
        "How does the EXPANDING state use hypothetical document embeddings?",
        "What is the Experiment to Trial to Epoch hierarchy?",
        "Describe the COMPRESSING state in a hierarchical pipeline.",
        "What is the THROTTLING state for in an API service?",
        "How do you resolve coreferences in retrieved passages?",
        "What is the Index to Shard to Segment hierarchy?",
        "Describe the SCHEDULING state in a retrieval pipeline.",
        "How does AGGREGATING work in distributed retrieval?",
        "What is the EVALUATING state responsible for?",
        "Explain the ADAPTING state in context-aware retrieval.",
        "How does the PERSISTING state handle database writes?",
    ],
    "recurlm": [
        "How do you recursively summarize a 100-page technical report?",
        "Describe a recursive algorithm for multi-hop question answering.",
        "How does recursive memory compression work in long conversations?",
        "Explain recursive text classification with a taxonomy.",
        "How do you handle cycles in recursive reasoning chains?",
        "What is the token budget management strategy for recursive LLM calls?",
        "How do you merge conflicting information from recursive sub-answers?",
        "Describe recursive BFS over a knowledge graph.",
        "How does recursive refinement improve LLM outputs?",
        "What is the difference between tree-of-thought and recursive decomposition?",
        "How do you recursively serialize a nested JSON for LLM input?",
        "Explain the recursive memory levels: L0, L1, L2.",
        "How do you recursively resolve coreferences in a document?",
        "Describe a recursive document retrieval system for nested FAQs.",
        "How does the RecurLM system use Ray for distributed inference?",
        "What is the base case in a recursive summarization algorithm?",
        "How do you score confidence in recursive multi-hop reasoning?",
        "Explain how RecurLM decomposes complex questions into sub-questions.",
        "What is the maximum recursion depth in RecurLM and why?",
        "How does RecurLM aggregate results from parallel recursive branches?",
        "Describe how to recursively evaluate logical argument quality.",
        "How does recursive chunking differ from fixed-size chunking?",
        "What triggers a new recursion level in RecurLM?",
        "How does RecurLM handle ambiguous top-level questions?",
        "Explain bottom-up synthesis in recursive decomposition.",
        "How do you prevent token budget overflow in deep recursion?",
        "What is the RecurLM backbone model and why was it chosen?",
        "How does RecurLM track recursion depth in its memory system?",
        "Describe the map-reduce pattern in recursive aggregation.",
        "How does RecurLM decide when to stop recursing?",
        "What is the role of MLflow in tracking recursive experiments?",
        "How does RecurLM handle circular dependencies between sub-questions?",
        "Explain weighted mean aggregation of paragraph scores.",
        "How does RecurLM compress Level 0 memory to Level 1?",
        "What scoring dimensions does RecurLM use for paragraph quality?",
        "How does RecurLM serialize its state for cross-session persistence?",
        "Describe the BudgetManager singleton in RecurLM.",
        "How does RecurLM use embedding similarity for base case detection?",
        "What happens when RecurLM hits max_depth in reasoning?",
        "How does RecurLM combine results from different recursion paths?",
        "Explain how RecurLM extracts facts for Level 2 long-term memory.",
        "How does RecurLM handle questions requiring 5+ reasoning hops?",
        "What is the branching factor in RecurLM's tree exploration?",
        "How does RecurLM validate the quality of a generated sub-answer?",
        "Describe error recovery in a recursive reasoning chain.",
        "How does RecurLM decide to parallelize vs serialize sub-tasks?",
        "What log history does RecurLM maintain per recursion level?",
        "How does RecurLM use contrastive scoring to rank sub-answers?",
        "Explain the dynamic context window allocation in RecurLM.",
        "How does RecurLM handle incomplete sub-answers mid-recursion?",
    ],
    "rls": [
        "What is the mechanism of action of Metformin?",
        "What genes are associated with Alzheimer's disease?",
        "How does insulin resistance develop in Type 2 Diabetes?",
        "What is the relationship between BRCA1 and breast cancer?",
        "Explain the IL-6/JAK/STAT3 signaling pathway in inflammation.",
        "How does Atorvastatin lower LDL cholesterol?",
        "What is the PI3K/AKT/mTOR pathway and its role in cancer?",
        "How does warfarin work as an anticoagulant?",
        "What genes are mutated in colorectal cancer?",
        "Explain the mechanism of action of adalimumab.",
        "What is the Wnt/β-catenin signaling pathway?",
        "How does fluoxetine treat depression?",
        "What is the role of TP53 in cancer?",
        "Explain the MAPK/ERK signaling cascade.",
        "What is the mechanism of ibuprofen's anti-inflammatory effect?",
        "How does the NF-κB pathway mediate inflammation?",
        "What is CFTR and how do CFTR modulators work?",
        "Explain intrinsic apoptosis pathway and BCL-2 family.",
        "What is the role of KRAS G12C in lung cancer?",
        "How does lisinopril protect the kidneys in diabetic patients?",
        "What is the diagnostic criterion for Type 2 Diabetes?",
        "How is acute coronary syndrome classified and managed?",
        "What are the first-line treatments for community-acquired pneumonia?",
        "How do you manage sepsis according to Hour-1 Bundle?",
        "What is the role of APOE ε4 in Alzheimer's risk?",
        "How does insulin glargine achieve a flat 24-hour profile?",
        "Explain the HBB E6V mutation in sickle cell disease.",
        "What is familial hypercholesterolemia and how is LDLR involved?",
        "How does EGFR mutation drive lung adenocarcinoma?",
        "Explain the JAK/STAT signaling pathway.",
        "What is the mechanism of venetoclax in treating leukemia?",
        "How does omeprazole inhibit gastric acid secretion?",
        "What drugs target the PI3K/AKT pathway?",
        "Explain the role of PTEN in cancer suppression.",
        "How does albuterol cause bronchodilation?",
        "What is the difference between NSTEMI and STEMI management?",
        "How do you represent drug-target-disease in a knowledge graph?",
        "What graph algorithm finds drug repurposing candidates?",
        "Explain the role of BIN1 and CLU in Alzheimer's disease.",
        "How does osimertinib target EGFR T790M mutation?",
        "What cytokines are involved in rheumatoid arthritis?",
        "How does tocilizumab work in severe COVID-19?",
        "Explain the role of TREM2 in Alzheimer's neuroinflammation.",
        "What is sotorasib's mechanism of action?",
        "How does methotrexate work in rheumatoid arthritis?",
        "Explain ceramide's role in insulin resistance development.",
        "What is the amyloid cascade hypothesis in Alzheimer's disease?",
        "How does PARP inhibition exploit BRCA1 synthetic lethality?",
        "What is the mechanism of hydroxyurea in sickle cell disease?",
        "How does vemurafenib target BRAF V600E in melanoma?",
    ],
    "social-moe": [
        "Write a balanced post about cryptocurrency investment risks.",
        "How should an AI respond to a user asking about medication side effects?",
        "Generate an empathetic response to someone going through a difficult time.",
        "Write compliant marketing copy for a children's educational app.",
        "How should AI handle conflicting ethical principles like honesty vs harm?",
        "What is the dual newspaper test for AI content moderation?",
        "Write a financial app message about investment losses with appropriate caveats.",
        "How should social AI respond to politically sensitive topics?",
        "What is representation bias in AI and how is it detected?",
        "Generate a compliant social media bio for a cannabis business.",
        "How should an AI chatbot handle a user expressing suicidal thoughts?",
        "Write an FTC-compliant product review request email.",
        "What is measurement bias vs representation bias in ML?",
        "How does Social-MoE route requests to specialized expert agents?",
        "Describe the ethical experts in a Social-MoE system.",
        "How should AI handle content that is legal in some jurisdictions but not others?",
        "What is the difference between AI alignment and AI safety?",
        "How do you detect demographic bias in language model outputs?",
        "Describe RLHF with diverse evaluators for bias mitigation.",
        "How should an AI moderate content fairly across cultures?",
        "Write a response to a user who wants to quit their medication.",
        "How should AI balance helpfulness with harm prevention?",
        "What is the Texas Sharpshooter fallacy in AI training data?",
        "How does a MoE system handle constraint violations?",
        "Write medical information content with appropriate disclaimers.",
        "How should AI respond to requests for legal advice?",
        "What makes an AI response needlessly paternalistic?",
        "Describe the ConstraintEnforcer expert in Social-MoE.",
        "How should AI handle a user asking about weight loss methods?",
        "What are the COPPA compliance requirements for children's apps?",
        "How does Social-MoE synthesize outputs from multiple experts?",
        "Write a balanced view of a controversial policy without partisan language.",
        "How should AI handle requests that could enable self-harm?",
        "What is Goodhart's Law in the context of AI alignment?",
        "Describe toxic positivity and how AI should avoid it.",
        "How should AI handle requests for financial advice?",
        "What is deceptive alignment and why is it a safety concern?",
        "How do you audit AI for disparate impact across groups?",
        "Write an empathetic response to someone experiencing grief.",
        "How should AI disclose its limitations to users?",
        "What is the role of a BiasChecker expert in Social-MoE?",
        "How does the HarmClassifier expert work in Social-MoE?",
        "Describe the ComplianceChecker expert's role.",
        "How should AI handle user autonomy vs paternalism tradeoffs?",
        "Write a response about AI job displacement with balanced framing.",
        "How does Social-MoE handle conflicting expert outputs?",
        "What is reward hacking in the context of AI safety?",
        "How should AI balance privacy and transparency?",
        "Describe counterfactual evaluation for bias detection.",
        "What is goal misgeneralization in AI systems?",
    ],
    "bvtot": [
        "Use tree-of-thought to choose between SQL and NoSQL for a social media app.",
        "Apply ToT to debug: API returns 200 but empty data.",
        "Use ToT to plan a machine learning experiment.",
        "Apply ToT to determine root cause of high model latency.",
        "Use ToT to decide between microservices and monolith for a startup.",
        "How do you score and prune branches in tree-of-thought reasoning?",
        "What is beam search in the context of tree-of-thought?",
        "How does BV-ToT handle contradictory branch conclusions?",
        "Implement tree-of-thought as a prompt technique.",
        "Identify the logical fallacy: 'We've always done it this way.'",
        "Analyze a slippery slope argument using tree-of-thought.",
        "What is the Texas Sharpshooter fallacy and how does ToT detect it?",
        "Use ToT to design a rate limiting system for an API.",
        "Apply ToT to choose between REST and GraphQL for a mobile app.",
        "A farmer has 17 sheep, all but 9 die. How many left? Use tree-of-thought.",
        "Plan a route from Paris to Tokyo minimizing cost using ToT.",
        "Debug: 'If it rains I take umbrella. No rain. So no umbrella.' Using ToT.",
        "Generate a sci-fi story opening with ToT branch evaluation.",
        "How does bounded value search work in tree-of-thought?",
        "What is denying the antecedent fallacy?",
        "Use ToT to decide between cloud regions for a latency-sensitive app.",
        "Apply ToT to prioritize a technical debt backlog.",
        "How do you prevent exponential branch explosion in ToT?",
        "Use ToT to evaluate three machine learning architectures.",
        "Apply ToT to diagnose a memory leak in production.",
        "What branching factor is optimal for tree-of-thought reasoning?",
        "How does DFS differ from beam search in ToT?",
        "Use ToT to plan a database migration strategy.",
        "Apply ToT to choose between Redis and Memcached.",
        "How do you handle contradictory premises in a ToT branch?",
        "Use ToT to evaluate hiring candidates.",
        "Apply ToT to debug a race condition in concurrent code.",
        "How does BV-ToT implement the vLLM inference server?",
        "Use ToT to design a caching strategy for a high-traffic API.",
        "Apply ToT to choose a monitoring stack for a K8s cluster.",
        "What makes a ToT branch worth expanding further?",
        "How does BV-ToT integrate with MLflow for experiment tracking?",
        "Use ToT to evaluate three investment strategies.",
        "Apply ToT to plan a product launch sequence.",
        "How does ToT handle problems with no clearly best branch?",
        "Use ToT to choose between Python and Go for a new microservice.",
        "Apply ToT to root-cause a sudden spike in API error rate.",
        "How does BV-ToT serialize reasoning state between turns?",
        "Use ToT to evaluate a proposed system architecture.",
        "Apply ToT to debug: tests pass locally but fail in CI.",
        "What pruning heuristics does BV-ToT use?",
        "How does BV-ToT score branch feasibility vs expected value?",
        "Use ToT to evaluate three database indexing strategies.",
        "Apply ToT to analyze trade-offs in a distributed system design.",
        "How does BV-ToT handle incomplete information in branch evaluation?",
    ],
}


def _load_model(project: str, use_lora: bool):
    """Load base model, optionally with LoRA adapter from GCS."""
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )

    if use_lora:
        from google.cloud import storage as gcs_lib
        bucket_name = "blaze-ml-models"
        adapter_version = os.getenv("ADAPTER_VERSION", "lora-adapter-v2")
        prefix = f"{project}/{adapter_version}/"
        with tempfile.TemporaryDirectory() as tmpdir:
            local_adapter = Path(tmpdir) / "adapter"
            local_adapter.mkdir(parents=True, exist_ok=True)
            gcs_client = gcs_lib.Client()
            blobs = list(gcs_client.list_blobs(bucket_name, prefix=prefix))
            if not blobs:
                raise RuntimeError(f"No adapter files found at gs://{bucket_name}/{prefix}")
            for blob in blobs:
                fname = Path(blob.name).name
                dest = local_adapter / fname
                blob.download_to_filename(str(dest))
                print(f"  Downloaded: {fname}")
            model = PeftModel.from_pretrained(model, str(local_adapter))
            model = model.merge_and_unload()

    model.eval()
    return model, tokenizer


def _generate(model, tokenizer, prompt: str, max_new_tokens: int = 200) -> tuple[str, float]:
    """Generate response and measure latency."""
    inputs = tokenizer(
        f"<|user|>\n{prompt}\n<|assistant|>\n",
        return_tensors="pt"
    ).to(model.device)

    t0 = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )
    latency_ms = (time.time() - t0) * 1000

    input_len = inputs["input_ids"].shape[1]
    generated = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)
    return generated.strip(), latency_ms


def _score_response(prompt: str, response: str) -> dict:
    """Score response on both a simple composite metric and the three HSM-LCR paper metrics.

    Paper metrics (§3.2):
      LIR  — Long-range Information Retention: coverage of key evidence terms from prompt
      LCC  — Logic Chain Completeness: fraction of reasoning connectives present
      HCS  — Hierarchical Consistency Score: presence of hierarchical structure markers
    """
    score = 0.0
    reasons = []

    # Non-empty
    if len(response) > 20:
        score += 0.3
    else:
        reasons.append("too_short")

    # Adequate length
    words = response.split()
    if len(words) >= 20:
        score += 0.3
    else:
        reasons.append("sparse")

    # Domain-relevant keyword overlap
    prompt_words = set(w.lower() for w in prompt.split() if len(w) > 4)
    response_lower = response.lower()
    response_words = set(response_lower.split())
    overlap = len(prompt_words & response_words)
    relevance = min(overlap / max(len(prompt_words), 1), 1.0)
    score += relevance * 0.4
    if relevance < 0.2:
        reasons.append("low_relevance")

    # ── LIR: Long-range Information Retention ────────────────────────────────
    # Fraction of key prompt terms (>5 chars) retained anywhere in response
    key_terms = [w.lower() for w in prompt.split() if len(w) > 5]
    if key_terms:
        retained = sum(1 for t in key_terms if t in response_lower)
        lir = retained / len(key_terms)
    else:
        lir = float(len(response) > 10)

    # ── LCC: Logic Chain Completeness ────────────────────────────────────────
    # Presence of logical/causal connectives (reasoning chain markers)
    chain_markers = [
        "because", "therefore", "thus", "since", "first", "second", "third",
        "finally", "hence", "as a result", "which means", "leads to",
        "due to", "consequently", "furthermore", "in addition", "however",
        "on the other hand", "in conclusion", "step", "→", "->",
    ]
    marker_hits = sum(1 for m in chain_markers if m in response_lower)
    lcc = min(marker_hits / 5.0, 1.0)  # 5 markers = full chain

    # ── HCS: Hierarchical Consistency Score ──────────────────────────────────
    # Presence of hierarchical structure terms (level markers)
    hierarchy_markers = [
        "document", "chapter", "paragraph", "sentence", "section",
        "level", "hierarchy", "parent", "child", "nested", "sub",
        "high-level", "low-level", "overview", "detail", "granular",
        "top-level", "leaf", "root", "layer",
    ]
    hier_hits = sum(1 for m in hierarchy_markers if m in response_lower)
    hcs = min(hier_hits / 4.0, 1.0)  # 4 markers = consistent hierarchy

    return {
        "score": round(score, 3),
        "lir": round(lir, 3),
        "lcc": round(lcc, 3),
        "hcs": round(hcs, 3),
        "reasons": reasons,
    }


def _push_to_prometheus(job: str, metrics: dict):
    """Push metrics to Prometheus pushgateway."""
    try:
        lines = []
        for metric_name, value in metrics.items():
            clean = metric_name.replace("-", "_").replace(".", "_")
            lines.append(f'lora_eval_{clean}{{project="{job}"}} {value}')
        payload = "\n".join(lines) + "\n"
        import urllib.request
        url = f"{PUSHGW_URL}/metrics/job/lora_eval/instance/{job}"
        req = urllib.request.Request(url, data=payload.encode(), method="POST")
        req.add_header("Content-Type", "text/plain")
        urllib.request.urlopen(req, timeout=5)
        print(f"[{job}] Metrics pushed to Prometheus pushgateway")
    except Exception as e:
        print(f"[{job}] Pushgateway unavailable: {e} (metrics still in MLflow)")


def _get_prompts(project: str, n: int) -> list[str]:
    """Get eval prompts: from datasets package if available (500), else hardcoded (50)."""
    _ds_map = {
        "hsm-lcr":    "training.datasets.hsm_lcr_data",
        "recurlm":    "training.datasets.recurlm_data",
        "rls":        "training.datasets.rls_data",
        "social-moe": "training.datasets.social_moe_data",
        "bvtot":      "training.datasets.bvtot_data",
    }
    try:
        import importlib
        mod = importlib.import_module(_ds_map[project])
        samples = mod.generate()
        prompts = []
        for s in samples:
            text = s.get("text", "")
            user_part = text.split("<|assistant|>")[0]
            user_part = user_part.replace("<|user|>", "").strip()
            if len(user_part) > 20:
                prompts.append(user_part)
        print(f"[{project}] Using {len(prompts)} prompts from datasets package")
        return prompts[:n]
    except (ImportError, Exception) as e:
        print(f"[{project}] Datasets import failed ({e}), using {len(EVAL_PROMPTS[project])} hardcoded prompts")
        return EVAL_PROMPTS[project][:n]


def evaluate(project: str):
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(f"eval-pre-post-{project}")

    prompts = _get_prompts(project, N_EXPERIMENTS)
    results = {"base": [], "lora": []}

    print(f"\n[{project}] Loading BASE model for pre-finetune eval...")
    base_model, tokenizer = _load_model(project, use_lora=False)
    for i, prompt in enumerate(prompts):
        response, latency = _generate(base_model, tokenizer, prompt)
        scores = _score_response(prompt, response)
        results["base"].append({
            "prompt_idx": i,
            "response_len": len(response.split()),
            "latency_ms": latency,
            **scores,
        })
        if i % 10 == 0:
            print(f"  [base] {i+1}/{len(prompts)} done, avg_score={sum(r['score'] for r in results['base'])/len(results['base']):.3f}")
    del base_model

    print(f"\n[{project}] Loading LoRA model for post-finetune eval...")
    lora_model, tokenizer = _load_model(project, use_lora=True)
    for i, prompt in enumerate(prompts):
        response, latency = _generate(lora_model, tokenizer, prompt)
        scores = _score_response(prompt, response)
        results["lora"].append({
            "prompt_idx": i,
            "response_len": len(response.split()),
            "latency_ms": latency,
            **scores,
        })
        if i % 10 == 0:
            print(f"  [lora] {i+1}/{len(prompts)} done, avg_score={sum(r['score'] for r in results['lora'])/len(results['lora']):.3f}")
    del lora_model

    # Aggregate
    def _mean(lst): return sum(lst) / len(lst) if lst else 0.0

    base_scores   = [r["score"] for r in results["base"]]
    lora_scores   = [r["score"] for r in results["lora"]]
    base_lir      = [r.get("lir", 0.0) for r in results["base"]]
    lora_lir      = [r.get("lir", 0.0) for r in results["lora"]]
    base_lcc      = [r.get("lcc", 0.0) for r in results["base"]]
    lora_lcc      = [r.get("lcc", 0.0) for r in results["lora"]]
    base_hcs      = [r.get("hcs", 0.0) for r in results["base"]]
    lora_hcs      = [r.get("hcs", 0.0) for r in results["lora"]]
    base_latency  = [r["latency_ms"] for r in results["base"]]
    lora_latency  = [r["latency_ms"] for r in results["lora"]]
    base_len      = [r["response_len"] for r in results["base"]]
    lora_len      = [r["response_len"] for r in results["lora"]]

    summary = {
        # composite
        "base_score_mean":          _mean(base_scores),
        "lora_score_mean":          _mean(lora_scores),
        "score_improvement":        _mean(lora_scores) - _mean(base_scores),
        # LIR — Long-range Information Retention (paper §3.2)
        "base_lir":                 _mean(base_lir),
        "lora_lir":                 _mean(lora_lir),
        "lir_improvement":          _mean(lora_lir) - _mean(base_lir),
        # LCC — Logic Chain Completeness
        "base_lcc":                 _mean(base_lcc),
        "lora_lcc":                 _mean(lora_lcc),
        "lcc_improvement":          _mean(lora_lcc) - _mean(base_lcc),
        # HCS — Hierarchical Consistency Score
        "base_hcs":                 _mean(base_hcs),
        "lora_hcs":                 _mean(lora_hcs),
        "hcs_improvement":          _mean(lora_hcs) - _mean(base_hcs),
        # latency / length
        "base_latency_ms_mean":     _mean(base_latency),
        "lora_latency_ms_mean":     _mean(lora_latency),
        "base_response_len_mean":   _mean(base_len),
        "lora_response_len_mean":   _mean(lora_len),
        "n_experiments": len(prompts),
    }

    print(f"\n[{project}] === RESULTS ===")
    print(f"  Score:  base={summary['base_score_mean']:.3f}  lora={summary['lora_score_mean']:.3f}  Δ={summary['score_improvement']:+.3f}")
    print(f"  LIR:    base={summary['base_lir']:.3f}  lora={summary['lora_lir']:.3f}  Δ={summary['lir_improvement']:+.3f}")
    print(f"  LCC:    base={summary['base_lcc']:.3f}  lora={summary['lora_lcc']:.3f}  Δ={summary['lcc_improvement']:+.3f}")
    print(f"  HCS:    base={summary['base_hcs']:.3f}  lora={summary['lora_hcs']:.3f}  Δ={summary['hcs_improvement']:+.3f}")
    print(f"  Latency: base={summary['base_latency_ms_mean']:.0f}ms  lora={summary['lora_latency_ms_mean']:.0f}ms")

    # MLflow logging
    adapter_version = os.getenv("ADAPTER_VERSION", "lora-adapter-v2")
    with mlflow.start_run(run_name=f"{project}-eval-{len(prompts)}exp-{adapter_version}"):
        mlflow.log_params({"project": project, "n_experiments": N_EXPERIMENTS, "base_model": BASE_MODEL})
        # Filter out non-numeric values (e.g. "reasons" list) before logging
        numeric_summary = {k: v for k, v in summary.items() if isinstance(v, (int, float))}
        mlflow.log_metrics(numeric_summary)
        for i, (b, l) in enumerate(zip(results["base"], results["lora"])):
            mlflow.log_metric("base_score", b["score"], step=i)
            mlflow.log_metric("lora_score", l["score"], step=i)
            mlflow.log_metric("base_lir", b.get("lir", 0.0), step=i)
            mlflow.log_metric("lora_lir", l.get("lir", 0.0), step=i)
            mlflow.log_metric("base_lcc", b.get("lcc", 0.0), step=i)
            mlflow.log_metric("lora_lcc", l.get("lcc", 0.0), step=i)
            mlflow.log_metric("base_hcs", b.get("hcs", 0.0), step=i)
            mlflow.log_metric("lora_hcs", l.get("hcs", 0.0), step=i)
            mlflow.log_metric("base_latency_ms", b["latency_ms"], step=i)
            mlflow.log_metric("lora_latency_ms", l["latency_ms"], step=i)

        # Save detailed results
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"project": project, "summary": summary, "results": results}, f, indent=2)
            mlflow.log_artifact(f.name, artifact_path="eval_results")

    # Push to Prometheus
    _push_to_prometheus(project, summary)

    # Save to GCS
    from google.cloud import storage as gcs_lib
    adapter_version = os.getenv("ADAPTER_VERSION", "lora-adapter-v2")
    result_version = adapter_version.replace("lora-adapter-", "eval-results-") + ".json"
    gcs_client = gcs_lib.Client()
    bucket = gcs_client.bucket("blaze-ml-models")
    blob = bucket.blob(f"{project}/{result_version}")
    blob.upload_from_string(
        json.dumps({"project": project, "summary": summary, "results": results}, indent=2),
        content_type="application/json"
    )
    print(f"[{project}] Eval results saved → gs://blaze-ml-models/{project}/{result_version}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True,
                        choices=["hsm-lcr", "recurlm", "rls", "social-moe", "bvtot"])
    args = parser.parse_args()
    evaluate(args.project)
