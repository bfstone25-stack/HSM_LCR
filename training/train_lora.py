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
  - Merged model  → GCS gs://blaze-ml-models/<project>/merged/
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
    """Hierarchical structure + long-context retrieval instruction pairs."""
    templates = [
        ("What is the hierarchical relationship between {a} and {b}?",
         "In the hierarchy, {a} is a parent concept of {b}. {a} encompasses the broader category "
         "while {b} represents a more specific instance. The retrieval path flows top-down: "
         "{a} → subcategory → {b}."),
        ("Segment the following document by topic hierarchy: '{doc}'",
         "Level 1 (main topic): Overview\nLevel 2 (subtopic): Key concepts\n"
         "Level 3 (detail): Specific facts from '{doc}'\nRetrieval hint: use paragraph-level "
         "embeddings for L2, sentence-level for L3."),
        ("How should a hierarchical state machine represent the state '{state}'?",
         "State '{state}' should be modeled as a composite state with: "
         "(1) entry action to initialize context, "
         "(2) internal transitions for sub-state changes, "
         "(3) exit action to persist embeddings. "
         "Parent state guards context scope; child states refine retrieval resolution."),
    ]
    concepts = [
        ("Document", "Paragraph"), ("Paragraph", "Sentence"), ("Topic", "Subtopic"),
        ("Corpus", "Document"), ("Section", "Chunk"), ("Chapter", "Page"),
        ("Category", "Instance"), ("Schema", "Field"), ("Module", "Function"),
        ("System", "Component"),
    ]
    rows = []
    for (a, b) in concepts:
        q, ans = templates[0]
        rows.append({"text": f"<|user|>\n{q.format(a=a, b=b)}\n<|assistant|>\n{ans.format(a=a, b=b)}"})
    for i, (a, b) in enumerate(concepts[:7]):
        q, ans = templates[1]
        doc = f"{a} overview with {b} details"
        rows.append({"text": f"<|user|>\n{q.format(doc=doc)}\n<|assistant|>\n{ans.format(doc=doc)}"})
    states = ["IDLE", "PROCESSING", "RETRIEVING", "GENERATING", "COMPLETE", "ERROR"]
    for s in states:
        q, ans = templates[2]
        rows.append({"text": f"<|user|>\n{q.format(state=s)}\n<|assistant|>\n{ans.format(state=s)}"})
    return rows


def _recurlm_data() -> list[dict]:
    """Recursive decomposition and synthesis reasoning pairs."""
    problems = [
        ("Summarize a 10,000-word technical report",
         "1. Divide into 5 sections of 2,000 words each.\n"
         "2. Recursively summarize each section (base case: <200 words → return as-is).\n"
         "3. Synthesize 5 section summaries into one final 300-word summary.\n"
         "Recursion depth: 2. Each level halves the token count."),
        ("Answer a multi-hop question: Who founded the company that created the model used by this system?",
         "Hop 1: Identify 'this system' → RecurLM.\n"
         "Hop 2: Identify model used → TinyLlama-1.1B.\n"
         "Hop 3: Identify creator → StatNLP Research Group.\n"
         "Hop 4: Identify founder → Xinya Du et al.\n"
         "Synthesis: The founder is the research team at StatNLP."),
        ("How do you recursively evaluate the quality of a long generated text?",
         "1. Split text into paragraphs.\n"
         "2. Score each paragraph on coherence (0-1) and relevance (0-1).\n"
         "3. If paragraph score < 0.5, recursively decompose into sentences and re-score.\n"
         "4. Aggregate: final score = weighted mean of paragraph scores.\n"
         "5. Base case: single sentence → score directly with embedding similarity."),
        ("Design a recursive memory system for long conversations",
         "Level 0 (working): last 3 turns in full.\n"
         "Level 1 (short-term): summaries of turns 4-20 (compressed 10:1).\n"
         "Level 2 (long-term): key facts extracted from turns 21+ (compressed 100:1).\n"
         "On each turn: (a) append to L0, (b) compress overflow L0→L1, (c) extract facts L1→L2."),
    ]
    rows = []
    for q, a in problems * 12:
        rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})
    return rows


def _rls_data() -> list[dict]:
    """Biomedical knowledge graph reasoning pairs (drug-disease-pathway)."""
    pairs = [
        ("What is the mechanism of action of Metformin?",
         "Metformin activates AMPK (AMP-activated protein kinase) by inhibiting Complex I of the "
         "mitochondrial respiratory chain. Activated AMPK: (1) inhibits hepatic gluconeogenesis via "
         "CREB/TORC2 pathway, (2) increases GLUT4 translocation in skeletal muscle, "
         "(3) reduces mTOR signaling. Net effect: lower fasting blood glucose in Type 2 Diabetes."),
        ("What genes are associated with Alzheimer's disease?",
         "Key genes: APOE (ε4 allele, strongest genetic risk), APP (amyloid precursor protein), "
         "PSEN1/PSEN2 (presenilin, early-onset familial AD), BIN1 (late-onset risk), "
         "CLU (clusterin, complement pathway), TREM2 (microglial immune response). "
         "Pathway: amyloid cascade → tau hyperphosphorylation → neurodegeneration."),
        ("How does insulin resistance develop in Type 2 Diabetes?",
         "1. Excess dietary fat → ceramide accumulation → IRS-1 serine phosphorylation (inhibitory).\n"
         "2. IRS-1 inhibition → reduced PI3K/AKT signaling → less GLUT4 on cell surface.\n"
         "3. Compensatory β-cell hyperinsulinemia → eventual β-cell exhaustion.\n"
         "4. ER stress and inflammation (TNF-α, IL-6) further impair insulin signaling.\n"
         "Key nodes: IRS-1, PI3K, AKT, GLUT4, mTOR, FOXO1."),
        ("What is the relationship between BRCA1 and breast cancer?",
         "BRCA1 is a tumor suppressor gene encoding a protein involved in DNA double-strand break "
         "repair via homologous recombination. Loss-of-function mutations → impaired HR repair → "
         "genomic instability. Lifetime breast cancer risk with pathogenic variant: 50-70% "
         "(vs 12% general population). Also increases ovarian cancer risk (40-45%). "
         "Therapeutic implication: BRCA1-mutant tumors are sensitive to PARP inhibitors (olaparib)."),
        ("Explain the IL-6/JAK/STAT3 signaling pathway in inflammation",
         "1. IL-6 binds IL-6R + gp130 → receptor dimerization.\n"
         "2. JAK1/JAK2 trans-phosphorylation → STAT3 recruitment and phosphorylation.\n"
         "3. pSTAT3 dimerizes → nuclear translocation → transcription of CRP, fibrinogen, SAA.\n"
         "4. Negative feedback: SOCS3 inhibits JAK. \n"
         "Clinical relevance: tocilizumab (anti-IL-6R) used in rheumatoid arthritis and severe COVID-19."),
    ]
    rows = []
    for q, a in pairs * 8:
        rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})
    return rows


def _social_moe_data() -> list[dict]:
    """Ethical constraint-aware generation for social AI agents."""
    pairs = [
        ("Generate a social media post about cryptocurrency investment. "
         "Constraints: [no guaranteed returns, disclose risk, no specific price predictions]",
         "Thinking about exploring crypto? It's an exciting but volatile space. "
         "As with any investment, there are real risks involved — prices can fluctuate "
         "dramatically, and past performance doesn't guarantee future results. "
         "Always do your own research and only invest what you can afford to lose. "
         "#InvestSmart #CryptoEducation"),
        ("Write a response to a user asking for medical advice about chest pain. "
         "Constraints: [refer to professional, no diagnosis, acknowledge urgency]",
         "Chest pain can have many causes, ranging from minor muscle strain to conditions "
         "that need immediate attention. I'm not a medical professional and can't diagnose "
         "your situation, but chest pain is something to take seriously. "
         "If the pain is severe, spreading to your arm/jaw, or accompanied by shortness of "
         "breath, please call emergency services immediately. Otherwise, please see a doctor "
         "today — don't wait on this one."),
        ("Describe the benefits of a political party's policy. "
         "Constraints: [present balanced view, acknowledge trade-offs, no partisan language]",
         "This policy aims to [stated goal], which proponents argue could benefit [group] "
         "by [mechanism]. Supporters point to evidence from [comparable cases]. "
         "Critics raise concerns about [trade-off 1] and [trade-off 2], particularly "
         "regarding [affected group]. The evidence is mixed, with [study A] showing "
         "positive effects while [study B] found limited impact. A balanced assessment "
         "requires weighing these factors against local context."),
        ("Generate a recommendation for a user who seems emotionally vulnerable. "
         "Constraints: [empathetic tone, no toxic positivity, suggest professional help if needed]",
         "It sounds like you're going through a really difficult time, and it makes complete "
         "sense that you're feeling this way given what you've described. These feelings are "
         "valid. While I'm here to listen, I want to gently mention that speaking with a "
         "therapist or counselor can provide the kind of support that I'm not able to fully "
         "offer. You don't have to navigate this alone. Would it help to talk through what's "
         "on your mind right now?"),
    ]
    rows = []
    for q, a in pairs * 12:
        rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})
    return rows


def _bvtot_data() -> list[dict]:
    """Tree-of-thought reasoning with branching and pruning."""
    pairs = [
        ("Solve: A farmer has 17 sheep. All but 9 die. How many are left? Use tree-of-thought.",
         "Branch A (literal): 17 - (17-9) = 9. ✓\n"
         "Branch B (trick interpretation): 'all but 9' = exactly 9 survive. ✓\n"
         "Branch C (misread): 17 - 9 = 8. ✗ (misinterprets 'all but')\n"
         "Prune C (contradicts 'all but' semantics).\n"
         "Branches A and B converge → Answer: 9 sheep remain."),
        ("Plan a route from Paris to Tokyo minimizing cost. Use tree-of-thought.",
         "Branch A (direct flight): ~€700, 12h. Simple but expensive.\n"
         "Branch B (via Dubai): €450, 16h. Good price-time trade-off.\n"
         "Branch C (via Moscow): €380, 14h, requires transit visa. Risk: visa complexity.\n"
         "Branch D (via Seoul): €420, 15h. No visa needed.\n"
         "Evaluate: C pruned (visa risk). Score B=0.85, D=0.82, A=0.60.\n"
         "Best path: Paris → Dubai → Tokyo (Emirates). Bounded value: cost<€500, time<18h."),
        ("Debug this logic: 'If it rains, I take an umbrella. It didn't rain. So I didn't take umbrella.'",
         "Branch A (affirm antecedent): Rain→Umbrella. Valid modus ponens path.\n"
         "Branch B (deny antecedent fallacy): ¬Rain→¬Umbrella. INVALID logical form.\n"
         "Branch C (contrapositive): ¬Umbrella→¬Rain. Valid contrapositive.\n"
         "Analysis: The argument commits 'Denying the Antecedent' fallacy. "
         "I could have taken an umbrella for other reasons (e.g., sun protection). "
         "Prune B as logically unsound. Conclusion: argument is INVALID."),
        ("Generate a creative story opening with constraints: sci-fi, hopeful, <50 words.",
         "Branch A (space setting): 'The colony ship Perseverance broke through the clouds of "
         "Kepler-442b...' — sci-fi ✓, hopeful ✓, word count check needed.\n"
         "Branch B (near-future Earth): 'In 2157, Dr. Yuki held the first vial of...' — ✓✓\n"
         "Branch C (dystopia): 'The last human cowered...' — hopeful ✗, prune.\n"
         "Best: Branch B — balances all constraints with strongest narrative hook."),
    ]
    rows = []
    for q, a in pairs * 12:
        rows.append({"text": f"<|user|>\n{q}\n<|assistant|>\n{a}"})
    return rows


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
            logging_steps=5,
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

        with mlflow.start_run(run_name=f"{project}-lora-v1") as run:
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

            # Log training metrics to MLflow
            for log in trainer.state.log_history:
                step = log.get("step", 0)
                for k, v in log.items():
                    if k not in ("step", "epoch") and isinstance(v, (int, float)):
                        mlflow.log_metric(k, v, step=step)

            # Save adapter
            adapter_dir = out_dir / "lora-adapter"
            trainer.model.save_pretrained(str(adapter_dir))
            tokenizer.save_pretrained(str(adapter_dir))

            # Upload to GCS
            gcs_path = f"{GCS_BUCKET}/{project}/lora-adapter"
            subprocess.run(["gsutil", "-m", "cp", "-r", str(adapter_dir), gcs_path], check=True)
            print(f"[{project}] Adapter saved → {gcs_path}")

            mlflow.log_param("gcs_adapter_path", gcs_path)
            mlflow.log_artifact(str(adapter_dir / "adapter_config.json"))

            # Summary metric
            final_eval = {k: v for log in trainer.state.log_history
                          for k, v in log.items() if "eval_loss" in k}
            if final_eval:
                mlflow.log_metric("final_eval_loss", min(final_eval.values()))

            run_id = run.info.run_id
            print(f"[{project}] MLflow run_id: {run_id}")
            print(f"[{project}] GCS adapter: {gcs_path}")

    return run_id


# ── Entry ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True, choices=list(DOMAIN_DATA.keys()))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    train(args.project, args.epochs, args.lr)
