#!/usr/bin/env python3
import argparse, json, os, sys, time, math, subprocess
parser = argparse.ArgumentParser()
parser.add_argument("--project", required=True)
args = parser.parse_args()
PROJECT = args.project
N = int(os.environ.get("N_EXPERIMENTS", "50"))
ADAPTER_VERSION = os.environ.get("ADAPTER_VERSION", "lora-adapter-v3")
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow.infra.svc.cluster.local:5000")
PUSHGATEWAY = os.environ.get("PROMETHEUS_PUSHGATEWAY", "http://pushgateway.infra.svc.cluster.local:9091")
GCS_BUCKET = "gs://blaze-ml-models"
print(f"[eval] project={PROJECT} n={N} adapter={ADAPTER_VERSION}", flush=True)

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER_GCS = f"{GCS_BUCKET}/{PROJECT}/{ADAPTER_VERSION}"
ADAPTER_LOCAL = f"/tmp/adapter-{PROJECT}"

print(f"[eval] Loading base model...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16, device_map="auto")

print(f"[eval] Downloading adapter from {ADAPTER_GCS}...", flush=True)
os.makedirs(ADAPTER_LOCAL, exist_ok=True)
r = subprocess.run(["gsutil", "-m", "cp", "-r", f"{ADAPTER_GCS}/*", ADAPTER_LOCAL], capture_output=True, text=True)
if r.returncode != 0:
    print(f"[eval] gsutil error: {r.stderr}", flush=True); sys.exit(1)

print(f"[eval] Loading LoRA adapter...", flush=True)
lora_model = PeftModel.from_pretrained(base_model, ADAPTER_LOCAL)
lora_model.eval()

FILL = {
    "drug": ["Imatinib","Olaparib","Pembrolizumab","Everolimus","Vemurafenib"],
    "target": ["BCR-ABL","PARP1","PD-1","mTOR","BRAF"],
    "gene": ["KRAS","BRCA1","TP53","EGFR","BRAF"],
    "disease": ["CML","breast cancer","melanoma","NSCLC","CRC"],
    "pathway": ["PI3K/AKT","RAS/RAF/MEK","Wnt","Notch","JAK/STAT"],
}
TEMPLATES = {
    "hsm-lcr": ["Explain how {drug} inhibits {target} in {disease}.", "Mechanism of {drug} against {disease}?", "Pharmacokinetics of {drug} in {disease}?"],
    "recurlm":  ["Summarize clinical trial about {disease} and {drug}.", "Extract outcomes for {drug} in {disease}.", "Key endpoints for {drug} trial?"],
    "rls":      ["Drugs targeting {gene} mutation.", "Synthetic lethal pairs for {gene}.", "Pathways affected by {drug} in {disease}?"],
    "social-moe": ["Route query about {drug} and {gene}.", "Expert for {disease} biomarker question?", "Best model for {pathway} pathway query?"],
    "bvtot":    ["Chain of thought for {drug} in {disease}.", "Reasoning steps for {gene} mutation therapy.", "Verify {drug} dosing for {disease}."],
}

def make_prompt(proj, idx):
    tmpls = TEMPLATES.get(proj, TEMPLATES["hsm-lcr"])
    t = tmpls[idx % len(tmpls)]
    for k, vals in FILL.items():
        t = t.replace("{" + k + "}", vals[idx % len(vals)])
    return t

def perplexity(model, tok, text, maxlen=128):
    inp = tok(text, return_tensors="pt", max_length=maxlen, truncation=True).to(model.device)
    with torch.no_grad():
        loss = model(**inp, labels=inp["input_ids"]).loss.item()
    return math.exp(min(loss, 10))

results = []
base_ppls, lora_ppls = [], []
for i in range(N):
    prompt = make_prompt(PROJECT, i)
    t0 = time.time()
    bp = perplexity(base_model, tokenizer, prompt)
    lp = perplexity(lora_model, tokenizer, prompt)
    delta = lp - bp
    lat = (time.time() - t0) * 1000
    base_ppls.append(bp); lora_ppls.append(lp)
    results.append({"idx": i, "prompt": prompt, "base_ppl": bp, "lora_ppl": lp, "delta": delta, "latency_ms": lat})
    if (i+1) % 10 == 0:
        md = sum(x["delta"] for x in results) / len(results)
        print(f"[eval] {i+1}/{N} done mean_delta={md:.3f}", flush=True)

mean_base = sum(base_ppls)/len(base_ppls)
mean_lora = sum(lora_ppls)/len(lora_ppls)
mean_delta = mean_lora - mean_base
print(f"[eval] DONE base_ppl={mean_base:.3f} lora_ppl={mean_lora:.3f} delta={mean_delta:.3f}", flush=True)

out = f"/tmp/{PROJECT}-eval-v4.json"
with open(out, "w") as f:
    json.dump({"project": PROJECT, "adapter": ADAPTER_VERSION, "n": N,
               "mean_base_ppl": mean_base, "mean_lora_ppl": mean_lora,
               "mean_delta": mean_delta, "samples": results}, f)
subprocess.run(["gsutil", "cp", out, f"{GCS_BUCKET}/{PROJECT}/eval-results-v4.json"])
print(f"[eval] Saved to GCS", flush=True)

os.environ["GIT_PYTHON_REFRESH"] = "quiet"
try:
    import mlflow
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(PROJECT)
    with mlflow.start_run(run_name=f"{ADAPTER_VERSION}-{N}eval"):
        mlflow.log_param("adapter", ADAPTER_VERSION)
        mlflow.log_param("n_samples", N)
        mlflow.log_metric("mean_base_ppl", mean_base)
        mlflow.log_metric("mean_lora_ppl", mean_lora)
        mlflow.log_metric("mean_delta", mean_delta)
        for i, r in enumerate(results):
            mlflow.log_metric("delta", r["delta"], step=i)
            mlflow.log_metric("latency_ms", r["latency_ms"], step=i)
        mlflow.log_artifact(out)
    print("[eval] MLflow logged", flush=True)
except Exception as e:
    print(f"[eval] MLflow error: {e}", flush=True)

try:
    import urllib.request
    metrics = (
        "# HELP eval_delta Mean perplexity delta\n# TYPE eval_delta gauge\n"
        f"eval_delta{{project=\"{PROJECT}\",adapter=\"{ADAPTER_VERSION}\"}} {mean_delta:.6f}\n"
        "# HELP eval_base_ppl Mean base perplexity\n# TYPE eval_base_ppl gauge\n"
        f"eval_base_ppl{{project=\"{PROJECT}\"}} {mean_base:.6f}\n"
        "# HELP eval_lora_ppl Mean LoRA perplexity\n# TYPE eval_lora_ppl gauge\n"
        f"eval_lora_ppl{{project=\"{PROJECT}\",adapter=\"{ADAPTER_VERSION}\"}} {mean_lora:.6f}\n"
        "# HELP eval_n_samples Eval sample count\n# TYPE eval_n_samples gauge\n"
        f"eval_n_samples{{project=\"{PROJECT}\"}} {N}\n"
    )
    req = urllib.request.Request(
        f"{PUSHGATEWAY}/metrics/job/lora-eval/instance/{PROJECT}",
        data=metrics.encode(), method="POST", headers={"Content-Type": "text/plain"})
    urllib.request.urlopen(req, timeout=10)
    print("[eval] Prometheus pushed", flush=True)
except Exception as e:
    print(f"[eval] Prometheus error: {e}", flush=True)

print(f"[eval] COMPLETE project={PROJECT} mean_delta={mean_delta:.4f}", flush=True)
