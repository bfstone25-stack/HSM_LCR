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
LANGFUSE_HOST = os.environ.get("LANGFUSE_HOST", "http://langfuse.infra.svc.cluster.local:3000")
LANGFUSE_PUBLIC_KEY = os.environ.get("LANGFUSE_PUBLIC_KEY", "pk-lf-placeholder")
LANGFUSE_SECRET_KEY = os.environ.get("LANGFUSE_SECRET_KEY", "sk-lf-placeholder")
OTEL_ENDPOINT = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "http://jaeger.infra.svc.cluster.local:4318")
print(f"[eval] project={PROJECT} n={N} adapter={ADAPTER_VERSION}", flush=True)

# ── OTEL setup ────────────────────────────────────────────────────────────────
try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    provider = TracerProvider(resource=Resource({"service.name": f"eval-{PROJECT}"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{OTEL_ENDPOINT}/v1/traces")))
    trace.set_tracer_provider(provider)
    tracer = trace.get_tracer("eval")
    print("[eval] OTEL tracer initialized", flush=True)
except Exception as e:
    tracer = None
    print(f"[eval] OTEL unavailable: {e}", flush=True)

# ── Langfuse setup ────────────────────────────────────────────────────────────
try:
    from langfuse import Langfuse
    lf = Langfuse(public_key=LANGFUSE_PUBLIC_KEY, secret_key=LANGFUSE_SECRET_KEY, host=LANGFUSE_HOST)
    print("[eval] Langfuse initialized", flush=True)
except Exception as e:
    lf = None
    print(f"[eval] Langfuse unavailable: {e}", flush=True)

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
# patch adapter_config.json: remove fields unsupported by peft==0.9.0
import json as _json
_cfg_path = os.path.join(ADAPTER_LOCAL, "adapter_config.json")
if os.path.exists(_cfg_path):
    with open(_cfg_path) as _f: _cfg = _json.load(_f)
    for _k in ["layer_replication", "loftq_config", "use_dora", "eva_config"]:
        _cfg.pop(_k, None)
    with open(_cfg_path, "w") as _f: _json.dump(_cfg, _f)
lora_model = PeftModel.from_pretrained(base_model, ADAPTER_LOCAL)
lora_model.eval()

def perplexity(model, tok, text):
    ids = tok(text, return_tensors="pt", max_length=256, truncation=True).input_ids.to(model.device)
    with torch.no_grad():
        loss = model(ids, labels=ids).loss
    return math.exp(loss.item())

def make_prompt(proj, idx):
    templates = [
        f"Explain the core concept of {proj} system in one sentence.",
        f"What is the main challenge in building {proj}?",
        f"Describe the architecture of {proj} briefly.",
        f"How does {proj} handle scalability?",
        f"What metrics matter most for {proj}?",
    ]
    return templates[idx % len(templates)]

results = []
print(f"[eval] Running {N} inference samples...", flush=True)

# Langfuse v4 API: use start_observation context manager per sample
print(f"[eval] Langfuse ready (v4 API)", flush=True) if lf else None

for i in range(N):
    prompt = make_prompt(PROJECT, i)
    t0 = time.time()

    # OTEL span per sample
    span_ctx = tracer.start_as_current_span(f"eval-sample-{i}") if tracer else None
    if span_ctx: span_ctx.__enter__()

    # Langfuse v4: start_observation as context manager
    lf_obs = None
    if lf:
        try:
            lf_obs = lf.start_observation(
                name=f"eval-{PROJECT}-sample-{i}",
                as_type="generation",
                input=prompt,
                metadata={"project": PROJECT, "adapter": ADAPTER_VERSION, "sample": i}
            )
        except Exception as e:
            if i == 0: print(f"[eval] Langfuse obs failed: {e}", flush=True)

    bp = perplexity(base_model, tokenizer, prompt)
    lp = perplexity(lora_model, tokenizer, prompt)
    lat = (time.time() - t0) * 1000
    delta = lp - bp

    if lf_obs:
        try:
            lf.update_current_generation(
                output=f"base_ppl={bp:.2f} lora_ppl={lp:.2f} delta={delta:.4f}",
                usage_details={"total": 256},
                metadata={"base_ppl": bp, "lora_ppl": lp, "delta": delta, "latency_ms": lat}
            )
            lf_obs.end()
        except: pass

    if span_ctx:
        try:
            trace.get_current_span().set_attributes({"base_ppl": bp, "lora_ppl": lp, "delta": delta, "latency_ms": lat})
            span_ctx.__exit__(None, None, None)
        except: pass

    results.append({"idx": i, "prompt": prompt, "base_ppl": bp, "lora_ppl": lp, "delta": delta, "latency_ms": lat})
    if (i+1) % 10 == 0:
        print(f"[eval] {i+1}/{N} done", flush=True)

if lf:
    try: lf.flush()
    except: pass
if tracer:
    try: provider.force_flush()
    except: pass

mean_base = sum(r["base_ppl"] for r in results) / len(results)
mean_lora = sum(r["lora_ppl"] for r in results) / len(results)
mean_delta = sum(r["delta"] for r in results) / len(results)
print(f"[eval] COMPLETE project={PROJECT} mean_delta={mean_delta:.4f}", flush=True)

out = f"/tmp/eval-results-{PROJECT}.json"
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
    with mlflow.start_run(run_name=f"{ADAPTER_VERSION}-{N}eval-traced"):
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
        f"eval_delta{{project=\"{PROJECT}\",adapter=\"{ADAPTER_VERSION}\"}} {mean_delta:.6f}\n"
        f"eval_base_ppl{{project=\"{PROJECT}\"}} {mean_base:.6f}\n"
        f"eval_lora_ppl{{project=\"{PROJECT}\",adapter=\"{ADAPTER_VERSION}\"}} {mean_lora:.6f}\n"
        f"eval_n_samples{{project=\"{PROJECT}\"}} {N}\n"
    )
    req = urllib.request.Request(
        f"{PUSHGATEWAY}/metrics/job/lora-eval/instance/{PROJECT}",
        data=metrics.encode(), method="POST", headers={"Content-Type": "text/plain"})
    urllib.request.urlopen(req, timeout=10)
    print("[eval] Prometheus pushed", flush=True)
except Exception as e:
    print(f"[eval] Prometheus error: {e}", flush=True)
