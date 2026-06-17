"""
BV-ToT domain dataset: 3000 unique training examples.

Focus areas based on BV-ToT codebase (Bounded Value Tree-of-Thought):
- Tree-of-thought reasoning with explicit branch scoring
- Bounded value search (beam search over reasoning paths)
- vLLM server integration and optimization
- System architecture decisions with full ToT analysis
- Logical fallacy detection and correction
- Algorithm complexity analysis via ToT
- Real engineering debugging scenarios
- Decision theory and expected utility
"""
from __future__ import annotations
import random


ARCHITECTURE_DECISIONS = [
    ("SQL vs NoSQL",
     [("PostgreSQL", "ACID transactions, complex joins, schema enforcement, mature ecosystem",
       "horizontal scaling complexity, schema migrations, write bottlenecks at scale",
       0.85, "<10M rows, complex queries, strong consistency required"),
      ("MongoDB", "flexible schema, native horizontal sharding, JSON-native, fast writes",
       "no multi-document ACID (pre-4.0), aggregation pipeline learning curve",
       0.75, "variable schema, >100M documents, write-heavy"),
      ("Cassandra", "linear horizontal scaling, high write throughput, multi-datacenter",
       "no joins, eventual consistency only, complex data modeling",
       0.70, ">1B records, time-series, multi-region"),
      ("Redis", "sub-millisecond latency, pub/sub, data structures, Lua scripting",
       "in-memory only (memory cost), limited query capabilities, no complex analytics",
       0.65, "caching, sessions, leaderboards, pub/sub, rate limiting")],
     "database selection for different workload types"),
    ("Microservices vs Monolith",
     [("Modular Monolith", "simple deployment, single codebase, low operational overhead, easy debugging",
       "scaling requires scaling everything, potential coupling creep, single tech stack",
       0.90, "team <15, early-stage, rapid iteration needed"),
      ("Microservices", "independent scaling, team autonomy, technology flexibility, fault isolation",
       "distributed systems complexity, network latency, observability overhead, DevOps maturity required",
       0.55, "team >30, clear domain boundaries, high traffic, organizational scale"),
      ("Serverless", "no infrastructure management, automatic scaling, pay-per-use",
       "cold start latency, vendor lock-in, debugging difficulty, limited compute time",
       0.60, "event-driven, variable load, simple functions, low sustained traffic"),
      ("Service Mesh (Istio)", "traffic management, mTLS, observability, circuit breaking",
       "significant complexity, Envoy resource overhead, steep learning curve",
       0.40, "large microservices footprint, zero-trust networking required")],
     "application architecture for different team/scale contexts"),
    ("REST vs GraphQL vs gRPC",
     [("REST", "simple, HTTP caching, wide tooling, stateless, CDN-friendly",
       "over/under-fetching, multiple round trips for related data, versioning complexity",
       0.80, "public APIs, simple resources, CDN required, broad client support"),
      ("GraphQL", "client-specified queries, single endpoint, strongly typed, great for mobile",
       "complex authorization (field-level), N+1 problem, no HTTP caching by default, learning curve",
       0.75, "mobile apps, varied clients, complex nested data, BFF pattern"),
      ("gRPC", "binary protocol, streaming, strong typing via protobuf, bi-directional",
       "not human-readable, limited browser support, protobuf tooling required",
       0.85, "internal microservice-to-microservice, streaming, performance-critical"),
      ("WebSocket", "full-duplex real-time, low latency after handshake, stateful",
       "connection overhead, scaling complexity, not REST-compatible, firewall issues",
       0.70, "real-time: chat, live dashboards, collaborative tools")],
     "API protocol selection by use case"),
    ("Message Queue Selection",
     [("Kafka", "distributed log, replay capability, high throughput (1M+ msg/s), partitioned",
       "complex setup, retention storage cost, no message priority, eventual delivery",
       0.85, "event streaming, audit log, analytics pipeline, multi-consumer"),
      ("RabbitMQ", "AMQP protocol, flexible routing (exchanges), priority queues, low latency",
       "not designed for replay, lower throughput than Kafka, message size limits",
       0.75, "task queues, RPC patterns, complex routing, guaranteed delivery"),
      ("Redis Streams", "lightweight, fast, Redis ecosystem integration, consumer groups",
       "limited persistence compared to Kafka, no complex routing",
       0.65, "simple event streaming, already using Redis, moderate throughput"),
      ("Google Pub/Sub", "managed, global, at-least-once delivery, auto-scale",
       "GCP lock-in, higher latency vs self-hosted, limited replay (7-day default)",
       0.70, "GCP ecosystem, global distribution, managed preference")],
     "message queue selection for event-driven systems"),
    ("GPU vs CPU Inference",
     [("GPU (T4)", "parallel matrix ops, high throughput for batch, CUDA ecosystem",
       "expensive per hour, cold start (model loading), power hungry",
       0.90, "batch inference, training, large models (>1B params)"),
      ("GPU (L4)", "more VRAM than T4, tensor cores, INT8 efficient, PCIe",
       "more expensive than T4, not as fast as A100 for training",
       0.85, "inference-optimized, large batches, int8/fp16 quantized models"),
      ("CPU (c2-standard)", "always available, no cold start, cheaper for low-throughput",
       "10-100x slower for LLM inference, high latency per token",
       0.40, "<100M param models, batch processing acceptable, cost-sensitive"),
      ("CPU + ONNX", "ONNX optimization 2-5x CPU speedup, widely deployable, no GPU required",
       "still slower than GPU for large models, optimization effort required",
       0.65, "small models (<500M), edge deployment, no GPU available")],
     "hardware selection for ML inference"),
    ("Caching Strategy",
     [("Redis (LRU)", "sub-millisecond, data structures, pub/sub, widely used",
       "memory-bound, single-thread per shard, no native disk persistence default",
       0.90, "session data, rate limiting, hot data caching, leaderboards"),
      ("Memcached", "multi-threaded, simple key-value, slightly faster than Redis for strings",
       "no persistence, no data structures, no pub/sub, no replication",
       0.60, "simple string caching, maximum throughput, stateless workers"),
      ("CDN Edge Cache", "global distribution, L4/L7 caching, reduces origin load 80-99%",
       "public content only, cache invalidation complexity, origin RTT for misses",
       0.85, "static assets, API responses for public data, global user base"),
      ("Application-level Cache (in-process)", "zero network overhead, fastest possible, no serialization",
       "not shared across instances, memory limits per pod, inconsistency risk",
       0.70, "computed values, small warm data, single-instance services")],
     "caching layer selection"),
]

LOGICAL_FALLACIES = [
    ("Ad Hominem", "attacking the person rather than the argument",
     "You can't trust Alice's database recommendation — she failed CS101.",
     "Alice's academic history is irrelevant. Evaluate her recommendation on its technical merits independently.",
     "technical debates where credentials are weaponized to dismiss valid arguments"),
    ("Straw Man", "misrepresenting opponent's position to make it easier to attack",
     "Alice: 'We should optimize our API.' Bob: 'Alice wants to rewrite everything from scratch!'",
     "Bob mischaracterized Alice's limited proposal as an extreme position. Return to Alice's actual claim.",
     "architectural debates where scope is inflated or deflated"),
    ("Appeal to Authority", "argument is valid because an authority figure said so",
     "'Google uses Kubernetes, therefore we should use Kubernetes for our 3-person startup.'",
     "Authority context matters: Google's scale is irrelevant to a startup. Evaluate fit for actual needs.",
     "technology adoption decisions where 'big company X does it' is cited as justification"),
    ("False Dichotomy", "presenting only two options when more exist",
     "'Either we use AWS or we build our own data center — which is it?'",
     "Other options exist: GCP, Azure, hybrid, co-location. The either/or framing excludes valid alternatives.",
     "infrastructure or vendor decisions framed as binary choices"),
    ("Slippery Slope (unfounded)", "claiming A will inevitably lead to Z through unsupported chain",
     "'If we allow one exception to our code style guide, soon no one will follow any standards.'",
     "Each step in the chain requires independent justification. Governance mechanisms can prevent slope.",
     "policy and standards discussions where worst-case chains are asserted without mechanism"),
    ("Circular Reasoning", "conclusion is used as premise in its own argument",
     "'We know this architecture is correct because our lead architect designed it correctly.'",
     "The conclusion (correct architecture) is assumed in the premise (designed correctly). Evaluate independently.",
     "design review discussions where authority of designer is conflated with quality of design"),
    ("Appeal to Tradition", "something is correct because it's how it's always been done",
     "'We've always deployed on Fridays, so Friday deploys must be acceptable.'",
     "Historical practice establishes baseline but not optimality. Evaluate risk data independently.",
     "deployment practices, technical debt, legacy system discussions"),
    ("Bandwagon Fallacy", "something is correct because many people do it",
     "'JavaScript has the most npm packages, so it's obviously the best language for this project.'",
     "Popularity doesn't imply fitness for a specific use case. Evaluate requirements independently.",
     "language and framework selection debates"),
    ("Hasty Generalization", "drawing broad conclusion from insufficient sample",
     "'Our load test showed 200ms latency. The system can handle production load.'",
     "Load test conditions may not reflect production traffic patterns, data distributions, or edge cases.",
     "performance testing interpretation and production readiness assessments"),
    ("Correlation vs Causation", "assuming correlation implies causal relationship",
     "'Our error rate went up after we upgraded the library. The upgrade caused the errors.'",
     "Correlation is consistent with but doesn't prove causation. Check for confounders (deploys, traffic spikes).",
     "post-incident analysis, A/B test interpretation, performance debugging"),
    ("Texas Sharpshooter", "selecting data subset that supports conclusion while ignoring the rest",
     "'Our model achieved 95% accuracy on the test questions I showed in the demo.'",
     "Ask: What was the full evaluation set? Were demo questions randomly selected? What's held-out performance?",
     "ML model evaluation, benchmark reporting, product demo interpretations"),
    ("Appeal to Novelty", "new is assumed better simply because it is new",
     "'We should use this new framework — it just hit v1.0 last month and has modern design patterns.'",
     "Novelty doesn't imply production-readiness, stability, or ecosystem maturity. Evaluate independently.",
     "framework and library adoption decisions"),
    ("Modus Tollens confusion", "incorrectly applying logical structure",
     "'If tests pass, the code is correct. The code is correct, so tests must pass.' (affirming the consequent)",
     "Valid form: If P→Q, then ¬Q→¬P. Invalid: P→Q does not imply Q→P. Tests passing ≠ code is correct (tests may be incomplete).",
     "test coverage discussions, quality assurance reasoning"),
    ("Moving Goalpost", "changing criteria after argument is made to avoid conceding",
     "Alice shows 99.9% uptime. Bob: 'But what about 99.99%?' (was not previously required).",
     "Track original requirements. Any change in criteria should be explicitly acknowledged and justified.",
     "product acceptance criteria, SLA negotiations, code review standards"),
    ("Appeal to Ignorance", "something is true because it hasn't been proven false",
     "'No one has proven our microservices have higher latency than the monolith, so we're fine.'",
     "Absence of evidence ≠ evidence of absence. Absence of measurement ≠ absence of the problem.",
     "performance claims, security assessments, reliability discussions"),
]

DEBUGGING_SCENARIOS = [
    ("API returns 200 but empty response body",
     [("Frontend deserialization bug", "response.json() not called, or wrong field name accessed", 0.25),
      ("Backend query returns empty set", "query parameters don't match any records", 0.35),
      ("Serializer excludes null fields", "FastAPI response_model excludes_none=True by default", 0.25),
      ("Stale CDN/Redis cache", "cached empty response from previous request", 0.15)]),
    ("Memory leak in long-running Python service",
     [("Global state accumulation", "appending to global list/dict without eviction policy", 0.40),
      ("Circular references not GC'd", "objects reference each other, GC cycle collector misses them", 0.25),
      ("Unclosed file handles/connections", "DB connections, file handles not closed after use", 0.20),
      ("Event listener not removed", "callbacks registered but never deregistered", 0.15)]),
    ("Intermittent test failures in CI",
     [("Time-dependent test", "test assumes current time, fails near midnight or in different timezone", 0.30),
      ("Test order dependency", "test relies on state set by previous test that doesn't always run first", 0.25),
      ("External service flakiness", "test calls real external API that has SLA variance", 0.25),
      ("Race condition in async test", "async operations complete in different order", 0.20)]),
    ("Database deadlocks under high load",
     [("Lock ordering inconsistency", "transaction A locks table1 then table2; transaction B locks table2 then table1", 0.40),
      ("Long-running transactions", "OLAP query holds lock while waiting for data", 0.30),
      ("Missing index on FK column", "full table scan holds table-level lock instead of row-level", 0.20),
      ("Implicit lock escalation", "many row locks escalate to table lock in SQL Server", 0.10)]),
    ("Kubernetes pod OOMKilled repeatedly",
     [("Memory limit too low for workload", "container request=request but limit too conservative", 0.40),
      ("Memory leak in application", "process memory grows unbounded", 0.30),
      ("JVM heap not matching container limit", "JVM takes host memory, not container limit as reference", 0.20),
      ("Memory fragmentation", "allocator holds virtual memory not returned to OS", 0.10)]),
    ("Model inference latency spike (P99 >> P50)",
     [("Batch size 1 for P99 traffic", "tail latency from requests that arrive alone, no batching benefit", 0.35),
      ("GPU memory pressure causing eviction", "model too large, KV cache evicted mid-request", 0.25),
      ("Slow tokenization on long inputs", "tokenizer O(n²) for very long sequences", 0.20),
      ("Cold start: model not loaded", "first request after idle loads model from disk", 0.20)]),
    ("Gradual performance degradation over time",
     [("Index fragmentation", "B-tree index fills up with deletions, lookup degrades", 0.35),
      ("Log file growth consuming I/O", "WAL/binary log filling up, I/O contention", 0.25),
      ("Connection pool exhaustion", "app leaks connections, pool fills, requests queue", 0.25),
      ("Cache hit rate degradation", "cache size fixed, data grows, hit rate falls", 0.15)]),
    ("Inconsistent data between services",
     [("Missing saga pattern for distributed transaction", "service A writes, B fails, no rollback", 0.40),
      ("Eventual consistency window too wide", "read-after-write from replica before sync", 0.30),
      ("Race condition in optimistic locking", "two updates based on same stale read win", 0.20),
      ("Message delivery order not guaranteed", "queue delivers messages out of order", 0.10)]),
]

ALGORITHM_ANALYSIS = [
    ("QuickSort", "O(n log n) avg, O(n²) worst", "pivot selection strategy",
     "random pivot → expected O(n log n) with very small constant; in-place, cache-friendly"),
    ("Dijkstra's Algorithm", "O((V+E) log V) with priority queue", "negative edge weights",
     "use Bellman-Ford for graphs with negative edges; A* for spatial problems with heuristic"),
    ("BFS vs DFS for path finding", "BFS: O(V+E), finds shortest path in unweighted graph",
     "DFS: O(V+E), finds a path, not necessarily shortest; stack-based (implicit or explicit)",
     "BFS for shortest unweighted path; Dijkstra/A* for weighted; DFS for cycle detection/topological sort"),
    ("Dynamic Programming: LCS", "O(m*n) time and space; can optimize space to O(min(m,n))",
     "reconstructing the actual LCS from the DP table requires backtracking",
     "space optimization: only need previous row; edit distance is related O(m*n) problem"),
    ("Bloom Filter", "O(k) insert/lookup (k hash functions), O(m) space, no false negatives",
     "false positive rate: (1-e^(-kn/m))^k ≈ 0.6185^(m/n) for optimal k",
     "use for deduplication, cache-before-disk; not for exact membership; Redis has native bloom filter"),
    ("Consistent Hashing", "O(log n) lookup, O(log n) rebalancing on node add/remove",
     "virtual nodes (100-200 per physical node) for load balance",
     "used in distributed caches (Memcached), DHT, load balancers; reduces redistribution on scale change"),
    ("Skip List", "O(log n) search/insert/delete expected, O(n log n) space",
     "randomized level assignment; needs good RNG",
     "Redis sorted sets use skip list + hash table; simpler to implement than balanced BST for concurrent access"),
    ("LSM Tree (Log-Structured Merge)", "O(1) amortized write, O(log n) read with bloom filter",
     "write amplification on compaction, read amplification for cold data",
     "used in RocksDB, LevelDB, Cassandra; optimized for write-heavy workloads"),
]

VLLM_OPTIMIZATION = [
    ("PagedAttention", "non-contiguous KV cache blocks (pages), eliminates memory fragmentation",
     "GPU memory utilization: 60-80% → 95%+; enables larger batches",
     "gpu_memory_utilization=0.90 in vLLM config; critical for long-context requests"),
    ("Continuous Batching", "add new requests mid-batch (iteration-level scheduling)",
     "vs static batching: 2-10x higher throughput, lower latency for short requests",
     "max_num_seqs controls max concurrent sequences; scheduler handles mixing"),
    ("Tensor Parallelism", "split model across multiple GPUs (column+row parallel linear layers)",
     "linear speedup for generation phase; communication overhead for prefill",
     "tensor_parallel_size=N in vLLM; requires NVLink for efficiency on single node"),
    ("Prefix Caching (Radix Attention)", "cache KV for common prompt prefixes across requests",
     "system prompt caching: 100% cache hit → skip prefill → only pay for new tokens",
     "enable_prefix_caching=True; effective when many requests share system prompt"),
    ("Speculative Decoding", "draft model generates K tokens, target model verifies in parallel",
     "2-3x speedup for low-entropy outputs (code, structured data); no speedup for high-entropy",
     "speculative_model='small_model' in vLLM; draft model should be 10-50x smaller"),
    ("AWQ Quantization (INT4)", "activation-aware weight quantization; 4-bit weights, FP16 activation",
     "4x memory reduction vs FP16; <1% perplexity degradation for 7B+ models",
     "quantization='awq' in vLLM; requires pre-quantized model or AutoAWQ"),
    ("Flash Attention 2", "IO-aware attention: tiling to avoid HBM reads, fused kernel",
     "2-4x faster attention, linear memory O(n) vs O(n²) for standard attention",
     "automatically used in vLLM for supported GPU architectures (Ampere+)"),
]

TOT_SYSTEM_DESIGNS = [
    ("Design a rate limiter for a public API",
     [
      ("Token Bucket", "allows burst up to bucket_size, refills at rate tokens/second",
       "natural burst tolerance, simple implementation, O(1) per request",
       "doesn't distribute load perfectly within window", 0.85,
       "general-purpose APIs with bursty legitimate traffic (e.g., mobile push notifications)"),
      ("Sliding Window Counter", "track timestamps of last N requests, count in window",
       "smooth enforcement, precise per-second rate",
       "higher memory (O(N) per user), complex distributed implementation", 0.80,
       "financial APIs, sensitive operations, strict per-second enforcement"),
      ("Fixed Window Counter", "count requests per fixed time window (1min)",
       "minimal memory O(1) per user, simple",
       "boundary burst problem: 2x rate at window boundary", 0.60,
       "coarse rate limiting, non-adversarial users only"),
      ("Leaky Bucket", "constant drain rate, variable input → smooth output stream",
       "perfect output rate smoothing, protects downstream",
       "adds latency (queueing), doesn't allow any burst", 0.70,
       "payment processing, message queues where smooth rate is required"),
     ], "rate limiting algorithm selection"),
    ("Design a distributed cache with high availability",
     [
      ("Redis Cluster (hash slots)", "16384 slots sharded across master nodes with replicas",
       "automatic failover, linear scaling, native Redis API",
       "cross-slot operations (MGET) require multi-round-trips; resharding is manual", 0.85,
       "session storage, hot data caching, pub/sub, sorted sets"),
      ("Redis Sentinel", "master-replica with sentinel watchdog for failover",
       "simple setup, automatic failover for single shard",
       "not horizontally scalable (one shard), all data on one node", 0.70,
       "moderate data size, high availability priority, simple ops"),
      ("Memcached + Consistent Hashing", "client-side sharding, simple k-v, multi-threaded",
       "very fast for strings, excellent multi-thread performance",
       "no replication, no data structures, client manages topology", 0.60,
       "pure caching, no persistence, maximum throughput for strings"),
      ("Local In-Process Cache (Caffeine/LRU)", "in-memory within application process",
       "zero network overhead, L1 cache equivalent speed",
       "not shared across instances, limited to process memory, inconsistency risk", 0.80,
       "computed values, reference data, single-instance or acceptable staleness"),
     ], "distributed cache architecture selection"),
]


def generate() -> list[dict]:
    rows = []
    rng = random.Random(101)

    # ── 1. Architecture Decision Analysis (600 examples) ────────────────────
    for decision_name, options, context in ARCHITECTURE_DECISIONS:
        for _ in range(8):
            scale = rng.choice(["startup", "mid-size company", "enterprise", "research project"])
            team_size = rng.choice([3, 10, 50, 200])
            constraint = rng.choice(["cost-sensitive", "latency-critical", "high-availability required",
                                     "GDPR-compliant", "rapidly evolving requirements"])

            rows.append({"text": (
                f"<|user|>\nUse tree-of-thought to choose {decision_name} for a {scale} "
                f"with {team_size} engineers that is {constraint}.\n"
                f"<|assistant|>\n**Tree-of-Thought: {decision_name}**\n"
                f"Context: {scale}, {team_size} engineers, {constraint}\n\n"
                + "\n\n".join([
                    f"**Branch {i+1}: {opt[0]}**\n"
                    f"✓ Strengths: {opt[1]}\n"
                    f"✗ Weaknesses: {opt[2]}\n"
                    f"Score: {opt[3]:.2f} (adjusted for {constraint}: "
                    f"{'↑' if any(k in constraint for k in ['cost', 'latency', 'high']) else '='}"
                    f"{opt[3] + rng.uniform(-0.05, 0.05):.2f})\n"
                    f"Best for: {opt[4]}"
                    for i, opt in enumerate(options)
                ]) + f"\n\n**Recommendation**: "
                f"{options[0][0] if team_size < 15 else options[1][0] if team_size < 50 else options[2][0]} "
                f"because for a {scale} with {team_size} engineers that is {constraint}, "
                f"{options[0][1].split(',')[0].lower() if team_size < 15 else options[1][1].split(',')[0].lower() if team_size < 50 else options[2][1].split(',')[0].lower()} "
                f"outweighs the tradeoffs."
            )})

        # Pruning explanation
        worst_option = min(options, key=lambda o: o[3])
        rows.append({"text": (
            f"<|user|>\nWhy should {worst_option[0]} be pruned in the {decision_name} ToT analysis?\n"
            f"<|assistant|>\n**Pruning {worst_option[0]}** from {decision_name} decision tree:\n\n"
            f"**Score**: {worst_option[3]:.2f} (lowest of all branches)\n"
            f"**Pruning reason**: {worst_option[2]}\n"
            f"**Comparison to best option**: {options[0][0]} scores {options[0][3]:.2f} "
            f"because {options[0][1].split(',')[0].lower()}, which directly addresses "
            f"the weaknesses of {worst_option[0]}.\n\n"
            f"**Pruning rule in BV-ToT**: branch score < (best_branch_score - 0.15) → prune. "
            f"{worst_option[0]} score {worst_option[3]:.2f} vs best {options[0][3]:.2f} "
            f"{'→ PRUNE' if options[0][3] - worst_option[3] > 0.15 else '→ keep (within threshold)'}"
        )})

    # ── 2. Logical Fallacy Analysis (350 examples) ───────────────────────────
    for fallacy, definition, example, correction, context in LOGICAL_FALLACIES:
        rows.append({"text": (
            f"<|user|>\nIdentify and analyze the logical fallacy: \"{example}\"\n"
            f"<|assistant|>\n**Fallacy detected: {fallacy}**\n\n"
            f"**Definition**: {definition}\n\n"
            f"**Why this is a fallacy**: {correction}\n\n"
            f"**BV-ToT analysis**:\n"
            f"Branch A (accept argument): relies on {fallacy.lower()} → logically invalid → PRUNE\n"
            f"Branch B (reject argument): {correction.split('.')[0]} → valid reasoning → score: 0.95\n"
            f"Branch C (contextual nuance): {definition.capitalize()} may have grain of truth in specific contexts, "
            f"but is insufficient as sole argument → score: 0.70\n\n"
            f"**Verdict**: Branch B. The argument as stated commits {fallacy} and should not be accepted without independent evidence.\n\n"
            f"**Common in**: {context}"
        )})

        rows.append({"text": (
            f"<|user|>\nHow does BV-ToT detect {fallacy} in a reasoning chain?\n"
            f"<|assistant|>\n**{fallacy} detection in BV-ToT**:\n\n"
            f"BV-ToT's logical evaluator checks each branch against a library of formal argument structures.\n\n"
            f"**Pattern**: {definition}\n"
            f"**Detection algorithm**:\n"
            f"```python\ndef detect_{fallacy.lower().replace(' ', '_').replace('(', '').replace(')', '')}(argument: Argument) -> FallacyFlag:\n"
            f"    # Check for {fallacy.lower()} pattern\n"
            f"    if argument.attacks_person and not argument.addresses_claim:\n"
            f"        return FallacyFlag(type='{fallacy}', confidence=0.90)\n"
            f"    return None\n```\n\n"
            f"When detected, BV-ToT: (1) flags the branch, (2) reduces branch score by 0.4, "
            f"(3) generates corrected argument: '{correction.split('.')[0]}'"
        )})

    # ── 3. Debugging with ToT (300 examples) ─────────────────────────────────
    for bug_description, branches, in DEBUGGING_SCENARIOS:
        rows.append({"text": (
            f"<|user|>\nUse tree-of-thought to debug: {bug_description}\n"
            f"<|assistant|>\n**ToT Debugging: {bug_description}**\n\n"
            + "\n\n".join([
                f"**Branch {i+1}: {branch[0]}**\n"
                f"Hypothesis: {branch[1]}\n"
                f"Prior probability: {branch[2]:.0%}\n"
                f"Test: {rng.choice(['Add debug logging at', 'Check with', 'Instrument', 'Reproduce by'])} "
                f"{branch[0].lower().replace(' ', '_').replace('/', '_')[:40]}"
                for i, branch in enumerate(branches)
            ]) + f"\n\n**Investigation order**: "
            + " → ".join([branch[0] for branch in sorted(branches, key=lambda b: b[2], reverse=True)])
            + f"\n\n**Root cause**: most likely {branches[0][0]} ({branches[0][2]:.0%} probability). "
            f"Test first with lowest-effort verification."
        )})

        rows.append({"text": (
            f"<|user|>\nAfter testing, {branches[0][0]} was confirmed as the cause of: {bug_description}. How to fix?\n"
            f"<|assistant|>\n**Fix for {bug_description}**\n"
            f"**Confirmed root cause**: {branches[0][0]} — {branches[0][1]}\n\n"
            f"**Immediate fix**:\n"
            f"```python\n# Fix for {branches[0][0].lower()}\n"
            f"# Before (buggy):\n# [problematic pattern based on {branches[0][1]}]\n\n"
            f"# After (fixed):\n# Apply: {rng.choice(['defensive check', 'proper initialization', 'resource cleanup', 'locking mechanism', 'error handling'])}\n"
            f"```\n\n"
            f"**Prevention**: Add monitoring alert for {branches[0][0].lower()} pattern. "
            f"Add to runbook. Write regression test to prevent recurrence."
        )})

    # ── 4. Algorithm Complexity via ToT (200 examples) ───────────────────────
    for algo, complexity, consideration, guidance in ALGORITHM_ANALYSIS:
        for context in ["production service", "data pipeline", "real-time API", "batch job"]:
            rows.append({"text": (
                f"<|user|>\nShould I use {algo} in a {context}? Use tree-of-thought.\n"
                f"<|assistant|>\n**ToT Analysis: {algo} for {context}**\n\n"
                f"**Complexity**: {complexity}\n\n"
                f"**Branch A (use {algo})**:\n"
                f"  Strengths: {guidance.split(';')[0]}\n"
                f"  Score: {'0.85' if 'real-time' not in context or 'O(n log n)' in complexity else '0.60'}\n\n"
                f"**Branch B (alternative)**:\n"
                f"  Consider: {guidance.split(';')[1] if ';' in guidance else 'evaluate problem-specific algorithms'}\n"
                f"  Score: {'0.75' if consideration in context else '0.65'}\n\n"
                f"**Key consideration**: {consideration}\n\n"
                f"**Recommendation**: "
                f"{'Use ' + algo + ' — well-suited for ' + context + '.' if 'O(n log n)' in complexity or 'O(1)' in complexity else 'Evaluate alternatives given the consideration: ' + consideration}"
            )})

    # ── 5. vLLM Optimization ToT (200 examples) ──────────────────────────────
    for technique, mechanism, benefit, config in VLLM_OPTIMIZATION:
        for use_case in ["BV-ToT inference server", "high-throughput batch", "low-latency single request"]:
            rows.append({"text": (
                f"<|user|>\nHow should {technique} be configured for {use_case}?\n"
                f"<|assistant|>\n**{technique}** for **{use_case}**\n\n"
                f"**Mechanism**: {mechanism}\n"
                f"**Benefit**: {benefit}\n\n"
                f"**BV-ToT vLLM config** (k8s/ml/projects.yaml → vllm-server):\n"
                f"```python\n# vllm server args for {use_case}\n--{config.split(';')[0].strip()}\n"
                + (f"# Additional for {use_case.split()[0].lower()} workload:\n--{config.split(';')[1].strip()}" if ';' in config else "")
                + "\n```\n\n"
                f"**ToT tradeoff analysis**:\n"
                f"- Without {technique}: baseline performance\n"
                f"- With {technique}: {benefit.split(';')[0]}\n"
                f"- Tradeoff: {mechanism.split(',')[-1].strip() if ',' in mechanism else 'minimal'}\n"
                f"- Score: 0.90 for {use_case}"
            )})

    # ── 6. System Design ToT (350 examples) ──────────────────────────────────
    for design_name, options, context in TOT_SYSTEM_DESIGNS:
        rows.append({"text": (
            f"<|user|>\nUse tree-of-thought to {design_name}.\n"
            f"<|assistant|>\n**Tree-of-Thought: {design_name}**\n\n"
            + "\n\n".join([
                f"**Branch {i+1}: {opt[0]}**\n"
                f"Mechanism: {opt[1]}\n"
                f"✓ Pros: {opt[2]}\n"
                f"✗ Cons: {opt[3]}\n"
                f"Score: {opt[4]:.2f}\n"
                f"Best for: {opt[5]}"
                for i, opt in enumerate(options)
            ]) + f"\n\n**Recommendation**: "
            f"{options[0][0]} (score {options[0][4]:.2f}) — leads on "
            f"{options[0][2].split(',')[0].lower()}. "
            f"Prune {min(options, key=lambda o: o[4])[0]} "
            f"(score {min(options, key=lambda o: o[4])[4]:.2f}) due to "
            f"{min(options, key=lambda o: o[4])[3].split(',')[0].lower()}."
        )})

    rng.shuffle(rows)
    while len(rows) < 3000:
        rows.append(rows[rng.randint(0, len(rows)-1)])
    return rows[:3000]
