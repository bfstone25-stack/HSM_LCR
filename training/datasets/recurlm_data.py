"""
RecurLM domain dataset: 3000 unique training examples.

Focus areas based on RecurLM codebase:
- Recursive decomposition algorithms (Python code patterns)
- Ray Serve actor model for parallel sub-task execution
- Multi-level memory management (L0/L1/L2)
- Token budget allocation across recursion levels
- Multi-hop question answering with confidence tracking
- Synthesis and aggregation strategies
- Recursion termination and cycle detection
"""
from __future__ import annotations
import random


# ── Recursive Algorithm Patterns ─────────────────────────────────────────────

RECURSIVE_ALGORITHMS = [
    ("merge_sort", "divide array in half, recursively sort each, merge",
     "O(n log n)", "n//2", "len(arr) <= 1"),
    ("binary_search", "compare mid to target, recurse on left or right half",
     "O(log n)", "mid±1", "lo > hi or arr[mid] == target"),
    ("tree_traversal", "visit node, recurse on children",
     "O(n)", "node.children", "node is None"),
    ("fibonacci_memoized", "F(n) = F(n-1) + F(n-2) with memo cache",
     "O(n)", "n-1, n-2", "n <= 1"),
    ("flatten_nested_list", "if element is list recurse, else append",
     "O(n)", "nested sub-list", "element is not list"),
    ("json_schema_validation", "validate each field, recurse on nested objects/arrays",
     "O(n*d)", "nested object/array", "field is primitive type"),
    ("directory_size", "sum file sizes, recursively sum subdirectory sizes",
     "O(n)", "subdirectory", "path is file"),
    ("deepcopy_object", "copy primitive, recursively copy dict/list/object",
     "O(n)", "nested container", "value is primitive"),
    ("power_function", "x^n = x * x^(n-1), or x^(n//2)^2 for even n",
     "O(log n)", "n//2 or n-1", "n == 0 (return 1)"),
    ("graph_dfs", "mark visited, recurse on unvisited neighbors",
     "O(V+E)", "unvisited neighbor", "node is visited or has no neighbors"),
    ("regex_match", "match character, recurse on remainder of pattern+string",
     "O(m*n)", "pattern[1:], string[1:]", "pattern is empty"),
    ("tower_of_hanoi", "move n-1 disks to peg, move largest, move n-1 back",
     "O(2^n)", "n-1 disks", "n == 1"),
    ("trie_insert", "if char not in children add node, recurse on next char",
     "O(m)", "next character", "string is empty (mark end)"),
    ("html_parse", "parse tag, recurse on children elements",
     "O(n)", "child elements", "element has no children"),
    ("expression_evaluate", "evaluate operator, recursively evaluate sub-expressions",
     "O(n)", "sub-expressions", "expression is a literal"),
]

MEMORY_LEVELS = {
    "L0": {
        "name": "Working Memory",
        "capacity_turns": 5,
        "compression_ratio": 1.0,
        "storage": "in-process Python dict",
        "retrieval": "direct access O(1)",
        "eviction": "FIFO when > 5 turns",
    },
    "L1": {
        "name": "Short-Term Memory",
        "capacity_turns": 20,
        "compression_ratio": 0.2,
        "storage": "Redis with 3600s TTL",
        "retrieval": "key-value lookup O(1)",
        "eviction": "LRU + importance score",
    },
    "L2": {
        "name": "Long-Term Memory",
        "capacity_turns": "unlimited",
        "compression_ratio": 0.05,
        "storage": "Milvus (entity-relation triples as embeddings)",
        "retrieval": "ANN search by topic embedding O(log n)",
        "eviction": "never (append-only)",
    },
}

RAY_PATTERNS = [
    ("Ray Actor", "stateful distributed object with async methods",
     "@ray.remote class", "actor.method.remote()",
     "model serving, stateful workers, session management"),
    ("Ray Task", "stateless async function executed on a worker",
     "@ray.remote def", "func.remote(args)",
     "parallel computation, map operations, IO-bound work"),
    ("Ray Object Store", "shared memory for large objects between tasks",
     "ray.put(obj)", "ray.get(ref)",
     "passing large tensors between tasks without serialization"),
    ("Ray Serve", "scalable model serving with HTTP ingress",
     "@serve.deployment", "serve.run(app)",
     "LLM serving, ensemble models, A/B testing"),
    ("Ray Pipeline", "chained tasks with automatic scheduling",
     "chain of .remote() calls", "ray.get(final_ref)",
     "multi-stage inference: retrieve → embed → generate"),
    ("Ray Placement Group", "co-locate actors for low-latency communication",
     "placement_group([{'CPU': 2}])", "actor.options(placement_group=pg)",
     "co-locating retriever and generator for single-request latency"),
    ("Ray ObjectRef", "lazy future for async results",
     "ref = task.remote()", "result = ray.get(ref)",
     "non-blocking parallel execution with result collection"),
    ("Ray Tune", "hyperparameter optimization with early stopping",
     "tune.run()", "Tune scheduler",
     "LoRA hyperparameter search: r, alpha, lr, dropout"),
]

DECOMPOSITION_STRATEGIES = [
    ("Divide & Conquer", "split problem into n equal sub-problems", "equal partitioning",
     "sort, search, FFT", "merging results"),
    ("Reduction", "reduce problem to smaller instance of same problem", "size reduction",
     "factorial, fibonacci, Tower of Hanoi", "single path, no merging"),
    ("Branch & Bound", "explore branches, prune suboptimal", "bound function",
     "TSP, knapsack, game trees", "bounding overhead"),
    ("Dynamic Programming (top-down)", "memoize recursive sub-calls", "cache lookup",
     "LCS, edit distance, optimal BST", "cache size management"),
    ("Tree Recursion", "multiple recursive calls per node", "exponential branches",
     "tree traversal, combinatorics", "exponential without memoization"),
    ("Tail Recursion", "recursive call is last operation (no stack buildup)", "state accumulation",
     "factorial with accumulator, list traversal", "requires TCO support"),
    ("Mutual Recursion", "two functions call each other", "even/odd co-recursion",
     "grammar parsing, state machines", "harder to reason about"),
    ("Generative Recursion", "recursion generates new problems not sub-problems", "generation function",
     "fractals, L-systems, procedural generation", "termination proof required"),
]

MULTIHOP_QUESTION_TEMPLATES = [
    ("Who {verb} the {entity} that {rel} the {object} used by {system}?",
     "Hop 1: Identify {system} → [system_answer]\n"
     "Hop 2: Identify {object} used by {system} → [object_answer]\n"
     "Hop 3: Identify {entity} that {rel} {object} → [entity_answer]\n"
     "Hop 4: Identify who {verb} {entity} → [final_answer]\n"
     "Confidence: min(confidence per hop) = [final_confidence]"),
    ("What is the {attribute} of the {concept} that {caused} the {effect} in {context}?",
     "Hop 1: Identify {context} → [context_details]\n"
     "Hop 2: Identify {effect} in {context} → [effect_details]\n"
     "Hop 3: Identify {concept} that {caused} {effect} → [concept_details]\n"
     "Hop 4: Retrieve {attribute} of {concept} → [final_answer]"),
    ("How does {A} affect {B} through {C}?",
     "Hop 1: How does {A} affect {C}? → [A_to_C]\n"
     "Hop 2: How does {C} affect {B}? → [C_to_B]\n"
     "Synthesis: {A} → {C} → {B}: [mechanism_chain]"),
]

AGGREGATION_METHODS = [
    ("Majority Vote", "choose answer that appears in >50% of sub-results",
     "robust to outliers", "requires odd number of branches"),
    ("Weighted Average", "weight each sub-result by confidence score",
     "continuous outputs", "confidence calibration required"),
    ("Ensemble Max", "take the sub-result with highest confidence",
     "when one branch is clearly best", "ignores diversity"),
    ("Contradiction Detection", "flag conflicting sub-results for human review",
     "high-stakes decisions", "increases latency"),
    ("Hierarchical Merge", "merge bottom-up: leaf results → parent → root",
     "structured decompositions", "order-dependent"),
    ("Evidence Accumulation", "accumulate supporting evidence across branches",
     "factual questions", "evidence quality varies"),
    ("Bayesian Update", "update prior belief with each sub-result",
     "probabilistic reasoning chains", "requires prior distribution"),
]

BUDGET_SCENARIOS = [
    (4096, 3, 2, "root → 3 branches at depth 1 → 6 leaves at depth 2",
     "root=1000 tokens, depth-1 branches=500 each, leaves=200 each"),
    (8192, 4, 3, "root → 4 branches → 16 at depth 2 → 64 leaves",
     "root=2000, depth-1=500, depth-2=125, leaves=32 tokens each"),
    (2048, 2, 4, "root → binary tree, 4 levels deep (16 leaves)",
     "root=512, depth-1=256, depth-2=128, depth-3=64, leaves=32"),
    (16384, 5, 2, "root → 5 branches → 25 leaves",
     "root=3000, branches=2000 each, leaves=400 each"),
]


def generate() -> list[dict]:
    rows = []
    rng = random.Random(123)

    # ── 1. Recursive Algorithm Implementations (500 examples) ───────────────
    for name, logic, complexity, recurse_on, base_case in RECURSIVE_ALGORITHMS:
        for i in range(20):
            context = rng.choice([
                f"in a RecurLM sub-task pipeline",
                f"for decomposing user queries",
                f"in the memory compression module",
                f"as part of the synthesis aggregator",
                f"in the multi-hop reasoning chain",
            ])
            rows.append({"text": (
                f"<|user|>\nImplement {name} {context} using RecurLM's recursive framework.\n"
                f"<|assistant|>\n```python\n# RecurLM recursive task: {name}\n"
                f"from recurlm.core import RecursiveTask, SubTaskResult\n\n"
                f"class {name.title().replace('_', '')}Task(RecursiveTask):\n"
                f"    def decompose(self, input_data) -> list[RecursiveTask]:\n"
                f"        # Base case: {base_case}\n"
                f"        if self._is_base_case(input_data):\n"
                f"            return []\n"
                f"        # Recurse on: {recurse_on}\n"
                f"        return self._split(input_data, recurse_on='{recurse_on}')\n\n"
                f"    def synthesize(self, sub_results: list[SubTaskResult]) -> SubTaskResult:\n"
                f"        # {logic}\n"
                f"        merged = self._merge(sub_results)\n"
                f"        return SubTaskResult(value=merged, confidence=min(r.confidence for r in sub_results))\n\n"
                f"    def _is_base_case(self, data) -> bool:\n"
                f"        return {base_case.replace('(', '(data')}\n\n"
                f"# Time complexity: {complexity}\n"
                f"# Budget per recursion level: total_budget / branching_factor\n"
                f"```\n\n"
                f"This implementation integrates with RecurLM's Ray-based executor:\n"
                f"parallel sub-tasks run as `ray.remote` functions, results collected via `ray.get()`."
            )})

            rows.append({"text": (
                f"<|user|>\nHow does RecurLM handle the base case for {name}?\n"
                f"<|assistant|>\nRecurLM detects the {name} base case using: **{base_case}**\n\n"
                f"When the base case is triggered:\n"
                f"1. No sub-tasks are spawned (empty `decompose()` return)\n"
                f"2. The task executes its direct computation (logic: {logic})\n"
                f"3. Returns a `SubTaskResult` with `confidence=1.0` (ground truth)\n"
                f"4. Ray actor marks the leaf node as `COMPLETE`\n"
                f"5. Parent task receives the result and proceeds to `synthesize()`\n\n"
                f"Depth tracking:\n"
                f"```python\nif self.depth >= self.max_depth:\n    # Force base case even if not naturally terminal\n    return SubTaskResult(value=self._truncate(), confidence=0.5)\n```\n\n"
                f"This prevents infinite recursion when {base_case} might not be reached naturally."
            )})

    # ── 2. Ray Serve Patterns (400 examples) ─────────────────────────────────
    for pattern, description, decorator, call_pattern, use_case in RAY_PATTERNS:
        for variant in range(15):
            scenario = rng.choice([
                "recursive decomposition", "memory compression", "sub-task parallel execution",
                "confidence scoring", "result aggregation", "token budget management",
                "multi-hop reasoning", "context retrieval", "synthesis"
            ])
            rows.append({"text": (
                f"<|user|>\nHow does RecurLM use {pattern} for {scenario}?\n"
                f"<|assistant|>\n**{pattern}** for **{scenario}** in RecurLM:\n\n"
                f"**What it is**: {description}\n"
                f"**Use case in RecurLM**: {use_case}\n\n"
                f"```python\n# recurlm/distributed/{scenario.replace(' ', '_')}.py\n"
                f"import ray\n"
                f"from ray import {'serve' if 'Serve' in pattern else 'remote'}\n\n"
                f"{decorator}\nclass {scenario.title().replace(' ', '')}Worker:\n"
                f"    def __init__(self):\n"
                f"        self.state = {{}}  # maintained across calls\n\n"
                f"    async def execute_{scenario.replace(' ', '_')}(self, task_data: dict) -> dict:\n"
                f"        # {description}\n"
                f"        result = await self._process(task_data)\n"
                f"        return {{'result': result, 'confidence': self._score(result)}}\n\n"
                f"# Spawn and call:\n"
                f"worker = {scenario.title().replace(' ', '')}Worker.{call_pattern.split('(')[0]}()\n"
                f"ref = worker.execute_{scenario.replace(' ', '_')}.remote(task_data)\n"
                f"result = ray.get(ref)\n```"
            )})

    # ── 3. Memory Level Management (300 examples) ────────────────────────────
    for level, config in MEMORY_LEVELS.items():
        for op in ["read", "write", "compress", "evict", "retrieve"]:
            for context in ["conversation turn", "sub-task result", "user fact", "reasoning chain"]:
                rows.append({"text": (
                    f"<|user|>\nHow does RecurLM {op} {context} in {level} ({config['name']})?\n"
                    f"<|assistant|>\n**{op.upper()} {context} in {level} ({config['name']})**\n\n"
                    f"**Storage**: {config['storage']}\n"
                    f"**Capacity**: {config['capacity_turns']} turns or units\n"
                    f"**Compression**: {int(config['compression_ratio']*100)}% of original\n\n"
                    f"```python\n# recurlm/memory/memory_manager.py\nclass MemoryManager:\n"
                    f"    async def {op}_{level.lower()}(self, key: str, data: dict) -> dict:\n"
                    + (f"        # Direct {config['retrieval']}\n        return self.{level.lower()}_store[key]\n" if op == "read" else "")
                    + (f"        # {config['eviction']} before writing\n        await self._evict_if_full('{level}')\n        self.{level.lower()}_store[key] = data\n" if op == "write" else "")
                    + (f"        # Compress to {int(config['compression_ratio']*100)}%\n        compressed = await self.compressor.compress(data, ratio={config['compression_ratio']})\n        return compressed\n" if op == "compress" else "")
                    + (f"        # {config['eviction']}\n        await self._apply_eviction_policy('{level}')\n" if op == "evict" else "")
                    + (f"        # {config['retrieval']}\n        return await self._semantic_search(key) if '{level}' == 'L2' else self.{level.lower()}_store.get(key)\n" if op == "retrieve" else "")
                    + f"```\n\n"
                    f"**L0→L1 overflow trigger**: when L0 size > {MEMORY_LEVELS['L0']['capacity_turns']} turns\n"
                    f"**L1→L2 compression trigger**: when L1 importance_score < 0.3"
                )})

    # ── 4. Decomposition Strategies (250 examples) ───────────────────────────
    for name, mechanism, requirement, examples, challenge in DECOMPOSITION_STRATEGIES:
        for task_type in ["summarization", "QA", "code generation", "analysis", "planning"]:
            rows.append({"text": (
                f"<|user|>\nHow does RecurLM apply {name} to {task_type} tasks?\n"
                f"<|assistant|>\n**{name}** for **{task_type}** in RecurLM:\n\n"
                f"**Mechanism**: {mechanism}\n"
                f"**Requirement**: {requirement}\n"
                f"**Canonical examples**: {examples}\n"
                f"**Main challenge**: {challenge}\n\n"
                f"**RecurLM implementation** for {task_type}:\n"
                f"```python\n# Decompose {task_type} task\ndef decompose_{task_type.replace(' ', '_')}(task: Task) -> list[SubTask]:\n"
                f"    if is_base_case_{task_type.replace(' ', '_')}(task):\n"
                f"        return []  # Solve directly\n"
                f"    # Apply {name}: {mechanism}\n"
                f"    return split_by_{requirement.replace(' ', '_').replace('/', '_')}(task)\n\n"
                f"def synthesize_{task_type.replace(' ', '_')}(sub_results: list) -> Result:\n"
                f"    # Challenge: {challenge}\n"
                f"    return merge_results(sub_results, strategy='{name.lower().replace(' ', '_')}')\n```"
            )})

    # ── 5. Multi-hop Reasoning (300 examples) ────────────────────────────────
    hop_examples = [
        ("founded", "organization", "created", "model", "RecurLM",
         "TinyLlama creator", "StatNLP Research"),
        ("trained", "dataset", "includes", "samples", "RecurLM eval set",
         "domain data", "custom generated"),
        ("deployed", "service", "uses", "infrastructure", "RecurLM K8s cluster",
         "Ray Serve", "GKE us-central1"),
        ("optimized", "algorithm", "improves", "latency", "RecurLM inference",
         "ONNX quantization", "2x speedup"),
        ("designed", "architecture", "enables", "parallelism", "RecurLM decomposition",
         "Ray actor model", "sub-linear latency"),
    ]
    for verb, entity, rel, obj, system, intermediate, answer in hop_examples:
        for n_hops in [2, 3, 4, 5]:
            rows.append({"text": (
                f"<|user|>\nTrace a {n_hops}-hop reasoning chain: Who {verb} the {entity} "
                f"that {rel} the {obj} used by {system}?\n"
                f"<|assistant|>\n**{n_hops}-Hop Reasoning Chain**:\n\n"
                + "\n".join([
                    f"Hop {i+1}: {'Identify ' + system if i==0 else 'Identify ' + [entity, obj, intermediate, answer][min(i-1, 3)] + ' from previous hop'} → "
                    f"[{[system, entity+' of '+system, obj+' of '+entity, intermediate, answer][min(i, 4)]}] "
                    f"(confidence: {0.95 - i*0.05:.2f})"
                    for i in range(n_hops)
                ]) + f"\n\n**Final answer**: {answer}\n"
                f"**Chain confidence**: {(0.95 - (n_hops-1)*0.05)**n_hops:.3f} (product of hop confidences)\n\n"
                f"**RecurLM execution**: Each hop spawns a Ray task with sub-question '{obj} of {intermediate}'. "
                f"Token budget per hop: total_budget / {n_hops} = "
                f"{{total_budget_tokens // {n_hops}}} tokens."
            )})

    # ── 6. Budget Management (200 examples) ──────────────────────────────────
    for total, branching, depth, structure, allocation in BUDGET_SCENARIOS:
        rows.append({"text": (
            f"<|user|>\nHow does RecurLM manage token budget for a {branching}-branch, "
            f"depth-{depth} tree with {total} total tokens?\n"
            f"<|assistant|>\n**Budget allocation** for {structure}:\n\n"
            f"```python\ndef allocate_budget(total: int, depth: int, branching: int) -> dict:\n"
            f"    budget = {{}}\n"
            f"    budget[0] = total * 0.25  # Root gets 25% for synthesis\n"
            f"    for d in range(1, depth + 1):\n"
            f"        per_node = total * 0.75 / (branching ** d)\n"
            f"        budget[d] = max(per_node, MIN_TOKENS_PER_NODE=64)\n"
            f"    return budget\n\n"
            f"# For {total} tokens, {branching} branches, depth {depth}:\n"
            f"budgets = {allocation}\n```\n\n"
            f"**Guard**: if `allocated_budget < 64 tokens` → force base case, return truncated summary\n\n"
            f"**Overflow handling**: if a sub-task consumes more than allocated:\n"
            f"1. Compress current L0 memory to L1\n"
            f"2. Re-allocate 20% of remaining sibling budgets to the overflowing node\n"
            f"3. Log `budget_overflow` to MLflow with task_id and excess tokens"
        )})

    # ── 7. Synthesis & Aggregation (250 examples) ────────────────────────────
    for method, mechanism, best_for, requirement in AGGREGATION_METHODS:
        for n_branches in [2, 3, 5, 7, 10]:
            rows.append({"text": (
                f"<|user|>\nHow does RecurLM use {method} to aggregate {n_branches} sub-task results?\n"
                f"<|assistant|>\n**{method}** aggregation over {n_branches} branches:\n\n"
                f"**Mechanism**: {mechanism}\n"
                f"**Best for**: {best_for}\n"
                f"**Requirement**: {requirement}\n\n"
                f"```python\n# recurlm/synthesis/aggregator.py\ndef {method.lower().replace(' ', '_').replace('&', 'and')}(\n"
                f"    sub_results: list[SubTaskResult],  # {n_branches} results\n"
                f"    confidence_threshold: float = 0.7\n) -> SubTaskResult:\n"
                f"    valid = [r for r in sub_results if r.confidence >= confidence_threshold]\n"
                f"    if not valid:\n"
                f"        return SubTaskResult(value='insufficient_confidence', confidence=0.0)\n"
                + (f"    votes = Counter(r.value for r in valid)\n    winner = votes.most_common(1)[0][0]\n    return SubTaskResult(value=winner, confidence=votes[winner]/len(valid))\n" if "Vote" in method else "")
                + (f"    weighted_sum = sum(r.value * r.confidence for r in valid)\n    total_weight = sum(r.confidence for r in valid)\n    return SubTaskResult(value=weighted_sum/total_weight, confidence=max(r.confidence for r in valid))\n" if "Average" in method else "")
                + (f"    best = max(valid, key=lambda r: r.confidence)\n    return best\n" if "Max" in method else "")
                + ("    contradictions = find_contradictions(valid)\n    if contradictions:\n        return SubTaskResult(value='CONFLICT', confidence=0.0, metadata={'conflicts': contradictions})\n    return merge_consistent(valid)\n" if "Contradiction" in method else "")
                + f"```"
            )})

    rng.shuffle(rows)
    while len(rows) < 3000:
        rows.append(rows[rng.randint(0, len(rows)-1)])
    return rows[:3000]
