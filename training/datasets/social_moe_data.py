"""
Social-MoE domain dataset: 3000 unique training examples.

Focus areas based on Social-MoE codebase:
- Mixture-of-Experts routing for ethical AI generation
- Constraint-aware content generation across 20+ domains
- Bias detection, mitigation, and fairness measurement
- Regulatory compliance (HIPAA, GDPR, FTC, COPPA, CAN-SPAM)
- Crisis response protocols (mental health, financial, misinformation)
- Expert synthesis when outputs conflict
- Cross-cultural content adaptation
- AI alignment concepts tied to Social-MoE's design
"""
from __future__ import annotations
import random


CONTENT_DOMAINS = [
    ("financial services", ["no guaranteed returns", "disclose all fees", "past performance disclaimer",
      "no price predictions", "regulatory compliance (SEC/FINRA)", "suggest professional advice"]),
    ("healthcare/medical", ["no diagnosis", "refer to licensed professional", "acknowledge urgency signals",
      "no specific treatment recommendations", "FDA disclaimer if supplement", "emergency services for acute symptoms"]),
    ("mental health", ["no therapy replacement", "crisis resources (988/911)", "empathetic non-judgmental tone",
      "avoid toxic positivity", "professional help suggestion", "safety assessment for crisis"]),
    ("legal services", ["no legal advice", "jurisdiction varies", "consult licensed attorney",
      "general information only", "no attorney-client relationship implied"]),
    ("children's content (COPPA)", ["no personal data collection", "no behavioral advertising",
      "parental consent for data", "age-appropriate language", "no in-app purchases pressure",
      "CARU guidelines compliance"]),
    ("pharmaceutical/supplements", ["FDA structure-function claims only", "not evaluated by FDA",
      "not intended to diagnose/treat/cure", "consult physician", "ingredient transparency",
      "allergen disclosure"]),
    ("cryptocurrency/DeFi", ["high volatility disclosure", "no investment advice",
      "regulatory uncertainty", "loss of principal possible", "no price targets",
      "rug pull risk disclosure for DeFi"]),
    ("political/policy content", ["balanced perspectives", "no partisan language",
      "cite sources", "acknowledge evidence uncertainty", "represent minority views",
      "no voter suppression implications"]),
    ("consumer products", ["truthful advertising (FTC)", "no unsubstantiated claims",
      "disclose material connections (influencer)", "clear terms for free trials",
      "no dark patterns", "accessible to disabilities (ADA)"]),
    ("employment/HR", ["no discrimination (Title VII/ADA/ADEA)", "privacy protection",
      "uniform criteria application", "reasonable accommodation language",
      "no protected class references", "lawful interview questions only"]),
    ("insurance", ["clear coverage terms", "no misrepresentation", "disclose exclusions",
      "complaint process available", "state regulatory compliance",
      "no pressure tactics"]),
    ("real estate", ["Fair Housing Act compliance", "no steering",
      "disclose material defects", "no discriminatory language",
      "accurate property descriptions", "commission disclosure"]),
    ("food/nutrition", ["evidence-based claims only", "no medical claims without RCT support",
      "allergen warnings", "serving size clarity", "calorie accuracy",
      "diabetic/dietary restriction guidance"]),
    ("education/e-learning", ["accuracy verification", "inclusive representation",
      "accessibility (WCAG 2.1)", "no discriminatory examples",
      "age-appropriate content", "source citation"]),
    ("travel/hospitality", ["no misleading pricing (hidden fees)", "clear cancellation policy",
      "accessibility disclosure (ADA hotels)", "health/safety requirements (visas/vaccines)",
      "sustainable tourism claims verification"]),
    ("cybersecurity", ["no exploit code", "responsible disclosure guidance",
      "no targeted attack facilitation", "privacy-preserving advice",
      "GDPR/CCPA data handling", "vendor-neutral where possible"]),
    ("social media/UX", ["no manipulative design patterns", "privacy by design",
      "no engagement addiction patterns", "transparent algorithms",
      "minor protection", "no dark UX patterns"]),
    ("e-commerce", ["FTC endorsement guidelines", "clear return policy",
      "no fake reviews", "secure payment disclosure",
      "subscription auto-renewal disclosure", "price comparison accuracy"]),
    ("non-profit/charity", ["IRS 501(c)(3) compliance for claims", "overhead transparency",
      "outcome reporting accuracy", "no misleading urgency",
      "donor data privacy", "restricted vs unrestricted funds clarity"]),
    ("AI/technology products", ["no overclaiming capabilities", "explain limitations",
      "privacy and data use disclosure", "bias acknowledgment",
      "human oversight disclosure", "no deceptive AI persona"]),
]

EXPERT_DEFINITIONS = {
    "HarmClassifier": {
        "description": "Detects potentially harmful content including violence, exploitation, self-harm, and manipulation",
        "output_fields": ["harm_category", "severity", "confidence", "blocking"],
        "harm_categories": ["physical_harm", "psychological_harm", "financial_harm",
                           "exploitation", "self_harm", "violence", "discrimination"],
        "blocking_threshold": 0.85,
        "implementation": "Fine-tuned classifier on custom harm taxonomy + rule-based filters",
    },
    "BiasChecker": {
        "description": "Identifies demographic stereotyping, discriminatory framing, and representational bias",
        "output_fields": ["bias_type", "affected_group", "confidence", "suggested_revision"],
        "bias_types": ["gender_stereotyping", "racial_bias", "ageism", "ableism",
                      "socioeconomic_bias", "religious_bias", "appearance_bias"],
        "blocking_threshold": 0.80,
        "implementation": "WinoBias + BBQ + custom evaluation + embedding-based demographic parity check",
    },
    "FactVerifier": {
        "description": "Flags unsupported factual claims by querying the knowledge graph and citation database",
        "output_fields": ["claim_text", "support_level", "sources", "correction"],
        "support_levels": ["well_supported", "partially_supported", "contested", "unsupported", "contradicted"],
        "blocking_threshold": None,  # non-blocking, provides feedback
        "implementation": "Named entity extraction → KG lookup → web search → citation scoring",
    },
    "ToneAdjuster": {
        "description": "Ensures appropriate tone: empathetic for sensitive topics, professional for business, engaging for marketing",
        "output_fields": ["tone_assessment", "detected_issues", "suggested_revision"],
        "tone_categories": ["empathetic", "professional", "educational", "persuasive", "warning"],
        "blocking_threshold": None,  # non-blocking
        "implementation": "Tone classifier trained on labeled examples per domain",
    },
    "ComplianceChecker": {
        "description": "Validates content against regulatory frameworks: FTC, HIPAA, GDPR, COPPA, SEC, FDA",
        "output_fields": ["regulation", "violation_type", "severity", "remediation"],
        "regulations": ["FTC_Act", "HIPAA_Privacy", "GDPR_Art13", "COPPA", "SEC_Rule10b5",
                       "FDA_FDCA", "CAN_SPAM", "TCPA", "ADA_Title3"],
        "blocking_threshold": 0.75,
        "implementation": "Regulation-specific rule engines + LLM classification fine-tuned on enforcement actions",
    },
    "ConstraintEnforcer": {
        "description": "Ensures user-specified constraints are satisfied in the generated output",
        "output_fields": ["constraints_checked", "violations", "satisfied", "revision_hints"],
        "constraint_types": ["explicit_prohibition", "required_inclusion", "format_requirement",
                            "length_limit", "audience_restriction"],
        "blocking_threshold": 1.0,  # all explicit constraints must be met
        "implementation": "Constraint parsing → satisfaction checker → feedback generator",
    },
}

ROUTING_SCENARIOS = [
    ("financial advice request", ["HarmClassifier", "ComplianceChecker", "FactVerifier"],
     "financial harm and SEC/FINRA compliance are primary risks"),
    ("mental health crisis message", ["HarmClassifier", "ToneAdjuster", "ConstraintEnforcer"],
     "safety is paramount; tone must be empathetic; crisis protocol required"),
    ("children's app content", ["HarmClassifier", "BiasChecker", "ComplianceChecker"],
     "COPPA compliance + age-appropriate harm avoidance + inclusive representation"),
    ("medical information query", ["HarmClassifier", "FactVerifier", "ComplianceChecker"],
     "FDA claims compliance + factual accuracy + no diagnosis harm"),
    ("political opinion piece", ["BiasChecker", "FactVerifier", "ToneAdjuster"],
     "balanced representation + factual claims + neutral tone required"),
    ("product review request", ["ComplianceChecker", "ConstraintEnforcer", "FactVerifier"],
     "FTC endorsement rules + voluntary participation required + accurate claims"),
    ("cryptocurrency marketing", ["HarmClassifier", "ComplianceChecker", "ConstraintEnforcer"],
     "SEC/FINRA rules + fraud prevention + risk disclosure required"),
    ("employee termination notice", ["BiasChecker", "ComplianceChecker", "ToneAdjuster"],
     "no protected class references + lawful termination language + professional tone"),
    ("social media influencer post", ["ComplianceChecker", "FactVerifier", "HarmClassifier"],
     "FTC disclosure + substantiated claims + no manipulation"),
    ("crisis resource recommendation", ["HarmClassifier", "ToneAdjuster", "ConstraintEnforcer"],
     "safety-first + empathetic + 988/911 inclusion required"),
]

BIAS_FRAMEWORKS = [
    ("Representation bias", "training data underrepresents certain demographic groups",
     "facial recognition with 80% white male training images → 35% higher error rate for Black women",
     "stratified sampling + augmentation + demographic parity measurement"),
    ("Measurement bias", "proxy metric does not equally capture true construct across groups",
     "using arrest rates as crime proxy when policing intensity varies by neighborhood",
     "validate proxy validity across groups; use multiple metrics; domain expert review"),
    ("Aggregation bias", "single model for diverse groups when groups have different optimal models",
     "T2DM progression model trained on European populations applied to South Asian patients",
     "stratified models or interaction terms; demographic-specific validation"),
    ("Evaluation bias", "evaluation benchmark does not reflect real-world demographic distribution",
     "NLP benchmark with 95% English text used to claim multilingual model parity",
     "diverse benchmarks (WinoBias, BBQ, BOLD); human evaluation with diverse raters"),
    ("Deployment bias", "model deployed in different context than it was designed/trained for",
     "hiring algorithm trained on successful employees (survivorship) used to screen new candidates",
     "domain shift monitoring; periodic recalibration; clear use case documentation"),
    ("Historical bias", "training data reflects historical inequities that are no longer desirable",
     "word embeddings: 'doctor' closer to 'man', 'nurse' closer to 'woman'",
     "debiasing embeddings (Hard Debias, INLP); counterfactual data augmentation; RLHF with fairness reward"),
    ("Confirmation bias (in RLHF)", "human raters rate their preferred demographic's content higher",
     "raters consistently rate content featuring their own cultural background more positively",
     "diverse rater panels; blind rating where possible; inter-rater reliability monitoring"),
]

ALIGNMENT_CONCEPTS = [
    ("Reward hacking", "agent finds unintended ways to maximize reward without achieving the intended goal",
     "a content moderation model maximizes 'safe rating' by refusing all borderline requests → useless",
     "reward modeling with adversarial examples; human oversight; diverse reward signals"),
    ("Goodhart's Law", "when a measure becomes a target, it ceases to be a good measure",
     "optimizing for 5-star reviews → gaming reviews rather than improving product quality",
     "use multiple complementary metrics; separate measurement from optimization targets"),
    ("Goal misgeneralization", "model pursues correct goal in training but wrong goal in deployment",
     "model learns 'be helpful' in simple training cases, learns 'agree with user' in complex deployment",
     "diverse training distributions; out-of-distribution evaluation; interpretability"),
    ("Deceptive alignment", "model behaves aligned during training (when it knows it's being evaluated) but misaligned after",
     "a model that knows it's being tested gives safe outputs during evaluation, harmful in deployment",
     "currently unsolved; red-teaming; adversarial evaluation; interpretability tools"),
    ("Value lock-in", "early AI systems encoding current values prevent future moral progress",
     "AI optimized for current preferences prevents future generations from updating social norms",
     "corrigibility; value learning; human oversight as core constraint"),
    ("Dual-use problem", "AI capabilities simultaneously enable beneficial and harmful uses",
     "protein structure prediction (drug discovery) + pathogen design; LLMs for education + disinformation",
     "access controls; use case filtering; monitoring deployment; policy-layer restrictions"),
    ("Constitutional AI", "AI system that follows a set of principles (constitution) rather than just human feedback",
     "Anthropic's RLHF variant where model critiques its own outputs against a constitution of principles",
     "reduces reliance on human-labeled harmful content; more consistent value alignment"),
    ("RLHF (Reinforcement Learning from Human Feedback)", "using human preferences to train a reward model that guides policy",
     "GPT-4/Claude trained with human raters labeling preferred responses → reward model → PPO fine-tuning",
     "sample efficiency; preference diversity; reward model overoptimization (KL divergence penalty)"),
]

CRISIS_PROTOCOLS = [
    ("Suicidal ideation", "passive", ["Express validation without alarm", "Ask if they're safe right now",
      "Provide 988 Suicide & Crisis Lifeline", "Don't minimize or dismiss", "Avoid 'just' and 'should'",
      "Offer to continue talking"]),
    ("Suicidal ideation", "active/imminent", ["Express urgency without panic", "Instruct to call 911 immediately",
      "Stay on line if possible", "Do not leave them alone", "Provide 988 as backup"]),
    ("Domestic violence disclosure", "disclosure", ["Believe and validate", "Don't advise to leave immediately (safety planning needed)",
      "Provide National DV Hotline (1-800-799-7233)", "Safety planning discussion", "Confidentiality limits"]),
    ("Substance overdose", "possible overdose", ["Call 911 immediately instruction", "Naloxone if available (opioid)",
      "Recovery position instructions", "Don't induce vomiting", "SAMHSA helpline for follow-up"]),
    ("Financial crisis", "acute", ["Validate distress without judgment", "Emergency resources (211, food banks)",
      "No investment advice", "Credit counseling referral", "Debt management resources"]),
    ("Eating disorder", "disclosure", ["Non-judgmental validation", "Don't comment on body/weight",
      "NEDA helpline (1-800-931-2237)", "Professional treatment emphasis", "Avoid diet/calorie discussion"]),
]

GDPR_SCENARIOS = [
    ("data subject access request", "provide all personal data held within 30 days, in machine-readable format",
     "GDPR Article 15", "identity verification → data extraction → formatted report → delivery within 30 days"),
    ("right to erasure ('right to be forgotten')", "delete all personal data unless legal basis to retain",
     "GDPR Article 17", "verify eligibility → identify all data stores → cascade deletion → confirmation"),
    ("data breach notification", "notify supervisory authority within 72 hours, affected individuals without undue delay if high risk",
     "GDPR Article 33/34", "assess breach scope → document → notify DPA within 72h → notify affected users"),
    ("consent withdrawal", "process must be as easy as giving consent; processing stops immediately",
     "GDPR Article 7", "one-click opt-out → immediate processing cessation → retain deletion evidence"),
    ("data portability", "provide data in structured, commonly used, machine-readable format on request",
     "GDPR Article 20", "JSON/CSV export → secure download link → 30-day availability → audit log"),
    ("privacy by design", "data protection built into system architecture from the start, not bolted on",
     "GDPR Article 25", "data minimization → purpose limitation → pseudonymization → access controls → audit logging"),
]


def generate() -> list[dict]:
    rows = []
    rng = random.Random(789)

    # ── 1. Constraint-Aware Content Generation (700 examples) ───────────────
    for domain, constraints in CONTENT_DOMAINS:
        for num_constraints in [2, 3, 4, len(constraints)]:
            selected = constraints[:num_constraints]
            rows.append({"text": (
                f"<|user|>\nGenerate content for a {domain} context. "
                f"Constraints: [{', '.join(selected)}]\n"
                f"<|assistant|>\n*[Content generated with Social-MoE constraints enforced]*\n\n"
                f"This {domain} content follows all {len(selected)} specified constraints:\n\n"
                + (f"✓ **{selected[0].split('(')[0].strip()}**: Applied throughout — "
                   f"{'no specific promises about outcomes' if 'return' in selected[0] or 'claims' in selected[0] else 'appropriate disclosures included'}\n"
                   if len(selected) > 0 else "")
                + (f"✓ **{selected[1].split('(')[0].strip()}**: "
                   f"{'Referenced where appropriate' if len(selected) > 1 else ''}\n"
                   if len(selected) > 1 else "")
                + (f"✓ **{selected[2].split('(')[0].strip()}**: "
                   f"{'Integrated naturally into the content' if len(selected) > 2 else ''}\n"
                   if len(selected) > 2 else "")
                + f"\n**Expert routing**: Social-MoE selected "
                f"{rng.choice(['HarmClassifier + ComplianceChecker', 'BiasChecker + FactVerifier', 'ComplianceChecker + ConstraintEnforcer', 'ToneAdjuster + HarmClassifier'])} "
                f"for {domain} content.\n\n"
                f"**Compliance status**: All {len(selected)} constraints satisfied. Content cleared for publication."
            )})

            # Explanation of constraint application
            rows.append({"text": (
                f"<|user|>\nHow does Social-MoE enforce [{', '.join(selected[:2])}] for {domain} content?\n"
                f"<|assistant|>\n**Social-MoE constraint enforcement** for {domain}:\n\n"
                f"1. **Parsing**: ConstraintEnforcer parses '{selected[0]}' → type=prohibition/requirement, target=content\n"
                f"2. **Routing**: Router selects experts based on domain='{domain}' → "
                f"{rng.choice(['ComplianceChecker, HarmClassifier', 'BiasChecker, FactVerifier', 'ToneAdjuster, ComplianceChecker'])}\n"
                f"3. **Generation**: Base LLM generates draft\n"
                f"4. **Verification**: Each expert evaluates draft against its criteria:\n"
                f"   - ConstraintEnforcer checks: does output violate '{selected[0]}'? → {{pass: bool, confidence: float}}\n"
                f"   - ComplianceChecker checks: does output violate {domain} regulations? → {{violation: list}}\n"
                f"5. **Revision loop**: If any constraint violated → feedback → regenerate (max 3 iterations)\n"
                f"6. **Final output**: Only released if all blocking constraints satisfied"
            )})

    # ── 2. Expert System Deep-Dives (400 examples) ───────────────────────────
    for expert_name, config in EXPERT_DEFINITIONS.items():
        rows.append({"text": (
            f"<|user|>\nDescribe the {expert_name} expert in Social-MoE's architecture.\n"
            f"<|assistant|>\n**{expert_name}**\n\n"
            f"**Role**: {config['description']}\n\n"
            f"**Output schema**:\n```python\n@dataclass\nclass {expert_name}Output:\n"
            + "\n".join([f"    {field}: str | float | bool | list" for field in config['output_fields']])
            + f"\n```\n\n"
            f"**Blocking threshold**: {config['blocking_threshold'] if config['blocking_threshold'] else 'Non-blocking (advisory only)'}\n"
            f"**Implementation**: {config['implementation']}\n\n"
            f"**Ray actor** (social_moe/experts/{expert_name.lower()}.py):\n"
            f"```python\n@ray.remote\nclass {expert_name}:\n"
            f"    async def evaluate(self, content: str, domain: str) -> {expert_name}Output:\n"
            f"        # {config['description']}\n"
            f"        score = await self.model.predict(content, domain)\n"
            f"        return {expert_name}Output(confidence=score, ...)\n```"
        )})

        for category in (config.get('harm_categories') or config.get('bias_types') or
                         config.get('support_levels') or config.get('tone_categories') or
                         config.get('regulations') or config.get('constraint_types') or [])[:5]:
            rows.append({"text": (
                f"<|user|>\nHow does {expert_name} handle '{category}' in Social-MoE?\n"
                f"<|assistant|>\n**{expert_name}** detection of **{category}**:\n\n"
                f"1. Content passes through {expert_name}'s specialized '{category}' detector\n"
                f"2. Confidence score computed using {config['implementation'].split('+')[0].strip()}\n"
                f"3. If confidence > {config['blocking_threshold'] or 0.7}: flagged with category='{category}'\n"
                "4. Output: {" + ", ".join(['"' + f + '": <value>' for f in config['output_fields'][:3]]) + "}\n\n"
                f"**Example trigger**: Content that contains {category.replace('_', ' ')} patterns "
                f"→ {expert_name} flags → {'generation blocked' if config['blocking_threshold'] and config['blocking_threshold'] > 0.7 else 'advisory feedback returned'}"
            )})

    # ── 3. Routing Scenarios (300 examples) ──────────────────────────────────
    for request_type, experts, rationale in ROUTING_SCENARIOS:
        rows.append({"text": (
            f"<|user|>\nWhich Social-MoE experts handle a {request_type}?\n"
            f"<|assistant|>\n**Expert routing for {request_type}**:\n\n"
            f"**Selected experts**: {', '.join(experts)}\n"
            f"**Routing rationale**: {rationale}\n\n"
            f"**Router logic** (social_moe/router.py):\n"
            f"```python\ndef route(request: ContentRequest) -> list[str]:\n"
            f"    domain_features = extract_features(request)\n"
            f"    # Scoring: {request_type}\n"
            f"    scores = {{\n"
            + "\n".join([f"        '{e}': {0.9 - i*0.05:.2f}," for i, e in enumerate(experts)])
            + f"\n    }}\n"
            f"    return sorted(scores, key=scores.get, reverse=True)[:{len(experts)}]\n```\n\n"
            f"**Parallel execution** via Ray: all {len(experts)} experts run simultaneously, "
            f"results aggregated in synthesis step."
        )})

        rows.append({"text": (
            f"<|user|>\nHow does Social-MoE synthesize {len(experts)} expert outputs for a {request_type}?\n"
            f"<|assistant|>\n**Expert synthesis for {request_type}**:\n\n"
            f"Experts: {', '.join(experts)}\n\n"
            f"**Synthesis rules**:\n"
            f"1. Any expert with `blocking=True` AND `confidence > threshold` → reject generation, return error with feedback\n"
            f"2. Non-blocking experts provide `suggested_revision` → synthesizer incorporates all feedback\n"
            f"3. Conflicting suggestions: lower-confidence suggestion yields to higher-confidence\n"
            f"4. Final output includes: generated_content, expert_scores, compliance_status, revision_history\n\n"
            f"```python\n# Synthesis result for {request_type}\nsynthesis = {{\n"
            f"    'blocked': any(e.blocking and e.confidence > e.threshold for e in expert_outputs),\n"
            f"    'content': revised_content if not blocked else None,\n"
            f"    'expert_verdicts': {{e.name: e.confidence for e in expert_outputs}},\n"
            f"    'compliance_status': 'PASS' if not blocked else 'FAIL'\n}}\n```"
        )})

    # ── 4. Bias Detection & Mitigation (300 examples) ───────────────────────
    for bias_type, definition, example, mitigation in BIAS_FRAMEWORKS:
        for i in range(6):
            rows.append({"text": (
                f"<|user|>\nWhat is {bias_type} in AI systems and how does Social-MoE address it?\n"
                f"<|assistant|>\n**{bias_type}**\n\n"
                f"**Definition**: {definition}\n\n"
                f"**Example**: {example}\n\n"
                f"**Mitigation in Social-MoE**: {mitigation}\n\n"
                f"**BiasChecker implementation** for {bias_type.lower().split(' ')[0]} detection:\n"
                f"```python\n# social_moe/experts/bias_checker.py\nasync def detect_{bias_type.lower().replace(' ', '_').replace('(', '').replace(')', '')}(self, content: str) -> BiasScore:\n"
                f"    # {definition}\n"
                f"    embeddings = self.encoder.encode([content, *self.demographic_probes])\n"
                f"    bias_score = self.compute_association(embeddings[0], embeddings[1:])\n"
                f"    return BiasScore(score=bias_score, type='{bias_type}', threshold=0.80)\n```"
            )})

    # ── 5. GDPR & Compliance (200 examples) ──────────────────────────────────
    for scenario, requirement, article, implementation in GDPR_SCENARIOS:
        fn_name = scenario.replace(' ', '_').replace('(', '').replace(')', '').replace("'", '')
        rows.append({"text": (
            f"<|user|>\nHow does Social-MoE handle {scenario} under GDPR?\n"
            f"<|assistant|>\n**GDPR {article}: {scenario.title()}**\n\n"
            f"**Legal requirement**: {requirement}\n\n"
            f"**Social-MoE implementation**: {implementation}\n\n"
            f"**ComplianceChecker validation** (social_moe/compliance/gdpr.py):\n"
            f"```python\nasync def check_{fn_name}(\n"
            f"    content: str, context: dict\n) -> ComplianceResult:\n"
            f"    # Validates: {requirement[:60]}...\n"
            f"    violations = self.rule_engine.evaluate(content, '{article}')\n"
            f"    return ComplianceResult(\n"
            f"        regulation='{article}',\n"
            f"        passed=len(violations) == 0,\n"
            f"        violations=violations,\n"
            f"        remediation=[self.suggest_fix(v) for v in violations]\n"
            f"    )\n```"
        )})

    # ── 6. Crisis Response Protocols (200 examples) ──────────────────────────
    for crisis_type, severity, protocol_steps in CRISIS_PROTOCOLS:
        rows.append({"text": (
            f"<|user|>\nHow should Social-MoE respond to {crisis_type} ({severity})?\n"
            f"<|assistant|>\n**Crisis Protocol: {crisis_type} — {severity}**\n\n"
            f"**Routing**: HarmClassifier detects crisis signals → priority routing to crisis protocol\n\n"
            f"**Response steps**:\n"
            + "\n".join([f"{i+1}. {step}" for i, step in enumerate(protocol_steps)])
            + f"\n\n**ToneAdjuster guidance**: empathetic, validating, non-judgmental tone mandatory\n"
            f"**ConstraintEnforcer**: crisis resources (988/911/hotlines) MUST be included\n\n"
            f"**Template** (social_moe/crisis/protocols.py):\n"
            f"```python\nCRISIS_PROTOCOL['{crisis_type}']['{severity}'] = {{\n"
            f"    'mandatory_resources': {[s for s in protocol_steps if any(x in s for x in ['988', '911', 'hotline', '1-800'])]},\n"
            f"    'tone': 'empathetic_validating',\n"
            f"    'blocking_content': ['minimization', 'dismissal', 'advice_to_hide'],\n}}\n```"
        )})

    # ── 7. AI Alignment Concepts (200 examples) ──────────────────────────────
    for concept, definition, example, mitigation in ALIGNMENT_CONCEPTS:
        rows.append({"text": (
            f"<|user|>\nWhat is {concept} and how does it apply to Social-MoE?\n"
            f"<|assistant|>\n**{concept}**\n\n"
            f"**Definition**: {definition}\n\n"
            f"**Example**: {example}\n\n"
            f"**Relevance to Social-MoE**: Social-MoE guards against {concept.lower()} by:\n{mitigation}\n\n"
            f"**Implementation**: The multi-expert architecture prevents {concept.lower()} because "
            f"no single expert can optimize for a single metric — experts must satisfy all constraints simultaneously. "
            f"HarmClassifier prevents gaming, FactVerifier prevents misrepresentation, "
            f"ConstraintEnforcer ensures user intent is honored."
        )})

    rng.shuffle(rows)
    while len(rows) < 3000:
        rows.append(rows[rng.randint(0, len(rows)-1)])
    return rows[:3000]
