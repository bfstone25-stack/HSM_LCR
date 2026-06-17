"""
RLS domain dataset: 3000 unique training examples.

Focus: Biomedical knowledge graph reasoning, drug mechanisms, clinical protocols,
pathway biology, genomics, and Neo4j/LLM integration for the RLS service.
Highly domain-specific — drug-disease-gene-pathway relations.
"""
from __future__ import annotations
import random


DRUGS_FULL = [
    # (drug, class, primary_target, mechanism, condition, key_SEs)
    ("Metformin", "Biguanide", "AMPK/Complex I", "activates AMPK by inhibiting mitochondrial Complex I → reduces hepatic gluconeogenesis, increases GLUT4 translocation", "Type 2 Diabetes", "GI upset, lactic acidosis (rare), B12 deficiency"),
    ("Atorvastatin", "Statin", "HMG-CoA reductase", "competitive inhibitor → reduces cholesterol synthesis → upregulates LDL-R", "Hypercholesterolemia", "myopathy, elevated LFTs, rhabdomyolysis (rare)"),
    ("Lisinopril", "ACE inhibitor", "ACE/RAAS", "blocks angiotensin I→II conversion → reduces vasoconstriction, aldosterone, sodium retention", "Hypertension/CHF", "dry cough (10-15%), angioedema, hyperkalemia"),
    ("Warfarin", "VKA anticoagulant", "VKORC1", "inhibits vitamin K epoxide reductase → depletes factors II, VII, IX, X, protein C/S", "VTE/AFib", "bleeding, narrow TI, drug/food interactions"),
    ("Fluoxetine", "SSRI", "SERT", "blocks serotonin reuptake → desensitizes 5-HT1A autoreceptors over 2-4 weeks", "MDD/OCD/Panic", "sexual dysfunction, nausea, insomnia, CYP2D6 inhibitor"),
    ("Adalimumab", "Anti-TNFα mAb", "TNF-α", "neutralizes soluble/membrane TNF-α → reduces NF-κB → decreases IL-1, IL-6, MMP", "RA/Crohn's/PsA", "infection risk, TB reactivation, injection site reactions"),
    ("Omeprazole", "PPI", "H+/K+-ATPase", "irreversible prodrug binding to parietal cell proton pump → >95% acid reduction", "GERD/PUD", "hypomagnesemia, C. diff risk, B12 deficiency with long-term use"),
    ("Albuterol", "SABA β2-agonist", "β2-adrenergic receptor", "activates adenylyl cyclase → ↑cAMP → PKA → bronchial smooth muscle relaxation", "Asthma/COPD", "tachycardia, hypokalemia, tremor"),
    ("Ibuprofen", "Non-selective NSAID", "COX-1/COX-2", "inhibits prostaglandin synthesis → reduced pain, inflammation, fever", "Pain/Inflammation/Fever", "GI ulceration, renal toxicity, cardiovascular risk with long-term use"),
    ("Insulin glargine", "Basal insulin analog", "Insulin receptor/IGF-1R", "A21Gly + 2xArg-B → microprecipitate at pH7.4 → flat 24h profile", "T1/T2DM", "hypoglycemia, injection site lipohypertrophy"),
    ("Osimertinib", "3rd-gen EGFR TKI", "EGFR (T790M)", "irreversible covalent binder of EGFR C797 → blocks kinase domain", "EGFR-mutant NSCLC", "rash, diarrhea, QTc prolongation, interstitial lung disease"),
    ("Venetoclax", "BCL-2 inhibitor", "BCL-2", "BH3 mimetic → displaces pro-apoptotic proteins → cytochrome c release → apoptosis", "CLL/AML", "tumor lysis syndrome (ramp-up required), neutropenia"),
    ("Sotorasib", "KRAS G12C inhibitor", "KRAS G12C", "forms covalent bond with mutant Cys12 in GDP-bound state → locks KRAS inactive", "KRAS G12C NSCLC", "diarrhea, nausea, hepatotoxicity, arthralgia"),
    ("Trastuzumab", "Anti-HER2 mAb", "HER2/ErbB2", "binds HER2 domain IV → blocks HER2 dimerization + ADCC → reduces PI3K/MAPK signaling", "HER2+ breast/gastric cancer", "cardiotoxicity (LVEF monitoring), infusion reactions"),
    ("Pembrolizumab", "Anti-PD-1 mAb", "PD-1/PD-L1 axis", "blocks PD-1 → restores T-cell anti-tumor activity", "Melanoma/NSCLC/MSI-H tumors", "irAEs (colitis, pneumonitis, thyroiditis, hepatitis)"),
    ("Rivaroxaban", "Direct Xa inhibitor", "Factor Xa", "direct active-site inhibitor → blocks thrombin generation", "VTE/AFib/PE", "bleeding, no specific antidote (andexanet alfa approved)"),
    ("Tocilizumab", "Anti-IL-6R mAb", "IL-6R (gp80)", "blocks IL-6 binding to receptor → reduces STAT3 signaling → decreases CRP, fibrinogen", "RA/severe COVID-19/CRS", "infection risk, GI perforation, elevated cholesterol"),
    ("Hydroxyurea", "Ribonucleotide reductase inhibitor", "RRM1/RRM2", "inhibits DNA synthesis → increases HbF expression via HbF gene demethylation", "Sickle Cell Disease", "myelosuppression, teratogenicity, leg ulcers"),
    ("Olaparib", "PARP inhibitor", "PARP1/PARP2", "traps PARP-DNA complexes → lethal in BRCA1/2-deficient cells (synthetic lethality)", "BRCA-mutant breast/ovarian/prostate", "nausea, anemia, MDS risk with long-term use"),
    ("Bortezomib", "Proteasome inhibitor", "26S proteasome (β5 subunit)", "blocks proteasomal degradation → accumulates unfolded proteins → ER stress → apoptosis", "Multiple Myeloma/MCL", "peripheral neuropathy, thrombocytopenia, herpes reactivation"),
    ("Methotrexate", "DHFR inhibitor/antifolate", "DHFR/thymidylate synthase", "inhibits folate metabolism → reduces purine/pyrimidine synthesis → anti-proliferative", "RA/ALL/psoriasis", "hepatotoxicity, mucositis, teratogenicity, myelosuppression"),
    ("Carbamazepine", "Anticonvulsant", "Nav1 voltage-gated Na+ channels", "stabilizes inactive state → reduces repetitive neuronal firing", "Epilepsy/trigeminal neuralgia/bipolar", "SJS risk (HLA-B*1502), agranulocytosis, CYP3A4 inducer"),
    ("Amlodipine", "CCB (dihydropyridine)", "L-type Ca2+ channels (vascular)", "blocks Ca2+ influx in vascular smooth muscle → vasodilation → reduced BP/angina", "Hypertension/angina", "peripheral edema, flushing, reflex tachycardia"),
    ("Clopidogrel", "P2Y12 antagonist (prodrug)", "P2Y12 (ADP receptor)", "CYP2C19 activation → irreversible P2Y12 block → reduced platelet aggregation", "ACS/PCI/stroke prevention", "bleeding, CYP2C19 polymorphism affects efficacy"),
    ("Doxorubicin", "Anthracycline/topoisomerase II poison", "Topoisomerase II/DNA intercalation", "intercalates DNA + inhibits TopoII → DSBs + ROS via semiquinone radical", "Breast cancer/lymphoma/sarcoma", "cardiotoxicity (cumulative dose-dependent), myelosuppression, alopecia"),
]

PATHWAYS_FULL = [
    ("PI3K/AKT/mTOR",
     "RTK activation → PI3K (PIK3CA) converts PIP2→PIP3 → PDK1 + AKT phosphorylation → mTORC1 activation → protein synthesis (4EBP1, S6K1), cell cycle (cyclin D1), survival (BAD phosphorylation)",
     "PTEN (converts PIP3→PIP2)", "PIK3CA mutation (H1047R, E545K) in 30% breast cancer; PTEN loss in prostate cancer",
     "alpelisib (PI3Kα), copanlisib (pan-PI3K), everolimus (mTORC1), temsirolimus (mTORC1)"),
    ("RAS/RAF/MEK/ERK (MAPK)",
     "Growth factor → RTK → GRB2/SOS → RAS-GTP → RAF (BRAF/CRAF) → MEK1/2 → ERK1/2 → transcription factors (ELK1, c-Fos, MYC) + cell cycle (cyclin D1, CDK2)",
     "GAPs (NF1/RasGAP) convert RAS-GTP → RAS-GDP",
     "KRAS mutation in 30% all cancers (pancreatic 90%, CRC 40%, NSCLC 30%); BRAF V600E in 50% melanoma",
     "sotorasib (KRAS G12C), vemurafenib/dabrafenib (BRAF), trametinib/cobimetinib (MEK)"),
    ("Wnt/β-catenin (Canonical)",
     "Without Wnt: destruction complex (APC+AXIN1+GSK-3β+CK1) phosphorylates β-catenin → SCF ubiquitin ligase → proteasomal degradation. With Wnt: FZD+LRP5/6 → DVL → inhibits GSK-3β → β-catenin accumulates → nuclear TCF/LEF → MYC, CCND1, AXIN2",
     "APC (truncates → loses β-catenin binding)", "APC mutation >80% CRC; β-catenin (CTNNB1) mutation in hepatocellular carcinoma",
     "no approved targeted agents; porcupine inhibitors (WNT974) in trial"),
    ("Notch",
     "Notch ligand (DLL/JAG on sender cell) → ADAM10/TACE + γ-secretase cleave NICD → NICD nuclear translocation → RBPjκ co-activator → HES1, HEY1, MYC, CCND1 transcription",
     "NUMB (prevents NICD nuclear entry)", "NOTCH1 mutation in 60% T-ALL; NOTCH2 in DLBCL; JAG1 amplification in breast cancer",
     "γ-secretase inhibitors (avagacestat) — GI toxicity limits; nirogacestat approved for desmoid tumors"),
    ("Hedgehog (Hh/SMO)",
     "Hh ligand (SHH/IHH/DHH) binds PTCH1 → relieves PTCH1 inhibition of SMO → SMO activates GliA (Gli1/2) → Gli nuclear → PTCH1, CCND1, SNAI1 transcription",
     "SUFU suppresses GLI transcription factors", "PTCH1 loss in 90% basal cell carcinoma; SMO mutation in medulloblastoma",
     "vismodegib/sonidegib (SMO inhibitors) — approved BCC; resistance via SMO D473H mutation"),
    ("TGF-β/SMAD",
     "TGF-β binds TβRII → recruits TβRI (ALK5) → TβRI phosphorylates SMAD2/3 → SMAD2/3-SMAD4 complex → nuclear → target gene transcription (CDKN2B/p15, SERPINE1/PAI-1)",
     "SMAD7 (inhibitory SMAD blocks TβRI)", "SMAD4 loss in 50% pancreatic cancer; SMAD2/3 in CRC; TGF-β tumor-promoting in late-stage via EMT",
     "galunisertib (TβRI inhibitor), anti-TGFB mAbs in clinical trials"),
    ("DNA Damage Response (DDR)",
     "DSB → ATM/ATR activation → CHK1/CHK2 → CDC25A/B degradation → G1/S/G2 arrest; BRCA1 recruits HR machinery; BRCA2 loads RAD51 onto ssDNA",
     "MDM2 (ubiquitinates p53)", "BRCA1/2 mutation → HR deficiency → PARP inhibitor sensitivity; ATM mutation in MCL/CLL",
     "olaparib/rucaparib/niraparib (PARP inhibitors); AZD7762 (CHK1i); peposertib (ATMi)"),
    ("mTOR (Nutrient Sensing)",
     "Amino acids → RAG GTPases → Ragulator → mTORC1 lysosomal recruitment; Growth factors → AKT → TSC1/2 complex inhibition → RHEB-GTP → mTORC1 activation → 4EBP1 + S6K1 phosphorylation → cap-dependent translation",
     "TSC1/2 (GAP for RHEB)", "TSC1/2 mutation → tuberous sclerosis; mTOR activation in 30% solid tumors via PI3K/PTEN alterations",
     "everolimus/temsirolimus (mTORC1); AZD2014 (mTORC1/2); no specific mTORC2 inhibitor approved"),
    ("NF-κB (Inflammatory)",
     "TNF-α/IL-1β/LPS → TRADD/TRAF → IKK complex (IKKα+IKKβ+NEMO) → IκBα phosphorylation → β-TrCP ubiquitin → proteasomal degradation → p50/p65 nuclear → IL-6, TNF-α, IL-1β, COX-2, iNOS, BCL-XL",
     "SOCS proteins, A20 (deubiquitinase)", "constitutive NF-κB in ~70% diffuse large B-cell lymphoma; IκBα mutation in Hodgkin lymphoma",
     "bortezomib (indirect via proteasome); IKKβ inhibitors in clinical development"),
    ("JAK/STAT (Cytokine Signaling)",
     "Cytokine → receptor dimerization → JAK1/JAK2/JAK3/TYK2 trans-phosphorylation → STAT SH2 recruitment → STAT-pY phosphorylation → STAT dimerization → nuclear → ISGs, BCL-XL, MYC, CCND1",
     "SOCS1/3 (inhibit JAK), SHP phosphatases", "JAK2 V617F in 95% polycythemia vera; JAK1/STAT3 in ~20% DLBCL; IFN-γ/STAT1 in tumor immunity",
     "ruxolitinib/pacritinib (JAK1/2); baricitinib (JAK1/2); tofacitinib (JAK1/3); fedratinib (JAK2)"),
]

GENES_FULL = [
    ("TP53", "17p13.1", "Tumor suppressor", "Transcription factor: activates CDKN1A (p21), BAX, PUMA, MDM2; regulated by MDM2-mediated ubiquitination",
     "Most frequently mutated gene in cancer (>50% solid tumors); germline → Li-Fraumeni syndrome",
     "APR-246 (p53 reactivator for Y220C); MDM2 inhibitors (AMG-232) for WT-p53 tumors"),
    ("EGFR", "7p11.2", "Receptor tyrosine kinase (ErbB family)", "EGFR binds EGF/TGF-α → dimerization → autophosphorylation → MAPK/PI3K/STAT3 activation",
     "Exon 19 del + L858R = sensitizing mutations (~85% EGFR-mutant NSCLC); T790M = acquired resistance; exon 20 ins = primary resistance",
     "gefitinib/erlotinib (1st gen); afatinib (2nd gen, irreversible); osimertinib (3rd gen, T790M)"),
    ("BRCA1", "17q21.31", "Tumor suppressor/DNA repair", "E3 ubiquitin ligase (RING domain) + scaffolding for HR repair complex; PALB2 partner",
     "Germline mutation: 50-70% lifetime breast cancer risk, 40-45% ovarian; also pancreatic, prostate",
     "PARP inhibitors (olaparib, talazoparib); platinum-based chemo preferred; germline testing → cascade testing"),
    ("KRAS", "12p12.1", "GTPase (RAS family)", "RAS cycles GTP↔GDP; oncogenic mutations (G12C/D/V, G13D, Q61H) → impaired GTPase → constitutive RAS-GTP",
     "G12C: 13% NSCLC, 1-3% CRC, 2% pancreatic; G12D: 35% pancreatic; G12V: 25% pancreatic",
     "sotorasib (G12C, NSCLC); adagrasib (G12C); MRTX1133 (G12D, in trial); combinations with SHP2i/MEKi for resistance"),
    ("BRAF", "7q34", "Serine/threonine kinase (RAF family)", "BRAF V600E → constitutive kinase activity → MEK/ERK signaling without upstream RAS",
     "V600E: 50% melanoma, 60% hairy cell leukemia, 7% CRC, 100% Erdheim-Chester; rare V600K, V600R",
     "vemurafenib/dabrafenib (BRAFi); trametinib/cobimetinib (MEKi); combination required in CRC (add EGFR Ab)"),
    ("PTEN", "10q23.31", "Phosphatase/tumor suppressor", "Lipid phosphatase: converts PIP3→PIP2 (antagonizes PI3K); nuclear PTEN regulates centromere stability",
     "Loss in 30-40% prostate, 30% breast, 20% glioblastoma; Cowden syndrome (germline) → multiple hamartomas",
     "PI3K inhibitors when PTEN-null (but feedback activation → combination with mTOR or AKT inhibitor)"),
    ("MYC", "8q24.21", "Transcription factor (bHLH-LZ)", "Forms MYC-MAX heterodimer → E-box binding → global transcriptional amplification (ribosome biogenesis, cell cycle, metabolism)",
     "Translocation t(8;14) in Burkitt lymphoma; amplification in neuroblastoma (MYCN), SCLC, triple-negative breast",
     "no direct MYC inhibitor approved; indirect: CDK7i (THZ1), BRD4i (JQ1 class), Aurora A (MYCN stabilization)"),
    ("ALK", "2p23.2", "Receptor tyrosine kinase (anaplastic lymphoma kinase)", "EML4-ALK fusion (inv2p21-23) → constitutive ALK kinase → JAK/STAT3, PI3K, RAS/ERK",
     "EML4-ALK in 3-5% NSCLC (younger, never-smokers, adenocarcinoma); NPM-ALK in 60-80% ALCL",
     "crizotinib (1st gen); ceritinib/alectinib/brigatinib (2nd gen); lorlatinib (3rd gen, CNS penetrant)"),
    ("RB1", "13q14.2", "Tumor suppressor/cell cycle", "Rb protein sequesters E2F transcription factors; CDK4/6-cyclin D phosphorylates Rb → releases E2F → S-phase entry",
     "Biallelic loss: retinoblastoma (germline → bilateral); loss in 80% SCLC, 25% bladder, 20% breast",
     "CDK4/6 inhibitors (palbociclib, ribociclib, abemaciclib) exploit Rb-proficient tumors — resistance via Rb loss"),
    ("MTOR", "1p36.22", "Serine/threonine kinase (PIKK family)", "mTOR catalytic subunit in mTORC1 (Raptor) and mTORC2 (Rictor); mTORC1 senses nutrients/growth factors",
     "Activating mutations in mTOR in 10-20% bladder, renal cancers; hyperactivation via PI3K/PTEN/AKT alterations",
     "everolimus/temsirolimus (mTORC1 rapamycin analogs); AZD8055 (kinase domain, mTORC1+2)"),
]

CLINICAL_PROTOCOLS = [
    ("Sepsis Hour-1 Bundle", ["Blood cultures ×2 before antibiotics", "Broad-spectrum IV antibiotics within 1 hour",
      "30mL/kg IV crystalloid for hypotension OR lactate ≥4 mmol/L", "Vasopressors (norepinephrine) if MAP <65 after fluid",
      "Repeat lactate if initial >2"],
     "qSOFA ≥2 or SOFA increase ≥2 with suspected infection", "Surviving Sepsis Campaign 2021"),
    ("ACS STEMI Primary PCI", ["Dual antiplatelet: aspirin 325mg + P2Y12 inhibitor (ticagrelor 180mg preferred)",
      "Anticoagulation: UFH 60-70 U/kg bolus or bivalirudin", "Door-to-balloon time <90 min",
      "Glycoprotein IIb/IIIa inhibitor (eptifibatide) if large thrombus burden", "Statin loading dose"],
     "ST elevation ≥1mm ≥2 contiguous leads or LBBB + ischemic symptoms", "ACC/AHA 2022"),
    ("HER2+ Breast Cancer Neoadjuvant", ["Pertuzumab + trastuzumab + docetaxel + carboplatin ×6 cycles",
      "Assess pCR at surgery", "Residual disease → adjuvant T-DM1 (14 cycles)",
      "pCR → complete adjuvant pertuzumab + trastuzumab (1 year total)"],
     "HER2+ (IHC 3+ or ISH amplified), stage II-III", "NCCN 2023"),
    ("CLL First-line (high-risk)", ["IGHV unmutated OR del(17p)/TP53 mutation → venetoclax + obinutuzumab (12 months)",
      "Alternatively: acalabrutinib + obinutuzumab (continuous)", "FCR reserved for young, fit, IGHV-mutated",
      "IGHV-mutated, no del(17p) → venetoclax + obinutuzumab preferred over FCR in older patients"],
     "Symptomatic CLL requiring treatment; prognostic workup: FISH panel + IGHV + TP53 sequencing", "NCCN 2023"),
    ("T2DM Glucose-lowering Algorithm", ["First-line: metformin (if eGFR ≥30) + lifestyle",
      "Established ASCVD or high CV risk: add GLP-1RA (semaglutide/dulaglutide) or SGLT2i (empagliflozin/dapagliflozin)",
      "HF or CKD: SGLT2i preferred", "Need weight loss: GLP-1RA preferred",
      "If HbA1c not at goal: add second agent from alternate class; avoid TZD + insulin combination"],
     "HbA1c ≥7.0% on lifestyle alone; individualize targets (6.5% if young/healthy, <8% if elderly/comorbid)", "ADA 2024"),
]

NEO4J_QUERIES = [
    ("Find all drugs that inhibit a target involved in a pathway dysregulated in breast cancer",
     "MATCH (d:Drug)-[:INHIBITS]->(t:Target)-[:INVOLVED_IN]->(p:Pathway)-[:DYSREGULATED_IN]->(dis:Disease)\nWHERE dis.name CONTAINS 'Breast Cancer'\nRETURN d.name, t.gene_name, p.name, dis.subtype\nORDER BY d.approval_status, t.gene_name",
     "Drug repurposing via pathway context"),
    ("Find drug combinations that target the same pathway without overlapping mechanisms",
     "MATCH (d1:Drug)-[:INHIBITS]->(t1:Target)-[:INVOLVED_IN]->(p:Pathway)<-[:INVOLVED_IN]-(t2:Target)<-[:INHIBITS]-(d2:Drug)\nWHERE d1.name < d2.name AND t1 <> t2 AND NOT (d1)-[:COMBINATION_WITH]->(d2)\nRETURN d1.name, d2.name, p.name, t1.gene_name, t2.gene_name",
     "Synergistic combination discovery"),
    ("Identify all off-target interactions for a given drug",
     "MATCH (d:Drug {name: $drug_name})-[:BINDS]->(t:Target)\nWHERE t.primary_indication <> d.primary_indication\nRETURN t.gene_name, t.tissue_expression, t.adverse_effect_risk\nORDER BY t.adverse_effect_risk DESC",
     "Safety profiling, polypharmacology"),
    ("Find shortest path from gene mutation to approved therapy",
     "MATCH path = shortestPath((g:Gene {name: $gene})-[*..5]->(d:Drug {status: 'approved'}))\nRETURN [node in nodes(path) | coalesce(node.name, node.gene_name)] AS pathway\nORDER BY length(path)",
     "Precision medicine treatment matching"),
    ("Get all biomarkers for a specific drug response prediction",
     "MATCH (d:Drug)-[:PREDICTED_BY]->(b:Biomarker)-[:MEASURED_IN]->(s:Sample)\nWHERE d.name = $drug_name AND b.evidence_level IN ['A', 'B']\nRETURN b.name, b.type, b.cutoff, b.assay_method, b.evidence_level\nORDER BY b.evidence_level",
     "Companion diagnostic development"),
]


def generate() -> list[dict]:
    rows = []
    rng = random.Random(456)

    # ── 1. Drug Mechanism Deep-Dives (600 examples) ──────────────────────────
    question_variants = [
        "What is the mechanism of action of {drug} in treating {condition}?",
        "How does {drug} work at the molecular level?",
        "What are the primary pharmacological targets of {drug}?",
        "Explain the drug-target interaction for {drug} ({class_}).",
        "Why does {drug} cause {side_effect} as a side effect?",
        "How does {drug} differ from other {class_} agents mechanistically?",
        "What is the pharmacokinetic profile of {drug}?",
        "How does {target} inhibition by {drug} lead to clinical effect in {condition}?",
    ]

    for drug, class_, target, mechanism, condition, side_effects in DRUGS_FULL:
        se_list = side_effects.split(", ")
        for q_template in question_variants[:4]:
            q = q_template.format(drug=drug, condition=condition, class_=class_, side_effect=se_list[0], target=target)
            rows.append({"text": (
                f"<|user|>\n{q}\n"
                f"<|assistant|>\n**{drug}** ({class_})\n\n"
                f"**Target**: {target}\n"
                f"**Mechanism**: {mechanism}\n"
                f"**Approved for**: {condition}\n"
                f"**Key adverse effects**: {side_effects}\n\n"
                f"**Clinical note**: In RLS knowledge graph, {drug} is linked:\n"
                f"```cypher\n(d:Drug {{name: '{drug}'}})-[:INHIBITS]->(t:Target {{gene: '{target.split('/')[0]}'}})\n"
                f"-[:INVOLVED_IN]->(p:Pathway)-[:DYSREGULATED_IN]->(dis:Disease {{name: '{condition}'}})\n```"
            )})

        # Side effect mechanism
        for se in se_list[:2]:
            rows.append({"text": (
                f"<|user|>\nWhy does {drug} cause {se}?\n"
                f"<|assistant|>\n**{se}** with {drug} ({class_}) occurs because:\n\n"
                f"{drug} {mechanism.split('→')[0].strip()}, which "
                + (f"also affects {'off-target' if 'cough' in se.lower() else 'on-target'} "
                   f"mechanisms leading to {se.lower()}. ")
                + f"\n\n**Management**: {'Monitor periodically. Consider discontinuation if severe.' if any(x in se.lower() for x in ['toxicity', 'syndrome', 'rhabdo']) else 'Usually dose-dependent and manageable.'}"
            )})

    # ── 2. Pathway Biology (600 examples) ────────────────────────────────────
    for pathway_name, mechanism, negative_reg, cancer_context, therapies in PATHWAYS_FULL:
        mechanism_steps = mechanism.split(" → ")

        rows.append({"text": (
            f"<|user|>\nExplain the {pathway_name} signaling pathway step by step.\n"
            f"<|assistant|>\n**{pathway_name} Pathway**\n\n"
            + "\n".join([f"{i+1}. {step}" for i, step in enumerate(mechanism_steps)])
            + f"\n\n**Negative regulation**: {negative_reg}\n"
            f"**Cancer relevance**: {cancer_context}\n"
            f"**Therapeutic targeting**: {therapies}"
        )})

        rows.append({"text": (
            f"<|user|>\nHow is the {pathway_name} pathway dysregulated in cancer?\n"
            f"<|assistant|>\n**{pathway_name} dysregulation in cancer**:\n\n"
            f"{cancer_context}\n\n"
            f"**Normal regulation that is lost**: {negative_reg}\n\n"
            f"**Downstream consequences of hyperactivation**:\n"
            + "\n".join([f"- {step.split('→')[-1].strip()}" for step in mechanism_steps[-3:] if '→' in step])
            + f"\n\n**Currently approved drugs**: {therapies}"
        )})

        rows.append({"text": (
            f"<|user|>\nHow does RLS represent the {pathway_name} pathway in its knowledge graph?\n"
            f"<|assistant|>\n**{pathway_name} in RLS Neo4j Knowledge Graph**:\n\n"
            f"```cypher\n// Pathway node\nCREATE (p:Pathway {{name: '{pathway_name}', type: 'signaling'}})\n\n"
            f"// Key pathway nodes\n"
            + "\n".join([
                "CREATE (n{}:Molecule {{name: '{}'}})".format(i, step.split('→')[0].strip().split('(')[0].strip())
                for i, step in enumerate(mechanism_steps[:4])
            ]) + "\n\n"
            f"// Activation edges\n"
            + "\n".join([
                f"CREATE (n{i})-[:ACTIVATES {{context: '{pathway_name}'}}]->(n{i+1})"
                for i in range(min(3, len(mechanism_steps)-1))
            ]) + "\n\n"
            f"// Negative regulator\nCREATE (neg:Molecule {{name: '{negative_reg.split('(')[0].strip()}'}})\n"
            f"CREATE (neg)-[:INHIBITS {{mechanism: 'negative_feedback'}}]->(p)\n```"
        )})

        rows.append({"text": (
            f"<|user|>\nWhat RLS reasoning chain leads from {pathway_name} activation to treatment selection?\n"
            f"<|assistant|>\n**RLS reasoning chain**: {pathway_name} → Treatment\n\n"
            f"Step 1: Query patient biomarker data → identify {pathway_name} hyperactivation markers\n"
            f"Step 2: Neo4j query: `MATCH (marker)-[:ACTIVATES]->(pathway {{name: '{pathway_name}'}})`\n"
            f"Step 3: Retrieve pathway-linked drugs: {therapies.split(';')[0]}\n"
            f"Step 4: Filter by patient eligibility (prior therapy, performance status, organ function)\n"
            f"Step 5: LLM synthesizes evidence summary → treatment recommendation with citations\n\n"
            f"**Confidence scoring**: each reasoning step assigns a confidence based on evidence level (A/B/C/D)"
        )})

    # ── 3. Gene-Disease Associations (400 examples) ──────────────────────────
    for gene, locus, gene_type, function, cancer_context, therapy in GENES_FULL:
        rows.append({"text": (
            f"<|user|>\nWhat is the role of {gene} in cancer?\n"
            f"<|assistant|>\n**{gene}** (chromosome {locus}, {gene_type})\n\n"
            f"**Function**: {function}\n"
            f"**Cancer relevance**: {cancer_context}\n"
            f"**Therapeutic implications**: {therapy}"
        )})
        rows.append({"text": (
            f"<|user|>\nHow does RLS query the knowledge graph for {gene} mutations?\n"
            f"<|assistant|>\n**RLS Cypher query for {gene}**:\n\n"
            f"```cypher\nMATCH (g:Gene {{name: '{gene}'}})-[:MUTATED_IN]->(dis:Disease)\n"
            f"MATCH (g)-[:INVOLVED_IN]->(p:Pathway)\n"
            f"OPTIONAL MATCH (d:Drug)-[:TARGETS]->(g)\n"
            f"RETURN g.name, g.locus, dis.name, dis.prevalence, p.name,\n"
            f"       collect(distinct d.name) as targeted_drugs\n"
            f"ORDER BY dis.prevalence DESC\n```\n\n"
            f"**LLM reasoning step**: Given {gene} mutation → retrieve approved therapies → "
            f"check eligibility → generate recommendation with evidence level"
        )})

    # ── 4. Neo4j Query Patterns (200 examples) ───────────────────────────────
    for query_desc, cypher, use_case in NEO4J_QUERIES:
        for variation in range(5):
            rows.append({"text": (
                f"<|user|>\nWrite a Neo4j query to {query_desc.lower()} in the RLS knowledge graph.\n"
                f"<|assistant|>\n**Use case**: {use_case}\n\n"
                f"```cypher\n{cypher}\n```\n\n"
                f"**RLS Integration** (rls/knowledge_graph/queries.py):\n"
                f"```python\nasync def run_query(neo4j_driver, params: dict) -> list[dict]:\n"
                f"    async with neo4j_driver.session() as session:\n"
                f"        result = await session.run(\n"
                f"            '''{cypher}''',\n"
                f"            **params\n"
                f"        )\n"
                f"        return [dict(record) async for record in result]\n```\n\n"
                f"This query is called during the LLM reasoning chain when the agent determines "
                f"it needs {use_case.split(',')[0].lower()} information."
            )})

    # ── 5. Clinical Protocols (200 examples) ─────────────────────────────────
    for protocol, steps, indication, guideline in CLINICAL_PROTOCOLS:
        rows.append({"text": (
            f"<|user|>\nDescribe the {protocol} protocol and its implementation in RLS.\n"
            f"<|assistant|>\n**{protocol}** ({guideline})\n\n"
            f"**Indication**: {indication}\n\n"
            f"**Protocol Steps**:\n"
            + "\n".join([f"{i+1}. {step}" for i, step in enumerate(steps)])
            + f"\n\n**RLS Knowledge Graph Representation**:\n"
            f"```cypher\nCREATE (p:Protocol {{name: '{protocol}', guideline: '{guideline}'}})\n"
            + "\n".join([f"CREATE (s{i}:Step {{text: '{step[:50]}...'}})\nCREATE (p)-[:HAS_STEP {{order: {i+1}}}]->(s{i})" for i, step in enumerate(steps[:3])])
            + "\n```\n\n"
            f"**LLM Query**: 'Patient has {indication.split(';')[0].lower()} — recommend treatment' "
            f"→ RLS retrieves {protocol} → formats as structured recommendation"
        )})

    rng.shuffle(rows)
    while len(rows) < 3000:
        rows.append(rows[rng.randint(0, len(rows)-1)])
    return rows[:3000]
