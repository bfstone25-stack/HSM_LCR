// Neo4j RLS Knowledge Graph — 药物/通路/基因/适应症初始化
// 数据来源: training/datasets/rls_data.py
// 使用方式: cypher-shell -u neo4j -p password --file rls_init.cypher

// 清除旧数据 (幂等)
MATCH (n) DETACH DELETE n;

// ── 约束 ──────────────────────────────────────────────────────────────────────
CREATE CONSTRAINT drug_name IF NOT EXISTS FOR (d:Drug) REQUIRE d.name IS UNIQUE;
CREATE CONSTRAINT pathway_name IF NOT EXISTS FOR (p:Pathway) REQUIRE p.name IS UNIQUE;
CREATE CONSTRAINT gene_name IF NOT EXISTS FOR (g:Gene) REQUIRE g.name IS UNIQUE;
CREATE CONSTRAINT condition_name IF NOT EXISTS FOR (c:Condition) REQUIRE c.name IS UNIQUE;

// ── 药物节点 (25种) ───────────────────────────────────────────────────────────
CREATE (:Drug {name:"Metformin", drug_class:"Biguanide", primary_target:"AMPK/Complex I",
  mechanism:"activates AMPK by inhibiting mitochondrial Complex I → reduces hepatic gluconeogenesis",
  side_effects:"GI upset, lactic acidosis (rare), B12 deficiency"});

CREATE (:Drug {name:"Atorvastatin", drug_class:"Statin", primary_target:"HMG-CoA reductase",
  mechanism:"competitive inhibitor → reduces cholesterol synthesis → upregulates LDL-R",
  side_effects:"myopathy, elevated LFTs, rhabdomyolysis (rare)"});

CREATE (:Drug {name:"Lisinopril", drug_class:"ACE inhibitor", primary_target:"ACE/RAAS",
  mechanism:"blocks angiotensin I→II conversion → reduces vasoconstriction, aldosterone",
  side_effects:"dry cough (10-15%), angioedema, hyperkalemia"});

CREATE (:Drug {name:"Warfarin", drug_class:"VKA anticoagulant", primary_target:"VKORC1",
  mechanism:"inhibits vitamin K epoxide reductase → depletes factors II, VII, IX, X",
  side_effects:"bleeding, narrow TI, drug/food interactions"});

CREATE (:Drug {name:"Fluoxetine", drug_class:"SSRI", primary_target:"SERT",
  mechanism:"blocks serotonin reuptake → desensitizes 5-HT1A autoreceptors over 2-4 weeks",
  side_effects:"sexual dysfunction, nausea, insomnia, CYP2D6 inhibitor"});

CREATE (:Drug {name:"Adalimumab", drug_class:"Anti-TNFα mAb", primary_target:"TNF-α",
  mechanism:"neutralizes soluble/membrane TNF-α → reduces NF-κB → decreases IL-1, IL-6",
  side_effects:"infection risk, TB reactivation, injection site reactions"});

CREATE (:Drug {name:"Omeprazole", drug_class:"PPI", primary_target:"H+/K+-ATPase",
  mechanism:"irreversible prodrug binding to parietal cell proton pump → >95% acid reduction",
  side_effects:"hypomagnesemia, C. diff risk, B12 deficiency with long-term use"});

CREATE (:Drug {name:"Albuterol", drug_class:"SABA β2-agonist", primary_target:"β2-adrenergic receptor",
  mechanism:"activates adenylyl cyclase → ↑cAMP → PKA → bronchial smooth muscle relaxation",
  side_effects:"tachycardia, hypokalemia, tremor"});

CREATE (:Drug {name:"Ibuprofen", drug_class:"Non-selective NSAID", primary_target:"COX-1/COX-2",
  mechanism:"inhibits prostaglandin synthesis → reduced pain, inflammation, fever",
  side_effects:"GI ulceration, renal toxicity, cardiovascular risk with long-term use"});

CREATE (:Drug {name:"Insulin glargine", drug_class:"Basal insulin analog", primary_target:"Insulin receptor",
  mechanism:"A21Gly + 2xArg-B → microprecipitate at pH7.4 → flat 24h profile",
  side_effects:"hypoglycemia, injection site lipohypertrophy"});

CREATE (:Drug {name:"Osimertinib", drug_class:"3rd-gen EGFR TKI", primary_target:"EGFR (T790M)",
  mechanism:"irreversible covalent binder of EGFR C797 → blocks kinase domain",
  side_effects:"rash, diarrhea, QTc prolongation, interstitial lung disease"});

CREATE (:Drug {name:"Venetoclax", drug_class:"BCL-2 inhibitor", primary_target:"BCL-2",
  mechanism:"BH3 mimetic → displaces pro-apoptotic proteins → cytochrome c release → apoptosis",
  side_effects:"tumor lysis syndrome (ramp-up required), neutropenia"});

CREATE (:Drug {name:"Sotorasib", drug_class:"KRAS G12C inhibitor", primary_target:"KRAS G12C",
  mechanism:"forms covalent bond with mutant Cys12 in GDP-bound state → locks KRAS inactive",
  side_effects:"diarrhea, nausea, hepatotoxicity, arthralgia"});

CREATE (:Drug {name:"Trastuzumab", drug_class:"Anti-HER2 mAb", primary_target:"HER2/ErbB2",
  mechanism:"binds HER2 domain IV → blocks HER2 dimerization + ADCC",
  side_effects:"cardiotoxicity (LVEF monitoring), infusion reactions"});

CREATE (:Drug {name:"Pembrolizumab", drug_class:"Anti-PD-1 mAb", primary_target:"PD-1/PD-L1 axis",
  mechanism:"blocks PD-1 → restores T-cell anti-tumor activity",
  side_effects:"irAEs (colitis, pneumonitis, thyroiditis, hepatitis)"});

CREATE (:Drug {name:"Rivaroxaban", drug_class:"Direct Xa inhibitor", primary_target:"Factor Xa",
  mechanism:"direct active-site inhibitor → blocks thrombin generation",
  side_effects:"bleeding, no specific antidote (andexanet alfa approved)"});

CREATE (:Drug {name:"Tocilizumab", drug_class:"Anti-IL-6R mAb", primary_target:"IL-6R (gp80)",
  mechanism:"blocks IL-6 binding to receptor → reduces STAT3 signaling",
  side_effects:"infection risk, GI perforation, elevated cholesterol"});

CREATE (:Drug {name:"Hydroxyurea", drug_class:"RNR inhibitor", primary_target:"RRM1/RRM2",
  mechanism:"inhibits DNA synthesis → increases HbF expression via HbF gene demethylation",
  side_effects:"myelosuppression, teratogenicity, leg ulcers"});

CREATE (:Drug {name:"Olaparib", drug_class:"PARP inhibitor", primary_target:"PARP1/PARP2",
  mechanism:"traps PARP-DNA complexes → lethal in BRCA1/2-deficient cells (synthetic lethality)",
  side_effects:"nausea, anemia, MDS risk with long-term use"});

CREATE (:Drug {name:"Bortezomib", drug_class:"Proteasome inhibitor", primary_target:"26S proteasome β5",
  mechanism:"blocks proteasomal degradation → accumulates unfolded proteins → ER stress → apoptosis",
  side_effects:"peripheral neuropathy, thrombocytopenia, herpes reactivation"});

CREATE (:Drug {name:"Methotrexate", drug_class:"DHFR inhibitor", primary_target:"DHFR/thymidylate synthase",
  mechanism:"inhibits folate metabolism → reduces purine/pyrimidine synthesis → anti-proliferative",
  side_effects:"hepatotoxicity, mucositis, teratogenicity, myelosuppression"});

CREATE (:Drug {name:"Carbamazepine", drug_class:"Anticonvulsant", primary_target:"Nav1 Na+ channels",
  mechanism:"stabilizes inactive state → reduces repetitive neuronal firing",
  side_effects:"SJS risk (HLA-B*1502), agranulocytosis, CYP3A4 inducer"});

CREATE (:Drug {name:"Amlodipine", drug_class:"CCB dihydropyridine", primary_target:"L-type Ca2+ channels",
  mechanism:"blocks Ca2+ influx in vascular smooth muscle → vasodilation",
  side_effects:"peripheral edema, flushing, reflex tachycardia"});

CREATE (:Drug {name:"Clopidogrel", drug_class:"P2Y12 antagonist", primary_target:"P2Y12 ADP receptor",
  mechanism:"CYP2C19 activation → irreversible P2Y12 block → reduced platelet aggregation",
  side_effects:"bleeding, CYP2C19 polymorphism affects efficacy"});

CREATE (:Drug {name:"Doxorubicin", drug_class:"Anthracycline", primary_target:"Topoisomerase II/DNA",
  mechanism:"intercalates DNA + inhibits TopoII → DSBs + ROS via semiquinone radical",
  side_effects:"cardiotoxicity (cumulative dose-dependent), myelosuppression, alopecia"});

// ── 通路节点 (10条) ───────────────────────────────────────────────────────────
CREATE (:Pathway {name:"PI3K/AKT/mTOR",
  description:"RTK activation → PI3K converts PIP2→PIP3 → AKT phosphorylation → mTORC1 → cell growth/survival",
  tumor_suppressor:"PTEN",
  cancer_relevance:"PIK3CA mutation in 30% breast cancer; PTEN loss in prostate cancer"});

CREATE (:Pathway {name:"RAS/RAF/MEK/ERK",
  description:"Growth factor → RTK → GRB2/SOS → RAS-GTP → RAF → MEK → ERK → transcription factors",
  tumor_suppressor:"NF1/RasGAP",
  cancer_relevance:"KRAS mutation in 30% all cancers; BRAF V600E in 50% melanoma"});

CREATE (:Pathway {name:"Wnt/β-catenin",
  description:"Wnt ligand inhibits destruction complex → β-catenin accumulates → TCF/LEF → MYC, CCND1",
  tumor_suppressor:"APC",
  cancer_relevance:"APC mutation >80% CRC"});

CREATE (:Pathway {name:"Notch",
  description:"Notch ligand → ADAM10/TACE + γ-secretase cleave NICD → HES1, HEY1, MYC transcription",
  tumor_suppressor:"NUMB",
  cancer_relevance:"NOTCH1 mutation in 60% T-ALL"});

CREATE (:Pathway {name:"Hedgehog",
  description:"Hh ligand binds PTCH1 → SMO activates GliA → PTCH1, CCND1, SNAI1 transcription",
  tumor_suppressor:"SUFU",
  cancer_relevance:"PTCH1 loss in 90% basal cell carcinoma"});

CREATE (:Pathway {name:"TGF-β/SMAD",
  description:"TGF-β → TβRII/TβRI → SMAD2/3-SMAD4 complex → nuclear → CDKN2B, SERPINE1",
  tumor_suppressor:"SMAD7",
  cancer_relevance:"SMAD4 loss in 50% pancreatic cancer"});

CREATE (:Pathway {name:"DNA Damage Response",
  description:"DSB → ATM/ATR → CHK1/CHK2 → cell cycle arrest; BRCA1/2 orchestrate homologous recombination",
  tumor_suppressor:"MDM2 (ubiquitinates p53)",
  cancer_relevance:"BRCA1/2 mutation → HR deficiency → PARP inhibitor sensitivity"});

CREATE (:Pathway {name:"mTOR Nutrient Sensing",
  description:"Amino acids → RAG GTPases → mTORC1 lysosomal recruitment → 4EBP1 + S6K1 → translation",
  tumor_suppressor:"TSC1/TSC2",
  cancer_relevance:"mTOR activation in 30% solid tumors via PI3K/PTEN alterations"});

CREATE (:Pathway {name:"NF-κB",
  description:"TNF-α/IL-1β → TRADD/TRAF → IKK → IκBα degradation → p50/p65 nuclear → IL-6, BCL-XL",
  tumor_suppressor:"SOCS proteins, A20",
  cancer_relevance:"constitutive NF-κB in ~70% DLBCL"});

CREATE (:Pathway {name:"JAK/STAT",
  description:"Cytokine → receptor → JAK trans-phosphorylation → STAT SH2 → STAT dimer → nuclear",
  tumor_suppressor:"SOCS1/SOCS3",
  cancer_relevance:"JAK2 V617F in myeloproliferative neoplasms; STAT3 activation in many cancers"});

// ── 关键基因节点 ──────────────────────────────────────────────────────────────
MERGE (:Gene {name:"KRAS", type:"oncogene", chromosome:"12p12.1"});
MERGE (:Gene {name:"BRAF", type:"oncogene", chromosome:"7q34"});
MERGE (:Gene {name:"EGFR", type:"oncogene", chromosome:"7p11.2"});
MERGE (:Gene {name:"HER2", type:"oncogene", chromosome:"17q12"});
MERGE (:Gene {name:"PD-1", type:"immune_checkpoint", chromosome:"2q37.3"});
MERGE (:Gene {name:"BCL-2", type:"anti-apoptotic", chromosome:"18q21.33"});
MERGE (:Gene {name:"PARP1", type:"dna_repair", chromosome:"1q42.12"});
MERGE (:Gene {name:"BRCA1", type:"tumor_suppressor", chromosome:"17q21.31"});
MERGE (:Gene {name:"BRCA2", type:"tumor_suppressor", chromosome:"13q12.3"});
MERGE (:Gene {name:"TP53", type:"tumor_suppressor", chromosome:"17p13.1"});
MERGE (:Gene {name:"PTEN", type:"tumor_suppressor", chromosome:"10q23.31"});
MERGE (:Gene {name:"APC", type:"tumor_suppressor", chromosome:"5q22.2"});
MERGE (:Gene {name:"SMAD4", type:"tumor_suppressor", chromosome:"18q21.2"});
MERGE (:Gene {name:"NF-κB", type:"transcription_factor", chromosome:"4q24"});
MERGE (:Gene {name:"STAT3", type:"transcription_factor", chromosome:"17q21.2"});

// ── 适应症节点 ────────────────────────────────────────────────────────────────
MERGE (:Condition {name:"Type 2 Diabetes"});
MERGE (:Condition {name:"Hypercholesterolemia"});
MERGE (:Condition {name:"Hypertension"});
MERGE (:Condition {name:"VTE/AFib"});
MERGE (:Condition {name:"MDD/OCD"});
MERGE (:Condition {name:"Rheumatoid Arthritis"});
MERGE (:Condition {name:"GERD/PUD"});
MERGE (:Condition {name:"Asthma/COPD"});
MERGE (:Condition {name:"Pain/Inflammation"});
MERGE (:Condition {name:"NSCLC"});
MERGE (:Condition {name:"CLL/AML"});
MERGE (:Condition {name:"Breast Cancer"});
MERGE (:Condition {name:"Melanoma"});
MERGE (:Condition {name:"Multiple Myeloma"});
MERGE (:Condition {name:"Sickle Cell Disease"});
MERGE (:Condition {name:"Epilepsy"});
MERGE (:Condition {name:"Colorectal Cancer"});

// ── 药物→适应症关系 ───────────────────────────────────────────────────────────
MATCH (d:Drug {name:"Metformin"}), (c:Condition {name:"Type 2 Diabetes"})
  CREATE (d)-[:TREATS {evidence:"first-line", guideline:"ADA"}]->(c);

MATCH (d:Drug {name:"Atorvastatin"}), (c:Condition {name:"Hypercholesterolemia"})
  CREATE (d)-[:TREATS {evidence:"first-line", guideline:"ACC/AHA"}]->(c);

MATCH (d:Drug {name:"Lisinopril"}), (c:Condition {name:"Hypertension"})
  CREATE (d)-[:TREATS {evidence:"first-line", guideline:"JNC"}]->(c);

MATCH (d:Drug {name:"Warfarin"}), (c:Condition {name:"VTE/AFib"})
  CREATE (d)-[:TREATS {evidence:"established"}]->(c);

MATCH (d:Drug {name:"Fluoxetine"}), (c:Condition {name:"MDD/OCD"})
  CREATE (d)-[:TREATS {evidence:"first-line", guideline:"APA"}]->(c);

MATCH (d:Drug {name:"Adalimumab"}), (c:Condition {name:"Rheumatoid Arthritis"})
  CREATE (d)-[:TREATS {evidence:"FDA-approved"}]->(c);

MATCH (d:Drug {name:"Osimertinib"}), (c:Condition {name:"NSCLC"})
  CREATE (d)-[:TREATS {evidence:"FDA-approved", biomarker:"EGFR T790M"}]->(c);

MATCH (d:Drug {name:"Sotorasib"}), (c:Condition {name:"NSCLC"})
  CREATE (d)-[:TREATS {evidence:"FDA-approved", biomarker:"KRAS G12C"}]->(c);

MATCH (d:Drug {name:"Venetoclax"}), (c:Condition {name:"CLL/AML"})
  CREATE (d)-[:TREATS {evidence:"FDA-approved"}]->(c);

MATCH (d:Drug {name:"Trastuzumab"}), (c:Condition {name:"Breast Cancer"})
  CREATE (d)-[:TREATS {evidence:"FDA-approved", biomarker:"HER2+"}]->(c);

MATCH (d:Drug {name:"Pembrolizumab"}), (c:Condition {name:"Melanoma"})
  CREATE (d)-[:TREATS {evidence:"FDA-approved"}]->(c);

MATCH (d:Drug {name:"Olaparib"}), (c:Condition {name:"Breast Cancer"})
  CREATE (d)-[:TREATS {evidence:"FDA-approved", biomarker:"BRCA1/2 mutation"}]->(c);

MATCH (d:Drug {name:"Bortezomib"}), (c:Condition {name:"Multiple Myeloma"})
  CREATE (d)-[:TREATS {evidence:"FDA-approved"}]->(c);

MATCH (d:Drug {name:"Hydroxyurea"}), (c:Condition {name:"Sickle Cell Disease"})
  CREATE (d)-[:TREATS {evidence:"FDA-approved"}]->(c);

MATCH (d:Drug {name:"Carbamazepine"}), (c:Condition {name:"Epilepsy"})
  CREATE (d)-[:TREATS {evidence:"first-line"}]->(c);

MATCH (d:Drug {name:"Doxorubicin"}), (c:Condition {name:"Breast Cancer"})
  CREATE (d)-[:TREATS {evidence:"FDA-approved"}]->(c);

// ── 药物→基因靶点关系 ─────────────────────────────────────────────────────────
MATCH (d:Drug {name:"Sotorasib"}), (g:Gene {name:"KRAS"})
  CREATE (d)-[:TARGETS {binding:"covalent", specificity:"G12C mutant only"}]->(g);

MATCH (d:Drug {name:"Osimertinib"}), (g:Gene {name:"EGFR"})
  CREATE (d)-[:TARGETS {binding:"irreversible covalent", specificity:"T790M mutant"}]->(g);

MATCH (d:Drug {name:"Trastuzumab"}), (g:Gene {name:"HER2"})
  CREATE (d)-[:TARGETS {binding:"monoclonal antibody", domain:"domain IV"}]->(g);

MATCH (d:Drug {name:"Pembrolizumab"}), (g:Gene {name:"PD-1"})
  CREATE (d)-[:TARGETS {binding:"monoclonal antibody"}]->(g);

MATCH (d:Drug {name:"Venetoclax"}), (g:Gene {name:"BCL-2"})
  CREATE (d)-[:TARGETS {binding:"BH3 mimetic", mechanism:"synthetic lethality"}]->(g);

MATCH (d:Drug {name:"Olaparib"}), (g:Gene {name:"PARP1"})
  CREATE (d)-[:TARGETS {binding:"PARP trapping", mechanism:"synthetic lethality with BRCA"}]->(g);

MATCH (d:Drug {name:"Adalimumab"}), (g:Gene {name:"NF-κB"})
  CREATE (d)-[:INHIBITS_PATHWAY {indirect:true, via:"TNF-α neutralization"}]->(g);

// ── 药物→通路关系 ─────────────────────────────────────────────────────────────
MATCH (d:Drug {name:"Sotorasib"}), (p:Pathway {name:"RAS/RAF/MEK/ERK"})
  CREATE (d)-[:INHIBITS {mechanism:"KRAS G12C covalent block → downstream inhibition"}]->(p);

MATCH (d:Drug {name:"Olaparib"}), (p:Pathway {name:"DNA Damage Response"})
  CREATE (d)-[:INHIBITS {mechanism:"PARP trapping → synthetic lethality in BRCA-deficient cells"}]->(p);

MATCH (d:Drug {name:"Bortezomib"}), (p:Pathway {name:"NF-κB"})
  CREATE (d)-[:INHIBITS {mechanism:"proteasome block → IκBα accumulation → NF-κB inhibition"}]->(p);

MATCH (d:Drug {name:"Adalimumab"}), (p:Pathway {name:"NF-κB"})
  CREATE (d)-[:INHIBITS {mechanism:"TNF-α neutralization → reduced NF-κB activation"}]->(p);

// ── BRCA相互作用 (合成致死) ───────────────────────────────────────────────────
MATCH (g1:Gene {name:"BRCA1"}), (g2:Gene {name:"PARP1"})
  CREATE (g1)-[:SYNTHETIC_LETHAL_WITH {context:"HR-deficient tumors"}]->(g2);

MATCH (g1:Gene {name:"BRCA2"}), (g2:Gene {name:"PARP1"})
  CREATE (g1)-[:SYNTHETIC_LETHAL_WITH {context:"HR-deficient tumors"}]->(g2);

// ── 通路相互影响 ──────────────────────────────────────────────────────────────
MATCH (p1:Pathway {name:"PI3K/AKT/mTOR"}), (p2:Pathway {name:"mTOR Nutrient Sensing"})
  CREATE (p1)-[:ACTIVATES {node:"mTORC1", context:"growth factor signaling"}]->(p2);

MATCH (p1:Pathway {name:"RAS/RAF/MEK/ERK"}), (p2:Pathway {name:"PI3K/AKT/mTOR"})
  CREATE (p1)-[:CROSSTALK {mechanism:"RAS can activate PI3K directly via p110α"}]->(p2);

RETURN "RLS Knowledge Graph initialized: 25 drugs, 10 pathways, 15 genes, 17 conditions" AS status;
