# Pharmacovigilance Advisory System

### Task-Partitioned Joint Transformer Entity & Relation Extraction with Multi-Backbone Ensembling and Knowledge-Graph Evidence Fusion for Drug Safety

An end-to-end pharmacovigilance system that extracts drug–disease (`CAUSES`, `TREATS`, `ASSOCIATED`) relationships from biomedical literature, combines top biomedical encoders via a zero-retraining **Bio-Ensemble**, fuses literature triples with curated drug-safety databases (SIDER + OnSIDES) in a Neo4j knowledge graph, and serves explainable suitability verdicts, severity-ranked side effects, and safer alternatives through a FastAPI + React web interface.











## 1. Overview

Adverse drug reactions (ADRs) are a major cause of preventable clinical harm, and much of the evidence about them sits inside unstructured biomedical text. This project automates literature extraction and fuses it with structured drug-safety databases to answer:

> **"Is drug _X_ suitable for condition _Y_ — and if not, what are safer alternatives?"**

The system operates in four stages:

| Stage | What It Does |
|---|---|
| **1. Extraction & Ensembling** | A task-partitioned shared Transformer encoder (with `ner_gate`/`re_gate`, residual subword pooling + `token_mean` CRF, and entity-type/distance-aware RE) is trained across **5 backbones** on three merged biomedical corpora (**6,089** deduplicated records) and combined into a zero-retraining **Bio-Ensemble** (`PubMedBERT + SciBERT + BioBERT`). |
| **2. Knowledge Fusion** | SIDER and OnSIDES (**28.9M rows**) are loaded into PostgreSQL; drug–side-effect links, gold-annotated `CAUSES_CONDITION` / `TREATS_CONDITION` / `ASSOCIATED_WITH` triples, and model-predicted relations are unified in a Neo4j knowledge graph. |
| **3. Evidence-Fusion Reasoning** | A priority-ordered reasoning engine combines curated clinical indications, human-annotated triples, model predictions, and SIDER/OnSIDES severity + boxed-warning data into suitability verdicts, ranked side effects, and safer alternatives. |
| **4. Explainability & Delivery** | Every verdict includes provenance badges, factor-level score breakdowns, entity-highlighted source sentences, and plain-language explanations served via FastAPI (with Redis caching) and React. |

## 2. Key Results

| Metric / Component | Final Verified Result |
|---|---|
| **Best Overall Model (`Bio-Ensemble`)** | **NER F1 0.881** (Acc **0.972**, P 0.871, R 0.891) · **RE F1 0.876** (Acc 0.876) · **E2E F1 0.619** (P 0.594, R 0.647) |
| **Best Single Backbone (`PubMedBERT`)** | **NER F1 0.871** (Acc **0.970**, R 0.888) · **RE F1 0.871** (Acc 0.870) · **E2E F1 0.615** (P 0.581, R 0.654) |
| **Per-Corpus Highlights (`Bio-Ensemble`)** | **ADE**: RE F1 **0.984**, E2E F1 **0.747** · **BC5CDR**: NER F1 **0.893** (Acc 0.978), RE F1 **0.881** · **BioRED**: NER F1 **0.853**, RE F1 **0.835** |
| **Unified Leakage-Free Corpus** | **6,089** deduplicated records (4,872 train / 609 val / 608 test), **0** shared PMIDs, **0** shared texts across splits; **6** entity types, **4** relation classes (`NONE`, `CAUSES`, `ASSOCIATED`, `TREATS`) |
| **Structured Knowledge Base (PostgreSQL)** | **12** source tables, **28,925,598** rows (SIDER + OnSIDES) |
| **Knowledge Graph (Neo4j)** | **14,740** nodes (3,351 Drugs, 6,123 SideEffects, 5,266 Diseases) and **184,494** relationships |

## 3. System Architecture

```mermaid
flowchart LR
    subgraph Text["1. Biomedical Text Corpora (6,089 Deduplicated Records)"]
        A1[BC5CDR<br/>1,500 abstracts] --> P
        A2[BioRED<br/>396 abstracts] --> P
        A3[ADE Corpus<br/>4,193 sentences] --> P
        P["String-Matched ADE Spans,<br/>60-Token Proximity Expansion,<br/>PubMed-ID Grouped Split (0 Leakage)"]
    end

    subgraph NLP["2. Task-Partitioned Joint NER + RE & Bio-Ensemble"]
        J["5 Backbones Benchmarked<br/>(BERT, RoBERTa, BioBERT, SciBERT, PubMedBERT)<br/>Feature Gates + Subword Pool CRF + Type/Dist RE"]
        E["Zero-Retraining Bio-Ensemble<br/>(PubMedBERT 45% + SciBERT 30% + BioBERT 25%)"]
        J --> E
    end

    P --> J
    E -->|Model-Predicted Relations<br/>CAUSES / TREATS / ASSOCIATED| G
    P -->|Gold Triples<br/>9,505 unique drug-disease| G

    subgraph KB["3. Structured Safety Data (28.9M Rows)"]
        S1[SIDER<br/>Frequencies & ATC] --> PG[(PostgreSQL 15)]
        S2[OnSIDES<br/>FDA Labels & Boxed Warnings] --> PG
    end

    PG -->|158,095 Side-Effect Pairs| G[(Neo4j 5.18<br/>Knowledge Graph<br/>14,740 Nodes / 184,494 Edges)]

    subgraph Advisory["4. Evidence Fusion, Explainability & Delivery"]
        C[Curated Clinical<br/>Indication Reference] --> R
        G --> R["Evidence-Fusion &<br/>Severity Ranking Engine"]
        PG -->|Frequencies &<br/>Boxed Warnings| R
        R --> X["Explainability Layer<br/>(Score Breakdown + Highlighted Snippets)"]
        X --> API["FastAPI v2<br/>/analyze + Redis Cache"]
        API --> UI["React Frontend<br/>(Verdicts, Badges, Alternatives)"]
    end
```

All backend services run in Docker Compose: GPU-enabled PyTorch/FastAPI container, PostgreSQL 15, Neo4j 5.18, and Redis 7.

## 4. Datasets

### 4.1 Unified Biomedical Text Corpora

| Corpus | Content | Unified Relation Mapping |
|---|---|---|
| **BC5CDR** | PubMed abstracts annotated with chemicals, diseases, and `CID` links | `CID` → `CAUSES` |
| **BioRED** | PubMed abstracts with 6 entity types and rich biomedical relations | Chemical–Disease `Positive_Correlation` → `CAUSES`; `Negative_Correlation` → `TREATS`; other relations → `ASSOCIATED` |
| **ADE Corpus** | Medical case-report sentences with drug → adverse-effect pairs | `ADVERSE` → `CAUSES` |

**Preprocessing Upgrades:**
- Replaced broken abstract-level ADE offsets with word-boundary-aware sentence string matching and merged all pairs per `(PMID, sentence)` into a single record (recovering 4,193 deduplicated ADE records).
- Bounded document-level concept-to-mention expansion to `max_token_dist = 60` tokens (keeping the closest mention pair as fallback) to eliminate noisy cross-abstract distractors.
- Deduplicated identical normalized texts and split 80 / 10 / 10 grouped by PubMed ID (`group_id`), verified at **0 shared PMIDs and 0 identical texts** across splits.

| Split | BC5CDR | BioRED | ADE Corpus | **Total** |
|---|---:|---:|---:|---:|
| Train | 1,209 | 313 | 3,350 | **4,872** |
| Validation | 145 | 46 | 418 | **609** |
| Test | 146 | 37 | 425 | **608** |
| **Total** | **1,500** | **396** | **4,193** | **6,089** |

**Label Space:**
- **NER (13 BIO tags):** `O`, plus `B-` / `I-` for `Chemical`, `Disease`, `Gene`, `Organism`, `Variant`, `CellLine`.
- **RE (4 classes):** `NONE`, `ASSOCIATED`, `CAUSES`, `TREATS`.

### 4.2 Structured Drug-Safety Data (PostgreSQL)

- **SIDER:** Drug names, ATC codes, MedDRA Preferred Term side effects, and placebo-excluded upper-bound frequencies.
- **OnSIDES:** FDA product labels, label-extracted adverse effects (`28.1M` rows), boxed warning flags, and RxNorm/MedDRA vocabularies.

## 5. Task-Partitioned Joint NER + RE Model & Bio-Ensemble

```
                        Input Tokens (max_length = 512)
                                       │
                        ┌──────────────▼──────────────┐
                        │     Transformer Encoder     │ (BERT / RoBERTa / BioBERT / SciBERT / PubMedBERT)
                        │   (Gradient Checkpointing)  │
                        └──────────────┬──────────────┘
                        ┌──────────────┴──────────────┐
                        ▼                             ▼
           ner_gate (Sigmoid Filter)      re_gate (Sigmoid Filter)
                        │                             │
      First+Mean Subword Pooling         [ent1; ent2; ent1*ent2; |ent1-ent2|;
      → Residual LayerNorm-GELU           between_ctx; CLS; type1; type2; dist]
      → Linear → token_mean CRF          → 2-Layer LayerNorm-GELU MLP (LS=0.03)
      → 13 BIO Tags                      → { NONE, ASSOCIATED, CAUSES, TREATS }
```

| Component | Configuration |
|---|---|
| **Feature Gating** | Learned `ner_gate` and `re_gate` sigmoid masks separating NER boundary cues from RE semantics |
| **NER Head** | `0.5 * (first_subword + mean_subword)` + residual LayerNorm–GELU projection + `token_mean` CRF |
| **RE Head** | `[ent1; ent2; ent1*ent2; \|ent1-ent2\|; between_ctx; CLS; type1(32d); type2(32d); dist_bucket(32d)]` + 2-layer MLP with label smoothing (`0.03`) |
| **Loss & Optimization** | `L = L_NER + 2.5 * L_RE`, AdamW (`lr=2e-5` encoder, `head_lr=1e-4` heads), cosine warmup, 10 epochs (`patience=3`) |
| **6 GB VRAM Settings** | `batch_size=4`, `grad_accum=2` (effective batch 8), FP16 AMP, `max_length=512` with gradient checkpointing |
| **Bio-Ensemble** | Zero-retraining sequential GPU fusion: `0.45 * PubMedBERT + 0.30 * SciBERT + 0.25 * BioBERT` (word-aligned NER emission averaging + CRF decoding; soft-voted RE and E2E probabilities) |

## 6. Experimental Results (Held-Out Test Set: 608 Records)

### 6.1 Named Entity Recognition (NER)

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| BERT-base | 0.961 | 0.803 | 0.858 | 0.830 |
| RoBERTa | 0.965 | 0.836 | 0.863 | 0.849 |
| BioBERT | 0.967 | 0.841 | 0.876 | 0.858 |
| SciBERT | 0.966 | 0.842 | 0.868 | 0.855 |
| PubMedBERT | 0.970 | 0.855 | 0.888 | 0.871 |
| **Bio-Ensemble** | **0.972** | **0.871** | **0.891** | **0.881** |

### 6.2 Relation Extraction (RE on Gold Entities)

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| BERT-base | 0.841 | 0.839 | 0.841 | 0.840 |
| RoBERTa | 0.858 | 0.857 | 0.858 | 0.857 |
| BioBERT | 0.858 | 0.858 | 0.858 | 0.858 |
| SciBERT | 0.867 | 0.867 | 0.867 | 0.867 |
| PubMedBERT | 0.870 | 0.871 | 0.870 | 0.871 |
| **Bio-Ensemble** | **0.876** | **0.876** | **0.876** | **0.876** |

### 6.3 Strict End-to-End (E2E) Extraction (Predicted Entities)

| Model | Precision | Recall | F1 |
|---|---:|---:|---:|
| BERT-base | 0.465 | 0.566 | 0.511 |
| RoBERTa | 0.560 | 0.623 | 0.590 |
| BioBERT | 0.556 | 0.610 | 0.582 |
| SciBERT | 0.549 | 0.624 | 0.584 |
| PubMedBERT | 0.581 | **0.654** | 0.615 |
| **Bio-Ensemble** | **0.594** | 0.647 | **0.619** |

### 6.4 Per-Corpus Performance Breakdown (`Bio-Ensemble`)

| Dataset | Test Records | NER Acc | NER F1 | RE Acc | RE F1 | E2E F1 |
|---|---:|---:|---:|---:|---:|---:|
| **ADE** | 425 | 0.960 | 0.878 | **0.985** | **0.984** | **0.747** |
| **BC5CDR** | 146 | **0.978** | **0.893** | 0.881 | 0.881 | 0.603 |
| **BioRED** | 37 | 0.963 | 0.853 | 0.836 | 0.835 | 0.584 |
| **Overall** | **608** | **0.972** | **0.881** | **0.876** | **0.876** | **0.619** |

## 7. Knowledge Base & Knowledge Graph

### 7.1 PostgreSQL Knowledge Base (28,925,598 Source Rows)

| Table | Source | Rows |
|---|---|---:|
| `sider_drug_names` | SIDER | 1,430 |
| `sider_drug_atc` | SIDER | 1,560 |
| `sider_side_effects` | SIDER | 309,849 |
| `sider_side_effect_freq` | SIDER | 291,632 |
| `onsides_product_label` | OnSIDES | 59,515 |
| `onsides_product_adverse_effect` | OnSIDES | 28,126,418 |
| `onsides_product_to_rxnorm` | OnSIDES | 94,608 |
| `onsides_vocab_meddra` | OnSIDES | 7,177 |
| `onsides_vocab_rxnorm_ingredient` | OnSIDES | 2,562 |
| `onsides_vocab_rxnorm_ingredient_to_product` | OnSIDES | 11,590 |
| `onsides_vocab_rxnorm_product` | OnSIDES | 18,594 |
| `onsides_high_confidence` | OnSIDES | 663 |
| **Total (12 tables)** | **SIDER + OnSIDES** | **28,925,598** |

### 7.2 Neo4j Knowledge Graph (14,740 Nodes · 184,494 Relationships)

| Node / Relationship | Count | Source |
|---|---:|---|
| `(:Drug)` / `(:SideEffect)` / `(:Disease)` | 3,351 / 6,123 / 5,266 | SIDER + Text Corpora |
| `(Drug)-[:CAUSES]->(SideEffect)` | 158,095 | SIDER (MedDRA PT) |
| `(Drug)-[:CAUSES_CONDITION]->(Disease)` | 9,292 | Gold Annotations |
| `(Drug)-[:ASSOCIATED_WITH]->(Disease)` | 1,217 | Gold Annotations |
| `(Drug)-[:TREATS_CONDITION]->(Disease)` | 203 | Gold Annotations (BioRED) |
| `(Drug)-[:MODEL_PREDICTED]->(Disease)` | 15,687 | Extracted Model Predictions |

## 8. Reasoning, Explainability, API & Frontend

- **6-Tier Evidence-Fusion Verdicts (`models/suitability.py`)**: Curated Clinical Reference → Unknown Check → Gold `MIXED_EVIDENCE` / `TREATS` / `CAUSES` → Model Directional `TREATS` / `CAUSES` → `ASSOCIATION_ONLY` → `NO_DIRECT_EVIDENCE`.
- **Multi-Source Severity Ranking (`models/severity_scoring.py`, `models/ranking_engine.py`)**: Combines SIDER frequency weights (`Common=3`, `Occasional=2`, `Rare=1`) with OnSIDES FDA label prevalence and `boxed_warning` bonuses.
- **Alternative-Drug Suggestion (`models/alternative_drugs.py`)**: Ranks SIDER/OnSIDES-verified candidates by `(evidence_tier, boxed_warning_count, burden_score)` while excluding causal drugs.
- **FastAPI v2 (`api/main.py`)**: Exposes `GET /health`, `POST /analyze` (with Redis caching), `GET /drug/{drug}/side-effects`, and `GET /disease/{disease}/alternatives`.
- **React UI (`frontend/src/App.js`)**: Renders color-coded verdicts, provenance/confidence badges, factor-level score breakdowns, boxed-warning side-effect pills, ranked alternatives, entity-highlighted evidence snippets, and expandable plain-language explanations.

## 9. Setup & Reproduction

```bash
# 1. Start Docker services (GPU NLP container, PostgreSQL, Neo4j, Redis)
docker compose up -d
docker exec -it text_analytics_nlp bash

# 2. Preprocess corpora & verify zero leakage
cd /workspace/scripts
python preprocess_bc5cdr.py && python preprocess_biored.py && python preprocess_ade.py
python merge_datasets.py && python build_label_maps.py && python sanity_check.py

# 3. Train & evaluate all 5 backbones (6GB VRAM safe) + run Bio-Ensemble
python smoke_test.py
nohup bash run_all_experiments.sh > /workspace/logs/run_all.log 2>&1 &
python evaluate_ensemble.py
python generate_metrics_images.py

# 4. Populate Knowledge Graph & start web app
python extract_disease_associations.py && python load_disease_associations.py
python generate_model_predictions.py --model_key pubmedbert --threshold 0.70
python load_model_predictions_to_neo4j.py && python generate_data_tables.py

# Backend (inside container): cd /workspace && uvicorn api.main:app --host 0.0.0.0 --port 8000
# Frontend (on host):         cd frontend && npm install && npm start
```

## 10. Limitations & Future Work

- **Exact-string entity matching:** Entity names are matched after lowercasing rather than normalized to RxNorm/MeSH concept IDs; brand names may be missed.
- **ATC-class alternative filtering:** `sider_drug_atc` is loaded in PostgreSQL and ready to be integrated for therapeutically equivalent alternative filtering.
- **Sparse literature `TREATS` coverage:** Only 203 unique gold drug–disease `TREATS` triples appear in BioRED; integrating dedicated indication resources (e.g., DrugCentral/RxNorm) and a quantitative advisory benchmark will further strengthen clinical recall.

## 11. Disclaimer

This system is an academic research prototype developed for pharmacovigilance text mining and knowledge-graph reasoning. Its outputs are generated automatically from literature and public databases and **must not be used as medical advice**.
