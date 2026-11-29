"""Zero-retraining Biomedical Ensemble Evaluator + Per-Corpus Benchmark Breakdown.

Combines already-trained biomedical checkpoints (PubMedBERT + SciBERT + BioBERT)
sequentially on GPU (100% OOM-safe on 6GB VRAM):
  * Pass 1: Word-aligned NER emission ensembling + CRF decoding, plus gold-span RE probability ensembling.
  * Pass 2: End-to-End (E2E) RE probability ensembling over the ensemble-predicted NER spans.
  * Per-Corpus Breakdown: Reports NER, RE, and E2E metrics separately for ADE, BC5CDR, BioRED, and Overall.
  * Updates results/model_comparison.csv with the 'Bio-Ensemble' row and renders
    results/figures/per_corpus_table.png.
"""
import argparse
import copy
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from seqeval.metrics import precision_score, recall_score, f1_score as seq_f1_score  # noqa: E402
from sklearn.metrics import accuracy_score, precision_recall_fscore_support  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "models"))
import pv_config as cfg  # noqa: E402
from dataset import build_entity_type2id  # noqa: E402
from evaluation import bio_to_spans  # noqa: E402
from joint_model import JointNERREModel  # noqa: E402
from pair_utils import candidate_pairs, gold_relation_set, token_distance, distance_bucket, type_pair_key, NONE_LABEL  # noqa: E402

CSV_COLUMNS = ["model_name", "model_key", "backbone",
               "ner_accuracy", "ner_precision", "ner_recall", "ner_f1",
               "re_accuracy", "re_precision", "re_recall", "re_f1",
               "e2e_precision", "e2e_recall", "e2e_f1"]


def load_tokenizer(backbone):
    try:
        return AutoTokenizer.from_pretrained(backbone, add_prefix_space=True)
    except TypeError:
        return AutoTokenizer.from_pretrained(backbone)


def tokenize_records(records, tokenizer, max_length):
    """Pre-tokenizes records and computes word->subword spans for one backbone."""
    encoded = []
    for r in records:
        enc = tokenizer(r["tokens"], is_split_into_words=True, truncation=True, max_length=max_length)
        word_ids = enc.word_ids()
        first_sub, last_sub = {}, {}
        for sub_idx, w_id in enumerate(word_ids):
            if w_id is None:
                continue
            first_sub.setdefault(w_id, sub_idx)
            last_sub[w_id] = sub_idx + 1
        n_vis = 0
        while n_vis in first_sub:
            n_vis += 1
        encoded.append({
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "word_first": [first_sub[w] for w in range(n_vis)],
            "word_spans": [(first_sub[w], last_sub[w]) for w in range(n_vis)],
            "n_visible": n_vis,
        })
    return encoded


def build_shared_gold_pairs(records, min_visible, label_maps, neg_ratio=2.5, max_eval_pairs=128, seed=42):
    """Builds identical deterministic gold-span candidate pairs shared across all ensemble models."""
    type_pairs = label_maps.get("re_type_pairs", [])
    re_label2id = label_maps["re_label2id"]
    type2id = build_entity_type2id(label_maps["ner_label2id"])
    shared = []
    for idx, r in enumerate(records):
        n_vis = min_visible[idx]
        cands = candidate_pairs(r, type_pairs, max_word=n_vis, max_token_dist=60)
        pos = [c for c in cands if c[2] != NONE_LABEL]
        neg = [c for c in cands if c[2] == NONE_LABEL]
        rng = random.Random(seed + idx)
        max_pos = max(1, int(round(max_eval_pairs / (1.0 + neg_ratio))))
        pos_chosen = rng.sample(pos, max_pos) if len(pos) > max_pos else pos
        rem = max(1, max_eval_pairs - len(pos_chosen))
        target_neg = max(1, int(round(neg_ratio * max(len(pos_chosen), 1))))
        n_neg = min(len(neg), rem, target_neg)
        neg_chosen = rng.sample(neg, n_neg) if n_neg > 0 else []
        chosen = pos_chosen + neg_chosen

        items = []
        for a, b, label in chosen:
            items.append((
                a["token_start"], a["token_end"], b["token_start"], b["token_end"],
                re_label2id.get(label, re_label2id[NONE_LABEL]),
                (type2id.get(a["type"], 0), type2id.get(b["type"], 0)),
                distance_bucket(token_distance(a, b)),
            ))
        shared.append(items)
    return shared


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def score_subset(indices, records, true_ner, pred_ner, gold_re_true, gold_re_probs,
                 e2e_meta_all, e2e_probs_all, id2re, e2e_threshold=0.50):
    sub_true_ner = [true_ner[i] for i in indices]
    sub_pred_ner = [pred_ner[i] for i in indices]
    ner_acc = accuracy_score([t for s in sub_true_ner for t in s], [t for s in sub_pred_ner for t in s])
    ner_p = precision_score(sub_true_ner, sub_pred_ner, zero_division=0)
    ner_r = recall_score(sub_true_ner, sub_pred_ner, zero_division=0)
    ner_f1 = seq_f1_score(sub_true_ner, sub_pred_ner, zero_division=0)

    t_re, p_re = [], []
    for i in indices:
        if gold_re_probs[i] is not None and len(gold_re_true[i]) > 0:
            t_re.extend(gold_re_true[i])
            p_re.extend(gold_re_probs[i].argmax(dim=-1).tolist())
    if t_re:
        re_acc = accuracy_score(t_re, p_re)
        re_p, re_r, re_f1, _ = precision_recall_fscore_support(t_re, p_re, average="weighted", zero_division=0)
    else:
        re_acc = re_p = re_r = re_f1 = 0.0

    tp, fp, fn = Counter(), Counter(), Counter()
    for i in indices:
        gold = gold_relation_set(records[i])
        predicted = set()
        if e2e_probs_all[i] is not None and len(e2e_meta_all[i]) > 0:
            confs, preds = e2e_probs_all[i].max(dim=-1)
            for (sa, sb), pid, cf in zip(e2e_meta_all[i], preds.tolist(), confs.tolist()):
                label = id2re[pid]
                if label != "NONE" and cf >= e2e_threshold:
                    first, second = sorted((sa, sb))
                    predicted.add((first, second, label))
        for rel in predicted:
            (tp if rel in gold else fp)[rel[2]] += 1
        for rel in gold - predicted:
            fn[rel[2]] += 1
    e2e_p, e2e_r, e2e_f1 = _prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))

    return {
        "records": len(indices),
        "ner_accuracy": float(ner_acc), "ner_precision": float(ner_p),
        "ner_recall": float(ner_r), "ner_f1": float(ner_f1),
        "re_accuracy": float(re_acc), "re_precision": float(re_p),
        "re_recall": float(re_r), "re_f1": float(re_f1),
        "e2e_precision": float(e2e_p), "e2e_recall": float(e2e_r), "e2e_f1": float(e2e_f1),
    }


def upsert_csv(path, row):
    rows = []
    if path.exists():
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("model_name") != row["model_name"]]
    rows.append(row)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def render_per_corpus_table(breakdown, out_path):
    header = ["Dataset", "Records", "NER Acc", "NER F1", "RE Acc", "RE F1", "E2E F1"]
    order = ["ADE", "BC5CDR", "BioRED", "Overall"]
    data = []
    for ds in order:
        if ds not in breakdown:
            continue
        m = breakdown[ds]
        data.append([
            ds, f"{m['records']:,}",
            f"{m['ner_accuracy']:.3f}", f"{m['ner_f1']:.3f}",
            f"{m['re_accuracy']:.3f}", f"{m['re_f1']:.3f}", f"{m['e2e_f1']:.3f}",
        ])
    fig, ax = plt.subplots(figsize=(10.5, 0.6 * len(data) + 1.4))
    ax.axis("off")
    ax.set_title("Per-Corpus Performance Breakdown — Biomedical Ensemble (Test Set)",
                 fontsize=13.5, fontweight="bold", pad=12, loc="left")
    t = ax.table(cellText=data, colLabels=header, cellLoc="center", loc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(11)
    t.scale(1, 1.8)
    for c in range(len(header)):
        t[0, c].set_facecolor("#2E5C8A")
        t[0, c].set_text_props(color="white", fontweight="bold")
        t[0, c].set_edgecolor("white")
    for i in range(len(data)):
        bg = "#DCE6F0" if data[i][0] == "Overall" else ("#F5F5F5" if i % 2 == 0 else "white")
        for c in range(len(header)):
            t[i + 1, c].set_facecolor(bg)
            t[i + 1, c].set_edgecolor("#DDDDDD")
            if data[i][0] == "Overall":
                t[i + 1, c].set_text_props(fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["pubmedbert", "scibert", "biobert"])
    parser.add_argument("--weights", nargs="+", type=float, default=[0.45, 0.30, 0.25])
    parser.add_argument("--test_path", default=str(cfg.PROCESSED_DIR / "ner_re_test.jsonl"))
    parser.add_argument("--label_maps", default=str(cfg.PROCESSED_DIR / "label_maps.json"))
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--e2e_threshold", type=float, default=0.50)
    args = parser.parse_args()

    if len(args.models) != len(args.weights):
        sys.exit("--models and --weights must have the same length.")
    w_sum = sum(args.weights)
    weights = [w / w_sum for w in args.weights]

    backbones = json.load(open(cfg.RESULTS_DIR / "backbones.json"))
    label_maps = json.load(open(args.label_maps))
    id2ner = {int(k): v for k, v in label_maps["ner_id2label"].items()}
    id2re = {int(k): v for k, v in label_maps["re_id2label"].items()}
    ner_label2id = label_maps["ner_label2id"]
    type2id = build_entity_type2id(ner_label2id)
    allowed = {tuple(p) for p in label_maps.get("re_type_pairs", [])}
    num_ner, num_re = len(id2ner), len(id2re)

    with open(args.test_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    print(f"Loaded {len(records)} test records. Ensemble: {list(zip(args.models, [round(w, 2) for w in weights]))}")

    # Pre-tokenize per model and compute shared visible word length per record
    enc_by_model = {}
    for key in args.models:
        hf_id = backbones[key]["hf_id"]
        tok = load_tokenizer(hf_id)
        enc_by_model[key] = tokenize_records(records, tok, args.max_length)
    min_visible = [min(enc_by_model[k][i]["n_visible"] for k in args.models) for i in range(len(records))]

    shared_gold_pairs = build_shared_gold_pairs(records, min_visible, label_maps)
    gold_re_true = [[item[4] for item in items] for items in shared_gold_pairs]

    ens_ner_emissions = [torch.zeros((min_visible[i], num_ner), dtype=torch.float32) for i in range(len(records))]
    ens_gold_re_probs = [
        torch.zeros((len(shared_gold_pairs[i]), num_re), dtype=torch.float32) if shared_gold_pairs[i] else None
        for i in range(len(records))
    ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    primary_crf = None

    # ---- PASS 1: NER emissions + Gold-span RE probabilities ----
    for key, w in zip(args.models, weights):
        hf_id = backbones[key]["hf_id"]
        ckpt = cfg.CHECKPOINT_DIR / key / "model.pt"
        print(f"[Pass 1] Running {key} ({hf_id}, weight={w:.2f}) ...", flush=True)
        model = JointNERREModel(hf_id, num_ner, num_re).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device), strict=False)
        model.eval()

        if primary_crf is None:
            primary_crf = copy.deepcopy(model.crf).to("cpu")

        encs = enc_by_model[key]
        with torch.no_grad():
            for i, e in enumerate(encs):
                n_vis = min_visible[i]
                if n_vis == 0:
                    continue
                input_ids = torch.tensor([e["input_ids"]], dtype=torch.long, device=device)
                attn = torch.tensor([e["attention_mask"]], dtype=torch.long, device=device)
                wfs = torch.tensor([e["word_first"][:n_vis]], dtype=torch.long, device=device)
                wspans = torch.tensor([e["word_spans"][:n_vis]], dtype=torch.long, device=device)
                wmask = torch.ones((1, n_vis), dtype=torch.bool, device=device)

                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    seq = model.encode(input_ids, attn)
                    _, emissions = model.ner_forward(seq, wfs, wmask, word_labels=None, word_spans_sub=wspans)
                em_cpu = emissions[0, :n_vis].float().cpu()
                em_cpu = em_cpu - em_cpu.mean(dim=-1, keepdim=True)
                ens_ner_emissions[i] += w * em_cpu

                items = shared_gold_pairs[i]
                if items:
                    ws = e["word_spans"]
                    pairs = [(ws[a_s][0], ws[a_e - 1][1], ws[b_s][0], ws[b_e - 1][1])
                             for (a_s, a_e, b_s, b_e, _, _, _) in items]
                    ptypes = [it[5] for it in items]
                    pdists = [it[6] for it in items]
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        logits = model.re_forward(seq, [pairs], re_labels=None, pair_types=[ptypes], pair_dists=[pdists])
                    ens_gold_re_probs[i] += w * torch.softmax(logits.float(), dim=-1).cpu()

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Decode ensemble NER sequences with primary CRF transitions
    primary_crf = primary_crf.to("cpu")
    true_ner, pred_ner, e2e_meta_all = [], [], []
    o_id = ner_label2id["O"]
    for i, r in enumerate(records):
        n_vis = min_visible[i]
        true_ner.append([r["ner_tags"][w] if w < len(r["ner_tags"]) else "O" for w in range(n_vis)])
        if n_vis == 0:
            pred_ner.append([])
            e2e_meta_all.append([])
            continue
        em = ens_ner_emissions[i].unsqueeze(0)
        mask = torch.ones((1, n_vis), dtype=torch.bool)
        tag_ids = primary_crf.decode(em, mask=mask)[0]
        tags = [id2ner[t] for t in tag_ids]
        pred_ner.append(tags)

        spans = bio_to_spans(tags)
        toks = r["tokens"][:n_vis]
        meta_i = []
        for a in range(len(spans)):
            for b in range(a + 1, len(spans)):
                sa, sb = spans[a], spans[b]
                if allowed and type_pair_key(sa[2], sb[2]) not in allowed:
                    continue
                if [t.lower() for t in toks[sa[0]:sa[1]]] == [t.lower() for t in toks[sb[0]:sb[1]]]:
                    continue
                if max(0, sb[0] - sa[1]) > 60:
                    continue
                meta_i.append((sa, sb))
        e2e_meta_all.append(meta_i)

    # ---- PASS 2: E2E RE probabilities on ensemble-predicted spans ----
    ens_e2e_probs = [
        torch.zeros((len(e2e_meta_all[i]), num_re), dtype=torch.float32) if e2e_meta_all[i] else None
        for i in range(len(records))
    ]
    for key, w in zip(args.models, weights):
        hf_id = backbones[key]["hf_id"]
        ckpt = cfg.CHECKPOINT_DIR / key / "model.pt"
        print(f"[Pass 2] E2E RE inference with {key} ...", flush=True)
        model = JointNERREModel(hf_id, num_ner, num_re).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device), strict=False)
        model.eval()
        encs = enc_by_model[key]
        with torch.no_grad():
            for i, meta_i in enumerate(e2e_meta_all):
                if not meta_i:
                    continue
                e = encs[i]
                ws = e["word_spans"]
                input_ids = torch.tensor([e["input_ids"]], dtype=torch.long, device=device)
                attn = torch.tensor([e["attention_mask"]], dtype=torch.long, device=device)
                pairs, ptypes, pdists = [], [], []
                for sa, sb in meta_i:
                    pairs.append((ws[sa[0]][0], ws[sa[1] - 1][1], ws[sb[0]][0], ws[sb[1] - 1][1]))
                    ptypes.append((type2id.get(sa[2], 0), type2id.get(sb[2], 0)))
                    pdists.append(distance_bucket(max(0, sb[0] - sa[1])))
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    seq = model.encode(input_ids, attn)
                    logits = model.re_forward(seq, [pairs], re_labels=None, pair_types=[ptypes], pair_dists=[pdists])
                ens_e2e_probs[i] += w * torch.softmax(logits.float(), dim=-1).cpu()
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Compute Overall + Per-Corpus Breakdown
    breakdown = {}
    all_idxs = list(range(len(records)))
    breakdown["Overall"] = score_subset(
        all_idxs, records, true_ner, pred_ner, gold_re_true, ens_gold_re_probs,
        e2e_meta_all, ens_e2e_probs, id2re, e2e_threshold=args.e2e_threshold,
    )
    for ds_name in ("ADE", "BC5CDR", "BioRED"):
        ds_idxs = [i for i, r in enumerate(records) if r.get("source_dataset") == ds_name]
        if ds_idxs:
            breakdown[ds_name] = score_subset(
                ds_idxs, records, true_ner, pred_ner, gold_re_true, ens_gold_re_probs,
                e2e_meta_all, ens_e2e_probs, id2re, e2e_threshold=args.e2e_threshold,
            )

    print("\n=== Biomedical Ensemble — Per-Corpus Breakdown (Test Set) ===")
    for ds_name in ("ADE", "BC5CDR", "BioRED", "Overall"):
        if ds_name in breakdown:
            m = breakdown[ds_name]
            print(f"{ds_name:<8} ({m['records']:>3} recs) | NER Acc {m['ner_accuracy']:.4f} F1 {m['ner_f1']:.4f} | "
                  f"RE Acc {m['re_accuracy']:.4f} F1 {m['re_f1']:.4f} | E2E F1 {m['e2e_f1']:.4f}")

    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(cfg.RESULTS_DIR / "metrics_ensemble.json", "w") as f:
        json.dump({"models": args.models, "weights": weights, "overall": breakdown["Overall"],
                   "per_corpus": breakdown}, f, indent=2)
    with open(cfg.RESULTS_DIR / "per_corpus_breakdown.json", "w") as f:
        json.dump(breakdown, f, indent=2)

    ov = breakdown["Overall"]
    row = {
        "model_name": "Bio-Ensemble",
        "model_key": "bio_ensemble",
        "backbone": "+".join(args.models),
        **{c: f"{ov[c]:.4f}" for c in CSV_COLUMNS[3:]},
    }
    upsert_csv(cfg.RESULTS_DIR / "model_comparison.csv", row)
    render_per_corpus_table(breakdown, cfg.RESULTS_DIR / "figures" / "per_corpus_table.png")
    print(f"\nUpdated {cfg.RESULTS_DIR / 'model_comparison.csv'} and saved metrics_ensemble.json")


if __name__ == "__main__":
    main()