"""
KB Encoding Diagnostic Script
==============================
测试不同编码策略对向量判别力的影响, 帮助定位向量崩塌发生在哪个环节。

用法:
  python scripts/test_kb_encoding.py \
      --processed_dir /root/autodl-tmp/mrg/data/mimic_cxr \
      --biomed_bert_path /root/autodl-tmp/mrg/biomedbert \
      --device cuda
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoTokenizer, AutoModel

# Copy of key constants and functions from kb_constructor.py
CHEXPERT_DISEASES = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly",
    "Lung Lesion", "Lung Opacity", "Edema", "Consolidation",
    "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion",
    "Pleural Other", "Fracture", "Support Devices",
]

DISEASE_DESCRIPTIONS = {
    "No Finding": "no acute cardiopulmonary abnormality identified, normal chest radiograph",
    "Enlarged Cardiomediastinum": "widened mediastinal contour, enlarged cardiomediastinal silhouette, abnormal mediastinal width",
    "Cardiomegaly": "enlarged cardiac silhouette, increased cardiothoracic ratio, heart size exceeding thoracic width",
    "Lung Lesion": "focal pulmonary nodule, discrete lung mass, solitary pulmonary lesion requiring followup",
    "Lung Opacity": "patchy airspace opacity, ground glass opacification, ill-defined pulmonary density",
    "Edema": "bilateral interstitial pulmonary edema, fluid overload pattern, perihilar alveolar edema",
    "Consolidation": "dense lobar consolidation, air bronchogram sign, alveolar filling pattern",
    "Pneumonia": "multifocal pneumonia, infectious infiltrates, airspace consolidation with clinical infection",
    "Atelectasis": "bibasilar subsegmental atelectasis, linear scar, volume loss with diaphragmatic elevation",
    "Pneumothorax": "apical pneumothorax, visceral pleural line, absent lung markings in pleural space",
    "Pleural Effusion": "blunting of costophrenic angle, layering pleural fluid, meniscus sign",
    "Pleural Other": "pleural thickening, calcified pleural plaque, chronic pleural disease",
    "Fracture": "acute rib fracture, clavicular fracture, traumatic osseous injury",
    "Support Devices": "endotracheal tube, central venous catheter, nasogastric tube, pacemaker leads",
}

DISEASE_KEYWORDS = {
    "No Finding": {
        "positive": ["no acute", "normal chest", "clear lungs", "unremarkable",
                     "no focal", "no evidence of acute", "no cardiopulmonary"],
        "negative_prefix": [],
    },
    "Cardiomegaly": {
        "positive": ["cardiomegaly", "enlarged cardiac", "enlarged heart",
                     "cardiothoracic ratio", "cardiac silhouette is enlarged",
                     "heart size", "cardiac enlargement", "cardiac diameter"],
        "negative_prefix": ["no cardiomegaly", "without cardiomegaly",
                            "no significant cardiomegaly"],
    },
    "Pneumothorax": {
        "positive": ["pneumothorax", "pleural line", "absent lung marking",
                     "visceral pleural", "apical pneumothorax",
                     "small pneumothorax", "moderate pneumothorax",
                     "large pneumothorax", "trace pneumothorax",
                     "ptx", "air in the pleural"],
        "negative_prefix": ["no pneumothorax", "without pneumothorax",
                            "no evidence of pneumothorax"],
    },
    "Pneumonia": {
        "positive": ["pneumonia", "pneumonitis", "multifocal pneumonia",
                     "infectious infiltrate", "likely pneumonia",
                     "suspicious for pneumonia", "pneumonic", "infection"],
        "negative_prefix": ["no pneumonia", "without pneumonia",
                            "no evidence of pneumonia"],
    },
    "Edema": {
        "positive": ["pulmonary edema", "interstitial edema", "alveolar edema",
                     "fluid overload", "pulmonary vascular congestion",
                     "edema pattern", "perihilar edema"],
        "negative_prefix": ["no pulmonary edema", "without edema"],
    },
    "Consolidation": {
        "positive": ["consolidation", "air bronchogram", "lobar consolidation",
                     "alveolar consolidation", "dense consolidation"],
        "negative_prefix": ["no consolidation", "without consolidation",
                            "no focal consolidation"],
    },
    "Atelectasis": {
        "positive": ["atelectasis", "volume loss", "subsegmental atelectasis",
                     "bibasilar atelectasis", "linear atelectasis",
                     "compressive atelectasis", "scar", "fibrosis", "scarring"],
        "negative_prefix": ["no atelectasis", "without atelectasis"],
    },
    "Pleural Effusion": {
        "positive": ["pleural effusion", "costophrenic angle", "meniscus",
                     "pleural fluid", "layering pleural", "blunting of the",
                     "effusion"],
        "negative_prefix": ["no pleural effusion", "without pleural effusion",
                            "no effusion"],
    },
    "Fracture": {
        "positive": ["fracture", "rib fracture", "clavicular fracture",
                     "acute fracture", "healing fracture", "fractured",
                     "bony injury", "osseous injury"],
        "negative_prefix": ["no fracture", "without fracture",
                            "no acute fracture"],
    },
    "Support Devices": {
        "positive": ["endotracheal tube", "ett", "central venous catheter",
                     "nasogastric tube", "ng tube", "pacemaker",
                     "chest tube", "pigtail catheter", "picc",
                     "central line", "swan-ganz"],
        "negative_prefix": [],
    },
    "Enlarged Cardiomediastinum": {
        "positive": ["enlarged cardiomediastin", "widened mediastin",
                     "mediastinal widening", "prominent mediastin",
                     "cardiomediastinal silhouette is enlarged"],
        "negative_prefix": ["no enlarged", "no widened", "without enlarged"],
    },
    "Lung Lesion": {
        "positive": ["pulmonary nodule", "lung mass", "pulmonary mass",
                     "lung nodule", "pulmonary lesion", "lung lesion",
                     "solitary nodule", "spiculated", "mass-like"],
        "negative_prefix": ["no pulmonary nodule", "no lung mass"],
    },
    "Lung Opacity": {
        "positive": ["opacity", "opacification", "ground glass",
                     "airspace opacity", "hazy opacity", "patchy opacity",
                     "ill-defined opacity", "infiltrate"],
        "negative_prefix": ["no focal opacity", "no airspace opacity",
                            "no significant opacity"],
    },
    "Pleural Other": {
        "positive": ["pleural thickening", "pleural plaque", "pleural calcif",
                     "chronic pleural", "pleural disease", "pleural fibrosis",
                     "apical pleural", "pleural abnormality"],
        "negative_prefix": ["no pleural thickening", "without pleural"],
    },
}


def extract_report_text(report: str) -> str:
    if not report:
        return ""
    import re
    text = report.strip()
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def extract_disease_sentences(report: str, disease_name: str,
                               max_sentences: int = 3) -> List[str]:
    import re
    keywords = DISEASE_KEYWORDS.get(disease_name)
    if keywords is None:
        return []
    positive = keywords["positive"]
    negative = keywords["negative_prefix"]
    sentences = re.split(r'(?<=[.!?])\s+', report)
    relevant = []
    for sent in sentences:
        sent_lower = sent.lower().strip()
        if len(sent_lower) < 15:
            continue
        has_positive = any(kw.lower() in sent_lower for kw in positive)
        if not has_positive:
            continue
        has_negative = any(nk.lower() in sent_lower for nk in negative)
        if has_negative:
            continue
        relevant.append(sent.strip())
        if len(relevant) >= max_sentences:
            break
    return relevant


def load_data(processed_dir: str) -> Tuple[np.ndarray, List[str]]:
    candidates = ["mimic_ammrg_annotation.json", "train.json"]
    train_path = None
    for name in candidates:
        p = Path(processed_dir) / name
        if p.exists():
            train_path = p
            break
    if train_path is None:
        raise FileNotFoundError(f"No data found in {processed_dir}")
    with open(train_path, "r") as f:
        data = json.load(f)
    if isinstance(data, dict) and "train" in data:
        samples = data["train"]
    else:
        samples = data

    labels_list, reports = [], []
    for s in samples:
        lbl = s.get("labels")
        if lbl is None:
            continue
        if isinstance(lbl, list):
            lbl = np.array(lbl, dtype=np.float32)
        labels_list.append(lbl)
        reports.append(s.get("report", ""))
    label_matrix = np.stack(labels_list, axis=0)
    print(f"Loaded {len(reports)} samples")
    return label_matrix, reports


def build_corpora(label_matrix, reports, max_sentences=50, max_chars=6000):
    """Build corpora: template_only, real_only, template+real(blend)."""
    import random
    rng = random.Random(42)

    disease_indices = {name: i for i, name in enumerate(CHEXPERT_DISEASES)}
    disease_sentences = {name: set() for name in CHEXPERT_DISEASES}

    for i, report in enumerate(reports):
        cleaned = extract_report_text(report)
        if not cleaned or len(cleaned) < 30:
            continue
        labels = label_matrix[i]
        for dname, idx in disease_indices.items():
            if labels[idx] > 0:
                sents = extract_disease_sentences(cleaned, dname)
                for s in sents:
                    disease_sentences[dname].add(s)

    corpora = {}
    for dname in CHEXPERT_DISEASES:
        template = DISEASE_DESCRIPTIONS.get(dname, dname.lower())
        sents = list(disease_sentences[dname])
        rng.shuffle(sents)

        real_only = ". ".join(sents[:max_sentences])[:max_chars]
        blended = template + ". " + real_only

        corpora[dname] = {
            "template": template,
            "real_only": real_only if real_only else template,
            "blended": blended,
            "n_sentences": len(sents),
        }

    return corpora


def encode_text(text: str, tokenizer, bert, device) -> np.ndarray:
    """Encode single text → (768,) using mean pooling."""
    if not text or len(text) < 5:
        return np.zeros(768, dtype=np.float32)
    tokens = tokenizer(text, return_tensors="pt", truncation=True,
                       max_length=512, padding=True).to(device)
    with torch.no_grad():
        outputs = bert(**tokens)
        vec = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
    return vec.squeeze(0).astype(np.float32)


def encode_long_text(text: str, tokenizer, bert, device) -> np.ndarray:
    """Chunk + average for long texts."""
    chunks = [text[i:i+2000] for i in range(0, len(text), 2000)]
    if not chunks:
        return np.zeros(768, dtype=np.float32)
    vecs = [encode_text(c, tokenizer, bert, device) for c in chunks[:4]]
    return np.mean(vecs, axis=0).astype(np.float32)


def encode_text_cls(text: str, tokenizer, bert, device) -> np.ndarray:
    """Encode using [CLS] token (NOT mean pooling). Returns (768,)."""
    if not text or len(text) < 5:
        return np.zeros(768, dtype=np.float32)
    tokens = tokenizer(text, return_tensors="pt", truncation=True,
                       max_length=512, padding=True).to(device)
    with torch.no_grad():
        outputs = bert(**tokens)
        vec = outputs.last_hidden_state[:, 0, :].cpu().numpy()  # [CLS]
    return vec.squeeze(0).astype(np.float32)


def encode_text_max(text: str, tokenizer, bert, device) -> np.ndarray:
    """Encode using max pooling over token dim. Returns (768,)."""
    if not text or len(text) < 5:
        return np.zeros(768, dtype=np.float32)
    tokens = tokenizer(text, return_tensors="pt", truncation=True,
                       max_length=512, padding=True).to(device)
    with torch.no_grad():
        outputs = bert(**tokens)
        vec = outputs.last_hidden_state.max(dim=1).values.cpu().numpy()
    return vec.squeeze(0).astype(np.float32)


def encode_long_cls(text: str, tokenizer, bert, device) -> np.ndarray:
    """[CLS] encoding with chunking for long texts."""
    chunks = [text[i:i+2000] for i in range(0, len(text), 2000)]
    if not chunks:
        return np.zeros(768, dtype=np.float32)
    vecs = [encode_text_cls(c, tokenizer, bert, device) for c in chunks[:4]]
    return np.mean(vecs, axis=0).astype(np.float32)


def compute_similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    """Cosine similarity matrix [N, N]."""
    eps = 1e-8
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True) + eps
    v_norm = vectors / norms
    return v_norm @ v_norm.T


def print_similarity_report(sim: np.ndarray, label: str, diseases: List[str]):
    """Print discriminability report."""
    N = len(diseases)
    off_diag = sim[~np.eye(N, dtype=bool)]
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  min_sim={off_diag.min():.4f}  "
          f"max_sim={off_diag.max():.4f}  "
          f"mean_sim={off_diag.mean():.4f}")

    # Find most similar disease pair
    max_pair_idx = np.unravel_index(np.argmax(sim + np.eye(N) * -999), sim.shape)
    print(f"  Most similar: {diseases[max_pair_idx[0]]} ↔ {diseases[max_pair_idx[1]]} "
          f"(sim={sim[max_pair_idx]:.4f})")

    # Top-3 similar pairs
    triu = np.triu(sim, k=1)
    flat_indices = np.argsort(triu.flatten())[::-1]
    print(f"\n  Top-3 similar pairs:")
    for rank, fi in enumerate(flat_indices[:3]):
        i, j = np.unravel_index(fi, sim.shape)
        print(f"    {rank+1}. {diseases[i]:30s} ↔ {diseases[j]:30s}  sim={sim[i,j]:.4f}")

    # Per-disease similarity to nearest neighbor
    print(f"\n  Per-disease nearest-neighbor similarity:")
    for i, name in enumerate(diseases):
        nn_sim = np.max(np.concatenate([sim[i, :i], sim[i, i+1:]]))
        status = "OK" if nn_sim < 0.80 else ("WARN" if nn_sim < 0.95 else "COLLAPSED")
        print(f"    {name:30s}: nn_sim={nn_sim:.4f}  [{status}]")

    if off_diag.max() > 0.95:
        print(f"\n  ⚠️  VECTORS COLLAPSED — max similarity > 0.95")
    elif off_diag.max() > 0.80:
        print(f"\n  ⚡ Moderately high similarity — may affect retrieval quality")
    else:
        print(f"\n  ✅ Vectors are well-separated")


def main():
    parser = argparse.ArgumentParser(description="KB Encoding Diagnostic")
    parser.add_argument("--processed_dir", type=str, required=True)
    parser.add_argument("--biomed_bert_path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_sentences", type=int, default=50,
                        help="Max real sentences per disease corpus")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load data
    label_matrix, reports = load_data(args.processed_dir)

    # Build corpora
    print("\nBuilding disease corpora...")
    corpora = build_corpora(label_matrix, reports,
                            max_sentences=args.max_sentences)
    for dname, info in corpora.items():
        print(f"  {dname:30s}: {info['n_sentences']:5d} sentences")
        print(f"    template:  {info['template'][:80]}...")
        print(f"    real_only: {info['real_only'][:80]}...")

    # Load BioMedBERT
    print(f"\nLoading BioMedBERT from {args.biomed_bert_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.biomed_bert_path,
                                              local_files_only=True)
    bert = AutoModel.from_pretrained(args.biomed_bert_path,
                                     local_files_only=True)
    bert.to(device)
    bert.eval()

    # ── Test 1: Template-only encoding ──
    print("\n\n" + "="*60)
    print("TEST 1: Template-only encoding (baseline)")
    print("="*60)
    v_template = np.stack([
        encode_text(corpora[d]["template"], tokenizer, bert, device)
        for d in CHEXPERT_DISEASES
    ])
    sim_template = compute_similarity_matrix(v_template)
    print_similarity_report(sim_template, "Template Only", CHEXPERT_DISEASES)

    # ── Test 2: Real-only encoding ──
    print("\n\n" + "="*60)
    print("TEST 2: Real reports only (keyword-filtered sentences)")
    print("="*60)
    v_real = np.stack([
        encode_long_text(corpora[d]["real_only"], tokenizer, bert, device)
        for d in CHEXPERT_DISEASES
    ])
    sim_real = compute_similarity_matrix(v_real)
    print_similarity_report(sim_real, "Real Reports Only", CHEXPERT_DISEASES)

    # ── Test 3: Template+Real text concatenation ──
    print("\n\n" + "="*60)
    print("TEST 3: Template+Real text concatenation (old approach)")
    print("="*60)
    v_blended_text = np.stack([
        encode_long_text(corpora[d]["blended"], tokenizer, bert, device)
        for d in CHEXPERT_DISEASES
    ])
    sim_blended_text = compute_similarity_matrix(v_blended_text)
    print_similarity_report(sim_blended_text, "Text Concatenation", CHEXPERT_DISEASES)

    # ── Test 4: Vector-level blending at different alphas ──
    for alpha in [0.1, 0.2, 0.3, 0.4, 0.5]:
        print(f"\n\n" + "="*60)
        print(f"TEST 4: Vector-level blend (α={alpha:.1f})")
        print("="*60)
        v_blend = []
        for d in CHEXPERT_DISEASES:
            v_t = encode_text(corpora[d]["template"], tokenizer, bert, device)
            v_r = encode_long_text(corpora[d]["real_only"], tokenizer, bert, device)
            # L2 normalize each
            v_t = v_t / (np.linalg.norm(v_t) + 1e-8)
            v_r = v_r / (np.linalg.norm(v_r) + 1e-8)
            # Blend
            v = alpha * v_t + (1.0 - alpha) * v_r
            v = v / (np.linalg.norm(v) + 1e-8)
            v_blend.append(v)
        v_blend = np.stack(v_blend)
        sim_blend = compute_similarity_matrix(v_blend)
        print_similarity_report(sim_blend, f"Vector Blend α={alpha:.1f}", CHEXPERT_DISEASES)

    # ── Test 5: [CLS] token (template only) ──
    print(f"\n\n{'='*60}")
    print("TEST 5: [CLS] token pooling — Template only")
    print("="*60)
    v_cls_template = np.stack([
        encode_text_cls(corpora[d]["template"], tokenizer, bert, device)
        for d in CHEXPERT_DISEASES
    ])
    sim_cls_template = compute_similarity_matrix(v_cls_template)
    print_similarity_report(sim_cls_template, "[CLS] Template", CHEXPERT_DISEASES)

    # ── Test 6: Max pooling (template only) ──
    print(f"\n\n{'='*60}")
    print("TEST 6: Max pooling — Template only")
    print("="*60)
    v_max_template = np.stack([
        encode_text_max(corpora[d]["template"], tokenizer, bert, device)
        for d in CHEXPERT_DISEASES
    ])
    sim_max_template = compute_similarity_matrix(v_max_template)
    print_similarity_report(sim_max_template, "Max Pool Template", CHEXPERT_DISEASES)

    # ── Summary ──
    print(f"\n\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"{'Method':<35s} {'min_sim':>8s} {'max_sim':>8s} {'mean_sim':>8s}")
    print(f"{'-'*35} {'-'*8} {'-'*8} {'-'*8}")

    methods = [
        ("Template Only (mean pool)", sim_template),
        ("Template Only [CLS]", sim_cls_template),
        ("Template Only (max pool)", sim_max_template),
        ("Real Reports Only", sim_real),
        ("Text Concatenation (old)", sim_blended_text),
    ]
    for label, sim in methods:
        off = sim[~np.eye(len(CHEXPERT_DISEASES), dtype=bool)]
        print(f"{label:<35s} {off.min():8.4f} {off.max():8.4f} {off.mean():8.4f}")

    for alpha in [0.1, 0.2, 0.3, 0.4, 0.5]:
        v_blend = []
        for d in CHEXPERT_DISEASES:
            v_t = encode_text(corpora[d]["template"], tokenizer, bert, device)
            v_r = encode_long_text(corpora[d]["real_only"], tokenizer, bert, device)
            v_t = v_t / (np.linalg.norm(v_t) + 1e-8)
            v_r = v_r / (np.linalg.norm(v_r) + 1e-8)
            v = alpha * v_t + (1.0 - alpha) * v_r
            v = v / (np.linalg.norm(v) + 1e-8)
            v_blend.append(v)
        v_blend = np.stack(v_blend)
        sim = compute_similarity_matrix(v_blend)
        off = sim[~np.eye(len(CHEXPERT_DISEASES), dtype=bool)]
        print(f"{'Vector Blend α=' + str(alpha):<35s} {off.min():8.4f} {off.max():8.4f} {off.mean():8.4f}")


if __name__ == "__main__":
    main()
