"""
Minimal BERT Collapse Diagnostic
=================================
逐层隔离 BioMedBERT 向量崩塌的根因。

假设:
  H1: 向量计算逻辑有 bug
  H2: BioMedBERT 权重加载有问题
  H3: mean pooling 在短文本上天然崩塌
  H4: 医学领域文本的 token embedding 本身过于相似
  H5: BioMedBERT vs 普通 BERT 表现不同
  H6: pooler_output 比 mean pooling 更好
"""

import os, sys
import numpy as np
import torch
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"


def cosine_sim_matrix(vectors):
    """Compute pairwise cosine similarity. Returns [N,N]."""
    eps = 1e-8
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True) + eps
    v = vectors / norms
    sim = v @ v.T
    off = sim[~np.eye(len(vectors), dtype=bool)]
    return {
        "min": off.min(), "max": off.max(), "mean": off.mean(),
        "sim_matrix": sim, "off_diag": off,
    }


def encode_pooler(texts, tokenizer, model, device):
    """pooler_output: [CLS] → Linear → Tanh"""
    vecs = []
    for t in texts:
        tok = tokenizer(t, return_tensors="pt", truncation=True,
                        max_length=128).to(device)
        with torch.no_grad():
            out = model(**tok)
            v = out.pooler_output.cpu().numpy()
        vecs.append(v.squeeze(0))
    return np.stack(vecs).astype(np.float32)


def encode_mean(texts, tokenizer, model, device):
    """Mean pooling over ALL tokens (no attention mask)."""
    vecs = []
    for t in texts:
        tok = tokenizer(t, return_tensors="pt", truncation=True,
                        max_length=128).to(device)
        with torch.no_grad():
            out = model(**tok)
            v = out.last_hidden_state.mean(dim=1).cpu().numpy()
        vecs.append(v.squeeze(0))
    return np.stack(vecs).astype(np.float32)


def encode_mean_masked(texts, tokenizer, model, device):
    """Mean pooling WITH attention mask (excludes PAD tokens)."""
    vecs = []
    for t in texts:
        tok = tokenizer(t, return_tensors="pt", truncation=True,
                        max_length=128).to(device)
        with torch.no_grad():
            out = model(**tok)
            hidden = out.last_hidden_state  # [1, L, 768]
            mask = tok["attention_mask"].unsqueeze(-1).float()  # [1, L, 1]
            v = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        vecs.append(v.cpu().numpy().squeeze(0))
    return np.stack(vecs).astype(np.float32)


def encode_cls(texts, tokenizer, model, device):
    """Raw [CLS] token (first position)."""
    vecs = []
    for t in texts:
        tok = tokenizer(t, return_tensors="pt", truncation=True,
                        max_length=128).to(device)
        with torch.no_grad():
            out = model(**tok)
            v = out.last_hidden_state[:, 0, :].cpu().numpy()
        vecs.append(v.squeeze(0))
    return np.stack(vecs).astype(np.float32)


def main():
    parser = lambda: None  # no argparse needed for debug
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--biomed_bert", type=str, default="/root/autodl-tmp/mrg/biomedbert")
    ap.add_argument("--bert", type=str, default="/root/autodl-tmp/mrg/bert")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    from transformers import AutoTokenizer, AutoModel

    # ══════════════════════════════════════════════════════
    # TEST 0: Sanity check — random vectors
    # ══════════════════════════════════════════════════════
    print("=" * 60)
    print("TEST 0: Sanity — 14 random 768-dim vectors")
    print("=" * 60)
    rng = np.random.RandomState(42)
    rand_vecs = rng.randn(14, 768).astype(np.float32)
    r = cosine_sim_matrix(rand_vecs)
    print(f"  Random vectors: min_sim={r['min']:.4f}, max_sim={r['max']:.4f}, "
          f"mean_sim={r['mean']:.4f}")
    print(f"  Expected: max < 0.3 (in 768D, random vectors are ~orthogonal)")
    if r['max'] > 0.3:
        print(f"  ⚠️  SANITY CHECK FAILED — similarity computation may be buggy!")

    # ══════════════════════════════════════════════════════
    # TEST 1: Single medical TERMS vs common English words
    # ══════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("TEST 1: Token-level — individual medical terms")
    print("=" * 60)

    for model_name, model_path in [("BioMedBERT", args.biomed_bert),
                                    ("BERT-base", args.bert)]:
        if not os.path.exists(model_path):
            print(f"  {model_name}: NOT FOUND at {model_path}, skipping")
            continue

        print(f"\n  Loading {model_name}...")
        tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = AutoModel.from_pretrained(model_path, local_files_only=True).to(device).eval()

        # 14 very different medical terms (one per disease)
        terms = [
            "normal chest radiograph",
            "widened mediastinum",
            "enlarged heart cardiomegaly",
            "pulmonary nodule mass",
            "ground glass opacity",
            "pulmonary edema fluid overload",
            "lobar consolidation air bronchogram",
            "multifocal pneumonia infection",
            "atelectasis volume loss",
            "apical pneumothorax pleural line",
            "pleural effusion blunting costophrenic angle",
            "pleural thickening calcified plaque",
            "acute rib fracture traumatic injury",
            "endotracheal tube pacemaker leads",
        ]

        # Test each pooling method
        for method_name, encode_fn in [
            ("mean (no mask)", encode_mean),
            ("mean (masked)", encode_mean_masked),
            ("[CLS] raw", encode_cls),
            ("pooler_output", encode_pooler),
        ]:
            try:
                vecs = encode_fn(terms, tok, model, device)
                r = cosine_sim_matrix(vecs)
                status = "COLLAPSED" if r['max'] > 0.95 else \
                         ("WARN" if r['max'] > 0.80 else "OK")
                print(f"    {method_name:20s}: "
                      f"min={r['min']:.4f} max={r['max']:.4f} "
                      f"mean={r['mean']:.4f} [{status}]")
            except Exception as e:
                print(f"    {method_name:20s}: ERROR: {e}")

        del model, tok

    # ══════════════════════════════════════════════════════
    # TEST 2: Short vs long medical text
    # ══════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("TEST 2: Text length effect (BioMedBERT)")
    print("=" * 60)

    tok = AutoTokenizer.from_pretrained(args.biomed_bert, local_files_only=True)
    model = AutoModel.from_pretrained(args.biomed_bert, local_files_only=True).to(device).eval()

    # Short: ~5 tokens each (single concept)
    short_texts = [
        "pneumothorax", "cardiomegaly", "pneumonia", "edema",
        "fracture", "effusion", "atelectasis", "consolidation",
        "nodule", "opacity", "emphysema", "fibrosis",
        "calcification", "catheter",
    ]

    # Long: ~50 tokens each (full sentence descriptions)
    long_texts = [
        "There is a large right apical pneumothorax with near complete collapse of the right lung and leftward shift of the mediastinum indicating tension physiology requiring immediate intervention",
        "The cardiac silhouette is markedly enlarged with a cardiothoracic ratio of 0.62 consistent with cardiomegaly and left ventricular dilatation",
        "Multifocal bilateral airspace opacities are present with evidence of lobar consolidation in the right lower lobe consistent with bacterial pneumonia",
        "There is diffuse bilateral interstitial and alveolar pulmonary edema with perihilar predominance and small bilateral pleural effusions consistent with fluid overload",
        "Acute displaced fractures of the right fourth and fifth ribs are noted laterally with associated small right pneumothorax",
        "Bilateral blunting of the costophrenic angles with layering pleural effusions greater on the right than left side",
        "Bibasilar subsegmental atelectasis with associated volume loss and elevation of the left hemidiaphragm",
        "Dense right upper lobe consolidation with air bronchograms and silhouetting of the right heart border",
        "A 2.3 cm spiculated pulmonary nodule is identified in the left upper lobe requiring CT correlation",
        "Diffuse ground glass opacities are present throughout both lungs with peripheral sparing consistent with COVID-19 pneumonia",
        "There is a moderate left pneumothorax with the visceral pleural line visible and no tension",
        "The endotracheal tube tip is 3 cm above the carina and a right internal jugular central venous catheter terminates in the superior vena cava",
        "Chronic bilateral apical pleural thickening and calcified pleural plaques are noted consistent with prior asbestos exposure",
        "No acute cardiopulmonary abnormality is identified, the lungs are clear and the cardiac and mediastinal silhouettes are within normal limits",
    ]

    for label, texts in [("Short (~1 word)", short_texts),
                          ("Long (~50 words)", long_texts)]:
        for method_name, encode_fn in [
            ("mean (masked)", encode_mean_masked),
            ("pooler_output", encode_pooler),
        ]:
            vecs = encode_fn(texts, tok, model, device)
            r = cosine_sim_matrix(vecs)
            status = "COLLAPSED" if r['max'] > 0.95 else \
                     ("WARN" if r['max'] > 0.80 else "OK")
            print(f"  {label:18s} {method_name:20s}: "
                  f"min={r['min']:.4f} max={r['max']:.4f} "
                  f"mean={r['mean']:.4f} [{status}]")

    del model, tok

    # ══════════════════════════════════════════════════════
    # TEST 3: Pooler output with template descriptions
    # ══════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("TEST 3: Original template descriptions + pooler_output")
    print("=" * 60)

    tok = AutoTokenizer.from_pretrained(args.biomed_bert, local_files_only=True)
    model = AutoModel.from_pretrained(args.biomed_bert, local_files_only=True).to(device).eval()

    templates = [
        "no acute cardiopulmonary abnormality identified, normal chest radiograph",
        "widened mediastinal contour, enlarged cardiomediastinal silhouette, abnormal mediastinal width",
        "enlarged cardiac silhouette, increased cardiothoracic ratio, heart size exceeding thoracic width",
        "focal pulmonary nodule, discrete lung mass, solitary pulmonary lesion requiring followup",
        "patchy airspace opacity, ground glass opacification, ill-defined pulmonary density",
        "bilateral interstitial pulmonary edema, fluid overload pattern, perihilar alveolar edema",
        "dense lobar consolidation, air bronchogram sign, alveolar filling pattern",
        "multifocal pneumonia, infectious infiltrates, airspace consolidation with clinical infection",
        "bibasilar subsegmental atelectasis, linear scar, volume loss with diaphragmatic elevation",
        "apical pneumothorax, visceral pleural line, absent lung markings in pleural space",
        "blunting of costophrenic angle, layering pleural fluid, meniscus sign",
        "pleural thickening, calcified pleural plaque, chronic pleural disease",
        "acute rib fracture, clavicular fracture, traumatic osseous injury",
        "endotracheal tube, central venous catheter, nasogastric tube, pacemaker leads",
    ]

    for method_name, encode_fn in [
        ("mean (no mask)", encode_mean),
        ("mean (masked)", encode_mean_masked),
        ("[CLS] raw", encode_cls),
        ("pooler_output", encode_pooler),
    ]:
        vecs = encode_fn(templates, tok, model, device)
        r = cosine_sim_matrix(vecs)
        status = "COLLAPSED" if r['max'] > 0.95 else \
                 ("WARN" if r['max'] > 0.80 else "OK")
        print(f"  {method_name:20s}: "
              f"min={r['min']:.4f} max={r['max']:.4f} "
              f"mean={r['mean']:.4f} [{status}]")

        # Show raw vector stats for first 3
        if method_name == "pooler_output":
            norms = np.linalg.norm(vecs, axis=-1)
            print(f"    Vector norms: min={norms.min():.4f} max={norms.max():.4f} "
                  f"mean={norms.mean():.4f}")
            # Check if vectors are all pointing in same direction
            mean_vec = vecs.mean(axis=0)
            mean_norm = np.linalg.norm(mean_vec)
            print(f"    Mean vector norm: {mean_norm:.4f} "
                  f"(if all identical → {np.sqrt(14)*vecs[0].mean():.2f}, "
                  f"if random → ~{np.sqrt(14/768):.4f})")

    del model, tok

    # ══════════════════════════════════════════════════════
    # TEST 4: BioMedBERT vs BERT-base on same texts
    # ══════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("TEST 4: BioMedBERT vs regular BERT-base (pooler_output)")
    print("=" * 60)

    test_phrases = [
        "normal chest radiograph",
        "enlarged cardiac silhouette",
        "apical pneumothorax",
        "acute rib fracture",
    ]

    for model_name, model_path in [("BioMedBERT", args.biomed_bert),
                                    ("BERT-base", args.bert)]:
        if not os.path.exists(model_path):
            print(f"  {model_name}: NOT FOUND, skipping")
            continue
        tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = AutoModel.from_pretrained(model_path, local_files_only=True).to(device).eval()

        vecs = encode_pooler(test_phrases, tok, model, device)
        r = cosine_sim_matrix(vecs)
        print(f"  {model_name:15s}: "
              f"min={r['min']:.4f} max={r['max']:.4f} "
              f"mean={r['mean']:.4f}")

        # Show actual pairwise similarities
        print(f"    Pairwise:")
        for i in range(len(test_phrases)):
            for j in range(i+1, len(test_phrases)):
                sim_val = r['sim_matrix'][i, j]
                print(f"      {test_phrases[i][:30]:30s} vs "
                      f"{test_phrases[j][:30]:30s} → {sim_val:.4f}")

        del model, tok

    # ══════════════════════════════════════════════════════
    # TEST 5: Is it the layernorm? Check before/after
    # ══════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("TEST 5: Layer-wise analysis — last hidden state distribution")
    print("=" * 60)

    tok = AutoTokenizer.from_pretrained(args.biomed_bert, local_files_only=True)
    model = AutoModel.from_pretrained(args.biomed_bert, local_files_only=True).to(device).eval()

    # Encode two very different phrases
    t1 = "normal chest radiograph no abnormality"
    t2 = "acute rib fracture traumatic injury"

    tok1 = tok(t1, return_tensors="pt", truncation=True,
               max_length=128).to(device)
    tok2 = tok(t2, return_tensors="pt", truncation=True,
               max_length=128).to(device)

    with torch.no_grad():
        out1 = model(**tok1, output_hidden_states=True)
        out2 = model(**tok2, output_hidden_states=True)

    # Check each layer's [CLS] embedding similarity
    print(f"  '[CLS]' cosine similarity across layers:")
    for layer_idx, (h1, h2) in enumerate(zip(out1.hidden_states,
                                               out2.hidden_states)):
        cls1 = h1[0, 0, :].cpu().numpy()
        cls2 = h2[0, 0, :].cpu().numpy()
        csim = np.dot(cls1, cls2) / (np.linalg.norm(cls1) * np.linalg.norm(cls2) + 1e-8)
        marker = " ← EMBEDDING" if layer_idx == 0 else \
                 (" ← FINAL" if layer_idx == len(out1.hidden_states)-1 else "")
        print(f"    Layer {layer_idx:2d}: cos_sim = {csim:.4f}{marker}")

    # Mean-pooled similarity across layers
    print(f"\n  'Mean-pooled' cosine similarity across layers:")
    for layer_idx, (h1, h2) in enumerate(zip(out1.hidden_states,
                                               out2.hidden_states)):
        m1 = h1[0].mean(dim=0).cpu().numpy()
        m2 = h2[0].mean(dim=0).cpu().numpy()
        csim = np.dot(m1, m2) / (np.linalg.norm(m1) * np.linalg.norm(m2) + 1e-8)
        marker = " ← EMBEDDING" if layer_idx == 0 else \
                 (" ← FINAL" if layer_idx == len(out1.hidden_states)-1 else "")
        print(f"    Layer {layer_idx:2d}: cos_sim = {csim:.4f}{marker}")

    del model, tok

    print("\n" + "=" * 60)
    print("DIAGNOSIS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
