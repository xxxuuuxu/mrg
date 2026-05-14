"""CheXbert label extractor wrapper for medical report evaluation.

Uses local BERT + chexbert.pth checkpoint for inference.
No network required — fully offline.
"""

import os
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from typing import List
import numpy as np


# 14 standard CheXpert diseases
CHEXPERT_DISEASES = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Lesion",
    "Lung Opacity",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]


class LocalCheXbert(nn.Module):
    """
    Self-contained CheXbert: BERT-base + 14-disease classification head.

    Loads BERT from a local path and the CheXbert head from a local
    chexbert.pth checkpoint. No HuggingFace network access required.
    """

    def __init__(
        self,
        bert_path: str = "/root/autodl-tmp/mrg/bert",
        checkpoint_path: str = "/root/.cache/chexbert/chexbert.pth",
        num_labels: int = 14,
        device: str = "cuda",
    ):
        super().__init__()
        self.device = device
        self.num_labels = num_labels

        self.bert = AutoModel.from_pretrained(bert_path, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(bert_path, local_files_only=True)

        hidden_size = self.bert.config.hidden_size
        self.classifier = nn.Linear(hidden_size, num_labels)

        ckpt = torch.load(checkpoint_path, map_location=device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif isinstance(ckpt, dict) and "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt

        bert_state = {}
        classifier_state = {}

        for key, value in state_dict.items():
            clean_key = key
            for prefix in ["model.", "module.", "bert_model."]:
                if key.startswith(prefix):
                    clean_key = key[len(prefix):]
                    break

            if any(x in clean_key.lower() for x in ["classifier", "linear", "fc", "head"]):
                if "weight" in clean_key:
                    classifier_state["weight"] = value
                elif "bias" in clean_key:
                    classifier_state["bias"] = value
            elif clean_key.startswith("bert.") or clean_key.startswith("encoder."):
                bert_state[clean_key] = value
            elif any(x in clean_key for x in ["embeddings", "layer.", "pooler"]):
                bert_state[clean_key] = value

        if bert_state:
            self.bert.load_state_dict(bert_state, strict=False)

        if classifier_state:
            try:
                self.classifier.load_state_dict(classifier_state)
            except Exception:
                self._auto_map_head(state_dict)

        self.to(device)
        self.eval()

    def _auto_map_head(self, state_dict):
        """Auto-detect classifier weights from state_dict tensors matching [14, ...]."""
        for key, value in state_dict.items():
            if isinstance(value, torch.Tensor):
                if value.ndim == 2 and value.shape[0] == self.num_labels:
                    self.classifier.weight.data = value.to(self.classifier.weight.device)
                elif value.ndim == 1 and value.shape[0] == self.num_labels:
                    self.classifier.bias.data = value.to(self.classifier.bias.device)

    @torch.no_grad()
    def predict(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Predict 14-disease labels for a list of report texts."""
        results = np.zeros((len(texts), self.num_labels), dtype=np.float32)

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            encoded = self.tokenizer(
                list(batch_texts),
                max_length=256,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            outputs = self.bert(**encoded)
            cls_emb = outputs.last_hidden_state[:, 0, :]
            logits = self.classifier(cls_emb)
            probs = torch.sigmoid(logits)
            results[i:i + len(batch_texts)] = (probs > 0.5).float().cpu().numpy()

        return results


class CheXbertWrapper:
    """
    Wrapper for CheXbert label extraction.

    Tries the official HF model first, then local chexbert.pth checkpoint,
    finally keyword fallback as last resort.
    """

    def __init__(
        self,
        device: str = "cuda",
        model_name: str = "stanford-futuredata/CheXbert",
        bert_path: str = "/root/autodl-tmp/mrg/bert",
        chexbert_path: str = "/root/.cache/chexbert/chexbert.pth",
    ):
        self.device = device
        self.bert_path = bert_path
        self.chexbert_path = chexbert_path
        self.tokenizer = AutoTokenizer.from_pretrained(bert_path, local_files_only=True)
        self.model = None
        self.use_local = False

        # Try official HF model first
        try:
            from transformers import AutoModelForSequenceClassification
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                trust_remote_code=True,
                local_files_only=True,
            )
            self.model.to(device)
            self.model.eval()
            print(f"Loaded official CheXbert from {model_name}")
        except Exception:
            print(f"Official CheXbert unavailable, trying local chexbert.pth ...")
            self._try_local_chexbert()

    def _try_local_chexbert(self):
        """Try loading CheXbert from a local .pth checkpoint."""
        for candidate in [
            self.chexbert_path,
            "/root/.cache/chexbert/chexbert.pth",
            "/root/.cache/chexbert/chexbert/Cache/chexbert.pth",
            os.path.expanduser("~/.cache/chexbert.pth"),
        ]:
            if os.path.exists(candidate):
                try:
                    self.model = LocalCheXbert(
                        bert_path=self.bert_path,
                        checkpoint_path=candidate,
                        device=self.device,
                    )
                    self.use_local = True
                    print(f"Loaded local CheXbert from {candidate}")
                    return
                except Exception as e:
                    print(f"  Failed: {candidate} ({e})")

        print("No local chexbert.pth found. Using keyword fallback (inaccurate).")
        print("For accurate evaluation, place chexbert.pth at ~/.cache/chexbert/chexbert.pth")

    @torch.no_grad()
    def extract_labels(
        self,
        reports: List[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Extract 14-dim disease label vectors from report texts."""
        if self.model is not None:
            if self.use_local:
                return self.model.predict(reports, batch_size=batch_size)
            else:
                return self._extract_official(reports, batch_size)
        else:
            return self._extract_fallback(reports)

    def _extract_official(self, reports: List[str], batch_size: int) -> np.ndarray:
        """Extract labels using the official HF CheXbert model."""
        N = len(reports)
        labels = np.zeros((N, len(CHEXPERT_DISEASES)), dtype=np.float32)

        for i in range(0, N, batch_size):
            batch_texts = reports[i:i + batch_size]
            encoded = self.tokenizer(
                list(batch_texts),
                max_length=256,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            outputs = self.model(**encoded)
            logits = outputs.logits
            probs = torch.sigmoid(logits)
            labels[i:i + len(batch_texts)] = (probs > 0.5).float().cpu().numpy()

        return labels

    def _extract_fallback(self, reports: List[str]) -> np.ndarray:
        """
        Keyword-based fallback extraction.
        Only used when no model checkpoint is available.
        """
        keyword_map = {
            "No Finding": ["no finding", "no acute", "no evidence"],
            "Enlarged Cardiomediastinum": ["enlarged cardiomediastinum",
                                           "wide mediastinum", "mediastinal widening"],
            "Cardiomegaly": ["cardiomegaly", "enlarged heart", "cardiac enlargement",
                            "enlarged cardiac"],
            "Lung Lesion": ["lung lesion", "pulmonary nodule", "lung nodule",
                           "pulmonary mass", "lung mass"],
            "Lung Opacity": ["lung opacity", "opacification",
                            "airspace opacity", "pulmonary opacity"],
            "Edema": ["edema", "pulmonary edema", "fluid overload",
                     "interstitial edema", "alveolar edema"],
            "Consolidation": ["consolidation", "airspace consolidation",
                             "lobar consolidation"],
            "Pneumonia": ["pneumonia", "pneumonic", "infectious",
                         "infiltrate", "infiltrates"],
            "Atelectasis": ["atelectasis", "atelectatic", "volume loss"],
            "Pneumothorax": ["pneumothorax", "pneumothoraces"],
            "Pleural Effusion": ["pleural effusion", "effusion", "pleural fluid"],
            "Pleural Other": ["pleural thickening", "pleural plaque", "pleural disease"],
            "Fracture": ["fracture", "fractured", "rib fracture", "clavicle fracture"],
            "Support Devices": ["support device", "tube", "catheter", "line",
                              "pacemaker", "endotracheal", "ett", "ng tube",
                              "chest tube", "picc"],
        }

        N = len(reports)
        labels = np.zeros((N, len(CHEXPERT_DISEASES)), dtype=np.float32)

        for i, report in enumerate(reports):
            report_lower = report.lower()
            for j, disease in enumerate(CHEXPERT_DISEASES):
                for keyword in keyword_map[disease]:
                    if keyword in report_lower:
                        labels[i, j] = 1.0
                        break

        return labels
