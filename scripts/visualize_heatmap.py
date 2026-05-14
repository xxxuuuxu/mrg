"""
Visual Feature Extraction Heatmap Visualization (Enhanced)
=================================================================
升级版: 支持多种 CAM 方法对比, 精确定位视觉特征聚焦问题。

CAM 方法:
  - grad_cam    标准 Grad-CAM (梯度平均池化)
  - grad_cam++  Grad-CAM Plus (二阶正梯度加权, 对小病灶更敏感)
  - score_cam   Score-CAM (无梯度, 基于特征扰动重要性, 最可信)
  - activation  特征 L2 范数 (无监督, 反映 backbone 固有偏好)
  - all          同时运行上述所有方法并对比

用法:
  python scripts/visualize_heatmap.py --method all --num_samples 5
  python scripts/visualize_heatmap.py --method grad_cam++,score_cam --num_samples 10
  python scripts/visualize_heatmap.py --method activation --num_samples 20
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from pathlib import Path
import sys
import json
import argparse
from torchvision import transforms
from typing import Optional, List, Dict, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.modules.encoder import PurifiedVisualEncoder
from src.config import load_config

# ══════════════════════════════════════════════════════════════════
# Constants
# ══════════════════════════════════════════════════════════════════
DISEASE_NAMES = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
    "Enlarged C-M", "Fracture", "Lung Lesion", "Lung Opacity",
    "No Finding", "Pleural Effusion", "Pleural Other", "Pneumonia",
    "Pneumothorax", "Support Devices",
]

DENORMALIZE_MEAN = [0.485, 0.456, 0.406]
DENORMALIZE_STD  = [0.229, 0.224, 0.225]

# Swin-Tiny 各 stage 的 spatial resolution (用于多层级可视化)
# Stage 1: 56x56, Stage 2: 28x28, Stage 3: 14x14, Stage 4: 7x7
STAGE_RESOLUTIONS = {0: 56, 1: 28, 2: 14, 3: 7}


# ══════════════════════════════════════════════════════════════════
# Utility Functions
# ══════════════════════════════════════════════════════════════════
def denormalize(tensor: torch.Tensor) -> np.ndarray:
    img = tensor.clone().permute(1, 2, 0).cpu().numpy()
    for i in range(3):
        img[:, :, i] = img[:, :, i] * DENORMALIZE_STD[i] + DENORMALIZE_MEAN[i]
    return np.clip(img, 0, 1)


def load_image(path: str, image_size: int = 224) -> torch.Tensor:
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=DENORMALIZE_MEAN, std=DENORMALIZE_STD),
    ])
    return transform(Image.open(path).convert("RGB"))


def resolve_image_path(image_rel: str, image_root: str,
                        project_root: str = ".") -> Optional[str]:
    image_rel = image_rel.replace("\\", "/")
    candidates = [
        Path(image_rel),
        Path(project_root) / image_rel,
        Path(image_root) / Path(image_rel).name,
    ]
    parts = image_rel.split("/")
    if "images" in parts:
        idx = parts.index("images")
        candidates.append(Path(image_root).parent / "/".join(parts[idx:]))
    for n in [2, 3]:
        if len(parts) >= n:
            candidates.append(Path(image_root) / "/".join(parts[-n:]))
    for p in candidates:
        try:
            if p.exists():
                return str(p)
        except OSError:
            pass
    return None


def _grid_size(seq_len: int) -> int:
    return int(np.sqrt(seq_len))


def _cam_to_heatmap(cam_1d: torch.Tensor, target_size: int = 224,
                    normalize: bool = True,
                    p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    """将一维 CAM 向量 [S] 转为 2D heatmap [H, W], 支持 percentile 归一化."""
    S = cam_1d.size(0)
    g = _grid_size(S)
    cam_2d = cam_1d.view(1, 1, g, g)
    cam_2d = F.interpolate(cam_2d, size=(target_size, target_size),
                           mode="bilinear", align_corners=False)
    result = cam_2d.squeeze().detach().cpu().numpy()

    if normalize:
        # Percentile-based normalization: 减少离群值的干扰
        vmin, vmax = np.percentile(result, p_low), np.percentile(result, p_high)
        if vmax - vmin > 1e-8:
            result = (result - vmin) / (vmax - vmin)
            result = np.clip(result, 0, 1)
        else:
            c_min, c_max = result.min(), result.max()
            if c_max - c_min > 1e-8:
                result = (result - c_min) / (c_max - c_min)
    return result


def overlay_heatmap(image_rgb: np.ndarray, heatmap: np.ndarray,
                    alpha: float = 0.5, cmap_name: str = "jet") -> np.ndarray:
    cmap_obj = cm.get_cmap(cmap_name)
    heatmap_colored = cmap_obj(heatmap)[:, :, :3]
    return np.clip(alpha * heatmap_colored + (1 - alpha) * image_rgb, 0, 1)


# ══════════════════════════════════════════════════════════════════
# Activation Capture
# ══════════════════════════════════════════════════════════════════
class ActivationCapture:
    """捕获 Swin backbone 各层级的激活图."""

    def __init__(self, encoder: PurifiedVisualEncoder):
        self.encoder = encoder
        self._stage_activations: Dict[int, torch.Tensor] = {}
        self._handles = []

        # 注册每个 stage 最后一层的 hook
        swin = encoder.swin
        for stage_idx, stage_layers in enumerate(swin.encoder.layers):
            # stage_layers.blocks[-1] 是该 stage 最后一个 block
            last_block = stage_layers.blocks[-1]
            handle = last_block.register_forward_hook(
                self._make_hook(stage_idx)
            )
            self._handles.append(handle)

        # 也 hook 整个 Swin 的最终输出 (用于 Grad-CAM)
        self._final_activation = None

        def _final_hook(module, inp, output):
            if hasattr(output, "last_hidden_state"):
                self._final_activation = output.last_hidden_state
            elif isinstance(output, (list, tuple)):
                self._final_activation = output[0]
            else:
                self._final_activation = output

        self._final_handle = swin.register_forward_hook(_final_hook)

    def _make_hook(self, stage_idx: int):
        def hook(module, inp, output):
            # output of a SwinBlock is (hidden_states,)
            if isinstance(output, tuple):
                self._stage_activations[stage_idx] = output[0]
            else:
                self._stage_activations[stage_idx] = output
        return hook

    def clear(self):
        self._stage_activations.clear()
        self._final_activation = None

    def remove_all(self):
        for h in self._handles:
            h.remove()
        self._final_handle.remove()


# ══════════════════════════════════════════════════════════════════
# CAM Methods
# ══════════════════════════════════════════════════════════════════
class StandardGradCAM:
    """标准 Grad-CAM: w_k = global_avg_pool(gradient)"""

    def __init__(self, capture: ActivationCapture):
        self.capture = capture

    def compute(self, image: torch.Tensor,
                target_class: Optional[int] = None) -> np.ndarray:
        self.capture.encoder.zero_grad()
        self.capture.clear()

        images = image.unsqueeze(0).unsqueeze(0)
        outputs = self.capture.encoder(images)
        disease_logits = outputs["disease_logits"]

        if target_class is None:
            target_class = disease_logits.argmax(dim=1).item()

        act = self.capture._final_activation  # [1, S, D]
        score = disease_logits[0, target_class]

        grad = torch.autograd.grad(score, act,
                                   retain_graph=False, create_graph=False)[0]
        weights = grad.mean(dim=1, keepdim=True)
        cam = (weights * act).sum(dim=-1)
        cam = F.relu(cam).squeeze(0)  # [S]
        return _cam_to_heatmap(cam)


class GradCAMPlusPlus:
    """
    Grad-CAM++: 使用二阶正梯度加权, 对小病灶和多实例定位更好.

    w_k^c = Σ_i Σ_j α_{ij}^{kc} * ReLU(∂Y^c/∂A_{ij}^k)
    其中 α 由二阶导数决定, 增强了对小激活区域的敏感度.
    """

    def __init__(self, capture: ActivationCapture):
        self.capture = capture

    def compute(self, image: torch.Tensor,
                target_class: Optional[int] = None) -> np.ndarray:
        self.capture.encoder.zero_grad()
        self.capture.clear()

        images = image.unsqueeze(0).unsqueeze(0)
        outputs = self.capture.encoder(images)
        disease_logits = outputs["disease_logits"]

        if target_class is None:
            target_class = disease_logits.argmax(dim=1).item()

        act = self.capture._final_activation  # [1, S, D]
        score = disease_logits[0, target_class]

        # 一阶梯度
        grad = torch.autograd.grad(score, act,
                                   retain_graph=True, create_graph=True)[0]
        # 正梯度部分
        grad_relu = F.relu(grad)  # [1, S, D]

        # 二阶梯度: 对一阶梯度的平方和求导
        grad_2 = torch.autograd.grad(
            grad_relu.sum(), act,
            retain_graph=False, create_graph=False
        )[0]  # [1, S, D]

        # Grad-CAM++ 权重: alpha = grad_2 / (2*grad_2 + Σ(grad_relu^3))
        grad_2_sq = grad_2.pow(2)
        grad_relu_3 = grad_relu.pow(3)

        sum_grad_relu_3 = grad_relu_3.sum(dim=1, keepdim=True)
        denom = 2 * grad_2_sq + sum_grad_relu_3 + 1e-8
        alpha = grad_2_sq / denom

        # 加权求和
        weights = (alpha * grad_relu).sum(dim=1, keepdim=True)  # [1, 1, D]
        cam = (weights * act).sum(dim=-1)
        cam = F.relu(cam).squeeze(0)
        return _cam_to_heatmap(cam)


class ScoreCAM:
    """
    Score-CAM: 无梯度方法, 基于特征扰动.

    核心思想: 对每个通道 k, 将该通道的激活图作为 mask 乘回原图,
    比较扰动前后的目标 logit 变化, 变化越大 = 该通道越重要.

    这不受梯度饱和/消失影响, 是"最诚实"的 CAM 方法.
    """

    def __init__(self, capture: ActivationCapture):
        self.capture = capture

    def compute(self, image: torch.Tensor,
                target_class: Optional[int] = None,
                max_channels: int = 256) -> np.ndarray:
        """
        Score-CAM 需要对每个通道做一次前向, 比较慢.
        max_channels 限制做 CAM 的通道数. 我们选激活最强的 top-k 通道.
        """
        self.capture.encoder.eval()
        self.capture.clear()

        images = image.unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            outputs = self.capture.encoder(images)
            disease_logits = outputs["disease_logits"]

        if target_class is None:
            target_class = disease_logits.argmax(dim=1).item()

        base_score = disease_logits[0, target_class].item()

        act = self.capture._final_activation  # [1, S, D]
        B, S, D = act.shape
        _g = int(np.sqrt(S))

        # 选 top-k 激活最强的通道 (减少计算量)
        channel_act = act.abs().mean(dim=1).squeeze(0)  # [D]
        top_k = min(max_channels, D)
        _, top_indices = torch.topk(channel_act, top_k)

        importance = torch.zeros(D, device=act.device)

        for ch_idx in top_indices:
            # 取该通道的激活图, upsample 到原图大小
            channel_map = act[0, :, ch_idx]  # [S]
            channel_map = channel_map.view(1, 1, _g, _g)
            channel_map_up = F.interpolate(
                channel_map, size=(224, 224),
                mode="bilinear", align_corners=False
            )  # [1, 1, 224, 224]

            # Min-max normalize
            cmin, cmax = channel_map_up.min(), channel_map_up.max()
            if cmax - cmin > 1e-8:
                channel_map_up = (channel_map_up - cmin) / (cmax - cmin)

            # 把 mask 应用到图像上
            masked_image = image.unsqueeze(0).unsqueeze(0) * channel_map_up
            with torch.no_grad():
                masked_outputs = self.capture.encoder(masked_image)
                masked_score = masked_outputs["disease_logits"][0, target_class].item()

            importance[ch_idx] = masked_score - base_score

        # 用 importance 作为权重, 加权求和激活图
        importance_relu = F.relu(importance)
        if importance_relu.sum() > 0:
            cam = (act.squeeze(0) * importance_relu.unsqueeze(0)).sum(dim=-1)  # [S]
        else:
            cam = act.squeeze(0).norm(dim=-1)

        cam = F.relu(cam)
        return _cam_to_heatmap(cam)


class MultiStageCAM:
    """
    多层级 CAM: 同时展示 Swin 不同 stage 的特征激活.

    Stage 0 (56x56): 最底层, 纹理/边缘
    Stage 1 (28x28): 低级结构
    Stage 2 (14x14): 中级语义
    Stage 3 (7x7):   高级语义 (用于分类)
    """

    def __init__(self, capture: ActivationCapture):
        self.capture = capture

    def compute(self, image: torch.Tensor) -> Dict[int, np.ndarray]:
        """返回 {stage_idx: heatmap_224x224}"""
        self.capture.encoder.eval()
        self.capture.clear()

        images = image.unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            self.capture.encoder(images)

        result = {}
        for stage_idx, act in self.capture._stage_activations.items():
            # act: [1, S_stage, D_stage]
            act_norm = act.norm(dim=-1).squeeze(0)  # [S]
            result[stage_idx] = _cam_to_heatmap(act_norm)
        return result


class FeatureActivationMap:
    """V_patch L2 范数激活图 (无监督, 反映模型固有偏好)."""

    def __init__(self, encoder: PurifiedVisualEncoder):
        self.encoder = encoder

    def compute(self, image: torch.Tensor) -> np.ndarray:
        self.encoder.eval()
        with torch.no_grad():
            images = image.unsqueeze(0).unsqueeze(0)
            outputs = self.encoder(images)
            V_patch = outputs["V_patch"]
        activation = V_patch.norm(dim=-1).squeeze(0)
        return _cam_to_heatmap(activation)


class AttentionWeightMap:
    """
    直接可视化 attention pooling 的权重 (不依赖梯度).

    如果 encoder 使用了 use_attention_pool=True,
    forward 输出中会包含 attn_weights [B, S], 直接作为热力图.

    这是最诚实的可视化: 显示模型自己选择聚焦的区域.
    """

    def __init__(self, encoder: PurifiedVisualEncoder):
        self.encoder = encoder

    def compute(self, image: torch.Tensor) -> Optional[np.ndarray]:
        self.encoder.eval()
        with torch.no_grad():
            images = image.unsqueeze(0).unsqueeze(0)
            outputs = self.encoder(images)
            attn = outputs.get("attn_weights", None)
            if attn is None:
                return None
        return _cam_to_heatmap(attn.squeeze(0))


# ══════════════════════════════════════════════════════════════════
# Visualization
# ══════════════════════════════════════════════════════════════════
def plot_cam_comparison(image_rgb: np.ndarray,
                        cam_results: Dict[str, np.ndarray],
                        sample_id: str,
                        output_dir: str) -> None:
    """
    并排对比不同 CAM 方法的结果。
    这让用户直观判断哪些方法是收敛的、哪些是发散的。
    """
    methods = list(cam_results.keys())
    n = len(methods)
    n_cols = min(3, n)
    n_rows = (n + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(5 * n_cols, 5 * n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes[None, :]

    for idx, method_name in enumerate(methods):
        row, col = idx // n_cols, idx % n_cols
        ax = axes[row][col]
        ax.imshow(overlay_heatmap(image_rgb, cam_results[method_name]))
        ax.set_title(method_name, fontsize=11)
        ax.axis("off")

    for idx in range(n, n_rows * n_cols):
        axes[idx // n_cols][idx % n_cols].axis("off")

    fig.suptitle(f"CAM Comparison — {sample_id}", fontsize=13)
    plt.tight_layout()
    out = os.path.join(output_dir, f"{sample_id}_cam_comparison.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [comparison] → {out}")


def plot_multistage(image_rgb: np.ndarray,
                    stage_maps: Dict[int, np.ndarray],
                    sample_id: str,
                    output_dir: str) -> None:
    """展示 Swin 4 个 stage 的特征激活"""
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
    axes[0].imshow(image_rgb, cmap="gray")
    axes[0].set_title("Original", fontsize=11)
    axes[0].axis("off")

    stage_names = {0: "Stage 1 (56×56)\nTexture/Edge",
                   1: "Stage 2 (28×28)\nLow-level Structure",
                   2: "Stage 3 (14×14)\nMid-level Semantics",
                   3: "Stage 4 (7×7)\nHigh-level Semantics"}
    for si in sorted(stage_maps.keys()):
        ax = axes[si + 1]
        im = ax.imshow(stage_maps[si], cmap="hot", vmin=0, vmax=1)
        ax.set_title(stage_names.get(si, f"Stage {si}"), fontsize=9)
        ax.axis("off")
    plt.colorbar(im, ax=axes[-1], fraction=0.046)

    fig.suptitle(f"Multi-Stage Feature Activation — {sample_id}", fontsize=13)
    plt.tight_layout()
    out = os.path.join(output_dir, f"{sample_id}_multistage.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [multistage] → {out}")


def plot_disease_cams(image_rgb: np.ndarray,
                      disease_maps: Dict[str, Tuple[float, np.ndarray]],
                      disease_labels: Optional[np.ndarray],
                      sample_id: str, method_name: str,
                      output_dir: str) -> None:
    """各疾病类别的 CAM 大图."""
    n = len(disease_maps)
    n_cols = min(4, n)
    n_rows = (n + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4 * n_cols, 3.5 * n_rows))
    if n_rows == 1:
        axes = np.array([axes]) if n_cols > 1 else np.array([[axes]])

    for idx, (dname, (prob, cam)) in enumerate(disease_maps.items()):
        row, col = idx // n_cols, idx % n_cols
        ax = axes[row][col]
        ax.imshow(overlay_heatmap(image_rgb, cam))
        d_idx = DISEASE_NAMES.index(dname)
        gt_str = " [GT]" if (disease_labels is not None and
                             disease_labels[d_idx] == 1) else ""
        tc = "green" if gt_str else "black"
        ax.set_title(f"{dname}\np={prob:.3f}{gt_str}", fontsize=9, color=tc)
        ax.axis("off")

    for idx in range(n, n_rows * n_cols):
        axes[idx // n_cols][idx % n_cols].axis("off")

    fig.suptitle(f"Grad-CAM++ by Disease — {sample_id}", fontsize=13)
    plt.tight_layout()
    out = os.path.join(output_dir, f"{sample_id}_{method_name}_disease.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [{method_name}_disease] → {out}")


# ══════════════════════════════════════════════════════════════════
# Main visualization logic
# ══════════════════════════════════════════════════════════════════
def visualize_sample(encoder: PurifiedVisualEncoder,
                     image_path: str,
                     sample_id: str,
                     disease_labels: Optional[np.ndarray],
                     methods: List[str],
                     output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    device = next(encoder.parameters()).device
    image_tensor = load_image(image_path).to(device)
    image_rgb = denormalize(image_tensor)

    # 获取 disease probabilities (所有方法共用)
    with torch.no_grad():
        images = image_tensor.unsqueeze(0).unsqueeze(0)
        outputs = encoder(images)
        logits = outputs["disease_logits"][0]
        probs = torch.sigmoid(logits).cpu().numpy()

    top_indices = np.argsort(probs)[::-1]
    active_diseases = [i for i in top_indices if probs[i] > 0.1]
    if len(active_diseases) < 5:
        active_diseases = top_indices[:5].tolist()

    capture = ActivationCapture(encoder)
    cam_comparison = {}  # method_name -> heatmap (for the predicted class)

    # ── Activation ──
    if "activation" in methods:
        fam = FeatureActivationMap(encoder)
        act_map = fam.compute(image_tensor)
        cam_comparison["activation"] = act_map

        # 同时尝试提取 attention weights
        awm = AttentionWeightMap(encoder)
        attn_map = awm.compute(image_tensor)
        if attn_map is not None:
            cam_comparison["attn_weights"] = attn_map

        n_plots = 3 + (1 if attn_map is not None else 0)
        fig, axes = plt.subplots(1, n_plots, figsize=(4.5 * n_plots, 5))
        axes[0].imshow(image_rgb, cmap="gray")
        axes[0].set_title("Original", fontsize=12)
        axes[0].axis("off")
        im = axes[1].imshow(act_map, cmap="jet", vmin=0, vmax=1)
        axes[1].set_title("Feature L2 Activation", fontsize=12)
        axes[1].axis("off")
        plt.colorbar(im, ax=axes[1], fraction=0.046)
        axes[2].imshow(overlay_heatmap(image_rgb, act_map))
        axes[2].set_title("Overlay", fontsize=12)
        axes[2].axis("off")
        if attn_map is not None:
            axes[3].imshow(overlay_heatmap(image_rgb, attn_map))
            axes[3].set_title("Attn Pool Weights\n(learned focus)", fontsize=12)
            axes[3].axis("off")
        plt.tight_layout()
        out = os.path.join(output_dir, f"{sample_id}_activation.png")
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [activation] → {out}{' (incl. attn weights)' if attn_map is not None else ''}")

    # ── Multi-stage ──
    if "multistage" in methods:
        ms_cam = MultiStageCAM(capture)
        stage_maps = ms_cam.compute(image_tensor)
        plot_multistage(image_rgb, stage_maps, sample_id, output_dir)
        # Add stage 4 (same as final) to comparison
        if 3 in stage_maps:
            cam_comparison["multistage_s4"] = stage_maps[3]

    # ── Standard Grad-CAM ──
    if "grad_cam" in methods:
        gc = StandardGradCAM(capture)
        pred_class = logits.argmax().item()
        try:
            gc_map = gc.compute(image_tensor, target_class=pred_class)
            cam_comparison["grad_cam"] = gc_map
            disease_cams = {}
            for di in active_diseases:
                disease_cams[DISEASE_NAMES[di]] = (
                    probs[di], gc.compute(image_tensor.clone(), target_class=di))
            plot_disease_cams(image_rgb, disease_cams, disease_labels,
                              sample_id, "grad_cam", output_dir)
        except Exception as e:
            print(f"  WARNING: grad_cam failed: {e}")

    # ── Grad-CAM++ ──
    if "grad_cam++" in methods:
        gcpp = GradCAMPlusPlus(capture)
        pred_class = logits.argmax().item()
        try:
            gcpp_map = gcpp.compute(image_tensor, target_class=pred_class)
            cam_comparison["grad_cam++"] = gcpp_map
            disease_cams = {}
            for di in active_diseases:
                disease_cams[DISEASE_NAMES[di]] = (
                    probs[di], gcpp.compute(image_tensor.clone(), target_class=di))
            plot_disease_cams(image_rgb, disease_cams, disease_labels,
                              sample_id, "gradcam_plusplus", output_dir)
        except Exception as e:
            print(f"  WARNING: grad_cam++ failed: {e}")

    # ── Score-CAM ──
    if "score_cam" in methods:
        sc = ScoreCAM(capture)
        pred_class = logits.argmax().item()
        try:
            sc_map = sc.compute(image_tensor, target_class=pred_class)
            cam_comparison["score_cam"] = sc_map
            # Score-CAM per disease is expensive; just top-3
            for di in active_diseases[:3]:
                try:
                    di_map = sc.compute(image_tensor.clone(), target_class=di)
                    cam_comparison[f"score_cam_{DISEASE_NAMES[di]}"] = di_map
                except Exception:
                    pass
        except Exception as e:
            print(f"  WARNING: score_cam failed: {e}")

    # ── CAM 对比图 ──
    if len(cam_comparison) >= 2:
        plot_cam_comparison(image_rgb, cam_comparison, sample_id, output_dir)

    capture.remove_all()


# ══════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Visual Feature Heatmap Visualization (Enhanced)")
    parser.add_argument("--checkpoint", type=str,
                        default="outputs/real_data_test/model.pt")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data_json", type=str,
                        default="data/processed/val.json")
    parser.add_argument("--image_root", type=str,
                        default="data/iu_xray/iu_xray/images")
    parser.add_argument("--method", type=str, default="all",
                        help="CAM 方法: activation, multistage, grad_cam, "
                             "grad_cam++, score_cam, all (逗号分隔)")
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="./outputs/heatmaps")
    parser.add_argument("--device", type=str, default="cuda",
                        choices=["cuda", "cpu"])
    parser.add_argument("--specific_ids", type=str, nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # 解析 method
    if args.method == "all":
        methods = ["activation", "multistage", "grad_cam", "grad_cam++", "score_cam"]
    else:
        methods = [m.strip() for m in args.method.split(",")]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    project_root = str(Path(__file__).parent.parent)

    print(f"Device: {device}  |  Methods: {methods}")
    print("=" * 60)

    # ── 加载模型 ──
    need_checkpoint = any(m in methods for m in
                          ["grad_cam", "grad_cam++", "score_cam"])
    if need_checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.exists():
            print(f"ERROR: Checkpoint not found: {args.checkpoint}")
            print("  Use --method activation,multistage for no-checkpoint modes")
            sys.exit(1)
        cfg = load_config(args.config)
        for key in ["tokenizer", "swin", "biomed_bert", "chexbert"]:
            old = getattr(cfg.model_paths, key, "")
            if old.startswith("/root/"):
                local = Path(project_root) / Path(old).name
                if local.exists():
                    setattr(cfg.model_paths, key, str(local))
        if cfg.encoder.backbone.startswith("/root/"):
            local_swin = Path(project_root) / "swin-tiny"
            if local_swin.exists():
                cfg.encoder.backbone = str(local_swin)

        from src.models.causal_cfg import CausalCFG
        model = CausalCFG(cfg)
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        model.to(device)
        model.eval()
        encoder = model.encoder
        print(f"Loaded checkpoint: epoch={ckpt.get('epoch','?')}, "
              f"step={ckpt.get('global_step','?')}")
    else:
        cfg = load_config(args.config)
        if cfg.encoder.backbone.startswith("/root/"):
            local_swin = Path(project_root) / "swin-tiny"
            if local_swin.exists():
                cfg.encoder.backbone = str(local_swin)
        encoder = PurifiedVisualEncoder(
            backbone_name=cfg.encoder.backbone,
            hidden_dim=cfg.encoder.hidden_dim,
            num_diseases=cfg.encoder.num_diseases,
            pretrained=True,
        )
        encoder.to(device)
        encoder.eval()
        print("Using pretrained Swin-Tiny backbone")

    # ── 加载数据 ──
    with open(args.data_json, "r", encoding="utf-8") as f:
        samples = json.load(f)

    if args.specific_ids:
        id_map = {}
        for s in samples:
            sid = str(s.get("id", s.get("sample_id", "")))
            id_map[sid] = s
        selected = [id_map[sid] for sid in args.specific_ids if sid in id_map]
    else:
        indices = np.random.choice(len(samples),
                                   size=min(args.num_samples, len(samples)),
                                   replace=False)
        selected = [samples[i] for i in indices]

    print(f"Visualizing {len(selected)} samples → {args.output_dir}/")

    # ── Disease labels ──
    label_paths = [
        Path(project_root) / "data" / "kb" / "train_labels.npy",
        Path(project_root) / "data" / "kb" / "test_labels.npy",
    ]
    disease_labels_all = None
    for lp in label_paths:
        if lp.exists():
            disease_labels_all = np.load(str(lp))
            print(f"Loaded disease labels from {lp}")
            break

    # ── 逐个可视化 ──
    success = 0
    for i, sample in enumerate(selected):
        sample_id = sample.get("id", sample.get("sample_id", str(i)))
        image_paths = sample.get("image_paths",
                                 [sample.get("image_path", "")])
        if not image_paths or not image_paths[0]:
            print(f"[{i+1}/{len(selected)}] {sample_id}: SKIP (no image)")
            continue
        img_path = resolve_image_path(image_paths[0], args.image_root,
                                      project_root)
        if img_path is None:
            print(f"[{i+1}/{len(selected)}] {sample_id}: SKIP (not found)")
            continue

        gt_labels = None
        if disease_labels_all is not None:
            for j, s in enumerate(samples):
                if str(s.get("id", "")) == str(sample_id) and \
                   j < len(disease_labels_all):
                    gt_labels = disease_labels_all[j]
                    break

        print(f"[{i+1}/{len(selected)}] {sample_id}")
        try:
            visualize_sample(encoder, img_path, sample_id, gt_labels,
                             methods, args.output_dir)
            success += 1
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    print(f"\nDone. {success}/{len(selected)} samples saved to "
          f"{args.output_dir}/")


if __name__ == "__main__":
    main()
