"""Configuration management for Causal-CFG."""

import os
import yaml
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelPathsConfig:
    tokenizer: str = "/root/autodl-tmp/mrg/bert"
    swin: str = "/root/autodl-tmp/mrg/swin-tiny"
    biomed_bert: str = "/root/autodl-tmp/mrg/biomedbert"
    chexbert: str = "/root/autodl-tmp/mrg/chexbert"
    vocab_size: int = 30522


@dataclass
class ExperimentConfig:
    name: str = "causal-cfg-v1"
    seed: int = 42
    output_dir: str = "./outputs"
    log_interval: int = 50
    save_interval: int = 1000
    eval_interval: int = 2000


@dataclass
class DataConfig:
    dataset: str = "iu_xray"
    data_dir: str = "./data/iu_xray"
    processed_dir: str = "./data/processed"
    kb_dir: str = "./data/kb"
    max_seq_len: int = 256
    max_images_per_sample: int = 2
    image_size: int = 224
    num_workers: int = 4
    pin_memory: bool = True


@dataclass
class TokenizerConfig:
    name: str = "bert-base-uncased"
    pad_token_id: int = 0
    bos_token_id: int = 101
    eos_token_id: int = 102


@dataclass
class EncoderConfig:
    backbone: str = "resnet101"
    weights_path: Optional[str] = None    # Local ResNet-101 weights file
    hidden_dim: int = 768
    num_diseases: int = 14
    freeze_after_epoch: int = 3
    cls_loss_weight: float = 0.5
    pretrained: bool = True
    use_attention_pool: bool = True
    attn_entropy_weight: float = 0.01


@dataclass
class RAGConfig:
    enabled: bool = True
    biomed_model: str = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    hidden_dim: int = 768
    num_triplets: int = 14
    top_k: int = 1
    trainable: bool = True


@dataclass
class DecoderConfig:
    vocab_size: int = 30522
    d_model: int = 768
    nhead: int = 8
    num_layers: int = 6
    dim_feedforward: int = 2048
    dropout: float = 0.1
    max_seq_len: int = 512
    alpha: float = 0.5
    use_contrastive: bool = True


@dataclass
class RLConfig:
    enabled: bool = True
    algorithm: str = "grpo"
    num_samples: int = 4
    eps_clip: float = 0.2
    gamma: float = 1.0
    w_ipw: float = 1.0
    w_causal: float = 0.5
    w_cider: float = 0.5
    kl_coef: float = 0.01
    ipw_temperature: float = 1.0


@dataclass
class Phase1Config:
    num_epochs: int = 30
    batch_size: int = 2
    gradient_accumulation_steps: int = 16
    learning_rate: float = 2.0e-4
    lr_scheduler: str = "cosine"
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1.0e-8
    max_grad_norm: float = 1.0
    label_smoothing: float = 0.1
    mixed_precision: str = "fp16"
    gradient_checkpointing: bool = True


@dataclass
class Phase2Config:
    num_epochs: int = 10
    batch_size: int = 2
    learning_rate: float = 5.0e-6
    lr_scheduler: str = "constant"
    warmup_steps: int = 0
    max_grad_norm: float = 1.0
    mixed_precision: str = "fp16"


@dataclass
class GenerationConfig:
    max_length: int = 256
    min_length: int = 30
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 0.9
    num_beams: int = 3
    do_sample: bool = False
    repetition_penalty: float = 1.2


@dataclass
class AblationConfig:
    remove_rag: bool = False
    remove_contrastive: bool = False
    remove_rl: bool = False
    remove_cls_loss: bool = False


@dataclass
class Config:
    model_paths: ModelPathsConfig = field(default_factory=ModelPathsConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    training_phase1: Phase1Config = field(default_factory=Phase1Config)
    training_phase2: Phase2Config = field(default_factory=Phase2Config)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    ablation: AblationConfig = field(default_factory=AblationConfig)


def load_config(config_path: str, ablation_config_path: Optional[str] = None) -> Config:
    """Load config from YAML file(s). If ablation config is provided, it overrides ablation flags."""
    # Load base config
    with open(config_path, "r", encoding="utf-8") as f:
        base_dict = yaml.safe_load(f)

    # Load ablation override if provided
    if ablation_config_path is not None and os.path.exists(ablation_config_path):
        with open(ablation_config_path, "r", encoding="utf-8") as f:
            ablation_dict = yaml.safe_load(f)
        if "ablation" in ablation_dict and "ablation" in base_dict:
            base_dict["ablation"].update(ablation_dict["ablation"])

    cfg = _dict_to_config(base_dict)
    return cfg


def _dict_to_config(d: dict) -> Config:
    """Recursively convert dict to Config dataclass."""
    return Config(
        model_paths=ModelPathsConfig(**d.get("model_paths", {})),
        experiment=ExperimentConfig(**d.get("experiment", {})),
        data=DataConfig(**d.get("data", {})),
        tokenizer=TokenizerConfig(**d.get("tokenizer", {})),
        encoder=EncoderConfig(**d.get("encoder", {})),
        rag=RAGConfig(**d.get("rag", {})),
        decoder=DecoderConfig(**d.get("decoder", {})),
        rl=RLConfig(**d.get("rl", {})),
        training_phase1=Phase1Config(**d.get("training_phase1", {})),
        training_phase2=Phase2Config(**d.get("training_phase2", {})),
        generation=GenerationConfig(**d.get("generation", {})),
        ablation=AblationConfig(**d.get("ablation", {})),
    )
