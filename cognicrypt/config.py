"""
CogniCrypt Configuration Module.

All hyperparameters and settings are taken directly from the paper:
  - Table 1: LLM backends
  - Table 2: Classifier architecture
  - Table 3: System requirements / software deps
  - Listing 1.4: Training hyperparameters
  - Listing 1.5: PPO configuration
"""

from __future__ import annotations

import os
import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Z3Config:
    """Z3 SMT solver settings (Listing 1.2)."""
    timeout_ms: int = 30_000
    unsat_core: bool = True
    parallel_enable: bool = True
    parallel_threads_max: int = 16


@dataclass
class ConcolicConfig:
    """Concolic execution engine settings (Listing 1.1)."""
    max_input_size: int = 4096
    auto_load_libs: bool = False
    use_sim_procedures: bool = True
    exploration_budget: int = 10_000
    z3: Z3Config = field(default_factory=Z3Config)


@dataclass
class ClassifierConfig:
    """Transformer vulnerability classifier settings (Table 2 & Listing 1.4)."""
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 2048
    max_seq_len: int = 2048
    dropout: float = 0.1
    # Training (Listing 1.4)
    batch_size: int = 64
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    epochs: int = 50
    warmup_steps: int = 1000
    fp_weight: float = 5.0
    fn_weight: float = 1.0
    label_smoothing: float = 0.05
    gradient_clip: float = 1.0
    # Scheduler
    scheduler_T0: int = 10
    scheduler_Tmult: int = 2
    # Inference
    threshold: float = 0.5
    # Feature dims
    num_syscall_types: int = 350
    feature_dim: int = 512


@dataclass
class LLMConfig:
    """LLM path prioritizer settings (Table 1 & Listing 1.3)."""
    backend: str = "mock"  # gpt4 | claude3 | gemini15 | llama3 | mixtral | mock
    model_name: str = "mock"
    max_tokens: int = 4096
    temperature: float = 0.1
    # API keys (env vars)
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    google_api_key: Optional[str] = None
    # HuggingFace (LLaMA / Mixtral)
    hf_token: Optional[str] = None
    load_in_4bit: bool = True
    torch_dtype: str = "bfloat16"
    device_map: str = "auto"
    # Prompt template (Listing 1.3)
    prompt_template: str = (
        "Analyze the following symbolic execution path "
        "constraint and disassembly context. Rate the "
        "likelihood (0.0-1.0) that this path leads to "
        "malicious behavior:\n\n"
        "Path Constraint: {constraint}\n"
        "Disassembly: {disasm}\n"
        "Maliciousness Score: "
    )

    def __post_init__(self):
        self.openai_api_key = self.openai_api_key or os.environ.get("OPENAI_API_KEY")
        self.anthropic_api_key = self.anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.google_api_key = self.google_api_key or os.environ.get("GOOGLE_API_KEY")
        self.hf_token = self.hf_token or os.environ.get("HF_TOKEN")


@dataclass
class RLConfig:
    """RL feedback module settings (Listing 1.5)."""
    enabled: bool = True
    lightweight: bool = True  # Use lightweight mock mode
    # PPO hyperparameters (Listing 1.5)
    model_name: str = "meta-llama/Meta-Llama-3-70B"
    learning_rate: float = 1.41e-5
    batch_size: int = 16
    mini_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    ppo_epochs: int = 4
    max_grad_norm: float = 0.5
    target_kl: float = 0.02
    init_kl_coef: float = 0.2
    adap_kl_ctrl: bool = True
    cliprange: float = 0.2
    vf_coef: float = 0.1
    # Reward shaping (Algorithm 3)
    reward_malicious: float = 1.0
    penalty_benign: float = -0.1
    # Lightweight mode
    lightweight_hidden_dim: int = 256
    lightweight_lr: float = 1e-3


@dataclass
class SignatureConfig:
    """Signature synthesis settings (Algorithm 5)."""
    dbscan_eps: float = 0.5
    dbscan_min_pts: int = 5
    embedding_dim: int = 128


@dataclass
class MessageBusConfig:
    """ZeroMQ message bus settings (Section 5.1)."""
    enabled: bool = True
    engine_endpoint: str = "tcp://127.0.0.1:5555"
    classifier_endpoint: str = "tcp://127.0.0.1:5556"
    rl_endpoint: str = "tcp://127.0.0.1:5557"
    prioritizer_endpoint: str = "tcp://127.0.0.1:5558"


@dataclass
class CogniCryptConfig:
    """Top-level configuration container."""
    concolic: ConcolicConfig = field(default_factory=ConcolicConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    signatures: SignatureConfig = field(default_factory=SignatureConfig)
    bus: MessageBusConfig = field(default_factory=MessageBusConfig)
    # Global
    log_level: str = "INFO"
    device: str = "cuda"
    output_dir: str = "./output"
    checkpoint_dir: str = "./checkpoints"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CogniCryptConfig":
        """Load configuration from a YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls._from_dict(data)

    @classmethod
    def _from_dict(cls, data: dict) -> "CogniCryptConfig":
        cfg = cls()
        for section_name, section_cls in [
            ("concolic", ConcolicConfig),
            ("classifier", ClassifierConfig),
            ("llm", LLMConfig),
            ("rl", RLConfig),
            ("signatures", SignatureConfig),
            ("bus", MessageBusConfig),
        ]:
            if section_name in data:
                section_data = data[section_name]
                if section_name == "concolic" and "z3" in section_data:
                    z3_data = section_data.pop("z3")
                    section_data["z3"] = Z3Config(**z3_data)
                setattr(cfg, section_name, section_cls(**section_data))
        for key in ("log_level", "device", "output_dir", "checkpoint_dir"):
            if key in data:
                setattr(cfg, key, data[key])
        return cfg

    def to_dict(self) -> dict:
        """Serialize to dict."""
        import dataclasses
        def _convert(obj):
            if dataclasses.is_dataclass(obj):
                return {k: _convert(v) for k, v in dataclasses.asdict(obj).items()}
            return obj
        return _convert(self)
