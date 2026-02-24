"""
HuggingFace Transformers LLM Adapter.

Supports LLaMA 3 70B and Mixtral 8x22B (Table 1).
Implementation follows Listing 1.3 of the paper.
"""

from __future__ import annotations

import logging
from cognicrypt.config import LLMConfig
from cognicrypt.llm.base import BaseLLMPrioritizer

logger = logging.getLogger(__name__)

# Default model names per Table 1
HF_MODELS = {
    "llama3": "meta-llama/Meta-Llama-3-70B",
    "mixtral": "mistralai/Mixtral-8x22B-v0.1",
}


class HuggingFaceLLMPrioritizer(BaseLLMPrioritizer):
    """
    HuggingFace Transformers path prioritizer.

    Loads the model with 4-bit quantization (bitsandbytes)
    for efficient GPU inference (Listing 1.3).
    """

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
        except ImportError:
            raise ImportError(
                "pip install transformers>=4.38 torch>=2.2 bitsandbytes accelerate"
            )

        model_name = config.model_name
        if model_name in HF_MODELS:
            model_name = HF_MODELS[model_name]

        logger.info("Loading HuggingFace model: %s (4-bit=%s)", model_name, config.load_in_4bit)

        # Listing 1.3 lines 6-8: tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            padding_side="left",
            token=config.hf_token,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Listing 1.3 lines 9-15: model with 4-bit quantization
        dtype = getattr(torch, config.torch_dtype, torch.bfloat16)
        load_kwargs = {
            "torch_dtype": dtype,
            "device_map": config.device_map,
            "token": config.hf_token,
        }
        if config.load_in_4bit:
            load_kwargs["load_in_4bit"] = True
            load_kwargs["bnb_4bit_compute_dtype"] = dtype

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        self.torch = torch
        logger.info("HuggingFace model loaded successfully")

    def predict(self, constraint_str: str, disasm_str: str) -> float:
        """
        Listing 1.3 lines 26-43: predict maliciousness score.
        """
        prompt = self.format_prompt(constraint_str, disasm_str)

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=self.config.max_tokens,
            truncation=True,
        ).to(self.model.device)

        with self.torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=10,
                temperature=self.config.temperature,
                do_sample=False,
            )

        score_text = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:]
        )
        return self.parse_score(score_text)
