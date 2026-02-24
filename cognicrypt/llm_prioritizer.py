"""LLM‑based path prioritiser for CogniCrypt.

The CogniCrypt paper proposes using a large language model (LLM) to
rank symbolic execution paths according to their likelihood of
revealing malicious behaviour【948279467055932†L465-L521】.  The LLM receives
the symbolic path constraint and a disassembly context as input and
returns a score in the range [0,1], which is used to weight the
priority queue in Algorithm 1【948279467055932†L509-L514】.

In this simplified implementation we provide two modes of operation:

* If the Hugging Face `transformers` library is available (and a
  supported model name is provided), the prioritiser will load that
  model and use it to generate a score.  Note that we only load
  causal language models in CPU‑only mode, which can be slow on large
  models.  This behaviour is primarily for demonstration.
* If `transformers` is not available or a model name is not
  specified, the prioritiser falls back to a pseudo‑random scoring
  function based on hashing the constraint and disassembly.  This
  provides deterministic ordering without requiring network or GPU
  access.

The prompt template used for LLM scoring loosely follows the one
shown in Listing 1.3 of the paper【948279467055932†L810-L860】.  Users can
customise the template when constructing the prioritiser.
"""

from __future__ import annotations

import hashlib
import logging
import random
from typing import Optional

try:
    # Hugging Face Transformers is optional
    from transformers import AutoTokenizer, AutoModelForCausalLM  # type: ignore
    import torch  # type: ignore
except Exception:
    AutoTokenizer = None  # type: ignore
    AutoModelForCausalLM = None  # type: ignore
    torch = None  # type: ignore


class LLMPathPrioritizer:
    """Path prioritiser using a large language model or a fallback hash.

    Parameters
    ----------
    model_name : str or None, optional
        The name of a Hugging Face model to load.  If `None` (the
        default) or if the transformers library is unavailable, a
        deterministic hash‑based scoring function will be used instead.
    prompt_template : str, optional
        A Python format string defining the prompt presented to the
        model.  It must include `{constraint}` and `{disasm}` tokens
        which will be replaced by the path constraint string and
        disassembly context respectively.  See Listing 1.3 for an
        example prompt【948279467055932†L810-L860】.
    device : str, optional
        Torch device on which to run the model (e.g., `"cpu"` or
        `"cuda"`).  Ignored when the fallback scoring is used.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        prompt_template: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch and torch.cuda.is_available() else "cpu")
        self._use_model = False
        self.tokenizer = None
        self.model = None
        # Default prompt loosely based on Listing 1.3【948279467055932†L810-L860】
        self.prompt_template = (
            prompt_template
            or "Analyze the following symbolic execution path constraint "
            "and disassembly context. Rate the likelihood (0.0-1.0) that this path "
            "leads to malicious behavior:\n\n"
            "Path Constraint: {constraint}\nDisassembly: {disasm}\n"
            "Maliciousness Score:"
        )
        if AutoTokenizer and AutoModelForCausalLM and model_name:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
                self.model = AutoModelForCausalLM.from_pretrained(model_name)
                if torch is not None:
                    self.model.to(self.device)
                self._use_model = True
            except Exception as exc:
                logging.warning(
                    "Failed to load model %s (%s); falling back to hash‑based scoring",
                    model_name,
                    exc,
                )
                self._use_model = False

    def _model_score(self, constraint_str: str, disasm_str: str) -> float:
        """Generate a maliciousness score using the loaded LLM.

        This method follows the approach outlined in Listing 1.3, where
        the prompt is fed into a causal language model and the next
        token generation is read as a floating‑point number.  Here we
        generate up to 10 new tokens and parse the resulting text
        as a float.  Errors will cause the method to return a
        random score.
        """
        assert self.model is not None and self.tokenizer is not None
        prompt = self.prompt_template.format(constraint=constraint_str, disasm=disasm_str)
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=4096, truncation=True).to(self.device)  # type: ignore
        try:
            with torch.no_grad():  # type: ignore
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=10,
                    temperature=0.1,
                    do_sample=False,
                )
            # Strip the prompt tokens to get the model's completion
            completion_ids = outputs[0][inputs["input_ids"].shape[1] :]
            completion_text = self.tokenizer.decode(completion_ids)
            score_str = completion_text.strip().split()[0]
            return float(score_str)
        except Exception:
            # In case of any failure (e.g. parsing), return a random score
            return random.random()

    def _hash_score(self, constraint_str: str, disasm_str: str) -> float:
        """Deterministically map constraint/disassembly to a score in [0,1]."""
        h = hashlib.sha256()
        h.update(constraint_str.encode("utf-8", errors="ignore"))
        h.update(b"||")
        h.update(disasm_str.encode("utf-8", errors="ignore"))
        digest = h.digest()
        # Convert first 8 bytes of digest to integer and normalise
        value = int.from_bytes(digest[:8], byteorder="big")
        return (value % 10_000) / 10_000.0

    def predict(self, constraint_str: str, disasm_str: str) -> float:
        """Predict the maliciousness probability for a given path.

        If an LLM is loaded this delegates to :meth:`_model_score`,
        otherwise it falls back to a deterministic hash‑based score.
        """
        if self._use_model:
            return self._model_score(constraint_str, disasm_str)
        return self._hash_score(constraint_str, disasm_str)