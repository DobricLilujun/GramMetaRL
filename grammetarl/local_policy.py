"""A local, in-process chat policy for the P1 measurements.

Why this exists: every P1 signal number so far was measured against an OpenAI-compatible endpoint
(Ollama serving gemma3:12b). To re-measure the same signals on an SFT-warmed policy there are two ways
to serve it: stand up another HTTP server, or generate in-process. The second keeps the measurement
honest by construction - the sampling code path in `scripts/p1_reward_smoke.py` is identical, only the
text source changes - and it removes a whole class of "the server changed the behaviour" confounds
(quantisation, chat template, sampling defaults).

`transformers`/`torch` are imported lazily so the extraction pipeline and its tests never touch them.
"""
from __future__ import annotations

from typing import Any


class LocalChatPolicy:
    """Chat-style generate() around a Hugging Face causal LM, optionally with a LoRA adapter.

    `chat()` returns `(text, meta)` with the same shape as `grammetarl.llm_http.chat_text`, so call
    sites do not care which backend they got. `temperature=0` (or None) means greedy.
    """

    def __init__(
        self,
        model_path: str,
        adapter_path: str | None = None,
        device: str = "cuda:0",
        max_prompt_tokens: int = 512,
        quantize: str = "",
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        kwargs: dict[str, object] = {"torch_dtype": torch.bfloat16, "device_map": device}
        if quantize == "4bit":
            # On a shared card a 12B bf16 policy does not always fit, and the policy numbers measured so
            # far came from a QUANTISED server (Ollama GGUF) anyway. Quantising is only legitimate if the
            # base and the SFT'd adapter are measured under the same stack, so the choice is recorded by
            # the caller in the artifact rather than left implicit.
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        self.quantize = quantize or "none(bf16)"
        model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
            model = model.merge_and_unload()
        model.eval()
        self.model = model
        self.max_prompt_tokens = max_prompt_tokens

    def chat(
        self,
        messages: list[dict[str, Any]],
        api_key: str | None = None,
        timeout: int | None = None,
        max_tokens: int = 128,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        torch = self._torch
        tok = self.tokenizer
        text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = tok(text, return_tensors="pt", truncation=True,
                     max_length=self.max_prompt_tokens).to(self.model.device)
        do_sample = bool(temperature and temperature > 0)
        kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": int(max_tokens),
            "do_sample": do_sample,
            "pad_token_id": tok.pad_token_id or tok.eos_token_id,
        }
        if do_sample:
            kwargs["temperature"] = float(temperature)
            kwargs["top_p"] = 0.95
        with torch.no_grad():
            out = self.model.generate(**kwargs)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        answer = tok.decode(new_tokens, skip_special_tokens=True).strip()
        return answer, {"usage": {"completion_tokens": int(new_tokens.shape[0])},
                       "finish_reason": "length" if new_tokens.shape[0] >= max_tokens else "stop"}
