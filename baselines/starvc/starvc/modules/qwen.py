"""Hugging Face causal LM backbone + tokenizer (paper: Qwen2.5-0.5B)."""

from __future__ import annotations

from typing import Any

import torch

from starvc.modules.base import Backbone, Tokenizer
from starvc.registry import register


@register("backbone", "hf_causal_lm")
class HFCausalLM(Backbone):
    """Any HF decoder-only LM with ``.model`` and ``.lm_head`` (Qwen2, Llama, ...).

    ``pretrained=False`` builds a random model from the config;
    ``config_overrides`` changes its size (e.g. the paper's 12-layer ablation).
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B",
        pretrained: bool = True,
        config_overrides: dict[str, Any] | None = None,
        attn_implementation: str = "sdpa",
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        from transformers import AutoConfig, AutoModelForCausalLM

        config = AutoConfig.from_pretrained(model_name, **(config_overrides or {}))
        config._attn_implementation = attn_implementation
        if pretrained:
            self.lm = AutoModelForCausalLM.from_pretrained(model_name, config=config)
        else:
            self.lm = AutoModelForCausalLM.from_config(config)
        if gradient_checkpointing:
            self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.dim = config.hidden_size
        self.text_vocab_size = config.vocab_size

    def embed_text(self, ids):
        return self.lm.get_input_embeddings()(ids)

    def text_logits(self, hidden):
        return self.lm.lm_head(hidden)

    def forward(self, inputs_embeds, attention_mask, position_ids, past_key_values=None, use_cache=False):
        if use_cache and past_key_values is None:
            from transformers import DynamicCache

            past_key_values = DynamicCache()
        out = self.lm.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask.long(),
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        return out.last_hidden_state, (out.past_key_values if use_cache else None)


@register("tokenizer", "hf")
class HFTokenizer(Tokenizer):
    """Defaults match Qwen2.5: EOS = <|endoftext|>, PAD = <|fim_pad|> (unused in pretraining text)."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B", eos_token: str = "<|endoftext|>", pad_token: str = "<|fim_pad|>"):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.eos_id = self.tok.convert_tokens_to_ids(eos_token)
        self.pad_id = self.tok.convert_tokens_to_ids(pad_token)
        if self.eos_id == self.pad_id or self.tok.unk_token_id in (self.eos_id, self.pad_id):
            raise ValueError("EOS and PAD must be distinct known tokens")

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)
