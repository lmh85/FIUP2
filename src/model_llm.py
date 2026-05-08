from dataclasses import dataclass
from typing import Optional
import contextlib

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM
from transformers.file_utils import ModelOutput


@dataclass
class MultiOutput(ModelOutput):
    conv_loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    rec_loss: Optional[torch.FloatTensor] = None
    rec_logits: Optional[torch.FloatTensor] = None


class PromptLLMforCRS(nn.Module):
    def __init__(self, llm: AutoModelForCausalLM):
        super().__init__()
        self.llm = llm
        self.config = llm.config

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        llm = AutoModelForCausalLM.from_pretrained(pretrained_model_name_or_path, **kwargs)
        return cls(llm)

    def resize_token_embeddings(self, new_num_tokens):
        return self.llm.resize_token_embeddings(new_num_tokens)

    def get_input_embeddings(self):
        return self.llm.get_input_embeddings()

    def _prepend_prefix(self, input_ids, attention_mask, prompt_embeds):
        inputs_embeds = self.llm.get_input_embeddings()(input_ids)
        prompt_embeds = prompt_embeds.to(inputs_embeds.dtype)
        batch_size, prefix_len = prompt_embeds.shape[:2]
        combined_embeds = torch.cat([prompt_embeds, inputs_embeds], dim=1)
        prefix_mask = torch.ones(
            batch_size, prefix_len,
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        combined_mask = torch.cat([prefix_mask, attention_mask], dim=1)
        return combined_embeds, combined_mask, prefix_len

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        prompt_embeds=None,
        rec=False,
        entity_embeds=None,
        rec_labels=None,
        conv=False,
        conv_labels=None,
        pretrain_token_embeds=None,
        pretrain_attention_mask=None,
        **kwargs,
    ):
        for k in ['entity_embeds', 'rec_labels', 'conv_labels',
                  'pretrain_token_embeds', 'pretrain_attention_mask']:
            kwargs.pop(k, None)

        llm_no_grad = rec and not conv

        if llm_no_grad and pretrain_token_embeds is not None:
            # pre-training: 用 RoBERTa token_embeds 做 pooled，跳过 Qwen，速度提升 10-20x
            hidden_states = pretrain_token_embeds.float()
            attention_mask = pretrain_attention_mask  # 用 RoBERTa 的 mask
            lm_logits_full = None
        else:
            with contextlib.nullcontext():
                if prompt_embeds is not None:
                    combined_embeds, combined_mask, prefix_len = self._prepend_prefix(
                        input_ids, attention_mask, prompt_embeds
                    )
                    outputs = self.llm(
                        inputs_embeds=combined_embeds,
                        attention_mask=combined_mask,
                        output_hidden_states=True,
                        **kwargs,
                    )
                    hidden_states = outputs.hidden_states[-1][:, prefix_len:].clone()
                    lm_logits_full = outputs.logits[:, prefix_len:].clone()
                else:
                    outputs = self.llm(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        output_hidden_states=True,
                        **kwargs,
                    )
                    hidden_states = outputs.hidden_states[-1].clone()
                    lm_logits_full = outputs.logits.clone()
                del outputs

        rec_loss, rec_logits = None, None
        if rec and entity_embeds is not None:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            entity_embeds = entity_embeds.to(pooled.dtype)
            rec_logits = pooled @ entity_embeds.T
            if rec_labels is not None:
                rec_loss = F.cross_entropy(rec_logits, rec_labels)

        conv_loss, lm_logits = None, None
        if conv:
            lm_logits = lm_logits_full
            if conv_labels is not None:
                shift_logits = lm_logits[..., :-1, :].contiguous()
                shift_labels = conv_labels[..., 1:].contiguous()
                conv_loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                )

        return MultiOutput(
            conv_loss=conv_loss,
            logits=lm_logits,
            rec_loss=rec_loss,
            rec_logits=rec_logits,
        )

    def generate(self, input_ids=None, attention_mask=None, prompt_embeds=None, **kwargs):
        if prompt_embeds is not None:
            combined_embeds, combined_mask, _ = self._prepend_prefix(
                input_ids, attention_mask, prompt_embeds
            )
            return self.llm.generate(
                inputs_embeds=combined_embeds,
                attention_mask=combined_mask,
                **kwargs,
            )
        return self.llm.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        )
