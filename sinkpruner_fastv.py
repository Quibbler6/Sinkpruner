"""Official-FastV port for LLaVA-1.5-7B on transformers 4.37.2.

Faithful reimplementation of FastV (Chen et al., 2024) matching the reference
`fastv_forward.py`: at decoder layer K (`agg_layer`), rank the image tokens by the
average attention they receive from the last query token at layer K-1, keep the top
`keep` image tokens, and mask out the rest for all layers >= K (attention masking,
KV-cache preserved). System-prompt length (image start index) is captured dynamically
from `prepare_inputs_labels_for_multimodal`.
"""
import types
import torch
from typing import List, Optional, Union
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask


def _fastv_llama_forward(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[List[torch.FloatTensor]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
) -> Union[tuple, BaseModelOutputWithPast]:
    output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    use_cache = use_cache if use_cache is not None else self.config.use_cache
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    if input_ids is not None and inputs_embeds is not None:
        raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
    elif input_ids is not None:
        batch_size, seq_length = input_ids.shape[:2]
    elif inputs_embeds is not None:
        batch_size, seq_length = inputs_embeds.shape[:2]
    else:
        raise ValueError("You have to specify either input_ids or inputs_embeds")

    past_key_values_length = 0
    if use_cache:
        use_legacy_cache = not isinstance(past_key_values, Cache)
        if use_legacy_cache:
            past_key_values = DynamicCache.from_legacy_cache(past_key_values)
        past_key_values_length = past_key_values.get_usable_length(seq_length)

    if position_ids is None:
        device = input_ids.device if input_ids is not None else inputs_embeds.device
        position_ids = torch.arange(past_key_values_length, seq_length + past_key_values_length, dtype=torch.long, device=device)
        position_ids = position_ids.unsqueeze(0)

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    seq_length_with_past = seq_length + past_key_values_length
    device = inputs_embeds.device

    # FastV config
    SYS = getattr(self, "fast_v_sys_length", None)
    IMG_LEN = getattr(self, "fast_v_image_token_length", 576)
    KEEP = getattr(self, "fast_v_attention_rank", IMG_LEN)
    K = getattr(self, "fast_v_agg_layer", 2)
    do_fastv = SYS is not None and KEEP < IMG_LEN

    def build_4d(mask2d):
        return _prepare_4d_causal_attention_mask(mask2d, (batch_size, seq_length), inputs_embeds, past_key_values_length)

    base_mask = build_4d(None if attention_mask is None else attention_mask)
    hidden_states = inputs_embeds

    all_hidden_states = () if output_hidden_states else None
    all_self_attns = () if output_attentions else None
    next_decoder_cache = None
    gen_mask = None
    prev_attn = None

    for idx, decoder_layer in enumerate(self.layers):
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if not do_fastv:
            layer_mask = base_mask
            want_attn = output_attentions
        elif idx < K:
            layer_mask = base_mask
            want_attn = True  # need layer K-1 attention to rank
        elif idx == K:
            if prev_attn is not None:
                avg = torch.mean(prev_attn, dim=1)[0]           # [q, kv] avg over heads, batch0
                last_tok = avg[-1]                               # attention from last query token
                img_attn = last_tok[SYS:SYS + IMG_LEN]
                k = min(int(KEEP), img_attn.shape[0])
                top_idx = img_attn.topk(k).indices + SYS
                m2d = torch.ones((batch_size, seq_length_with_past), dtype=torch.bool, device=device)
                m2d[:, SYS:SYS + IMG_LEN] = False
                m2d[:, top_idx] = True
                gen_mask = build_4d(m2d)
            layer_mask = gen_mask if gen_mask is not None else base_mask
            want_attn = output_attentions
        else:
            layer_mask = gen_mask if gen_mask is not None else base_mask
            want_attn = output_attentions

        layer_outputs = decoder_layer(
            hidden_states,
            attention_mask=layer_mask,
            position_ids=position_ids,
            past_key_value=past_key_values,
            output_attentions=want_attn,
            use_cache=use_cache,
        )
        hidden_states = layer_outputs[0]
        if do_fastv and idx == K - 1:
            prev_attn = layer_outputs[1]

        if use_cache:
            next_decoder_cache = layer_outputs[2 if want_attn else 1]
        if output_attentions:
            all_self_attns += (layer_outputs[1],)

    hidden_states = self.norm(hidden_states)
    if output_hidden_states:
        all_hidden_states += (hidden_states,)

    next_cache = None
    if use_cache:
        next_cache = next_decoder_cache.to_legacy_cache() if use_legacy_cache else next_decoder_cache
    if not return_dict:
        return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
    return BaseModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=next_cache,
        hidden_states=all_hidden_states,
        attentions=all_self_attns,
    )


def apply_fastv(model, keep, layer_k=2, image_token_len=576):
    """Patch a plain LLaVA-1.5 model to run FastV (keep `keep` image tokens from layer K)."""
    from llava.constants import IMAGE_TOKEN_INDEX
    lm = model.model  # LlamaModel
    lm.fast_v_image_token_length = int(image_token_len)
    lm.fast_v_attention_rank = int(keep)
    lm.fast_v_agg_layer = int(layer_k)
    lm.fast_v_sys_length = None

    # capture image-token start index (system-prompt length) dynamically
    orig_prepare = model.prepare_inputs_labels_for_multimodal

    def prepare_hook(self, input_ids, *args, **kwargs):
        try:
            row = input_ids[0] if input_ids is not None else None
            if row is not None:
                pos = (row == IMAGE_TOKEN_INDEX).nonzero(as_tuple=False)
                if pos.numel() > 0:
                    lm.fast_v_sys_length = int(pos[0].item())
        except Exception:
            pass
        return orig_prepare(input_ids, *args, **kwargs)

    model.prepare_inputs_labels_for_multimodal = types.MethodType(prepare_hook, model)
    lm.forward = types.MethodType(_fastv_llama_forward, lm)
    return model
