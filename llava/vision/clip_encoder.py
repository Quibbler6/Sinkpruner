#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
# ------------------------------------------------------------------------
# Modified from LLaVA (https://github.com/haotian-liu/LLaVA)
# Copyright 2024 Senqiao Yang
# ------------------------------------------------------------------------
import torch
import os
import torch.nn as nn

from transformers import CLIPVisionModel, CLIPImageProcessor, CLIPVisionConfig
from transformers.models.clip.modeling_clip import CLIPEncoderLayer, CLIPAttention, CLIPEncoder

from .utils import *


class CLIPVisionTowerVisionPrune(nn.Module):
    """Vision-side token selection (SinkPruner Stage 1: Visual Sanitizer).

    Operates on the second-to-last CLIP layer (`hidden_states[-2]`, `attentions[-2]`):
      1. Identify high-norm (attention-sink) patch tokens (top `HIGH_NORM_PCT` by L2 norm).
      2. Select dominant (salience) tokens by CLS->patch attention, with sinks masked out.
      3. Optionally average-pool the sink tokens into a single token that is kept.
      4. Select contextual (diversity) tokens from the remaining pool, either by
         similarity-based de-duplication (VERSION 3_*) or uniform sample & merge (VERSION 2_*).
    """

    @torch.no_grad()
    def forward(self, images):

        if type(images) is list:
            image_features = []
            for image in images:
                image_forward_out = self.vision_tower(image.to(device=self.device, dtype=self.dtype).unsqueeze(0), output_hidden_states=True, output_attentions=True)
                image_feature = self.feature_select(image_forward_out).to(image.dtype)
                image_features.append(image_feature)
        else:

            image_forward_outs = self.vision_tower(images.to(device=self.device, dtype=self.dtype), output_hidden_states=True, output_attentions=True)
            attn_weights  = image_forward_outs.attentions[-2]
            hidden_states = image_forward_outs.hidden_states[-2]
            metric = self.vision_tower.vision_model.encoder.layers[-2].metric
            dominant_num =  self.vision_tower._info["dominant"]
            contextual_num = self.vision_tower._info["contextual"]

            # ------------------------------------------------------------------------------------
            # Version Control for Dominant Token Selection
            # ------------------------------------------------------------------------------------
            VERSION = os.environ.get("VERSION", "1_0")


            if VERSION in ['2_1', '3_1', '2_2', '3_2']:
                # [New Logic for 3.1]: Remove High-Norm Tokens before selecting Dominant Tokens

                # 1. Identify High-Norm Tokens (Sinks)
                # [SinkPruner] Instead of a manually-set absolute threshold, dynamically define
                # the high-norm (sink) tokens as the top `HIGH_NORM_PCT` (default 1%) of patch
                # tokens by L2 norm -- a scale-free percentile rule.
                patch_hidden = hidden_states[:, 1:, :] # [B, N-1, D] (Excluding CLS)
                patch_norms = torch.norm(patch_hidden, p=2, dim=-1) # [B, N-1]
                num_patches = patch_norms.shape[1]
                high_norm_pct = float(os.environ.get("HIGH_NORM_PCT", "0.01"))
                k_high = max(1, int(round(high_norm_pct * num_patches)))  # top 1% count (e.g. 576 -> 6)
                # Build an exact top-1% mask per image (guarantees a consistent count across the batch)
                topk_norm_idx = patch_norms.topk(k_high, dim=1).indices  # [B, k_high]
                high_norm_mask = torch.zeros_like(patch_norms, dtype=torch.bool)  # [B, N-1]
                high_norm_mask.scatter_(1, topk_norm_idx, True)

                # 2. Select Dominant Tokens (Excluding Sinks)
                cls_idx = 0
                cls_attention = attn_weights[:, :, cls_idx, cls_idx+1:] # [B, H, N-1]
                cls_attention_sum = cls_attention.sum(dim=1) # [B, N-1]

                # Mask out High-Norm tokens (set to -inf) so they are not selected as dominant
                cls_attention_masked = cls_attention_sum.masked_fill(high_norm_mask, -float('inf'))
                topk_indices = cls_attention_masked.topk(dominant_num, dim=1).indices

                gather_indices = topk_indices.unsqueeze(-1).expand(-1, -1, hidden_states.shape[-1])
                dominant_tokens = torch.gather(patch_hidden, 1, gather_indices) # [B, K, D]

                # Prepare visualization indices (add 1 for CLS offset)
                all_indices = torch.cat([torch.zeros((hidden_states.shape[0], 1), dtype=topk_indices.dtype, device=topk_indices.device), topk_indices + 1], dim=1)

                # =================================================================
                # [Ablation Logic for 2.2]: Average Pool High-Norm Tokens and Keep
                # =================================================================
                if VERSION in ['2_2', '3_2']:
                    # Calculate Average of Sinks
                    # patch_hidden: [B, N-1, D]
                    # high_norm_mask: [B, N-1]

                    # Zero out non-sink tokens and sum
                    sink_sum = (patch_hidden * high_norm_mask.unsqueeze(-1).to(patch_hidden.dtype)).sum(dim=1) # [B, D]

                    # Count sinks per image to compute mean (clamp min=1 to avoid div by zero)
                    sink_count = high_norm_mask.sum(dim=1, keepdim=True).to(patch_hidden.dtype).clamp(min=1.0) # [B, 1]

                    # [B, 1, D]
                    sink_pooled = (sink_sum / sink_count).unsqueeze(1)

                    # Add the pooled sink token to the preserved dominant tokens
                    dominant_tokens = torch.cat([dominant_tokens, sink_pooled], dim=1)
                # =================================================================

                # 3. Prepare Remaining Pool for Contextual Stage
                # Keep tokens that are NOT Sink AND NOT Dominant
                # Note: 'metric' corresponds to patch tokens
                tokens_to_keep_mask = ~high_norm_mask
                tokens_to_keep_mask.scatter_(1, topk_indices, False)

                # Filter metric and hidden states using the mask
                # Note: This assumes consistent number of high-norm tokens across the batch to allow .view()
                # If high-norm counts differ per image, this view might fail for B>1 without padding.
                metric_patch = metric[:, 1:, :]  # [B, 576, 64]
                metric_filtered = metric_patch[tokens_to_keep_mask].view(hidden_states.shape[0], -1, metric.shape[-1])

                # Filter hidden states (using patch_hidden which excludes CLS)
                hidden_states_filtered = patch_hidden[tokens_to_keep_mask].view(hidden_states.shape[0], -1, hidden_states.shape[-1])

            else:
                # [Original Logic for 2.0 / 3.0]
                cls_idx = 0
                cls_attention = attn_weights[:, :, cls_idx, cls_idx+1:]
                cls_attention_sum = cls_attention.sum(dim=1)
                topk_indices = cls_attention_sum.topk(dominant_num, dim=1).indices + 1
                all_indices = torch.cat([torch.zeros((hidden_states.shape[0], 1), dtype=topk_indices.dtype, device=topk_indices.device), topk_indices], dim=1)

                mask = torch.ones_like(hidden_states[:, :, 0], dtype=torch.bool, device=metric.device).scatter_(1, all_indices, False)
                dominant_tokens = hidden_states.masked_select(~mask.unsqueeze(-1)).view(hidden_states.shape[0], dominant_num + 1, hidden_states.shape[2])

                ### Filter
                metric_filtered = metric[mask].view(hidden_states.shape[0], hidden_states.shape[1] - (dominant_num + 1), metric.shape[2])

                hidden_states_filtered = hidden_states.masked_select(mask.unsqueeze(-1)).view(hidden_states.shape[0], hidden_states.shape[1] - (dominant_num +1), hidden_states.shape[2])


            metric_normalized = metric_filtered / metric_filtered.norm(dim=-1, keepdim=True)

            ## Contextual Visual Tokens
            # ------------------------------------------------------------------------------------
            # Version Control:
            # If version is '3_0' OR '3_1' OR '3_2', use VisPruner Algorithm 1.
            # Otherwise, use the original Uniform Sampling and Merge.
            # ------------------------------------------------------------------------------------
            if VERSION in ['3_0', '3_1', '3_2']:
                # VisPruner Algorithm 1 Implementation
                B, N, C = metric_normalized.shape
                # Initialize indices: [0, 1, ..., N-1] for each batch
                residual_indices = torch.arange(N, device=metric_normalized.device).repeat(B, 1) # (B, N)
                diverse_token_num = contextual_num

                while True:
                    # Gather current tokens based on residual_indices
                    residual_tokens = metric_normalized[torch.arange(B, device=metric_normalized.device).unsqueeze(-1), residual_indices]

                    # Determine how many tokens to remove in this iteration (VisPruner hardcodes max step to 8)
                    r = min(8, residual_tokens.shape[1] - diverse_token_num)
                    if r <= 0:
                        break

                    # Split into two groups (a: even indices, b: odd indices)
                    a, b = residual_tokens[..., ::2, :], residual_tokens[..., 1::2, :] # (B, R // 2, C)

                    # Calculate Similarity: a @ b.T
                    scores = a @ b.transpose(-1, -2) # (B, len(a), len(b))
                    scores = scores.max(dim=-1).values # (B, len(a))

                    # Select tokens to keep in 'a' (remove top r most similar)
                    distinct_indices = scores.argsort(dim=-1, descending=True)[:, r:] # (B, len(a) - r)

                    # Update residual_indices
                    indices_a = residual_indices[..., ::2]
                    indices_b = residual_indices[..., 1::2]

                    kept_indices_a = torch.gather(indices_a, 1, distinct_indices)
                    residual_indices = torch.cat([kept_indices_a, indices_b], dim=-1) # (B, Current_N - r)

                # Final sorting to maintain relative spatial order
                residual_indices = torch.sort(residual_indices, dim=-1).values

                # Gather the final features from hidden_states_filtered
                contextual_tokens = hidden_states_filtered[torch.arange(B, device=hidden_states_filtered.device).unsqueeze(-1), residual_indices]

            else:
                # Baseline logic (uniform sample & merge), used by the VERSION 2_* variants
                step = max(1, metric_normalized.shape[1] // contextual_num)
                target_indices = torch.arange(0, metric_normalized.shape[1], step, device=metric_normalized.device)[:contextual_num]
                target_tokens = metric_normalized[:, target_indices, :]

                tokens_to_merge = metric_normalized[:, ~torch.isin(torch.arange(metric_normalized.shape[1], device=metric_normalized.device), target_indices), :]
                similarity = torch.bmm(tokens_to_merge, target_tokens.transpose(1, 2))
                assign_one_hot = torch.zeros(tokens_to_merge.shape[0], tokens_to_merge.shape[1], contextual_num, dtype=hidden_states_filtered.dtype, device=metric_normalized.device)
                assign_one_hot.scatter_(2, similarity.argmax(dim=2).unsqueeze(-1), 1)
                counts = assign_one_hot.sum(dim=1).clamp(min=1).unsqueeze(-1)
                hidden_to_merge = hidden_states_filtered[:, ~torch.isin(torch.arange(hidden_states_filtered.shape[1], device=hidden_states_filtered.device), target_indices), :]
                aggregated_hidden = torch.bmm(assign_one_hot.transpose(1, 2), hidden_to_merge) / counts
                target_hidden = hidden_states_filtered[:, target_indices, :]

                contextual_tokens = target_hidden + aggregated_hidden

            # Merge with target hidden states and concatenate
            hidden_states_save = torch.cat([dominant_tokens, contextual_tokens], dim=1).to(images.dtype)

        return hidden_states_save, all_indices
