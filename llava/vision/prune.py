"""Vision-side token selection for SinkPruner (Stage 1: Visual Sanitizer).

``apply_vision_pruning`` monkey-patches the loaded LLaVA model so that the CLIP
vision tower runs the SinkPruner selection path: high-norm outliers are isolated
and pooled into a single sink token, salience tokens are picked by CLS attention,
and the remaining budget is filled by a similarity-based diversity pass.
"""
from .utils import CLIP_EncoderLayer_forward, CLIPAttention_forward, apply_info
from .clip_encoder import CLIPVisionTowerVisionPrune
from .llava_arch import (
    prepare_inputs_labels_for_multimodal_vision_prune,
    encode_images_vision_prune,
    encode_images_vision_prune_multi,
    restore_image_features_sorted,
)


def apply_vision_pruning(model, dominant=191, contextual=30):
    """Attach vision-side pruning to ``model`` and return it.

    ``dominant`` and ``contextual`` are the salience and diversity pool sizes.
    Their sum is the number of visual tokens the encoder emits.
    """
    apply_info(model.model.vision_tower.vision_tower,
               dominant_num=dominant - 1, contextual_num=contextual)

    from transformers.models.clip.modeling_clip import CLIPEncoderLayer, CLIPAttention

    CLIPEncoderLayer.forward = CLIP_EncoderLayer_forward
    CLIPAttention.forward = CLIPAttention_forward

    from llava.model.multimodal_encoder.clip_encoder import CLIPVisionTower
    CLIPVisionTower.forward = CLIPVisionTowerVisionPrune.forward

    from llava.model.llava_arch import LlavaMetaForCausalLM
    if hasattr(LlavaMetaForCausalLM, 'prepare_inputs_labels_for_multimodal'):
        LlavaMetaForCausalLM.prepare_inputs_labels_for_multimodal = (
            prepare_inputs_labels_for_multimodal_vision_prune)
        LlavaMetaForCausalLM.restore_image_features_sorted = restore_image_features_sorted
        LlavaMetaForCausalLM.encode_images_vision_prune_multi = encode_images_vision_prune_multi
        LlavaMetaForCausalLM.encode_images_vision_prune = encode_images_vision_prune

    return model
