import torch
import os

VERSION = os.getenv("VERSION", "1_0")
V2_0 = VERSION != "1_0"

RETAIN_TOKN = int(os.getenv("RETAIN_TOKN", "192"))

# ------------------------------------------------------------------------------------
# Ablation hooks (read at import time; the launching shell must export before python starts)
#   PRUNE_LOC     : comma-separated LLM prune layer indices, e.g. "2,6,15" (default [2,6,15]).
#   SPARSE_TOKENS : comma-separated per-stage retain counts, e.g. "54,36,22". When set, it
#                   overrides sparse_token_dict[RETAIN_TOKN]. Length must match len(PRUNE_LOC).
# These let a layer-position / pruning-rate sensitivity analysis vary the prune layers and
# per-stage budgets WITHOUT editing code, while keeping the vision side (image_shape=2*retain)
# fixed by RETAIN_TOKN.
# ------------------------------------------------------------------------------------
_PRUNE_LOC_ENV = os.getenv("PRUNE_LOC", "").strip()
PRUNE_LOC = [int(x) for x in _PRUNE_LOC_ENV.split(",") if x.strip() != ""] if _PRUNE_LOC_ENV else [2, 6, 15]
layer_dict = {loc: i for i, loc in enumerate(PRUNE_LOC)}

_SPARSE_TOKENS_ENV = os.getenv("SPARSE_TOKENS", "").strip()
SPARSE_TOKENS_OVERRIDE = [int(x) for x in _SPARSE_TOKENS_ENV.split(",") if x.strip() != ""] if _SPARSE_TOKENS_ENV else None
# for llava v1.5
sparse_token_list_192 = [300, 200, 110] if not V2_0 else [300, 200, 118]       # 2*576  4*300 10*200  16*110
sparse_token_list_128 = [230, 130, 92]  # 2 * 256 + 4 * 238 + 10 * 96 + 16 * 72
sparse_token_list_96 = [238, 48, 26] if not V2_0 else [246, 54, 28]

sparse_token_list_64 = [110, 74, 42] # 2 * 128 + 4 * 110 + 10 * 74 + 16 * 42

sparse_token_list_32 = [54, 36, 22]

sparse_token_list_58 = [104, 68, 36]

sparse_token_list_576 = [576, 576, 576]

# ------------------------------------------------------------------------------------
# for llava-NeXT-7b (llava-v1.6-vicuna-7b, 32 LLM layers)
# ------------------------------------------------------------------------------------
# The vision side emits a fixed 2*retain tokens (dominant+contextual), which is the initial
# v_token_num (=image_shape) entering the LLM. The LLM prunes at layers 2/6/15 down to
# [s0,s1,s2]. The per-layer visual-token count over the 32 layers is:
#   layers[0,1]      -> 2*retain   (2 layers)
#   layers[2..5]     -> s0         (4 layers)
#   layers[6..14]    -> s1         (9 layers)
#   layers[15..31]   -> s2         (17 layers)
# Mean "Equal Tokens" = int( (2*(2*retain) + 4*s0 + 9*s1 + 17*s2) / 32 ), strictly == retain.
#   retain=320 (2R=640): (1280 + 4*540 + 9*360 + 17*210)/32 = 10250/32 = 320.31 -> 320
#   retain=160 (2R=320): ( 640 + 4*270 + 9*180 + 17*106)/32 =  5142/32 = 160.68 -> 160
sparse_token_list_320 = [540, 360, 210]
sparse_token_list_160 = [270, 180, 106]

sparse_token_dict = {
    576: sparse_token_list_576,
    192: sparse_token_list_192,
    128: sparse_token_list_128,
    96 : sparse_token_list_96,
    64 : sparse_token_list_64,
    58 : sparse_token_list_58,
    32 : sparse_token_list_32,
    320: sparse_token_list_320,
    160: sparse_token_list_160,
}

def attn_postprocess_topk(self_attn_weights, v_token_start, v_token_num, text_token_start, t_token_idx, layer_idx):
    '''
    self_attn_weights: [B, H, L, L]
    '''
    self_attn_weights = self_attn_weights.mean(1) # B, L[Q], L[K]

    t_token_idx = t_token_idx[1] + text_token_start
    relation_vis_text = self_attn_weights[:, t_token_idx , v_token_start: v_token_start+v_token_num] # B, L2, L1

    relation_vis_text = relation_vis_text.mean(1) # B, L1

    relation_vis = relation_vis_text
    s_flag = True       # s_flag controls whether token merge is needed.

    sparse_token_list = SPARSE_TOKENS_OVERRIDE if SPARSE_TOKENS_OVERRIDE is not None else sparse_token_dict[RETAIN_TOKN]

    if v_token_num != 0:
        mask = torch.zeros_like(relation_vis, dtype=bool)
        _, indices = torch.topk(relation_vis, min(sparse_token_list[layer_dict[layer_idx]], v_token_num - 1), dim=1)
        mask[0][indices] = 1
    else:
        mask = torch.ones_like(relation_vis_text, dtype=bool)
        s_flag = False
    return mask, s_flag, relation_vis_text

def select_attn_head_by_sum(self_attn_weights, t_token_idx, v_token_start, text_token_start):
    # [1,28,token_num,token_num] -> [28,text_token_num,visual_token_num]
    each_head_text_to_visual_attn = self_attn_weights[0][:, t_token_idx , v_token_start: text_token_start]
    # [28,text_token_num,visual_token_num] -> [28]
    sum_attn_per_head = each_head_text_to_visual_attn.sum((1,2))
    select_attn_head_idx = sum_attn_per_head.topk(14)[1]

    return self_attn_weights[:,select_attn_head_idx,:,:][:,:,:] #(B, H_selected, L_t, L_v)

if __name__ == "__main__":

    self_attn_weights, v_token_start, v_token_num, text_token_start = torch.rand(4, 16, 1084, 1084), 36, 576, 700
    mask = attn_postprocess_topk(self_attn_weights, v_token_start, v_token_num, text_token_start)
    print(mask.shape)
