import argparse
import torch
import os
import json
import pandas as pd
from tqdm import tqdm
import shortuuid
import matplotlib.pyplot as plt
import numpy as np
import math
from PIL import Image
import sys 

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, process_images, load_image_from_base64, get_model_name_from_path

# ================= 1. 增强版 Hook 类 =================

class ManualAttentionCapture:
    def __init__(self, model, layer_idx):
        self.model = model
        self.layer_idx = layer_idx
        self.hook_handle = None
        self.captured_attn = None
        self.captured_sink = None  # 新增：用于存储 Sink Value
    
    def __enter__(self):
        llm = self.model.model if hasattr(self.model, 'model') else self.model
        if not (hasattr(llm, 'layers') and self.layer_idx < len(llm.layers)):
            print(f"❌ [ERROR] Layer {self.layer_idx} 不存在。")
            return self
            
        # Hook 该层的输入 LayerNorm，获取进入 Attention 之前的特征 x
        target_module = llm.layers[self.layer_idx].input_layernorm
        attn_module = llm.layers[self.layer_idx].self_attn 
        
        def hook(module, input, output):
            if self.captured_attn is not None:
                return

            hidden_states = output # [Batch, SeqLen, Dim]
            
            with torch.no_grad():
                # --- 1. 计算 Attention Matrix (保持不变) ---
                q = attn_module.q_proj(hidden_states)
                k = attn_module.k_proj(hidden_states)
                
                bsz, q_len, _ = q.size()
                n_heads = attn_module.num_heads
                d_head = attn_module.head_dim
                
                q = q.view(bsz, q_len, n_heads, d_head).transpose(1, 2)
                k = k.view(bsz, q_len, n_heads, d_head).transpose(1, 2)
                
                scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_head)
                probs = torch.softmax(scores, dim=-1)
                
                self.captured_attn = probs.detach().cpu()

                # --- 2. 修改：计算 Sink Dimension Value (指定 D_sink = {1415, 2533}) ---
                # 公式: phi(x) = max_{d in D_sink} (|x[d] / RMS(x)|)
                
                # 1. 计算 RMS: sqrt(mean(x^2))
                rms = torch.sqrt(torch.mean(hidden_states.pow(2), dim=-1, keepdim=True)) # [Batch, SeqLen, 1]
                
                # 2. Normalize
                norm_x = hidden_states / (rms + 1e-6) # [Batch, SeqLen, Dim]
                
                # 3. 提取指定 Sink Dimensions
                # LLaVA-1.5-7B 的 Sink Dimensions
                target_dims = torch.tensor([1415, 2533], device=hidden_states.device, dtype=torch.long)
                
                # 使用 index_select 在最后一个维度提取
                # 结果 shape: [Batch, SeqLen, 2]
                selected_norm_x = torch.index_select(norm_x, dim=-1, index=target_dims)
                
                # 4. 在选定的维度中取绝对值的最大值
                sink_values = torch.max(torch.abs(selected_norm_x), dim=-1).values # [Batch, SeqLen]
                
                self.captured_sink = sink_values.detach().cpu()
                
                print(f"🔧 [HOOK] Layer {self.layer_idx} 捕获成功 (SeqLen: {q_len}, D_sink indices: {target_dims.tolist()})")

        self.hook_handle = target_module.register_forward_hook(hook)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.hook_handle:
            self.hook_handle.remove()

# ================= 2. 绘图函数 =================

def plot_sink_distribution(sink_vals, attn_vals, layer_idx, save_path="sink_distribution.png"):
    if not sink_vals:
        print("⚠️ No data to plot.")
        return
    
    print(f"📊 正在绘制 {len(sink_vals)} 个点的散点图...")
    plt.figure(figsize=(10, 8))
    
    plt.scatter(sink_vals, attn_vals, alpha=0.2, s=10, c='#7B68EE', edgecolors='none')
    
    plt.title(f"Visual attention sink tokens distribution", fontsize=24, fontweight='bold')
    plt.xlabel("Sink dimension value", fontsize=18)
    plt.ylabel("Attention weights", fontsize=18)
    plt.yscale('log')
    plt.tick_params(axis='both', labelsize=18)
    plt.grid(True, which="both", ls="-", alpha=0.1)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"✅ 结果已保存至: {os.path.abspath(save_path)}")
    plt.close()

# ================= 3. 辅助函数 =================

all_options = ['A', 'B', 'C', 'D']

def split_list(lst, n):
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]

def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]

def is_none(value):
    if value is None: return True
    if type(value) is float and math.isnan(value): return True
    if type(value) is str and value.lower() == 'nan': return True
    if type(value) is str and value.lower() == 'none': return True
    return False

def get_options(row, options):
    parsed_options = []
    for option in options:
        option_value = row[option]
        if is_none(option_value): break
        parsed_options.append(option_value)
    return parsed_options

# ================= 4. 主评估函数 =================

def eval_model(args):
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(model_path, args.model_base, model_name)

    # --- Vision-side pruning setup ---
    VERSION = os.getenv("VERSION", "1_0")
    RETAIN_TOKN = int(os.getenv("RETAIN_TOKN", "192"))
    from llava.vision import apply_vision_pruning
    if VERSION in ['2_0', '2_1', '2_2'] and RETAIN_TOKN == 64:
        model = apply_vision_pruning(model, dominant=108, contextual=20)
    elif VERSION in ['2_0', '2_1', '2_2'] and RETAIN_TOKN == 32:
        model = apply_vision_pruning(model, dominant=54, contextual=10)
    elif VERSION in ['3_0', '3_1', '3_2'] and RETAIN_TOKN == 64:
        model = apply_vision_pruning(model, dominant=64, contextual=64)
    elif VERSION in ['3_0', '3_1', '3_2'] and RETAIN_TOKN == 32:
        model = apply_vision_pruning(model, dominant=32, contextual=32)
    elif VERSION in ['3_0', '3_1', '3_2'] and RETAIN_TOKN == 128:
        model = apply_vision_pruning(model, dominant=128, contextual=128)
    else:
        Exception("Unsupported VERSION and RETAIN_TOKN combination")
    # -----------------------

    questions = pd.read_table(os.path.expanduser(args.question_file))
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")
    retained_tokens = args.retained_tokens

    if 'plain' in model_name and 'finetune' not in model_name.lower() and 'mmtag' not in args.conv_mode:
        args.conv_mode = args.conv_mode + '_mmtag'

    # ================= 🔴 强制覆盖参数 (解决 shell 脚本不传参问题) =================
    
    # # 如果命令行没有传 vis_layer_idx，这里强制设为 10 (你可以改为你想要的层，比如 2, 15)
    # VIS_LAYER = args.vis_layer_idx if args.vis_layer_idx is not None else 10
    
    # # 强制限制为 10 个样本
    # VIS_LIMIT = args.vis_limit if args.vis_limit else 10
    
    # print(f"\n" + "="*50)
    # print(f"🚀 DEBUG MODE ACTIVATED")
    # print(f"🎯 Target Layer: {VIS_LAYER}")
    # print(f"🛑 Limit: {VIS_LIMIT} cases")
    # print("="*50 + "\n")

    # # 统计变量
    # all_sink_values = []
    # all_attn_means = []
    # vis_count = 0
    
    # # === [ADD] 新增统计累加器 ===
    # stat_accum_vis_tokens = 0      # visual tokens 总量
    # stat_accum_sink_tokens = 0     # sink tokens (>5) 总量
    # stat_case_ratios = []          # 每个 case 的占比 (sink/vis)
    # ==========================

    # ===========================================================================

    for index, row in tqdm(questions.iterrows(), total=len(questions)):
        options = get_options(row, all_options)
        cur_option_char = all_options[:len(options)]
        num_rounds = len(options) if args.all_rounds else 1

        for round_idx in range(num_rounds):
            idx = row['index']
            question = row['question']
            hint = row['hint']
            image = load_image_from_base64(row['image'])
            if not is_none(hint): question = hint + '\n' + question
            for option_char, option in zip(all_options[:len(options)], options):
                question = question + '\n' + option_char + '. ' + option
            qs = cur_prompt = question
            if model.config.mm_use_im_start_end:
                qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
            else:
                qs = DEFAULT_IMAGE_TOKEN + '\n' + qs

            if args.single_pred_prompt:
                qs += '\n' + "Answer with the option's letter from the given choices directly."

            conv = conv_templates[args.conv_mode].copy()
            conv.append_message(conv.roles[0], qs)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()

            input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
            image_tensor = process_images([image], image_processor, model.config)[0]

            # ================= Hook 挂载 =================
            # capture_ctx = ManualAttentionCapture(model, VIS_LAYER)
            # capture_ctx.__enter__()
            # ============================================

            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids,
                    images=image_tensor.unsqueeze(0).half().cuda(),
                    image_sizes=[image.size],
                    retained_tokens = retained_tokens,
                    do_sample=True if args.temperature > 0 else False,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_beams=args.num_beams,
                    max_new_tokens=1024,
                    use_cache=True)
            
            # # # ================= 数据收集 =================
            # # capture_ctx.__exit__(None, None, None)
            
            # if capture_ctx.captured_attn is not None:
            #     attn_map = capture_ctx.captured_attn[0].mean(dim=0) 
            #     sink_vals = capture_ctx.captured_sink[0]
            #     total_seq_len = attn_map.shape[0]

            #     # locate visual tokens after compression
            #     input_len = input_ids.shape[1]
            #     try:
            #         v_start_idx = (input_ids[0] == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0][0].item()
            #     except:
            #         v_start_idx = 1 # Fallback
                
            #     # Visual Tokens 的长度 = (Total - (Input - 1))
            #     # 注意：这里假设 hook 抓取的是 prefill 阶段，SeqLen = Input + Visual (encoded)
            #     # 如果 generate 产生了新 token，total_seq_len 会变长，但 hook 如果只抓第一次 forward 就没问题
            #     # ManualAttentionCapture 的逻辑里有 `if self.captured_attn is not None: return`，保证只抓第一次
                
            #     # 文本部分长度 (除去 <image>)
            #     text_len_in_input = input_len - 1
            #     num_visual_tokens = total_seq_len - text_len_in_input
                
            #     v_end_idx = v_start_idx + num_visual_tokens
                
            #     if v_end_idx <= total_seq_len:
            #         vis_sink_vals = sink_vals[v_start_idx:v_end_idx]
                    
            #         # 取 v_end_idx 之后的所有 token (Prompt 后缀 + 生成的 tokens) 作为 Query
            #         if v_end_idx < total_seq_len:
            #             text_to_vis_attn = attn_map[v_end_idx:, v_start_idx:v_end_idx]
            #             vis_attn_means = text_to_vis_attn.mean(dim=0)

            #             if len(vis_sink_vals) == len(vis_attn_means):
            #                 all_sink_values.extend(vis_sink_vals.tolist())
            #                 all_attn_means.extend(vis_attn_means.tolist())
                            
            #                 # === [ADD] 统计当前 Case 的数据 ===
            #                 cur_vis_len = len(vis_sink_vals)
            #                 cur_sink_count = (vis_sink_vals > 5).sum().item()
                            
            #                 stat_accum_vis_tokens += cur_vis_len
            #                 stat_accum_sink_tokens += cur_sink_count
                            
            #                 ratio = cur_sink_count / cur_vis_len if cur_vis_len > 0 else 0
            #                 stat_case_ratios.append(ratio)
            #                 # =================================

            #                 vis_count += 1
            #                 print(f"📊 [PROGRESS] Collected case {vis_count}/{VIS_LIMIT}. Visual Tokens: {cur_vis_len}, Sinks>5: {cur_sink_count}")
            #             else:
            #                 print(f"⚠️ Dims mismatch: Sink {len(vis_sink_vals)} vs Attn {len(vis_attn_means)}")
            # else:
            #     print("⚠️ [WARN] Hook did not capture any data!")
            # # ============================================

            outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
            ans_file.write(json.dumps({"question_id": idx, "text": outputs}) + "\n")
            ans_file.flush()

            options = options[1:] + options[:1]
            cur_option_char = cur_option_char[1:] + cur_option_char[:1]

        # ================= 强制退出逻辑 =================
        # if vis_count >= VIS_LIMIT:
        #     print(f"\n🛑 Reached limit of {VIS_LIMIT} cases. Drawing plot and exiting...")
        #     RETAIN_TOKN=os.getenv("RETAIN_TOKN", "64")
        #     VERSION=os.getenv("VERSION", "1_0")
        #     save_name = f"v{VERSION}_sink_distribution_layer_{VIS_LAYER}_vision_prune_{RETAIN_TOKN}.png"
        #     plot_sink_distribution(all_sink_values, all_attn_means, VIS_LAYER, save_path=save_name)
            
        #     # === [ADD] 打印统计结果 ===
        #     if vis_count > 0:
        #         avg_vis = stat_accum_vis_tokens / vis_count
        #         avg_sink = stat_accum_sink_tokens / vis_count
        #         avg_ratio = sum(stat_case_ratios) / len(stat_case_ratios)
                
        #         print("\n" + "="*40)
        #         print("📊 [STATISTICS RESULT]")
        #         print(f"Layer Index: {VIS_LAYER}")
        #         print(f"Total Cases: {vis_count}")
        #         print(f"Average Visual Tokens per Case     : {avg_vis:.4f}")
        #         print(f"Average Attention Sink Tokens (>5) : {avg_sink:.4f}")
        #         print(f"Average Sink Ratio (Sinks/Vis)     : {avg_ratio * 100:.2f}%")
        #         print("="*40 + "\n")
        #     # =========================
            
            # ans_file.close()
            # # 强制终止程序
            # sys.exit(0) 
        # ===============================================

    ans_file.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, default="")
    parser.add_argument("--question-file", type=str, default="tables/question.jsonl")
    parser.add_argument("--answers-file", type=str, default="answer.jsonl")
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--all-rounds", action="store_true")
    parser.add_argument("--single-pred-prompt", action="store_true")
    parser.add_argument("--lang", type=str, default="en")
    parser.add_argument("--retained_tokens", type=int, default=192)
    
    # 哪怕 shell 脚本没传，我们也在代码里默认开启，或者在这里手动解析
    parser.add_argument("--vis-layer-idx", type=int, default=2)
    parser.add_argument("--vis-limit", type=int, default=10)
    
    args = parser.parse_args()

    eval_model(args)