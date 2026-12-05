import torch

torch.backends.cuda.matmul.allow_tf32 = True

import os
import sys
import logging
from tqdm import tqdm
from datetime import timedelta

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model

from accelerate import Accelerator, DistributedType, InitProcessGroupKwargs
from accelerate.state import AcceleratorState
from typing import List, Optional, Union, Tuple
import warnings

warnings.filterwarnings("ignore")

eval_logger = logging.getLogger("lmms-eval")

# Make the repository root importable so the installed `llava` package resolves even when
# lmms-eval is launched from another working directory.
_SINKPRUNER_ROOT = os.environ.get("SINKPRUNER_ROOT", os.path.expanduser("~/sinkpruner"))
if _SINKPRUNER_ROOT not in sys.path:
    sys.path.insert(0, _SINKPRUNER_ROOT)

try:
    # NOTE: score.py reads VERSION / RETAIN_TOKN at IMPORT time, so the launching
    # shell MUST export VERSION and RETAIN_TOKN before python starts.
    from llava.model.builder import load_pretrained_model
    from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
    from llava.conversation import conv_templates
    from llava.vision import apply_vision_pruning
except Exception as e:
    eval_logger.debug("SinkPruner is not installed correctly.\nError: %s" % e)


@register_model("sinkpruner")
class SinkPruner(lmms):
    """
    SinkPruner on LLaVA-1.5-7B: a text-guided LLM-side pruner operating on top of a
    vision-side sanitizer that removes high-norm attention sinks.

    Pruning is controlled by process-level env vars (set by the eval launch script, because
    llava/model/.../score.py reads them at import time):
      VERSION      : vision-side selection variant (SinkPruner uses "3_2").
      RETAIN_TOKN  : visual-token budget (e.g. 32). Selects the per-stage LLM budget
                     (sparse_token_list_32 = [54,36,22]) and the salience/diversity split.

    High-norm (sink) tokens are dynamically defined as the top 1% of patch tokens by L2 norm
    (see llava/vision/clip_encoder.py); no manual norm threshold is used.

    Only batch_size=1 is supported (variable-length token pruning).
    """

    def __init__(
        self,
        pretrained: str,
        truncation: Optional[bool] = True,
        device: Optional[str] = "cuda:0",
        batch_size: Optional[Union[int, str]] = 1,
        model_name=None,
        device_map="cuda:0",
        conv_template="vicuna_v1",
        use_cache=True,
        dynamic_sparse: Union[bool, str] = True,
        **kwargs,
    ) -> None:
        super().__init__()
        assert kwargs == {}, f"Unexpected kwargs: {kwargs}"

        accelerator_kwargs = InitProcessGroupKwargs(timeout=timedelta(weeks=52))
        accelerator = Accelerator(kwargs_handlers=[accelerator_kwargs])
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        elif accelerator.num_processes == 1 and device_map == "auto":
            self._device = torch.device(device)
            self.device_map = device_map
        else:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"

        if isinstance(dynamic_sparse, str):
            dynamic_sparse = dynamic_sparse.lower() in ("1", "true", "yes")

        self.VERSION = os.environ.get("VERSION", "1_0")
        self.RETAIN_TOKN = int(os.environ.get("RETAIN_TOKN", "192"))
        # Pruning-method selector for controlled comparison (all on the SAME LLaVA-1.5-7B):
        #   "sinkpruner" (default): text-guided LLM-side prune + sink-aware vision side.
        #   "visionzip": vision-side selection only, original (non-sink-aware) variant.
        #   "fastv": FastV attention-based LLM-layer token pruning.
        #   "none": no pruning baseline.
        self.prune_method = os.environ.get("PRUNE_METHOD", "sinkpruner").strip().lower()
        # Baseline (no pruning): RETAIN_TOKN >= 576 keeps all visual tokens. Load the plain
        # LLaVA model with neither LLM-side nor vision-side pruning.
        self.no_prune = self.RETAIN_TOKN >= 576 or self.prune_method == "none"
        # The vision-only variants run on plain LLaVA, without LLM-side dynamic pruning.
        if self.no_prune or self.prune_method in ("visionzip", "fastv"):
            dynamic_sparse = False
        model_name = model_name if model_name is not None else get_model_name_from_path(pretrained)

        eval_logger.info(
            f"[SinkPruner] Loading {model_name} | method={self.prune_method} VERSION={self.VERSION} "
            f"RETAIN_TOKN={self.RETAIN_TOKN} dynamic_sparse={dynamic_sparse} no_prune={self.no_prune}"
        )

        # dynamic_sparse=True selects LlavaLlamaDynamicForCausalLM.
        self._tokenizer, self._model, self._image_processor, self._max_length = load_pretrained_model(
            model_path=pretrained,
            model_base=None,
            model_name=model_name,
            device_map=self.device_map,
            torch_dtype=torch.float16,
            dynamic_sparse=dynamic_sparse,
        )

        # Apply the selected token-pruning method.
        if self.prune_method == "visionzip":
            # Vision-side selection only, with an explicit salience/diversity split.
            _d = int(os.environ["VZ_DOMINANT"])
            _c = int(os.environ["VZ_CONTEXTUAL"])
            eval_logger.info(f"[vision-only] dominant={_d} contextual={_c} total={_d + _c}")
            self._model = apply_vision_pruning(self._model, dominant=_d, contextual=_c)
        elif self.prune_method == "fastv":
            from sinkpruner_fastv import apply_fastv
            _keep = int(os.environ["FASTV_KEEP"])
            _k = int(os.environ.get("FASTV_LAYER", "2"))
            eval_logger.info(f"[FastV] keep_image_tokens={_keep} agg_layer_k={_k}")
            apply_fastv(self._model, keep=_keep, layer_k=_k)
        elif not self.no_prune:
            self._model = self._apply_vision_pruning(self._model, self.VERSION, self.RETAIN_TOKN)
        else:
            eval_logger.info("[SinkPruner] Baseline mode: no pruning (576 visual tokens preserved)")

        self._config = self._model.config
        self._model.eval()
        self.truncation = truncation
        self.batch_size_per_gpu = int(batch_size)
        assert self.batch_size_per_gpu == 1, "SinkPruner only supports batch_size=1 (variable-length token pruning)"
        self.conv_template = conv_template
        self.use_cache = use_cache

        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [DistributedType.FSDP, DistributedType.MULTI_GPU], "Only DDP and FSDP are supported."
            if accelerator.distributed_type == DistributedType.FSDP:
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(self.model, evaluation_mode=True)
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(f"Using {accelerator.num_processes} devices with data parallelism")
            self._rank = self.accelerator.local_process_index
            self._world_size = accelerator.num_processes
        else:
            eval_logger.info(f"Using single device: {self._device}")
            self.model.to(self._device)
            self._rank = 0
            self._world_size = 1

    @staticmethod
    def _apply_vision_pruning(model, version, retain):
        """Map VERSION / RETAIN_TOKN to the salience (dominant) and diversity (contextual) pool sizes."""
        # Ablation override: directly set the salience(dominant)/diversity(contextual) pool
        # sizes via env vars (keeping their sum == 2*RETAIN). Set before python starts.
        _d = os.getenv("VZ_DOMINANT", "").strip()
        _c = os.getenv("VZ_CONTEXTUAL", "").strip()
        if _d != "" and _c != "":
            eval_logger.info(f"[SinkPruner] VZ pool override: dominant={_d} contextual={_c}")
            return apply_vision_pruning(model, dominant=int(_d), contextual=int(_c))
        if version in ["2_0", "2_1", "2_2"] and retain == 64:
            return apply_vision_pruning(model, dominant=108, contextual=20)
        elif version in ["2_0", "2_1", "2_2"] and retain == 32:
            return apply_vision_pruning(model, dominant=54, contextual=10)
        # Baseline variant (VERSION=2_0) controlled-comparison budgets: identical token budget & 1:1
        # dominant:contextual split as SinkPruner, so the ONLY difference vs SinkPruner(3_2) is
        # the vision-side selection algorithm (original vs sink-aware).
        elif version in ["2_0", "2_1", "2_2"] and retain == 192:
            return apply_vision_pruning(model, dominant=192, contextual=192)
        elif version in ["2_0", "2_1", "2_2"] and retain == 58:
            return apply_vision_pruning(model, dominant=58, contextual=58)
        # LLaVA-NeXT-7B (anyres) SinkPruner budgets: dominant+contextual total == 2*retain,
        # with a ~7:1 dominant:contextual ratio. The selector internally uses dominant_num = D-1
        # and (VERSION 3_2) appends 1 pooled sink token, so the vision side emits exactly
        # (D-1)+1+C = D+C = 2*retain tokens (global fixed-budget selection over anyres patches).
        elif version in ["3_0", "3_1", "3_2"] and retain == 320:
            return apply_vision_pruning(model, dominant=560, contextual=80)   # 560:80 = 7:1, total 640 = 2*320
        elif version in ["3_0", "3_1", "3_2"] and retain == 160:
            return apply_vision_pruning(model, dominant=280, contextual=40)   # 280:40 = 7:1, total 320 = 2*160
        elif version in ["3_0", "3_1", "3_2"] and retain == 192:
            return apply_vision_pruning(model, dominant=192, contextual=192)
        elif version in ["3_0", "3_1", "3_2"] and retain == 128:
            return apply_vision_pruning(model, dominant=128, contextual=128)
        elif version in ["3_0", "3_1", "3_2"] and retain == 64:
            return apply_vision_pruning(model, dominant=64, contextual=64)
        elif version in ["3_0", "3_1", "3_2"] and retain == 58:
            return apply_vision_pruning(model, dominant=58, contextual=58)
        elif version in ["3_0", "3_1", "3_2"] and retain == 32:
            return apply_vision_pruning(model, dominant=32, contextual=32)
        else:
            raise Exception(f"Unsupported VERSION={version} and RETAIN_TOKN={retain} combination")

    @property
    def config(self):
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        else:
            return self._model

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def tok_decode(self, tokens):
        try:
            return self.tokenizer.decode(tokens)
        except Exception:
            return self.tokenizer.decode([tokens])

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("Loglikelihood is not implemented for SinkPruner")

    def flatten(self, input):
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []

        def _collate(x):
            toks = self.tokenizer.encode(x[0])
            return -len(toks), x[0]

        re_ords = utils.Collator([reg.args for reg in requests], _collate, grouping=True)
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        for chunk in chunks:
            contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*chunk)
            task = task[0]
            split = split[0]
            batched_visuals = [doc_to_visual[0](self.task_dict[task][split][ids]) for ids in doc_id]
            flattened_visuals = self.flatten(batched_visuals)
            gen_kwargs = all_gen_kwargs[0]

            until = [self.tok_decode(self.eot_token_id)]
            if "until" in gen_kwargs:
                until = gen_kwargs.pop("until")
                if isinstance(until, str):
                    until = [until]

            if "image_aspect_ratio" in gen_kwargs.keys() and "image_aspect_ratio" not in self._config.__dict__:
                self._config.image_aspect_ratio = gen_kwargs.pop("image_aspect_ratio")

            # ---- process image(s) ----
            if flattened_visuals:
                image_tensor = process_images(flattened_visuals, self._image_processor, self._config)
                if isinstance(image_tensor, tuple):
                    image_tensor = image_tensor[1]
                if type(image_tensor) is list:
                    image_tensor = [_image.to(dtype=torch.float16, device=self.device) for _image in image_tensor]
                else:
                    image_tensor = image_tensor.to(dtype=torch.float16, device=self.device)
            else:
                image_tensor = None

            # ---- build prompt with conversation template ----
            context = contexts[0]
            if image_tensor is not None and DEFAULT_IMAGE_TOKEN not in context:
                question = DEFAULT_IMAGE_TOKEN + "\n" + context
            else:
                question = context
            conv = conv_templates[self.conv_template].copy()
            conv.append_message(conv.roles[0], question)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()

            input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(self.device)

            image_sizes = [flattened_visuals[idx].size for idx in range(len(flattened_visuals))]
            if "max_new_tokens" not in gen_kwargs:
                gen_kwargs["max_new_tokens"] = 1024
            if "temperature" not in gen_kwargs:
                gen_kwargs["temperature"] = 0
            if "top_p" not in gen_kwargs:
                gen_kwargs["top_p"] = None
            if "num_beams" not in gen_kwargs:
                gen_kwargs["num_beams"] = 1

            try:
                with torch.inference_mode():
                    output_ids = self.model.generate(
                        input_ids,
                        images=image_tensor,
                        image_sizes=image_sizes,
                        do_sample=True if gen_kwargs["temperature"] > 0 else False,
                        temperature=gen_kwargs["temperature"],
                        top_p=gen_kwargs["top_p"],
                        num_beams=gen_kwargs["num_beams"],
                        max_new_tokens=gen_kwargs["max_new_tokens"],
                        use_cache=self.use_cache,
                    )
                if isinstance(output_ids, tuple):
                    output_ids = output_ids[0]
                text_outputs = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
            except Exception as e:
                eval_logger.error(f"Error {e} in generating")
                text_outputs = ""

            for term in until:
                if len(term) > 0:
                    text_outputs = text_outputs.split(term)[0]

            res.append(text_outputs)
            self.cache_hook.add_partial("generate_until", (context, gen_kwargs), text_outputs)
            pbar.update(1)
        pbar.close()
        # CRITICAL: Collator reorders requests (by length) for efficient batching; restore the
        # ORIGINAL request order before returning, otherwise responses are misaligned with docs
        # (breaks every task whose prompt lengths vary: MME/TextVQA/GQA/SQA). Uniform-length
        # tasks like POPE happen to survive the missing restore, which masks the bug.
        res = re_ords.get_original(res)
        return res

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError("TODO: Implement multi-round generation")
