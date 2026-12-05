#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Install the SinkPruner model wrapper into an lmms-eval 0.2.0 installation.

Idempotent. Run with the Python of the environment where lmms-eval is installed:

    python lmms_eval_integration/install.py

It performs three changes inside ``site-packages/lmms_eval``:
  1. copies ``sinkpruner.py`` (this directory) into ``lmms_eval/models/``;
  2. registers ``"sinkpruner": "SinkPruner"`` in ``lmms_eval/models/__init__.py``;
  3. patches ``lmms_eval/api/task.py`` so a task yaml's ``token: True`` falls back to
     anonymous access when no HF token is configured, and removes the hardcoded
     ``token=True`` in ``lmms_eval/tasks/gqa/utils.py``.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _lmms_eval_dir():
    try:
        import lmms_eval
    except ImportError:
        sys.exit(
            "[install] lmms_eval is not importable in this Python environment.\n"
            "          Activate the env with `pip install lmms-eval==0.2.0` first."
        )
    return os.path.dirname(os.path.abspath(lmms_eval.__file__))


def main():
    target_root = _lmms_eval_dir()
    print(f"[install] lmms_eval location: {target_root}")

    # 1. copy the wrapper
    src = os.path.join(HERE, "sinkpruner.py")
    dst = os.path.join(target_root, "models", "sinkpruner.py")
    shutil.copyfile(src, dst)
    print(f"[install] wrapper copied -> {dst}")

    # 2. register the model
    init_py = os.path.join(target_root, "models", "__init__.py")
    s = open(init_py).read()
    if '"sinkpruner"' not in s:
        anchor = '"llava": "Llava",'
        assert anchor in s, f"[install] registration anchor not found in {init_py}"
        s = s.replace(anchor, anchor + '\n    "sinkpruner": "SinkPruner",', 1)
        open(init_py, "w").write(s)
        print("[install] registered 'sinkpruner' in models/__init__.py")
    else:
        print("[install] models/__init__.py already registered")

    # 3a. anonymous-token fallback in api/task.py (ConfigurableTask.download, the
    #     load_dataset call that actually receives **dataset_kwargs from task yamls)
    task_py = os.path.join(target_root, "api", "task.py")
    s = open(task_py).read()
    anchor = (
        "        self.dataset = datasets.load_dataset(\n"
        "            path=self.DATASET_PATH,\n"
        "            name=self.DATASET_NAME,\n"
        "            download_mode=datasets.DownloadMode.REUSE_DATASET_IF_EXISTS,\n"
        "            download_config=download_config,\n"
        "            **dataset_kwargs if dataset_kwargs is not None else {},\n"
        "        )"
    )
    patch = (
        "        # [Anonymous fallback] A yaml `token: True` raises LocalTokenNotFoundError when no HF\n"
        "        # token is configured, even for public datasets. Downgrade to anonymous access.\n"
        "        if dataset_kwargs is not None and dataset_kwargs.get(\"token\", None) and not (os.getenv(\"HF_TOKEN\") or os.getenv(\"HUGGING_FACE_HUB_TOKEN\")):\n"
        "            dataset_kwargs[\"token\"] = False\n\n"
    )
    if "Anonymous fallback" not in s:
        assert anchor in s, f"[install] load_dataset anchor not found in {task_py}"
        s = s.replace(anchor, patch + anchor, 1)
        open(task_py, "w").write(s)
        print("[install] patched api/task.py (anonymous token fallback)")
    else:
        print("[install] api/task.py already patched")

    # 3b. drop hardcoded token=True in gqa/utils.py
    gqa_py = os.path.join(target_root, "tasks", "gqa", "utils.py")
    if os.path.exists(gqa_py):
        s = open(gqa_py).read()
        if "token=True" in s:
            import re
            s = re.sub(r", *token=True", "", s)
            s = re.sub(r"token=True, *", "", s)
            open(gqa_py, "w").write(s)
            print("[install] patched tasks/gqa/utils.py (removed token=True)")
        else:
            print("[install] tasks/gqa/utils.py already clean")

    # 3c. deterministic pure-python exact_match (offline `evaluate.load` may resolve to
    #     a wrong cached module with predictions1/predictions2 inputs)
    metrics_py = os.path.join(target_root, "api", "metrics.py")
    s = open(metrics_py).read()
    anchor = 'exact_match = evaluate.load("exact_match")'
    if anchor in s:
        replacement = (
            "class _PureExactMatch:\n"
            "    \"\"\"Deterministic pure-python replacement for the HF `evaluate` exact_match metric.\n\n"
            "    Replicates the upstream semantics (regexes_to_ignore / ignore_case /\n"
            "    ignore_punctuation / ignore_numbers) without the hub-backed module loader,\n"
            "    which resolves to the wrong cached module when the hub is unreachable.\n"
            "    \"\"\"\n\n"
            "    def compute(self, predictions=None, references=None, regexes_to_ignore=None,\n"
            "                ignore_case=False, ignore_punctuation=False, ignore_numbers=False):\n"
            "        import re as _re\n"
            "        import string as _string\n"
            "        preds, refs = list(predictions), list(references)\n"
            "        if regexes_to_ignore is not None:\n"
            "            for pat in regexes_to_ignore:\n"
            "                preds = [_re.sub(pat, \"\", x) for x in preds]\n"
            "                refs = [_re.sub(pat, \"\", x) for x in refs]\n"
            "        if ignore_case:\n"
            "            preds = [x.lower() for x in preds]\n"
            "            refs = [x.lower() for x in refs]\n"
            "        if ignore_punctuation:\n"
            "            table = _string.punctuation.maketrans(\"\", \"\", _string.punctuation)\n"
            "            preds = [x.translate(table) for x in preds]\n"
            "            refs = [x.translate(table) for x in refs]\n"
            "        if ignore_numbers:\n"
            "            table = _string.digits.maketrans(\"\", \"\", _string.digits)\n"
            "            preds = [x.translate(table) for x in preds]\n"
            "            refs = [x.translate(table) for x in refs]\n"
            "        score = sum(float(str(p) == str(r)) for p, r in zip(preds, refs)) / max(1, len(refs))\n"
            "        return {\"exact_match\": score}\n\n\n"
            "exact_match = _PureExactMatch()"
        )
        s = s.replace(anchor, replacement, 1)
        open(metrics_py, "w").write(s)
        print("[install] patched api/metrics.py (pure-python exact_match)")
    else:
        print("[install] api/metrics.py already patched")

    # 3d. evaluate cache cleanup must not abort the eval (sandboxed FS / safe-delete guards)
    eval_mod = os.path.join(os.path.dirname(os.path.dirname(target_root)), "evaluate", "module.py")
    if os.path.exists(eval_mod):
        s = open(eval_mod).read()
        old = """                    del self.writer
                    self.writer = None
                    os.remove(file_path)
                    filelock.release()"""
        new = """                    del self.writer
                    self.writer = None
                    try:
                        os.remove(file_path)
                    except OSError:
                        # Leaving the metric cache file behind is harmless; a removal
                        # failure (e.g. sandboxed FS or unwritable trash) must not
                        # abort the evaluation.
                        logger.warning(f"Could not remove cache file {file_path}; kept.")
                    filelock.release()"""
        if old in s:
            s = s.replace(old, new, 1)
            open(eval_mod, "w").write(s)
            print("[install] patched evaluate/module.py (non-fatal cache cleanup)")
        else:
            print("[install] evaluate/module.py already patched or anchor absent")

    # 3e. MMBench dev: fail fast when the OpenAI answer-extraction API is unreachable
    #     (upstream retries a dead API 3 outer x 5 inner x 3 s per unparseable prediction)
    mmbench_py = os.path.join(target_root, "tasks", "mmbench", "mmbench_evals.py")
    if os.path.exists(mmbench_py):
        s = open(mmbench_py).read()
        old = """        while retry:
            ans = self.get_chat_response(prompt)
            if "Failed to obtain answer via API" in ans:
                msg = "GPT API failed to answer. "
                eval_logger.info(msg)
                retry -= 1"""
        new = """        while retry:
            try:
                ans = self.get_chat_response(prompt)
            except Exception as e:
                # Offline / no-API-key fallback: treat the unparseable prediction as
                # wrong instead of crashing the evaluation.
                eval_logger.info(f"GPT API unavailable ({type(e).__name__}); mark prediction as unparsed.")
                return None, item["prediction"]
            if "Failed to obtain answer via API" in ans:
                # Fail fast: retrying a dead API only wastes time (3 outer x 5 inner x 3 s
                # per unparseable prediction). Mark as unparsed (= wrong) immediately.
                eval_logger.info("GPT API failed to answer; mark prediction as unparsed.")
                return None, item["prediction"]"""
        if old in s:
            s = s.replace(old, new, 1)
            open(mmbench_py, "w").write(s)
            print("[install] patched mmbench_evals.py (GPT fail-fast fallback)")
        elif "mark prediction as unparsed" in s:
            print("[install] mmbench_evals.py already patched")
        else:
            print("[install] WARNING: mmbench_evals.py anchor not found (upstream changed?)")

    # 3f. TextVQA paper convention: append "Reference OCR token: ..." to the prompt
    #     (matches LLaVA's native llava_textvqa_val_v051_ocr.jsonl eval)
    tvqa_yaml = os.path.join(target_root, "tasks", "textvqa", "_default_template_textvqa_yaml")
    if os.path.exists(tvqa_yaml):
        s = open(tvqa_yaml).read()
        if "ocr: false" in s:
            s = s.replace("ocr: false", "ocr: true", 1)
            open(tvqa_yaml, "w").write(s)
            print("[install] patched textvqa template (ocr: true, paper convention)")
        else:
            print("[install] textvqa template already ocr:true")

    # 4. install bundled extra tasks (e.g. mmstar, absent from the lmms-eval 0.2.0 dist)
    tasks_src = os.path.join(HERE, "tasks")
    if os.path.isdir(tasks_src):
        for name in sorted(os.listdir(tasks_src)):
            src_dir = os.path.join(tasks_src, name)
            dst_dir = os.path.join(target_root, "tasks", name)
            if os.path.isdir(src_dir) and not os.path.exists(dst_dir):
                shutil.copytree(src_dir, dst_dir)
                print(f"[install] task installed -> tasks/{name}")
            elif os.path.isdir(src_dir):
                print(f"[install] task tasks/{name} already present, skipped")

    # 5. guard nextqa's import-time nltk.download against hanging when the nltk data
    #    server is unreachable: only download when the packages are actually missing.
    nextqa_utils = os.path.join(target_root, "tasks", "nextqa", "utils.py")
    if os.path.exists(nextqa_utils):
        s = open(nextqa_utils).read()
        old = ('        nltk.download("averaged_perceptron_tagger", quiet=True)\n'
               '        nltk.download("wordnet", quiet=True)\n'
               '        nltk.download("punkt", quiet=True)')
        new = ('        import os as _os\n'
               '        if not any(_os.path.exists(_os.path.join(_p, "corpora", "wordnet")) or _os.path.exists(_os.path.join(_p, "corpora", "wordnet.zip")) for _p in nltk.data.path):\n'
               '            nltk.download("averaged_perceptron_tagger", quiet=True)\n'
               '            nltk.download("wordnet", quiet=True)\n'
               '            nltk.download("punkt", quiet=True)')
        if old in s:
            open(nextqa_utils, "w").write(s.replace(old, new))
            print("[install] patched nextqa/utils.py (nltk download only-if-missing)")
        else:
            print("[install] nextqa/utils.py already guarded or pattern absent")

    print("[install] Done. Verify with: python -c \"from lmms_eval.models import sinkpruner\"")


if __name__ == "__main__":
    main()
