"""Load Qwen3.5-9B in 4-bit on a Colab T4 and wrap it as llm(prompt) -> str.

First run: downloads from Hugging Face (~19 GB) and saves the 4-bit model (~7 GB) to Google Drive.
Later runs: loads the 4-bit copy from Drive, so nothing is downloaded again.
"""
import os
import time
import zlib

import torch
from transformers import AutoProcessor, BitsAndBytesConfig

try:
    from transformers import AutoModelForImageTextToText as AutoModel
except ImportError:  # older/newer transformers naming
    from transformers import AutoModelForMultimodalLM as AutoModel

MODEL_ID = "Qwen/Qwen3.5-9B"


def load_qwen(drive_dir="/content/drive/MyDrive/brain_age_project/models/qwen3.5-9b-4bit"):
    t0 = time.time()
    if os.path.exists(os.path.join(drive_dir, "config.json")):
        processor = AutoProcessor.from_pretrained(drive_dir)
        model = AutoModel.from_pretrained(drive_dir, device_map="auto")
        source = "Drive (4-bit copy)"
    else:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16)  # T4 has no bfloat16
        processor = AutoProcessor.from_pretrained(MODEL_ID)
        model = AutoModel.from_pretrained(MODEL_ID, quantization_config=bnb, device_map="auto")
        os.makedirs(drive_dir, exist_ok=True)
        model.save_pretrained(drive_dir)
        processor.save_pretrained(drive_dir)
        source = "Hugging Face (saved 4-bit copy to Drive)"
    print(f"Loaded from {source} in {time.time() - t0:.0f} s | GPU memory {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    return processor, model


def make_llm(processor, model, max_new_tokens=100, temperature=None, seed=None):
    """Greedy decoding by default (reproducible). For repeat runs pass temperature (e.g. 0.7) and a seed."""
    def llm(prompt):
        msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        inp = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                            return_dict=True, return_tensors="pt",
                                            enable_thinking=False).to(model.device)
        kw = {"max_new_tokens": max_new_tokens, "do_sample": temperature is not None}
        if temperature is not None:
            kw["temperature"] = temperature
            if seed is not None:
                # Per-case seed derived from the run seed AND the prompt: cases are independent of each other
                # (re-seeding with the same number before every call made all cases share one random draw),
                # and the same run seed still reproduces the same answers.
                torch.manual_seed((seed * 1_000_003 + zlib.crc32(prompt.encode())) % (2**31 - 1))
        out = model.generate(**inp, **kw)
        return processor.decode(out[0][inp["input_ids"].shape[-1]:], skip_special_tokens=True)
    return llm
