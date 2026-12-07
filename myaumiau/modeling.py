"""Load pinned language models and verify compatibility on real logits."""

import contextlib
from pathlib import Path
import random

import numpy as np
import torch

from .data import tokenizer_fingerprint
from .losses import collate
from .protocol import digest


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def autocast(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16, cache_enabled=False)
    return contextlib.nullcontext()


def logits(model, batch, device):
    with autocast(device):
        return model(input_ids=batch.ids, attention_mask=batch.attention, use_cache=False).logits


def load_tokenizer(cfg, role, tiny):
    if tiny:
        from .fixtures import tiny_tokenizer
        tokenizer = tiny_tokenizer()
        sha = digest(tokenizer.backend_tokenizer.to_str().encode())
    else:
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        source = cfg["sources"][role]
        tokenizer = AutoTokenizer.from_pretrained(source["repo"], revision=source["revision"])
        path = hf_hub_download(source["repo"], "tokenizer.json", revision=source["revision"])
        sha = digest(Path(path).read_bytes())
    return tokenizer, {**tokenizer_fingerprint(tokenizer), "tokenizer_json_sha256": sha}


def load_base(cfg, role, device, tiny):
    from transformers import AutoModelForCausalLM

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    if tiny:
        from .fixtures import tiny_model
        model = tiny_model(role).to(dtype=dtype)
    else:
        source = cfg["sources"][role]
        model = AutoModelForCausalLM.from_pretrained(
            source["repo"], revision=source["revision"], torch_dtype=dtype,
            attn_implementation="sdpa", low_cpu_mem_usage=True, use_safetensors=True,
        )
    model.config.use_cache = False
    model.requires_grad_(False)
    return model.eval()


def fresh_adapter(base, cfg, seed):
    from peft import LoraConfig, TaskType, get_peft_model

    set_seed(seed)
    model = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM, **cfg["lora"]))
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    if cfg["train"]["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def adapter_hash(model):
    import hashlib

    from peft import get_peft_model_state_dict

    sha = hashlib.sha256()
    for name, value in sorted(get_peft_model_state_dict(model, save_embedding_layers=False).items()):
        sha.update(name.encode())
        sha.update(value.detach().float().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


def checked_tokenizers(student, teacher, student_info, teacher_info):
    if (student.get_vocab() != teacher.get_vocab()
            or student_info["special_ids"] != teacher_info["special_ids"]
            or student_info["pad_id"] != teacher_info["pad_id"]):
        raise ValueError("KD stopped: teacher/student token→ID maps or special IDs differ.")
    return sorted(set(student.get_vocab().values()))


@torch.no_grad()
def check_models(student, teacher, probe, device, vocab, verify_fresh):
    student.eval()
    student_logits = logits(student, probe, device)
    if verify_fresh:
        with student.disable_adapter():
            base_logits = logits(student, probe, device)
        if not torch.equal(student_logits, base_logits):
            raise ValueError("Fresh zero-init LoRA changed the initial logits.")
    output_size = student_logits.size(-1)
    if teacher is not None and logits(teacher, probe, device).size(-1) != output_size:
        raise ValueError("KD stopped: real teacher/student logits have different dimensions.")
    if not vocab or vocab[0] < 0 or vocab[-1] >= output_size:
        raise ValueError("Tokenizer vocabulary IDs fall outside the real output dimension.")
    support = (slice(vocab[0], vocab[-1] + 1) if vocab[-1] - vocab[0] + 1 == len(vocab)
               else torch.tensor(vocab, device=device))
    return support, output_size


def probe_batch(rows, pad_id, device):
    return collate([{"ids": rows[0]["ids"][:8]}], pad_id, device)
