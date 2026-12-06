"""Paired LoRA adaptation and token-weighted evaluation."""

import json
import math
from pathlib import Path
import random
import time
import traceback
import uuid

import torch

from .data import load_manifest
from .losses import collate, entropy_sums, objective, token_sums
from .modeling import adapter_hash, checked_tokenizers, check_models, fresh_adapter
from .modeling import load_base, load_tokenizer, logits, probe_batch, set_seed
from .protocol import code_hash, digest, json_hash, read_json, versions, write_json

MIB = 1024**2


def runtime_info(device):
    mixed = device.type == "cuda"
    info = {"versions": versions(), "device": device.type, "cuda": torch.version.cuda,
            "precision": {"frozen_weights": "fp16" if mixed else "fp32",
                          "autocast": "fp16" if mixed else None, "trainable_weights": "fp32",
                          "loss": "fp32", "grad_scaler": mixed}}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(gpu=props.name, gpu_bytes=props.total_memory, capability=list((props.major, props.minor)),
                    cudnn=torch.backends.cudnn.version())
    return info


def signature(cfg, manifest_path):
    return {"protocol_sha256": json_hash(cfg), "manifest_sha256": digest(Path(manifest_path).read_bytes()),
            "code_sha256": code_hash()}


def device_for(profile, name):
    device = torch.device(name or ("cpu" if profile == "smoke" else "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable for this profile.")
    if device.type not in ("cpu", "cuda") or profile != "smoke" and device.type != "cuda":
        raise ValueError("Use CUDA for main/pilot, CPU or CUDA for smoke.")
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    return device


class Journal:
    def __init__(self, path, retries):
        self.path = path
        self.status = {"state": "running", "optimizer_steps": 0, "tokens_seen": 0,
                       "skipped_optimizer_steps": 0}
        if path.exists() and retries:
            old_status = read_json(path / "status.json")
            if old_status["state"] == "failed":
                path.rename(path.with_name(f"{path.name}.failed-{uuid.uuid4().hex[:8]}"))
        path.mkdir(parents=True, exist_ok=False)
        self.update()

    def update(self, **fields):
        self.status.update(fields)
        write_json(self.path / "status.json", self.status)

    def event(self, **fields):
        with (self.path / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(fields, allow_nan=False, sort_keys=True) + "\n")
        if fields["event"] in ("eval", "failure"):
            print(fields, flush=True)


def chunks(rows, n):
    for start in range(0, len(rows), n):
        yield rows[start:start+n]


def train_order(rows, seed, epochs):
    rng = random.Random(seed)
    order = []
    for _ in range(epochs):
        epoch = list(range(len(rows)))
        rng.shuffle(epoch)
        order.extend(epoch)
    return order


@torch.no_grad()
def evaluate(model, rows, pad_id, device, microbatch, temperatures=(), support=None):
    model.eval()
    ce_sum, count = 0.0, 0
    entropy = {str(t): 0.0 for t in temperatures}
    start = time.perf_counter()
    for window in chunks(rows, microbatch):
        batch = collate(window, pad_id, device)
        output = logits(model, batch, device)
        ce, _ = token_sums(output, batch)
        ce_sum += ce.item()
        count += batch.count
        if temperatures:
            for temp, value in entropy_sums(output, batch, temperatures, support).items():
                entropy[temp] += value
    nll = ce_sum / count
    if not math.isfinite(nll) or not all(math.isfinite(value) for value in entropy.values()):
        raise FloatingPointError("Non-finite evaluation NLL or entropy.")
    return {"nll": nll, "ppl": math.exp(nll), "ce_sum": ce_sum, "tokens": count,
            "seconds": time.perf_counter() - start,
            **({"teacher_entropy": {t: v / count for t, v in entropy.items()}} if entropy else {})}


def memory_info(device):
    if device.type != "cuda":
        return {}
    free_bytes, _ = torch.cuda.mem_get_info(device)
    return {"cuda_free_mib": free_bytes / MIB,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / MIB,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / MIB}


def train(cfg, profile, model, teacher, records, pad_id, device, temp, support, seed, journal, initial_val):
    from transformers import get_linear_schedule_with_warmup

    train_cfg = cfg["train"]
    optimizer_cfg = cfg["optimizer"]
    microbatch = train_cfg["microbatch"]
    width = microbatch * train_cfg["accumulation"]
    planned = train_cfg["planned_steps"]
    stop = cfg["pilot"]["steps"] if profile == "pilot" else planned
    eval_steps = {0, stop} if profile == "pilot" else set(train_cfg["eval_steps"])
    val = records["val"][:cfg["pilot"]["val_examples"]] if profile == "pilot" else records["val"]
    order = train_order(records["train"], seed, train_cfg["epochs"])[:stop * width]
    write_json(journal.path / "train_order.json", order)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=optimizer_cfg["lr"], weight_decay=optimizer_cfg["weight_decay"])
    scheduler = get_linear_schedule_with_warmup(optimizer, optimizer_cfg["warmup"], planned)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda", init_scale=1024)
    val_last = evaluate(model, val, pad_id, device, microbatch) if initial_val is None else {
        **initial_val, "seconds": 0.0, "source": "base_student",
    }
    journal.event(event="eval", split="val", step=0, **val_last)
    val_seconds = val_last["seconds"]
    update_seconds = 0.0
    for step, indices in enumerate(chunks(order, width), 1):
        start = time.perf_counter()
        model.train()
        window = [records["train"][i] for i in indices]
        count = sum(len(row["ids"]) - 1 for row in window)
        metrics = torch.zeros(3, dtype=torch.float64, device=device)
        optimizer.zero_grad(set_to_none=True)
        for rows in chunks(window, microbatch):
            batch = collate(rows, pad_id, device)
            with torch.no_grad():
                soft = logits(teacher, batch, device) if teacher is not None else None
            hard = logits(model, batch, device)
            ce, kl = token_sums(hard, batch, soft, temp, support)
            loss = objective(ce, kl, count, temp, cfg["hard_alpha"])
            scaler.scale(loss).backward()
            with torch.no_grad():
                metrics[0] += ce
                metrics[2] += loss
                if kl is not None:
                    metrics[1] += kl
            del ce, kl, loss, hard, soft
        ce_total, kl_total, loss_value = metrics.tolist()
        if not all(map(math.isfinite, (ce_total, kl_total, loss_value))):
            journal.update(skipped_optimizer_steps=1)
            raise FloatingPointError(f"Non-finite loss at update {step}.")
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, optimizer_cfg["max_grad_norm"]).item()
        old_scale = scaler.get_scale()
        if not math.isfinite(grad_norm):
            journal.update(skipped_optimizer_steps=1)
            raise FloatingPointError(f"Non-finite gradient at update {step}.")
        if step == 1 and grad_norm == 0:
            raise FloatingPointError("First update produced zero LoRA gradient.")
        lr = optimizer.param_groups[0]["lr"]
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < old_scale:
            journal.update(skipped_optimizer_steps=1)
            raise FloatingPointError(f"GradScaler skipped update {step}.")
        if teacher is not None and any(p.grad is not None for p in teacher.parameters()):
            raise RuntimeError("Frozen teacher received a gradient.")
        scheduler.step()
        elapsed = time.perf_counter() - start
        update_seconds += elapsed
        journal.update(optimizer_steps=step, tokens_seen=journal.status["tokens_seen"] + count)
        journal.event(event="update", step=step, tokens=count, lr=lr, ce=ce_total / count,
                      loss=loss_value, kl=kl_total / count if temp else None,
                      weighted_kl=(1-cfg["hard_alpha"]) * temp**2 * kl_total / count if temp else None,
                      grad_norm=grad_norm, seconds=elapsed, **memory_info(device))
        if step in eval_steps:
            val_last = evaluate(model, val, pad_id, device, microbatch)
            val_seconds += val_last["seconds"]
            journal.event(event="eval", split="val", step=step, **val_last)
    model.save_pretrained(journal.path / "adapter", save_embedding_layers=False)
    result = {"final_val": val_last, "optimizer_steps": stop, "train_order_sha256": json_hash(order),
              "final_adapter_sha256": adapter_hash(model), "tokens_seen": journal.status["tokens_seen"],
              "update_seconds": update_seconds, "val_seconds": val_seconds}
    if profile == "pilot":
        result["projected_run_seconds"] = (update_seconds * planned / stop +
                                          val_seconds * len(train_cfg["eval_steps"]) / len(eval_steps)
                                          * len(records["val"]) / len(val))
        result["pilot_val_stories"] = len(val)
    return result


def execute(cfg, profile, mode, temperature, seed, manifest_path, out, device, tiny=False,
            retries=False, phase="runs", checkpoint=None, selection_hash=None, initial_val=None):
    manifest = load_manifest(cfg, manifest_path)
    records = manifest["splits"]
    journal = Journal(out, retries)
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    meta = {"profile": profile, "phase": phase, "mode": mode, "temperature": temperature, "seed": seed,
            "resolved_config": cfg, "signature": signature(cfg, manifest_path), "runtime": runtime_info(device),
            "sources": cfg["sources"], "data_stats": manifest["stats"], "memory_start": memory_info(device),
            "backend": "tiny-test" if tiny else "huggingface", "selection_sha256": selection_hash}
    try:
        write_json(out / "resolved.json", meta)
        role = "teacher" if mode == "teacher" else "student"
        tokenizer, token_meta = load_tokenizer(cfg, role, tiny)
        if role == "student" and token_meta != manifest["tokenizer"]:
            raise ValueError("Actual student tokenizer differs from the manifest.")
        tokenizers = {role: token_meta}
        vocab = sorted(set(tokenizer.get_vocab().values()))
        pad_id = token_meta["pad_id"]
        kd_train = mode == "kd" and phase == "runs"
        if role == "teacher" or kd_train:
            other_role = "student" if role == "teacher" else "teacher"
            other, other_meta = load_tokenizer(cfg, other_role, tiny)
            tokenizers[other_role] = other_meta
            student = tokenizer if role == "student" else other
            teacher = tokenizer if role == "teacher" else other
            vocab = checked_tokenizers(student, teacher, tokenizers["student"], tokenizers["teacher"])
            if tokenizers["student"] != manifest["tokenizer"]:
                raise ValueError("Student tokenizer differs from the manifest.")
        set_seed(seed if seed is not None else cfg["seeds"][0])
        base = load_base(cfg, role, device, tiny)
        adapts = mode in ("hard_only", "kd")
        initial = None
        if checkpoint is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(base, checkpoint, is_trainable=False).to(device)
            source_result = read_json(checkpoint.parent / "result.json")
            if adapter_hash(model) != source_result["final_adapter_sha256"]:
                raise ValueError("Adapter checksum differs from the selected final checkpoint.")
        elif adapts:
            model = fresh_adapter(base, cfg, seed).to(device)
            initial = adapter_hash(model)
        else:
            model = base.to(device)
        frozen_teacher = load_base(cfg, "teacher", device, tiny).to(device) if kd_train else None
        probe = probe_batch(records["train"], pad_id, device)
        support, output_size = check_models(model, frozen_teacher, probe, device, vocab, initial is not None)
        meta.update(tokenizers=tokenizers, output_vocab_size=output_size, kl_support_count=len(vocab),
                    initial_adapter_sha256=initial, fresh_adapter_logits_identical=True if initial else None,
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    checkpoint=str(checkpoint) if checkpoint else None, memory_after_loading=memory_info(device))
        write_json(out / "resolved.json", meta)
        if adapts and phase == "runs":
            result = train(cfg, profile, model, frozen_teacher, records, pad_id, device, temperature,
                           support, seed, journal, initial_val)
            if result["final_adapter_sha256"] == initial:
                raise RuntimeError("The adapter weights did not change.")
        else:
            split = "test" if phase == "holdout" else "val"
            temps = cfg["temperatures"] if mode == "teacher" and split == "val" else ()
            evaluated = evaluate(model, records[split], pad_id, device, cfg["train"]["microbatch"], temps, support)
            journal.event(event="eval", split=split, step=0, **evaluated)
            result = {f"final_{split}": evaluated, "optimizer_steps": 0, "tokens_seen": 0}
        result.update(seconds=time.perf_counter() - start, **memory_info(device))
        write_json(out / "result.json", result)
        journal.update(state="complete", seconds=result["seconds"])
        return result
    except (Exception, KeyboardInterrupt) as exc:
        reason = "oom" if isinstance(exc, torch.OutOfMemoryError) else (
            "non_finite" if isinstance(exc, FloatingPointError) else type(exc).__name__)
        journal.event(event="failure", reason=reason, message=str(exc), **memory_info(device))
        journal.update(state="failed", reason=reason, seconds=time.perf_counter() - start)
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
