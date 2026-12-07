"""Small random Qwen3 and synthetic stories, exclusively for smoke tests."""

from .data import BOUNDARIES, NORMALIZATION, SAMPLING, build_splits, data_spec, split_stats
from .data import tokenizer_fingerprint, validate_manifest
from .protocol import digest, write_json


def tiny_config(cfg):
    cfg["sources"] = {name: {"repo": f"local-smoke/{name}", "revision": None}
                      for name in cfg["sources"]}
    return cfg


def tiny_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {token: index for index, token in enumerate(["[EOS]", "[UNK]", "story"] +
                                                        [f"word{i}" for i in range(80)])}
    core = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    core.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=core, eos_token="[EOS]", pad_token="[EOS]",
                                   unk_token="[UNK]")


def tiny_model(role):
    import torch
    from transformers import AutoModelForCausalLM, Qwen3Config

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026 if role == "student" else 2027)
        config = Qwen3Config(vocab_size=88, hidden_size=32, intermediate_size=64,
                            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                            head_dim=8, max_position_embeddings=128, pad_token_id=0,
                            eos_token_id=0, use_cache=False)
        return AutoModelForCausalLM.from_config(config, attn_implementation="eager")


def prepare_tiny(cfg, path):
    tokenizer = tiny_tokenizer()
    fingerprint = {**tokenizer_fingerprint(tokenizer),
                   "tokenizer_json_sha256": digest(tokenizer.backend_tokenizer.to_str().encode())}

    def rows(split, start):
        for index in range(start, start + 24):
            text = ["story", f"word{index}", *(f"word{j}" for j in range(index % 18 + 1))]
            yield split, index - start, " ".join(text)

    streams = {"train": rows("train", 0), "validation": rows("validation", 24)}
    records, filtering, preview = build_splits(cfg, tokenizer, streams)
    manifest = {"spec": data_spec(cfg), "normalization": NORMALIZATION, "boundaries": BOUNDARIES,
                "sampling": SAMPLING, "tokenizer": fingerprint,
                "splits": records, "stats": split_stats(records), "filtering": filtering,
                "train_preview": preview}
    validate_manifest(cfg, manifest)
    write_json(path, manifest)
    return manifest
