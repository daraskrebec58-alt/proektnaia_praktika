"""Materialize deterministic, globally disjoint TinyStories splits."""

from pathlib import Path
import random
import re
import unicodedata

from .protocol import digest, json_hash, read_json, write_json

SPLITS = ("train", "val", "test")
NORMALIZATION = "NFC; Unicode whitespace collapsed and stripped"
BOUNDARIES = "no BOS; EOS only at the end of a complete story if there is room"
SAMPLING = "sorted Parquet paths; seeded shard order and bounded buffer replacement"


def tokenizer_fingerprint(tokenizer):
    vocab = tokenizer.get_vocab()
    specials = {name: tokenizer.convert_tokens_to_ids(tokens)
                for name, tokens in tokenizer.special_tokens_map.items()}
    specials["all_special_ids"] = sorted(tokenizer.all_special_ids)
    return {"vocab_sha256": json_hash(vocab), "vocab_count": len(vocab),
            "special_ids": specials, "pad_id": padding_id(tokenizer)}


def padding_id(tokenizer):
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id


def normalized(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def shuffled_buffer(rows, size, rng):
    from itertools import islice

    rows = iter(rows)
    buffer = list(islice(rows, size))
    for row in rows:
        index = rng.randrange(len(buffer))
        yield buffer[index]
        buffer[index] = row
    rng.shuffle(buffer)
    yield from buffer


def tokenize_story(tokenizer, story, max_length):
    # Detect truncation before adding the optional EOS. One lookahead is enough.
    ids = tokenizer.encode(story, add_special_tokens=False, truncation=True, max_length=max_length + 1)
    truncated = len(ids) > max_length
    if len(ids) < max_length and tokenizer.eos_token_id is not None:
        ids.append(tokenizer.eos_token_id)
    return ids[:max_length], truncated


def build_splits(cfg, tokenizer, streams):
    sizes = cfg["data"]["sizes"]
    records = {split: [] for split in SPLITS}
    seen_text, seen_ids = set(), set()
    stats = {}
    preview = []
    for source_split, targets in (("train", ("train",)), ("validation", ("val", "test"))):
        rng = random.Random(cfg["data_seed"])
        stream = shuffled_buffer(streams[source_split], cfg["data"]["shuffle_buffer"], rng)
        stats[source_split] = {"examined": 0, "empty": 0, "short": 0,
                               "text_duplicates": 0, "token_duplicates": 0}
        counts = stats[source_split]
        for split in targets:
            for shard, index, text in stream:
                counts["examined"] += 1
                text = normalized(text)
                if not text:
                    counts["empty"] += 1
                    continue
                text_hash = digest(text.encode())
                if text_hash in seen_text:
                    counts["text_duplicates"] += 1
                    continue
                ids, truncated = tokenize_story(tokenizer, text, cfg["data"]["max_length"])
                if len(ids) < 2:
                    counts["short"] += 1
                    continue
                tokens_hash = json_hash(ids)
                if tokens_hash in seen_ids:
                    counts["token_duplicates"] += 1
                    continue
                seen_text.add(text_hash)
                seen_ids.add(tokens_hash)
                record = {"split": split, "order": len(records[split]), "source_split": source_split,
                          "shard": shard, "row": index, "text_sha256": text_hash,
                          "token_sha256": tokens_hash, "truncated": truncated, "ids": ids}
                records[split].append(record)
                if split == "train" and len(preview) < 3:
                    preview.append(text)
                if len(records[split]) == sizes[split]:
                    break
            if len(records[split]) != sizes[split]:
                raise ValueError(f"TinyStories exhausted before the {split} quota.")
    return records, stats, preview


def split_stats(records):
    return {split: {"stories": len(rows), "truncated": sum(row["truncated"] for row in rows),
                    "target_tokens": sum(len(row["ids"]) - 1 for row in rows)}
            for split, rows in records.items()}


def data_spec(cfg):
    return {"dataset": cfg["sources"]["dataset"], "tokenizer": cfg["sources"]["student"],
            "data_seed": cfg["data_seed"], **cfg["data"]}


def validate_manifest(cfg, manifest):
    if manifest["spec"] != data_spec(cfg):
        raise ValueError("Manifest differs from the resolved data protocol.")
    seen_text, seen_ids, seen_source = set(), set(), set()
    for split in SPLITS:
        rows = manifest["splits"][split]
        if len(rows) != cfg["data"]["sizes"][split]:
            raise ValueError(f"Incorrect number of {split} examples.")
        for order, row in enumerate(rows):
            expected_source = "train" if split == "train" else "validation"
            if (row["split"], row["order"], row["source_split"]) != (split, order, expected_source):
                raise ValueError("Invalid manifest split or order.")
            source = (row["shard"], row["row"])
            ids_hash = json_hash(row["ids"])
            if ids_hash != row["token_sha256"] or not 2 <= len(row["ids"]) <= cfg["data"]["max_length"]:
                raise ValueError("Invalid manifest token sequence.")
            if row["text_sha256"] in seen_text or ids_hash in seen_ids or source in seen_source:
                raise ValueError("Overlapping examples in the manifest.")
            seen_text.add(row["text_sha256"])
            seen_ids.add(ids_hash)
            seen_source.add(source)
    if manifest["stats"] != split_stats(manifest["splits"]):
        raise ValueError("Manifest totals differ from its records.")
    return manifest


def load_manifest(cfg, path):
    return validate_manifest(cfg, read_json(path))



def parquet_rows(location):
    import fsspec
    from pyarrow.parquet import ParquetFile

    # Early exit is normal once a quota is filled. Avoid Arrow's asynchronous
    # scanner reading a Python-backed remote file during interpreter shutdown.
    with fsspec.open(location, "rb") as file:
        parquet = ParquetFile(file, pre_buffer=False)
        for batch in parquet.iter_batches(columns=["text"], batch_size=1024, use_threads=False):
            for text in batch.column(0).to_pylist():
                yield {"text": text}


def prepare(cfg, path, local_parquet=False):
    from datasets import IterableDataset
    from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
    from transformers import AutoTokenizer

    path = Path(path)
    if path.exists():
        return load_manifest(cfg, path)
    source = cfg["sources"]["dataset"]
    hf_args = dict(repo_id=source["repo"], revision=source["revision"], repo_type="dataset")
    files = HfApi().list_repo_files(**hf_args)
    source_paths = {}
    for split in ("train", "validation"):
        paths = sorted(f for f in files if f.startswith(f"data/{split}-") and f.endswith(".parquet"))
        if not paths:
            raise ValueError(f"Missing Parquet files for the official {split} split.")
        random.Random(cfg["data_seed"]).shuffle(paths)
        source_paths[split] = paths

    def rows(split):
        for shard in source_paths[split]:
            location = (hf_hub_download(filename=shard, **hf_args) if local_parquet else
                        hf_hub_url(filename=shard, **hf_args))
            data = IterableDataset.from_generator(parquet_rows, gen_kwargs={"location": location})
            for index, row in enumerate(data):
                yield shard, index, row["text"]

    student = cfg["sources"]["student"]
    tokenizer = AutoTokenizer.from_pretrained(student["repo"], revision=student["revision"])
    tokenizer_file = hf_hub_download(student["repo"], "tokenizer.json", revision=student["revision"])
    streams = {s: rows(s) for s in source_paths}
    try:
        records, filtering, preview = build_splits(cfg, tokenizer, streams)
    finally:
        for stream in streams.values():
            stream.close()
    manifest = {"spec": data_spec(cfg), "normalization": NORMALIZATION, "boundaries": BOUNDARIES,
                "sampling": SAMPLING, "shard_paths_in_order": source_paths,
                "tokenizer": {**tokenizer_fingerprint(tokenizer),
                              "tokenizer_json_sha256": digest(Path(tokenizer_file).read_bytes())},
                "splits": records, "stats": split_stats(records),
                "filtering": filtering, "train_preview": preview}
    validate_manifest(cfg, manifest)
    write_json(path, manifest)
    return manifest
