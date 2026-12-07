"""Assemble the TeX report from verified main-profile artifacts."""

from pathlib import Path
import shutil
import subprocess

from .data import load_manifest
from .protocol import code_hash, digest, json_hash, read_json


def copy_summary(source, destination, cfg, signature, split):
    summary_file = source / "summary.json"
    if not summary_file.exists():
        return None
    summary = read_json(summary_file)
    if (summary["profile"] != "main" or summary["split"] != split
            or summary["signature"] != signature or summary["config"] != cfg):
        raise ValueError(f"Incompatible report summary at {summary_file}")
    if not summary["complete"]:
        if split == "val":
            total = len(summary["runs"]) + len(summary["missing"])
            destination.joinpath("partial.tex").write_text(
                f"Завершено {len(summary['runs'])} из {total} заданий основной серии. "
                "Сравнение температур будет заполнено по полной матрице.", encoding="utf-8")
        return None
    mapping = {"table.tex": f"{'validation' if split == 'val' else 'test'}.tex"}
    if split == "val":
        mapping.update({name: name for name in ("analysis.tex", "conclusions.tex", "temperature.pdf", "curves.pdf")})
    else:
        lock = read_json(source.parent / "validation" / "selection.json")
        validation = read_json(source.parent / "validation" / "summary.json")
        if summary["selection"] != lock or lock["validation_sha256"] != json_hash(validation):
            raise ValueError("The test summary differs from the locked validation selection.")
        mapping["analysis.tex"] = "test-analysis.tex"
    for original, name in mapping.items():
        shutil.copyfile(source / original, destination / name)
    return summary


def configured_method(cfg):
    train, optimizer, lora = cfg["train"], cfg["optimizer"], cfg["lora"]
    settings = {
        "trainquota": cfg["data"]["sizes"]["train"],
        "valquota": cfg["data"]["sizes"]["val"],
        "testquota": cfg["data"]["sizes"]["test"],
        "dataseed": cfg["data_seed"], "shufflebuffer": cfg["data"]["shuffle_buffer"],
        "contextlimit": cfg["data"]["max_length"],
        "lorarank": lora["r"], "lorascale": lora["lora_alpha"],
        "loradropout": str(lora["lora_dropout"]).replace(".", "{,}"),
        "learningrate": format(optimizer["lr"], "g").replace(".", "{,}"),
        "weightdecay": str(optimizer["weight_decay"]).replace(".", "{,}"),
        "maxgradnorm": str(optimizer["max_grad_norm"]).replace(".", "{,}"),
        "warmupsteps": optimizer["warmup"], "epochs": train["epochs"], "microbatch": train["microbatch"],
        "accumulation": train["accumulation"], "optimizersteps": train["planned_steps"],
        "trainseeds": ", ".join(map(str, cfg["seeds"])),
        "evalgrid": ", ".join(map(str, train["eval_steps"])),
        "gradientcheckpoint": "Включён gradient checkpointing." if train["gradient_checkpointing"] else "",
    }
    return "\n".join(rf"\renewcommand{{\{name}}}{{{value}}}" for name, value in settings.items()) + "\n"


def report_code_hash(artifacts, notebook):
    local = code_hash()
    frozen_path = artifacts / "main" / "frozen.json"
    if not frozen_path.is_file():
        return local
    expected = read_json(frozen_path)["signature"]["code_sha256"]
    if expected == local:
        return local
    if notebook.is_file():
        prefix = "# myaumiau:"
        sections = {}
        for cell in read_json(notebook)["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"]).strip()
                if source.startswith(prefix):
                    sections[source.splitlines()[0][len(prefix):]] = source
        if json_hash(sections) == expected:
            return expected
    raise ValueError("The experiment code differs from the frozen notebook or local sources.")


def build_report(args, cfg):
    report = args.report_dir.resolve()
    generated = report / "generated"
    run_code_hash = report_code_hash(args.artifacts, Path(__file__).resolve().parents[1] / "myaumiau_colab.ipynb")
    generated.mkdir(parents=True, exist_ok=True)
    (generated / "protocol.tex").write_text(configured_method(cfg), encoding="utf-8")
    for name in ("data.tex", "pilot.tex", "validation.tex", "test.tex", "analysis.tex",
                 "conclusions.tex", "temperature.pdf", "curves.pdf", "partial.tex", "test-analysis.tex",
                 "model-check.tex"):
        (generated / name).unlink(missing_ok=True)
    if args.data.exists():
        manifest = load_manifest(cfg, args.data)
        signature = {"protocol_sha256": json_hash(cfg), "manifest_sha256": digest(args.data.read_bytes()),
                     "code_sha256": run_code_hash}
        dataset = []
        for split, label in (("train", "Train"), ("val", "validation"), ("test", "holdout")):
            item = manifest["stats"][split]
            dataset.append(f"{label} ${item['stories']}/{item['truncated']}/{item['target_tokens']}$")
        (generated / "data.tex").write_text(
            r"\begingroup\raggedright\textit{Истории / усечения / целевые токены.} "
            + ", ".join(dataset) + r".\par\endgroup", encoding="utf-8")
        pilot_file = args.artifacts / "pilot" / "summary.json"
        if pilot_file.is_file():
            pilot = read_json(pilot_file)
            if pilot["signature"] == signature and pilot["runs"]:
                jobs = pilot["runs"]
                passed = sum(job["status"]["state"] == "complete" for job in jobs)
                if len(jobs) == 2 and passed == 2:
                    first, last = jobs
                    resolved = read_json(args.artifacts / "pilot" / "runs" / "kd_t1" /
                                         f"seed-{cfg['seeds'][0]}" / "resolved.json")
                    (generated / "model-check.tex").write_text(
                        f"У обеих моделей совпали {resolved['kl_support_count']} соответствий токен--ID "
                        f"и специальные ID. Реальные выходы содержат {resolved['output_vocab_size']} "
                        f"логитов на позицию. LoRA обучает {resolved['trainable_parameters']} параметров.",
                        encoding="utf-8")
                    gpu = first["runtime"]["gpu"]
                    text = (f"На {gpu} оба пилота завершили по {first['optimizer_steps']} обновления. "
                            f"Пик памяти, выделенной тензорам PyTorch, составил "
                            f"{first['peak_allocated_mib']:.0f} и {last['peak_allocated_mib']:.0f} МиБ "
                            "при $T=1$ и $T=8$ соответственно.")
                    attempts = args.artifacts / "pilot" / "runs" / "kd_t1"
                    archived = list(attempts.glob("*.failed-*/metrics.jsonl"))
                    if any("CUBLAS_STATUS_ALLOC_FAILED" in log.read_text() for log in archived):
                        text += (" Первая попытка при $T=1$ остановилась на выделении памяти cuBLAS. "
                                 "Повтор при большем объёме свободной памяти прошёл с теми же настройками.")
                else:
                    failures = [job for job in jobs if job["status"]["state"] == "failed"]
                    oom = sum(job["status"]["reason"] == "oom" for job in failures)
                    text = (f"Из двух пилотов завершено {passed}. "
                            f"Число сбоев из-за нехватки видеопамяти: {oom}.")
                (generated / "pilot.tex").write_text(text, encoding="utf-8")
        root = args.artifacts / "main"
        validation = copy_summary(root / "validation", generated, cfg, signature, "val")
        if validation:
            copy_summary(root / "test", generated, cfg, signature, "test")
        elif (root / "frozen.json").is_file() and not (generated / "partial.tex").is_file():
            statuses = sorted((root / "runs").glob("*/*/status.json"))
            statuses = [path for path in statuses if ".failed-" not in path.parent.name]
            count = sum(read_json(path)["state"] == "complete" for path in statuses)
            total = len(cfg["seeds"]) * 5 + 2
            (generated / "partial.tex").write_text(
                f"Протокол зафиксирован. Завершено {count} из {total} заданий основной серии. "
                "Сравнение температур будет заполнено по полной матрице.", encoding="utf-8")
    if shutil.which("tectonic"):
        subprocess.run(["tectonic", "--outdir", str(report), "pp_final_report.tex"], cwd=report, check=True)
    elif shutil.which("xelatex"):
        for _ in range(2):
            subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error",
                            "pp_final_report.tex"], cwd=report, check=True)
    else:
        raise RuntimeError("Install Tectonic or XeLaTeX with Noto Serif to compile the supplied TeX.")
    print(report / "pp_final_report.pdf", flush=True)
