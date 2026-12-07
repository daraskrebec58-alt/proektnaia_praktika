"""Validate logs, select by validation NLL and generate report artifacts."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from .protocol import adaptations, json_hash, read_json, run_dir, write_json

DIAGNOSTICS = ("base_student", "teacher")
LABELS = {"hard_only": "Hard-only", "base_student": "Исходный student", "teacher": "Teacher",
          **{f"kd_t{t}": f"KD, T={t}" for t in (1, 2, 4, 8)}}


def conditions_for(cfg, selection):
    if selection is None:
        return adaptations(cfg) + list(DIAGNOSTICS)
    return list(dict.fromkeys([selection["condition"], "kd_t1", "hard_only"]))


def completed(path, cfg, profile, phase, condition, seed, signature, data_stats,
              runtime=None, selection_hash=None):
    if not (path / "status.json").exists():
        return None, "missing"
    status = read_json(path / "status.json")
    if status["state"] != "complete":
        return None, status["state"]
    meta = read_json(path / "resolved.json")
    result = read_json(path / "result.json")
    actual_condition = f"kd_t{meta['temperature']}" if meta["mode"] == "kd" else meta["mode"]
    if (meta["signature"] != signature or meta["resolved_config"] != cfg
            or (meta["profile"], meta["phase"], actual_condition, meta["seed"]) !=
            (profile, phase, condition, seed) or meta["selection_sha256"] != selection_hash
            or meta["data_stats"] != data_stats or (runtime is not None and meta["runtime"] != runtime)):
        raise ValueError(f"Incompatible run: {path}")
    log = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
    steps = cfg["train"]["planned_steps"] if phase == "runs" and seed is not None else 0
    grid = cfg["train"]["eval_steps"] if steps else [0]
    split = "test" if phase == "holdout" else "val"
    curves = [row for row in log if row["event"] == "eval"]
    updates = [row for row in log if row["event"] == "update"]
    tokens = data_stats["train"]["target_tokens"] * cfg["train"]["epochs"] if steps else 0
    if (status["optimizer_steps"] != steps or status["tokens_seen"] != tokens
            or status["skipped_optimizer_steps"] != 0 or result["tokens_seen"] != tokens
            or result["optimizer_steps"] != steps or sum(row["tokens"] for row in updates) != tokens
            or [row["step"] for row in updates] != list(range(1, steps + 1))
            or [row["step"] for row in curves] != grid
            or any(row["split"] != split or row["tokens"] != data_stats[split]["target_tokens"]
                   or not math.isfinite(row["nll"]) for row in curves)
            or any(curves[-1][key] != value for key, value in result[f"final_{split}"].items())
            or any(row["event"] == "failure" for row in log)):
        raise ValueError(f"Incomplete or inconsistent logs: {path}")
    if steps:
        order = read_json(path / "train_order.json")
        if (json_hash(order) != result["train_order_sha256"] or not meta["initial_adapter_sha256"]
                or not meta["fresh_adapter_logits_identical"] or not (path / "adapter").is_dir()):
            raise ValueError(f"Missing adapter or invalid record of paired initialization/order: {path}")
    return {"meta": meta, "result": result, "curves": curves, "updates": updates}, "complete"


def collect(root, cfg, profile, signature, data_stats, runtime=None, selection=None):
    phase, split = ("runs", "val") if selection is None else ("holdout", "test")
    expected = conditions_for(cfg, selection)
    folder = Path(root) / profile / phase
    actual = {p.name for p in folder.iterdir() if p.is_dir()} if folder.is_dir() else set()
    if actual - set(expected):
        raise ValueError(f"Unexpected conditions in {folder}: {sorted(actual - set(expected))}")
    runs, missing, pairs = [], [], {}
    for condition in expected:
        seeds = [None] if condition in DIAGNOSTICS else cfg["seeds"]
        condition_dir = folder / condition
        if condition_dir.is_dir():
            paths = [p for p in condition_dir.iterdir() if p.is_dir() and ".failed-" not in p.name]
            expected_names = {run_dir(root, profile, phase, condition, seed).name for seed in seeds}
            if {p.name for p in paths} - expected_names:
                raise ValueError(f"Unexpected seeds under {condition_dir}.")
        for seed in seeds:
            path = run_dir(root, profile, phase, condition, seed)
            run, state = completed(path, cfg, profile, phase, condition, seed, signature, data_stats,
                                   runtime, json_hash(selection) if selection else None)
            if run is None:
                missing.append({"condition": condition, "seed": seed, "state": state})
                continue
            if runtime is None:
                runtime = run["meta"]["runtime"]
            run.update(condition=condition, seed=seed, nll=run["result"][f"final_{split}"]["nll"])
            runs.append(run)
            if phase == "runs" and seed is not None:
                pair = (run["meta"]["initial_adapter_sha256"], run["result"]["train_order_sha256"])
                if seed in pairs and pairs[seed] != pair:
                    raise ValueError(f"Seed {seed} does not share the data order and initial LoRA weights.")
                pairs[seed] = pair
    return runs, missing, runtime


def distribution(values):
    return {"mean": mean(values), "sd": stdev(values) if len(values) > 1 else None}


def make_summary(cfg, runs, missing, profile, signature, data_stats, runtime, selection):
    split = "test" if selection else "val"
    nll = {(r["condition"], r["seed"]): r["nll"] for r in runs}
    entries, groups = [], {}
    for run in runs:
        condition, seed, score = run["condition"], run["seed"], run["nll"]
        result = run["result"]
        entry = {"condition": condition, "seed": seed, "nll": score, "ppl": result[f"final_{split}"]["ppl"],
                 "seconds": result["seconds"], "update_seconds": result.get("update_seconds"),
                 "peak_allocated_mib": result.get("peak_allocated_mib"),
                 "peak_reserved_mib": result.get("peak_reserved_mib"),
                 "tokens_seen": result["tokens_seen"], "optimizer_steps": result["optimizer_steps"]}
        for reference in ("kd_t1", "hard_only"):
            paired = nll.get((reference, seed)) if seed is not None else None
            entry[f"delta_{reference}"] = score - paired if paired is not None else None
        entries.append(entry)
        groups.setdefault(condition, []).append(entry)
    fields = ("nll", "ppl", "delta_kd_t1", "delta_hard_only", "seconds", "update_seconds",
              "peak_allocated_mib", "peak_reserved_mib")
    stats = {}
    for condition, group in groups.items():
        stats[condition] = {"n": len(group)}
        for field in fields:
            values = [entry[field] for entry in group if entry[field] is not None]
            if values:
                stats[condition][field] = distribution(values)
    teacher_run = next((r for r in runs if r["condition"] == "teacher"), None)
    entropy = teacher_run["result"]["final_val"]["teacher_entropy"] if teacher_run else None
    summary = {"profile": profile, "split": split, "complete": not missing, "missing": missing,
               "signature": signature, "runtime": runtime, "data_stats": data_stats, "seeds": cfg["seeds"],
               "planned_steps": cfg["train"]["planned_steps"], "config": cfg,
               "conditions": stats, "runs": entries, "teacher_entropy_nats": entropy,
               "selection": selection}
    if not missing and not selection:
        average = {t: stats[f"kd_t{t}"]["nll"]["mean"] for t in cfg["temperatures"]}
        summary["hypothesis_threshold_met"] = min(average[2], average[4]) < min(average[1], average[8])
        summary["possible_overfit_runs"] = sum(
            r["curves"][-1]["nll"] > min(point["nll"] for point in r["curves"][:-1])
            and mean(row["ce"] for row in r["updates"][-min(32, len(r["updates"])//2):])
            < mean(row["ce"] for row in r["updates"][:min(32, len(r["updates"])//2)])
            for r in runs if r["updates"] and len(r["updates"]) >= 2
        )
    return summary


def csv_rows(path, rows):
    if not rows:
        path.unlink(missing_ok=True)
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)



def rolling_training_ce(updates, window):
    smoothed = []
    for index, row in enumerate(updates):
        recent = updates[max(0, index - window + 1):index + 1]
        tokens = sum(point["tokens"] for point in recent)
        ce = sum(point["ce"] * point["tokens"] for point in recent) / tokens
        smoothed.append({**row, "ce": ce})
    return smoothed

def plots(out, summary, runs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10})
    title = "SMOKE · " if summary["profile"] == "smoke" else ""
    if not summary["complete"]:
        title += "Неполная серия · "
    temperatures = summary["config"]["temperatures"]
    stats = summary["conditions"]
    fig, axis = plt.subplots(figsize=(7.1, 3.65), layout="constrained")
    colors = ("#4b7f91", "#a2713d", "#8d609d", "#548465", "#b5635e")
    offsets = {seed: (i-(len(summary["seeds"])-1)/2)*0.08 for i, seed in enumerate(summary["seeds"])}
    for index, temperature in enumerate(temperatures):
        kd = f"kd_t{temperature}"
        rows = [r for r in summary["runs"] if r["condition"] == kd]
        for row in rows:
            seed = row["seed"]
            axis.scatter(index+offsets[seed], row["nll"], color=colors[summary["seeds"].index(seed)],
                         s=22, alpha=.9, zorder=4)
        if rows:
            nll = stats[kd]["nll"]
            axis.errorbar(index, nll["mean"], yerr=nll["sd"], marker="D", ms=5, capsize=6, color="#183853")
    for seed, color in zip(summary["seeds"], colors):
        if any(r["seed"] == seed and r["condition"].startswith("kd_") for r in summary["runs"]):
            axis.scatter([], [], color=color, s=22, label=f"seed {seed}")
    axis.plot([], [], marker="D", ms=5, color="#183853", label="Среднее ± SD" if len(summary["seeds"]) > 1 else "Среднее (1 seed)")
    if "hard_only" in stats:
        axis.axhline(stats["hard_only"]["nll"]["mean"], linestyle="--", color="#595959",
                     linewidth=1.1, label="Среднее hard-only")
    axis.set_xticks(range(len(temperatures)), temperatures)
    axis.set(xlabel="Температура KD", ylabel="Validation NLL, нат/токен", title=title+"Температура и качество student")
    axis.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    axis.ticklabel_format(axis="y", style="plain")
    axis.grid(axis="y", alpha=.2)
    axis.legend(frameon=False, loc="best", ncols=2)
    fig.savefig(out / "temperature.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.65), layout="constrained")
    window = 8 if summary["profile"] == "main" else 1
    for condition, color in zip(adaptations(summary["config"]), colors):
        members = [r for r in runs if r["condition"] == condition]
        for axis, key, metric in zip(axes, ("updates", "curves"), ("ce", "nll")):
            traces = [run[key] for run in members]
            if key == "updates" and window > 1:
                traces = [rolling_training_ce(points, window) for points in traces]
            for points in traces:
                axis.plot([row["step"] for row in points], [row[metric] for row in points],
                          color=color, alpha=.32, lw=.9)
            if traces:
                groups = list(zip(*traces))
                axis.plot([group[0]["step"] for group in groups], [mean(p[metric] for p in group) for group in groups],
                          label=LABELS[condition], color=color, lw=1.6)
            axis.set_xlabel("Шаг оптимизатора")
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Train CE, нат/токен")
    axes[0].set_title("Скользящее среднее за 8 шагов" if window > 1 else "Обучение", fontsize=10)
    axes[1].set_ylabel("Validation NLL, нат/токен")
    axes[1].set_xticks(summary["config"]["train"]["eval_steps"])
    if axes[1].get_legend_handles_labels()[0]:
        axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle(title + "Кривые обучения · тонкие линии — отдельные seed")
    fig.savefig(out / "curves.pdf")
    plt.close(fig)


def best_temperature(summary):
    return min((1, 2, 4, 8), key=lambda t: (summary["conditions"][f"kd_t{t}"]["nll"]["mean"], t))


def display(value, places=4):
    return f"{value:.{places}f}".replace(".", "{,}")


def tex_distribution(entry):
    value = display(entry["mean"])
    margin = f" \\pm {display(entry['sd'])}" if entry["sd"] is not None else ""
    return f"${value}{margin}$"


def result_tex(summary):
    rows = []
    for condition, stats in summary["conditions"].items():
        values = [r for r in summary["runs"] if r["condition"] == condition]
        by_seed = "/".join(display(r["nll"], 3).replace("{,}", ",") for r in values) if values[0]["seed"] is not None else "---"
        rows.append(" & ".join((LABELS[condition], by_seed, tex_distribution(stats["nll"]),
                               f"${display(stats['ppl']['mean'], 2)}$")) + r" \\")
    val = summary["split"] == "val"
    label = "Validation" if val else "Holdout"
    seeds = ", ".join(map(str, summary["seeds"]))
    return "\n".join((
        r"\begin{table}[H]\centering\small",
        rf"\caption{{NLL по seed ({seeds}), средняя NLL $\pm$ SD и средний PPL на {label}}}",
        r"\begin{tabular}{@{}lccc@{}}\toprule",
        r"Условие & NLL по seed & NLL $\pm$ SD & PPL \\ \midrule",
        *rows, r"\bottomrule\end{tabular}\end{table}", "",
    ))


def tex_analysis(summary):
    stats = summary["conditions"]
    meets = summary["hypothesis_threshold_met"]
    temperature = best_temperature(summary)
    score = stats[f"kd_t{temperature}"]["nll"]["mean"]
    comparisons = []
    for temp in (2, 4):
        stats_t = stats[f"kd_t{temp}"]
        pair = stats_t["delta_kd_t1"]
        diffs = [r["delta_kd_t1"] for r in summary["runs"] if r["condition"] == f"kd_t{temp}"]
        sign = "знак менялся" if min(diffs) < 0 < max(diffs) else "смены знака в этой серии не было"
        margin = " Модуль средней разности не превышал её SD." if abs(pair["mean"]) <= pair["sd"] else ""
        delta8 = stats_t["nll"]["mean"] - stats["kd_t8"]["nll"]["mean"]
        comparisons.append(
            rf"При $T={temp}$ парная разность с $T=1$ составила {tex_distribution(pair)} нат на токен, {sign}. "
            rf"Разность средних с $T=8$ равна ${display(delta8)}$." + margin
        )
    entropy = summary["teacher_entropy_nats"]
    entropy_str = ", ".join(f"$T={t}$ --- ${display(entropy[str(t)], 3)}$" for t in (1, 2, 4, 8))
    by_seed = {(r["condition"], r["seed"]): r["nll"] for r in summary["runs"]}
    ordering = [f"kd_t{t}" for t in (1, 2, 4, 8)]
    monotone = all(
        all(by_seed[a, seed] < by_seed[b, seed] for a, b in zip(ordering, ordering[1:]))
        for seed in summary["seeds"]
    )
    trend = ""
    if monotone:
        increase = stats["kd_t8"]["nll"]["mean"] - stats["kd_t1"]["nll"]["mean"]
        trend = (rf" При повышении $T$ NLL росла на каждом seed. "
                 rf"Между $T=1$ и $T=8$ средняя NLL выросла на ${display(increase)}$ нат на токен.")
    hard_wins = all(by_seed["hard_only", seed] < by_seed[condition, seed]
                    for seed in summary["seeds"] for condition in ordering)
    relative_to_base = ""
    base = stats["base_student"]["nll"]["mean"]
    if all(stats[condition]["nll"]["mean"] < base for condition in ordering):
        relative_to_base = " Все KD-конфигурации в среднем улучшили NLL исходного student."
    control = (
        "Во всех парных сравнениях hard-only показал более низкую NLL, чем KD. "
        "При этом бюджете обновлений добавление цели teacher уступило адаптации только по корпусу."
        if hard_wins else
        "Разности с hard-only показывают качество добавления цели teacher при равном бюджете обновлений."
    ) + relative_to_base
    count = summary["possible_overfit_runs"]
    hard = stats["hard_only"]["update_seconds"]["mean"]
    kd = stats[f"kd_t{temperature}"]["update_seconds"]["mean"]
    val = "Критерий гипотезы выполнен." if meets else "Критерий гипотезы не выполнен."
    analysis = "\n\n".join((
        val + trend + " " + " ".join(comparisons) + " По малому числу seed устойчивость оценивается описательно.",
        control,
        rf"В {count} из {len(summary['seeds'])*5} адаптаций train CE в конце была ниже, чем в начале, а финальная validation NLL превышала один из более ранних замеров. Это диагностический признак возможного переобучения.",
        rf"Среднее время обновлений для выбранной KD-конфигурации составило ${display(kd, 1)}$ с. У hard-only оно составило ${display(hard, 1)}$ с при одинаковом числе обновлений и токенов.",
    ))
    conclusions = "\n".join((
        r"\begin{enumerate}[noitemsep]",
        rf"\item Минимальная средняя validation NLL составила ${display(score)}$ при $T={temperature}$ в проверенной сетке.",
        rf"\item {val} Средняя энтропия teacher в натах на одних validation-позициях равна следующим значениям. {entropy_str}.",
        rf"\item Для выбранной температуры парная разность с hard-only равна {tex_distribution(stats[f'kd_t{temperature}']['delta_hard_only'])} нат на токен.",
        r"\end{enumerate}",
    ))
    return analysis, conclusions


def test_analysis(summary):
    choice = summary["selection"]
    condition, temperature = choice["condition"], choice["temperature"]
    stats = summary["conditions"][condition]
    hard = tex_distribution(stats["delta_hard_only"])
    note = rf"На holdout парная разность NLL для $T={temperature}$ относительно hard-only составила {hard} нат на токен."
    if temperature != 1:
        baseline = tex_distribution(stats["delta_kd_t1"])
        note += rf" Парная разность относительно $T=1$ составила {baseline} нат на токен."
    return note + "\n"


def write_outputs(out, summary, runs):
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "summary.json", summary)
    csv_rows(out / "runs.csv", summary["runs"])
    csv_rows(out / "conditions.csv", [
        {"condition": condition, "n": stats["n"], **{
            f"{metric}_{field}": value
            for metric, distribution in stats.items() if metric != "n"
            for field, value in distribution.items()
        }}
        for condition, stats in summary["conditions"].items()
    ])
    if summary["split"] == "val" and runs:
        plots(out, summary, runs)
        csv_rows(out / "curves.csv", [
            {"condition": r["condition"], "seed": r["seed"], **row}
            for r in runs for row in r["curves"] + r["updates"]
        ])
    if summary["profile"] == "main" and summary["complete"]:
        (out / "table.tex").write_text(result_tex(summary), encoding="utf-8")
        if summary["split"] == "val":
            analysis, conclusions = tex_analysis(summary)
            (out / "analysis.tex").write_text(analysis, encoding="utf-8")
            (out / "conclusions.tex").write_text(conclusions, encoding="utf-8")
        else:
            (out / "analysis.tex").write_text(test_analysis(summary), encoding="utf-8")
