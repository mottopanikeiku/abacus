"""Turn results/raw.jsonl into results/table.md and the ladder chart.

usage: uv run bench/report.py [RESULTS_DIR] [THREADS, e.g. 1,4,8]
       python3 bench/report.py --pairs [RESULTS_DIR] [THREADS]  # read-only, standard library

The table shows medians over repetitions with 95% bootstrap intervals. When
raw.jsonl holds more than one benchmark job (the "run" field), the medians pool
them, and a last table sets the jobs side by side for the newest commit and
llama.cpp.
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

if not __package__:  # also support python -I -S bench/report.py --pairs
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.check import numerical_passed

COLORS = {1: "#9aa5b1", 2: "#7048e8", 4: "#4c8bf5", 8: "#e8590c", 16: "#2b8a3e"}
METRICS = [("decode_tok_s", "Decode"), ("prefill_tok_s", "Prefill")]
LLAMA_STYLE = {"llama.cpp Q8_0": "--", "llama.cpp Q4_0": ":"}


def median_ci(samples, n_boot=10000, seed=0):
    import numpy as np

    x = np.asarray(samples, dtype=float)
    boots = np.median(np.random.default_rng(seed).choice(x, size=(n_boot, len(x))), axis=1)
    return float(np.median(x)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def fmt(v):
    return f"{v:.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}"


def parse_json(text, where):
    def unique_keys(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError(f"duplicate key {key!r}")
            obj[key] = value
        return obj

    try:
        return json.loads(text, object_pairs_hook=unique_keys)
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from error


def rate(value, where):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{where}: expected a positive finite rate")
    return value


def validate_weights(weights, flags, where):
    formats = ("q4_0",) if flags == "--q4" else ("f32", "bf16", "q8_0")
    if weights not in formats:
        raise ValueError(f"{where}: unexpected weights for {flags or 'default'} configuration")


def check_passed(item, flags, where, *, legacy=False):
    if not isinstance(item, dict) or type(item.get("pass")) is not bool:
        raise ValueError(f"{where}: expected a boolean check verdict")
    validate_weights(item.get("weights"), flags, where)
    numeric = numerical_passed(item["weights"], item.get("prompts"), where, legacy=legacy)
    tokenizer = item.get("tokenizer_match", True if legacy else None)
    if type(tokenizer) is not bool:
        raise ValueError(f"{where}: invalid tokenizer verdict")
    # A legacy failure may be due to a tokenizer mismatch that wasn't recorded separately.
    if (item["pass"] or "tokenizer_match" in item) and item["pass"] != (numeric and tokenizer):
        raise ValueError(f"{where}: check verdict contradicts the diagnostics")
    return item["pass"]


def _identity(row, where):
    # Older results can identify a checked configuration, not a particular invocation or model.
    if "collection" in row and (not isinstance(row["collection"], str) or not row["collection"].strip()):
        raise ValueError(f"{where}: invalid collection ID")
    if "collection" in row or "model" in row:
        if not isinstance(row.get("model"), str) or not row["model"].strip():
            raise ValueError(f"{where}: missing or invalid model ID")
    return row.get("collection"), row.get("model")


def _read_checks(path):
    try:
        text = path.read_text()
    except FileNotFoundError:
        return {}
    items = parse_json(text, path)
    if not isinstance(items, list):
        raise ValueError(f"{path}: expected a list of checks")
    checks = {}
    for i, item in enumerate(items):
        where = f"{path}[{i}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where}: expected a check")
        index, flags = item.get("index"), item.get("flags", "")
        if (type(index) is not int or index < 0 or flags not in ("", "--q4") or
                any(not isinstance(item.get(k), str) or not item[k].strip() for k in ("tree", "step"))):
            raise ValueError(f"{where}: invalid check identity")
        collection, model = _identity(item, where)
        key = collection, index, item["tree"], flags
        if key in checks:
            raise ValueError(f"{where}: duplicate check for {key}")
        checks[key] = item["step"], model, check_passed(item, flags, where, legacy=model is None)
    return checks


def _read_runs(path, keep):
    """Index a repetition once. Older Graviton rows have no job ID or flags."""
    checks = _read_checks(path.with_name("check.json"))
    groups, labels, trees, collections = defaultdict(dict), {}, {}, {}
    lengths = model = None
    with path.open() as source:
        for line, text in enumerate(source, 1):
            where = f"{path}:{line}"
            r = parse_json(text, where)
            if not isinstance(r, dict):
                raise ValueError(f"{where}: expected an observation")
            t = r.get("threads")
            if type(t) is not int or t <= 0:
                raise ValueError(f"{where}: invalid thread count")
            if keep is not None and t not in keep:
                continue
            if type(r.get("rep")) is not int or r["rep"] < 0:
                raise ValueError(f"{where}: invalid repetition")
            tokens = r.get("pp"), r.get("tg")
            if any(type(n) is not int or n <= 0 for n in tokens):
                raise ValueError(f"{where}: invalid prefill/decode lengths")
            if lengths is not None and lengths != tokens:
                raise ValueError(f"{where}: mixed prefill/decode lengths")
            lengths = tokens
            for metric, _ in METRICS:
                rate(r.get(metric), f"{where}: {metric}")
            if "run" in r and (not isinstance(r["run"], str) or not r["run"].strip()):
                raise ValueError(f"{where}: invalid job ID")
            job = r.get("run", "")
            collection, row_model = _identity(r, where)
            if groups and row_model != model:
                raise ValueError(f"{where}: mixed models in observations")
            model = row_model
            if collections.setdefault(job, collection) != collection:
                raise ValueError(f"{where}: mixed collections for job {job}")
            label, flags = r.get("label"), r.get("flags", "")
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"{where}: invalid label")
            if r.get("runner") == "abacus":
                index, tree = r.get("index"), r.get("tree")
                if type(index) is not int or index < 0 or not isinstance(tree, str) or not tree:
                    raise ValueError(f"{where}: invalid abacus step or tree")
                if flags not in ("", "--q4") or ("--q4" in label.split() and not flags):
                    raise ValueError(f"{where}: invalid abacus flags for {label}")
                if trees.setdefault(index, tree) != tree:
                    raise ValueError(f"{where}: different trees for step {index + 1}")
                key = index, flags
                check = checks.get((collection, index, tree, flags))
                if check is not None:
                    step, checked_model, passed = check
                    if checked_model != model:
                        raise ValueError(f"{where}: check.json model disagrees with observations")
                    if step != label.removesuffix(" --q4"):
                        raise ValueError(f"{where}: check.json step disagrees with {label}")
                    if not passed:
                        raise ValueError(f"{where}: abacus check failed for {label} in check.json")
                r["checked"] = check is not None
            elif r.get("runner") == "llama.cpp":
                if label not in LLAMA_STYLE or flags != "":
                    raise ValueError(f"{where}: invalid llama.cpp format or flags")
                key = label
            else:
                raise ValueError(f"{where}: unknown runner")
            if labels.setdefault(key, label) != label:
                raise ValueError(f"{where}: conflicting labels for {key}")
            slot = job, r["rep"]
            if slot in groups[key, t]:
                raise ValueError(f"{where}: duplicate {r['label']} at {t} threads, job/rep {slot}")
            groups[key, t][slot] = r
    if not groups:
        raise ValueError("no observations for the requested threads")
    if keep and (missing := keep - {t for _, t in groups}):
        raise ValueError(f"no observations for thread counts {sorted(missing)}")
    return groups, labels, lengths, model


def _ratios(groups, a, b, t, metric, run=None):
    reference = groups.get((b, t), {})
    return [row[metric] / reference[slot][metric]
            for slot, row in groups.get((a, t), {}).items()
            if slot in reference and (run is None or slot[0] == run)]


def _audit(groups, labels, pairs, threads):
    for a, b in pairs:
        for t in threads:
            left, right = groups.get((a, t), {}), groups.get((b, t), {})
            matched = left.keys() & right.keys()
            result = {"step": a[0] + 1, "label": labels[a], "reference": b, "threads": t,
                      "abacus_check": "verified" if left and all(r["checked"] for r in left.values()) else "unchecked",
                      "pairs": len(matched), "jobs": len({job for job, _ in matched}),
                      "abacus_only": len(left) - len(matched), "llama_only": len(right) - len(matched)}
            for metric, name in METRICS:
                x = _ratios(groups, a, b, t, metric)
                result[name.lower() + "_ratio"] = median(x) if x else None
            yield result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", type=Path, default=Path(__file__).resolve().parent.parent / "results")
    ap.add_argument("threads", nargs="?", help="comma-separated thread counts")
    ap.add_argument("--pairs", action="store_true", help="print paired medians and coverage as JSON; write nothing")
    args = ap.parse_args(argv)
    out = args.out
    try:
        keep = {int(t) for t in args.threads.split(",")} if args.threads else None
        groups, labels, (pp, tg), model = _read_runs(out / "raw.jsonl", keep)
    except (OSError, KeyError, ValueError) as error:
        ap.error(str(error))
    threads = sorted({t for _, t in groups})
    steps = sorted(k for k in labels if isinstance(k, tuple) and not k[1])
    q4 = sorted(k for k in labels if isinstance(k, tuple) and k[1] == "--q4")
    llama = sorted(k for k in labels if isinstance(k, str))
    if not steps and not q4:
        ap.error("no abacus observations")
    pairs = [(series[-1], ref) for series, ref in ((steps, "llama.cpp Q8_0"), (q4, "llama.cpp Q4_0"))
             if series]
    if args.pairs:
        summary = {"pp": pp, "tg": tg, "comparisons": list(_audit(groups, labels, pairs, threads))}
        if model:
            summary["model"] = model
        print(json.dumps(summary, indent=2, allow_nan=False))
        return

    if any((index, "") not in labels for index, _ in q4):
        ap.error("the ladder plot needs an int8 observation for every --q4 step")
    try:
        cpu = parse_json((out / "machine.json").read_text(), out / "machine.json")
        if cpu.get("model") != model:
            raise ValueError("machine.json model disagrees with observations")
    except (OSError, ValueError) as error:
        ap.error(str(error))
    unchecked = {key for (key, _), group in groups.items() if isinstance(key, tuple)
                 and not all(r["checked"] for r in group.values())}
    for key in unchecked:
        labels[key] += " [unchecked]"

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    samples = defaultdict(list)
    runs = sorted({j for group in groups.values() for j, _ in group})
    for (key, t), group in groups.items():
        for (j, _), r in group.items():
            for metric, _ in METRICS:
                samples[key, t, metric].append(r[metric])
                samples[key, t, metric, j].append(r[metric])
            if r.get("load_s") is not None:
                samples[key, t, "load_s"].append(r["load_s"])
    stats = {k: median_ci(v) for k, v in samples.items()}

    def ratio(a, b, t, metric, run):
        x = _ratios(groups, a, b, t, metric, run)
        return median_ci(x) if x else None

    loads = [k for k in steps + q4 if any((k, t, "load_s") in stats for t in threads)]
    if loads:  # appended after the speed tables below
        load_lines = ["## Load seconds (quantization included)", "",
                      "| # | Commit | " + " | ".join(f"{t} thr" for t in threads) + " |",
                      "|---:|---|" + "---:|" * len(threads)]
        for k in loads:
            cells = []
            for t in threads:
                v = stats.get((k, t, "load_s"))
                cells.append(f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]" if v else "—")
            load_lines.append(f"| {k[0] + 1} | {labels[k]} | " + " | ".join(cells) + " |")
    model_label = f"{model}, " if model else ""
    lines = [f"{model_label}{pp}-token prefill and {tg}-token decode. Median tokens/s over interleaved repetitions "
             f"from {len(runs)} benchmark job(s); 95% bootstrap intervals resample repetitions, not jobs.", ""]
    lines += ["[unchecked] marks abacus configurations missing a passing check for one or more jobs."
              if unchecked else "All abacus configurations have passing checks.", ""]
    for metric, name in METRICS:
        lines += [f"## {name} tokens/s", "", "| # | Commit | " + " | ".join(f"{t} thr" for t in threads) + " |",
                  "|---:|---|" + "---:|" * len(threads)]
        for key in steps + q4 + llama:
            cells = []
            for t in threads:
                v = stats.get((key, t, metric))
                cells.append(f"{fmt(v[0])} [{fmt(v[1])}, {fmt(v[2])}]" if v else "—")
            num = str(key[0] + 1) if isinstance(key, tuple) else ""
            lines.append(f"| {num} | {labels[key]} | " + " | ".join(cells) + " |")
        lines.append("")
    pairs = [(a, b) for a, b in pairs if b in labels]
    if pairs:
        lines += ["## abacus vs llama.cpp", "", "Median throughput ratio and 95% interval over n repetitions "
                  "matched by job and thread count. A dash means no matched repetitions.", "",
                  "| Threads | " + " | ".join(f"{name}: {labels[a]} vs {b}" for a, b in pairs for _, name in METRICS) + " |",
                  "|---:|" + "---:|" * (len(METRICS) * len(pairs))]
        for t in threads:
            cells = []
            for a, b in pairs:
                for metric, _ in METRICS:
                    x = _ratios(groups, a, b, t, metric)
                    if x:
                        m, lo, hi = median_ci(x)
                        cells.append(f"{m:.2f}x [{lo:.2f}, {hi:.2f}] (n={len(x)})")
                    else:
                        cells.append("—")
            lines.append(f"| {t} | " + " | ".join(cells) + " |")
    if loads:
        lines += [""] + load_lines
    if len(runs) > 1:
        def row(name, t, per, as_ratio):
            latest_start = max((v[1] for v in per if v), default=None)
            earliest_end = min((v[2] for v in per if v), default=None)
            cells = []
            for v in per:
                if v is None:
                    cells.append("—")
                    continue
                m, lo, hi = v
                cell = f"{m:.2f}x [{lo:.2f}, {hi:.2f}]" if as_ratio else f"{fmt(m)} [{fmt(lo)}, {fmt(hi)}]"
                cells.append(cell + (" apart" if hi < latest_start or lo > earliest_end else ""))
            return f"| {name} | {t} | " + " | ".join(cells) + " |"

        lines += ["", "## Job to job", "", "Each benchmark job on its own, for the newest commit and llama.cpp, first "
                  "as ratios within a repetition, then as tokens/s. \"apart\" marks a value whose interval doesn't "
                  "overlap with another job's."]
        for metric, name in METRICS:
            for as_ratio in (True, False):
                if as_ratio and not pairs:
                    continue
                lines += ["", f"| {name} | Threads | " + " | ".join(f"job {i + 1}" for i in range(len(runs)))
                          + " |", "|---|---:|" + "---:|" * len(runs)]
                for t in threads:
                    if as_ratio:
                        for a, b in pairs:
                            per = [ratio(a, b, t, metric, j) for j in runs]
                            lines.append(row(f"{labels[a]} vs {b}", t, per, True))
                    else:
                        for key in [steps[-1]] + q4[-1:] + llama:
                            lines.append(row(labels[key], t, [stats.get((key, t, metric, j)) for j in runs], False))
        lines += ["", "Jobs: " + ", ".join(f"{i + 1} = {j}" for i, j in enumerate(runs)) + "."]
    (out / "table.md").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharex=True)
    x = {key[0]: i + 1 for i, key in enumerate(steps)}
    for ax, (metric, name) in zip(axes, METRICS):
        for t in threads:
            color = COLORS.get(t, "black")
            for series, style, face in ((steps, "-", color), (q4, ":", "white")):
                if series:
                    m = np.array([stats.get((k, t, metric), (np.nan,) * 3) for k in series])
                    ax.errorbar([x[k[0]] for k in series], m[:, 0], yerr=[m[:, 0] - m[:, 1], m[:, 2] - m[:, 0]],
                                color=color, ls=style, marker="o", ms=4, mfc=face, lw=1.8, capsize=2)
            for key in llama:
                if (key, t, metric) in stats:
                    ax.axhline(stats[key, t, metric][0], color=color, ls=LLAMA_STYLE.get(key, "-."), lw=1, alpha=0.8)
        ax.set_yscale("log")
        ax.set_title(f"{name} ({pp if metric == 'prefill_tok_s' else tg} tokens)", fontsize=12, loc="left")
        ax.set_ylabel("tokens/s")
        ax.set_xticks(list(x.values()), [labels[k] for k in steps], rotation=40, ha="right", fontsize=8)
        ax.set_xlim(0.5, len(steps) + 0.5)
        ax.grid(True, which="major", color="#e9ecef")
        ax.grid(True, which="minor", color="#f4f5f7", lw=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    legend = [Line2D([], [], color=COLORS.get(t, "black"), lw=1.8, label=f"{t} thread{'s' if t > 1 else ''}")
              for t in threads]
    legend += [Line2D([], [], color="#495057", lw=1.8, marker="o", ms=4, label="abacus")]
    if q4:
        q4_label = "abacus --q4 [unchecked]" if unchecked.intersection(q4) else "abacus --q4"
        legend += [Line2D([], [], color="#495057", lw=1.8, ls=":", marker="o", ms=4, mfc="white",
                          label=q4_label)]
    legend += [Line2D([], [], color="#495057", lw=1, ls=LLAMA_STYLE.get(k, "-."), label=k) for k in llama]
    axes[0].legend(handles=legend, frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"abacus commit by commit vs llama.cpp on {cpu['cpu']}, {cpu['cores']} CPUs",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "ladder.svg")

    print((out / "table.md").read_text())


if __name__ == "__main__":
    main()
