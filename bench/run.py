"""Benchmark every engine commit and llama.cpp the same way, then draw the chart.

usage: uv run bench/run.py --out DIR [--threads 1,4,8] [--reps 5] [--pp 128] [--tg 128] [--first N] [--lock FILE]

Steps:
  1. build every commit that touches src/ in its own git worktree, from step N on
  2. run tools/check.py against each build (skip with --skip-check)
  3. build llama.cpp at LLAMA_COMMIT and convert the model to GGUF
  4. for each repetition and thread count, run every commit and every llama.cpp
     format once, in a fresh random order, pinned to cores 0..threads-1 on Linux
  5. write raw.jsonl in a fresh output directory and call bench/report.py
"""
import argparse
import fcntl
import json
import os
import platform
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

if __package__:
    from . import report
else:
    import report

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache"
LLAMA_COMMIT = "785322d17f2d51e5185cf996a1f4e46d87640841"
LLAMA_FORMATS = ["Q8_0", "Q4_0"]
MAC = platform.system() == "Darwin"


def pin(cpus):
    """Linux pins runs to cores; macOS has no way to, so its runs float."""
    return ["taskset", "-c", cpus] if shutil.which("taskset") else []


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kw).stdout


def ladder():
    """(commit, tree, step name) for every commit that changes the engine, oldest first.
    The step name is the subject up to its first colon; results are keyed by tree."""
    out = sh(["git", "-C", ROOT, "log", "--reverse", "--format=%H %T %s", "HEAD", "--", "src"])
    return [(c, t, s.split(":")[0]) for c, t, s in (line.split(" ", 2) for line in out.splitlines())]


def build(sha):
    binary = CACHE / "bin" / sha
    if not binary.exists():
        tree = CACHE / "worktrees" / sha[:12]
        if not tree.exists():
            sh(["git", "-C", ROOT, "worktree", "add", "--detach", "--force", tree, sha])
        sh(["make", "-C", tree, "-B", "abacus"])
        binary.parent.mkdir(parents=True, exist_ok=True)
        (tree / "abacus").rename(binary)
    return binary


def setup_llama(model_dir, gguf_dir):
    src = CACHE / "llama.cpp"
    if not src.exists():
        sh(["git", "clone", "https://github.com/ggml-org/llama.cpp", src])
    sh(["git", "-C", src, "checkout", "-q", LLAMA_COMMIT])
    bench = src / "build" / "bin" / "llama-bench"
    if not bench.exists():
        # CPU only: on macOS that means no Metal and no Accelerate (BLAS)
        mac = ["-DGGML_METAL=OFF", "-DGGML_BLAS=OFF"] if MAC else []
        sh(["cmake", "-S", src, "-B", src / "build", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON",
            "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_SERVER=OFF", *mac])
        sh(["cmake", "--build", src / "build", "-j", str(os.cpu_count()), "--target", "llama-bench", "llama-quantize"])
    gguf_dir.mkdir(parents=True, exist_ok=True)
    name = model_dir.name
    bf16 = gguf_dir / f"{name}-BF16.gguf"
    if not bf16.exists():
        sh(["uv", "run", "--with", "sentencepiece", "python", src / "convert_hf_to_gguf.py", model_dir,
            "--outtype", "bf16", "--outfile", bf16], env={**os.environ, "PYTHONPATH": str(src / "gguf-py")})
    for fmt in LLAMA_FORMATS:
        out = gguf_dir / f"{name}-{fmt}.gguf"
        if not out.exists():
            sh([src / "build" / "bin" / "llama-quantize", bf16, out, fmt])
    return bench, {fmt: gguf_dir / f"{name}-{fmt}.gguf" for fmt in LLAMA_FORMATS}


def model_shape(model_dir, model, ref):
    """Check the export against the directory used for GGUF conversion, before building anything."""
    if ref is not None:
        path = ref / "ref.json"
        reference = report.parse_json(path.read_text(), path)
        if not isinstance(reference, dict) or reference.get("model") != model_dir.name:
            raise ValueError(f"--ref {path}: expected model {model_dir.name} from --model-dir")

    path = model_dir / "config.json"
    cfg = report.parse_json(path.read_text(), path)
    if not isinstance(cfg, dict) or cfg.get("model_type") != "qwen3":
        raise ValueError(f"{path}: expected a qwen3 configuration")
    # tools/export.py writes a 64-byte header, followed by the tokenizer and weights.
    with model.open("rb") as source:
        header = source.read(64)
    if len(header) != 64 or not header.startswith(struct.pack("<8si", b"abacus", 1)):
        raise ValueError(f"--model {model}: expected an abacus v1 header")
    dims = struct.unpack_from("<8i", header, 12)
    dim, hidden, layers, heads, kv, head_dim, vocab, _ = dims
    keys = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
            "num_key_value_heads", "head_dim", "vocab_size", "max_position_embeddings")
    for key, actual in zip(keys, dims):
        expected = cfg.get(key)
        if key == "head_dim" and expected is None:
            expected = dim // heads  # same default as tools/export.py
        if type(expected) is not int or expected <= 0 or actual != expected:
            raise ValueError(f"--model {model}: {key}={actual} does not match {path} ({expected})")
    return f"qwen3 dim={dim} hidden={hidden} layers={layers} heads={heads}/{kv} head_dim={head_dim} vocab={vocab}"


def abacus_commands(binary, model, options, flags, threads, pp, tg):
    """The scalar CLI has no -t option, even for one thread."""
    cmd = [binary, model, *flags]
    if "-t" in options:
        cmd += ["-t", str(threads)]
    elif threads != 1:
        return None
    return [*cmd, "--info"], [*cmd, "--bench", str(pp), str(tg)]


def run_check(cmd, flags):
    # Never give another child a path that a previous check could have populated.
    with tempfile.TemporaryDirectory(prefix="abacus-check-") as tmp:
        path = Path(tmp) / "check.json"
        status = subprocess.run([*cmd, *flags, "--json", path]).returncode
        if status not in (0, 1) or not path.is_file():
            raise ValueError(f"checker exited {status} without a usable report")
        result = report.parse_json(path.read_text(), path)
        passed = report.check_passed(result, " ".join(flags), path)
        if result.keys() != {"weights", "prompts", "tokenizer_match", "pass"}:
            raise ValueError("unexpected fields in checker report")
        if passed != (status == 0):
            raise ValueError(f"checker exited {status} but reported pass={passed}")
        return result


def validate_info(info, shape, flags):
    if not info.startswith(shape + " "):
        raise ValueError(f"abacus --info: expected {shape}")
    weights = [s.removeprefix("weights=") for s in info.split() if s.startswith("weights=")]
    if len(weights) != 1:
        raise ValueError("abacus --info: expected one weight format")
    report.validate_weights(weights[0], " ".join(flags), "abacus --info")


def abacus_rates(out, threads, pp, tg):
    row = report.parse_json(out, "abacus --bench")
    expected = {"threads": threads, "pp": pp, "tg": tg}
    if not isinstance(row, dict) or any(type(row.get(k)) is not int or row[k] != v for k, v in expected.items()):
        raise ValueError(f"abacus --bench: expected {expected}")
    return (report.rate(row.get("prefill_tok_s"), "abacus prefill"),
            report.rate(row.get("decode_tok_s"), "abacus decode"))


def llama_rates(out, gguf, threads, pp, tg):
    rates = {}
    for n, line in enumerate(out.splitlines(), 1):
        if not line.lstrip().startswith("{"):
            continue
        where = f"llama-bench:{n}"
        row = report.parse_json(line, where)
        if (any(type(row.get(k)) is not int for k in ("n_threads", "n_prompt", "n_gen"))
                or row["n_threads"] != threads):
            raise ValueError(f"{where}: expected prompt and generation counts at {threads} threads")
        model = row.get("model_filename")
        if not isinstance(model, str) or Path(model).name != gguf.name:
            raise ValueError(f"{where}: expected model {gguf.name}")
        if "build_commit" in row:
            commit = row["build_commit"]
            if not isinstance(commit, str) or len(commit) < 7 or not LLAMA_COMMIT.startswith(commit):
                raise ValueError(f"{where}: expected llama.cpp commit {LLAMA_COMMIT}")
        shape = row["n_prompt"], row["n_gen"]
        if shape not in ((pp, 0), (0, tg)) or shape in rates:
            raise ValueError(f"{where}: unexpected or duplicate measurement {shape}")
        rates[shape] = report.rate(row.get("avg_ts"), where)
    if len(rates) != 2:
        raise ValueError("llama-bench: expected one prefill and one decode measurement")
    return rates[pp, 0], rates[0, tg]


def machine(info):
    if MAC:
        cpu = sh(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
    else:
        cpu = next((line.split(":", 1)[1].strip() for line in sh(["lscpu"]).splitlines()
                    if line.startswith("Model name")), platform.processor())
    return {"cpu": cpu, "cores": os.cpu_count(), "kernel": platform.release(),
            "compiler": sh(["cc", "--version"]).splitlines()[0], "llama_cpp": LLAMA_COMMIT, "abacus": info}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", default="1,4,8")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--pp", type=int, default=128)
    ap.add_argument("--tg", type=int, default=128)
    ap.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", ROOT / "models" / "Qwen3-0.6B"), type=Path)
    ap.add_argument("--model", default=ROOT / "model.bin", type=Path)
    ap.add_argument("--ref", default=ROOT / "ref", type=Path)
    ap.add_argument("--gguf-dir", default=CACHE / "gguf", type=Path)
    ap.add_argument("--out", default=ROOT / "results", type=Path, help="new or empty results directory")
    ap.add_argument("--lock", help="flock this file while measuring")
    ap.add_argument("--max-load", type=float, default=3.0, help="wait until the 1-minute load average is below this")
    ap.add_argument("--skip-check", action="store_true")
    ap.add_argument("--check-cpus", default="0-7", help="cores for the correctness checks")
    ap.add_argument("--first", type=int, default=1, help="first ladder step to check and time")
    ap.add_argument("--no-llama", action="store_true")
    args = ap.parse_args()
    threads = [int(t) for t in args.threads.split(",")]
    if min(*threads, args.pp, args.tg, args.reps) < 1 or len(set(threads)) != len(threads):
        ap.error("use distinct positive thread counts and positive token and repetition counts")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        ap.error("--out must be new or empty; refusing to overwrite existing evidence")
    commits = ladder()
    if not 1 <= args.first <= len(commits):
        ap.error(f"--first must be between 1 and {len(commits)}")
    model_dir, model = args.model_dir.expanduser().absolute(), args.model.expanduser().resolve()
    ref = None if args.skip_check else args.ref.expanduser()
    try:
        shape = model_shape(model_dir, model, ref)
    except (OSError, ValueError) as error:
        ap.error(str(error))

    args.out.mkdir(parents=True, exist_ok=True)
    # A job name such as "local" can be reused, even with a different model or --skip-check.
    identity = {"collection": uuid.uuid4().hex, "model": model_dir.name}
    steps = list(enumerate(commits))[args.first - 1:]
    print(f"{len(steps)} engine commits")
    binaries = {sha: build(sha) for _, (sha, _, _) in steps}
    checks = []
    schedule = {t: [] for t in threads}
    for i, (sha, tree, name) in steps:
        usage = subprocess.run([binaries[sha]], capture_output=True, text=True)
        options = usage.stderr.split()
        if usage.returncode != 1 or "--bench" not in options or "--info" not in options:
            ap.error(f"cannot determine benchmark options for {name}")
        for flags in ([[], ["--q4"]] if "--q4" in options else [[]]):
            label = f"{name} {' '.join(flags)}".strip()
            for t, active in schedule.items():
                commands = abacus_commands(binaries[sha], model, options, flags, t, args.pp, args.tg)
                if commands:
                    active.append(("abacus", i, commands, tree, label, flags))
            if args.skip_check:
                continue
            cmd = [*pin(args.check_cpus), sys.executable, ROOT / "tools" / "check.py", binaries[sha], model, ref]
            try:
                result = run_check(cmd, flags)
            except (OSError, ValueError) as error:
                ap.error(f"check {i + 1} {label}: {error}")
            checks.append({**result, **identity, "index": i, "tree": tree, "step": name,
                           "flags": " ".join(flags)})
            print(f"check {i + 1:2d} {'PASS' if result['pass'] else 'FAIL'}  {label}")
    if checks:
        with (args.out / "check.json").open("x") as dest:
            json.dump(checks, dest, indent=1)
        if not all(c["pass"] for c in checks):
            ap.error("abacus correctness check failed; see check.json")
    if not args.no_llama:
        bench, ggufs = setup_llama(model_dir, args.gguf_dir.expanduser())
        for active in schedule.values():
            active.extend(("llama.cpp", None, gguf, None, f"llama.cpp {fmt}", []) for fmt, gguf in ggufs.items())

    lock = None
    if args.lock:
        lock = open(args.lock, "a")
        print(f"waiting for {args.lock}")
        fcntl.flock(lock, fcntl.LOCK_EX)
    while os.getloadavg()[0] > args.max_load:  # a busy machine slows spinning thread pools a lot
        print(f"load average {os.getloadavg()[0]:.1f} > {args.max_load}, waiting")
        time.sleep(60)
    last = binaries[steps[-1][1][0]]
    info = sh([last, model, "--info"]).strip()
    validate_info(info, shape, [])
    (args.out / "machine.json").write_text(json.dumps({**machine(info), **identity}, indent=1))
    raw = open(args.out / "raw.jsonl", "x")
    print(f"load average {os.getloadavg()[0]:.1f}; {sum(map(len, schedule.values())) * args.reps} runs")
    for rep in range(args.reps):
        for t, active in schedule.items():
            prefix = pin(f"0-{t - 1}")
            for kind, index, target, tree, label, flags in random.sample(active, len(active)):
                load_s = None
                if kind == "abacus":
                    info_cmd, bench_cmd = target
                    start = time.perf_counter()  # loading the model, quantization included
                    info = sh([*prefix, *info_cmd])
                    load_s = time.perf_counter() - start
                    validate_info(info, shape, flags)
                    out = sh([*prefix, *bench_cmd])
                    pp_ts, tg_ts = abacus_rates(out, t, args.pp, args.tg)
                else:
                    out = sh([*prefix, bench, "-m", target, "-t", str(t), "-p", str(args.pp),
                              "-n", str(args.tg), "-r", "1", "-o", "jsonl"])
                    pp_ts, tg_ts = llama_rates(out, target, t, args.pp, args.tg)
                row = {**identity, "runner": kind, "index": index, "tree": tree, "label": label, "flags": " ".join(flags),
                       "threads": t, "rep": rep, "pp": args.pp, "tg": args.tg, "prefill_tok_s": pp_ts,
                       "decode_tok_s": tg_ts, "load_s": load_s, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "load": round(os.getloadavg()[0], 2), "run": os.environ.get("GITHUB_RUN_ID", "local")}
                raw.write(json.dumps(row) + "\n")
                raw.flush()
                print(f"rep {rep} t={t:2d} {label[:44]:44s} prefill {pp_ts:8.1f}  decode {tg_ts:7.1f}")
    raw.close()
    if lock:
        lock.close()
    subprocess.run([sys.executable, ROOT / "bench" / "report.py", args.out, args.threads], check=True)


if __name__ == "__main__":
    main()
