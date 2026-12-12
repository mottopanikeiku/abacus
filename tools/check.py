"""Check abacus against the transformers reference written by tools/reference.py.

usage: uv run tools/check.py ABACUS MODEL REF_DIR [--q4] [--json OUT]

The pass rule is the same for every commit:
  tokenizer       ids identical to transformers on every case
  float weights   free-running greedy tokens identical on every prompt, and
                  teacher-forced logits within MAX_ABS_ERROR of the reference
  quantized       teacher-forced argmax agrees with the reference on at least a
                  share of positions, and mean KL stays under a limit; both are
                  in QUANTIZED, by weight format (--q4 runs abacus with --q4)
Teacher forcing runs twice: one token at a time (the decode path) and the
whole sequence in one call (the prefill path).
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean

if __package__:
    from .reference import PROMPTS, STEPS, TOKENIZER_CASES
else:
    from reference import PROMPTS, STEPS, TOKENIZER_CASES

# The historical diagnostics stored only the four distinct token counts.
# New rows also carry the identity of the source prompt, before chat wrapping.
PROMPT_LENGTHS = (25, 27, 23, 219)
PROMPT_IDS = tuple(hashlib.sha256(text.encode()).hexdigest() for _, text in PROMPTS)
MAX_ABS_ERROR = 0.002
QUANTIZED = {"q8_0": (0.90, 0.02), "q4_0": (0.80, 0.25)}  # minimum argmax agreement, maximum mean KL


def numerical_passed(weights, prompts, where, *, legacy=False):
    """Shared with the standard-library replay. Check both paths, not their pooled mean."""
    if not isinstance(prompts, list) or len(prompts) != len(PROMPTS):
        raise ValueError(f"{where}: expected {len(PROMPTS)} prompt results")
    exact = weights in ("f32", "bf16")
    ok = True
    for i, row in enumerate(prompts):
        at = f"{where}: prompt {i + 1}"
        if (not isinstance(row, dict) or type(row.get("prompt_tokens")) is not int
                or row["prompt_tokens"] != PROMPT_LENGTHS[i]):
            raise ValueError(f"{at}: unexpected prompt_tokens")
        if row.get("prompt_id", PROMPT_IDS[i] if legacy else None) != PROMPT_IDS[i]:
            raise ValueError(f"{at}: unexpected prompt identity")
        # Saved checks predate greedy_tokens; tools/reference.py generated 32 tokens per prompt.
        count = row.get("greedy_tokens", STEPS if legacy else None)
        matched = row.get("greedy_match")
        if type(count) is not int or count != STEPS or type(matched) is not int or not 0 <= matched <= count:
            raise ValueError(f"{at}: invalid greedy token counts")
        if exact and matched != count:
            ok = False
        for mode in ("decode", "prefill"):
            metrics = row.get(mode)
            if not isinstance(metrics, dict):
                raise ValueError(f"{at}: missing {mode} metrics")
            for key in ("max_abs_error", "argmax_agreement", "mean_kl"):
                value = metrics.get(key)
                upper = 1 if key == "argmax_agreement" else sys.float_info.max
                if type(value) not in (int, float) or not 0 <= value <= upper:
                    raise ValueError(f"{at}: invalid {mode} {key}")
            if exact and metrics["max_abs_error"] > MAX_ABS_ERROR:
                ok = False
    if exact:
        return ok
    agreement, kl = QUANTIZED[weights]
    return all(mean(r[mode]["argmax_agreement"] for r in prompts) >= agreement
               and mean(r[mode]["mean_kl"] for r in prompts) <= kl for mode in ("decode", "prefill"))


def _check_reference(ref, logits):
    count = len(PROMPTS)
    cases = len(TOKENIZER_CASES) + count
    if (len(ref["prompts"]) != count or len(ref["tokenizer"]) != cases
            or logits.ndim != 3 or logits.shape[:2] != (count, STEPS) or not logits.shape[2]):
        raise ValueError(f"expected {count} prompts × {STEPS} positions and {cases} tokenizer cases")
    if [case["text"] for case in ref["tokenizer"][:-count]] != TOKENIZER_CASES:
        raise ValueError("unexpected tokenizer cases")
    for i, (prompt, scores) in enumerate(zip(ref["prompts"], logits, strict=True)):
        kind, text = PROMPTS[i]
        case = ref["tokenizer"][i - count]
        if (len(prompt["ids"]) != PROMPT_LENGTHS[i] or case["ids"] != prompt["ids"]
                or case["text"] != prompt["text"]
                or (text not in prompt["text"] if kind == "chat" else text != prompt["text"])):
            raise ValueError(f"prompt {i + 1}: unexpected reference input")
        if prompt["greedy"] != scores.argmax(axis=-1).tolist():
            raise ValueError(f"prompt {i + 1}: greedy tokens disagree with reference logits")


def run(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def log_softmax(x):
    import numpy as np

    x = x.astype(np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def main():
    args = sys.argv[1:]
    json_out = None
    if "--json" in args:
        i = args.index("--json")
        json_out = args[i + 1]
        del args[i:i + 2]
    flags = ["--q4"] if "--q4" in args else []
    args = [a for a in args if a != "--q4"]
    if len(args) != 3:
        sys.exit(__doc__)
    import numpy as np

    abacus, model, ref_dir = args
    abacus = [abacus, model, *flags]
    ref = json.loads((Path(ref_dir) / "ref.json").read_text())
    ref_logits = np.load(Path(ref_dir) / "logits.npy", mmap_mode="r")
    _check_reference(ref, ref_logits)
    weights = run([*abacus, "--info"]).split("weights=")[1].split()[0]

    bad = [c["text"] for c in ref["tokenizer"] if run([*abacus, "--tokenize", c["text"]]).split() !=
           [str(i) for i in c["ids"]]]
    print(f"tokenizer: {len(ref['tokenizer']) - len(bad)}/{len(ref['tokenizer'])} cases match")
    for text in bad:
        print(f"  mismatch: {text[:60]!r}")

    report = {"weights": weights, "tokenizer_match": not bad, "prompts": []}
    for p, logits in zip(ref["prompts"], ref_logits, strict=True):
        ids, greedy = p["ids"], p["greedy"]
        out = [int(t) for t in run([*abacus, "--ids", " ".join(map(str, ids)), "-n", str(len(greedy))]).split()]
        if len(out) != len(greedy):
            sys.exit(f"expected {len(greedy)} greedy tokens, got {len(out)}")
        same = next((i for i, (a, b) in enumerate(zip(out, greedy)) if a != b), len(greedy))
        row = {"prompt_id": PROMPT_IDS[len(report["prompts"])], "prompt_tokens": len(ids),
               "greedy_tokens": len(greedy), "greedy_match": same}
        ref_lp = log_softmax(np.asarray(logits))
        for name, chunk in (("decode", 1), ("prefill", 0)):
            with tempfile.NamedTemporaryFile(suffix=".f32") as f:
                seq = " ".join(map(str, ids + greedy[:-1]))
                run([*abacus, "--ids", seq, "--dump-logits", f.name, "--from", str(len(ids)),
                     "--chunk", str(chunk)])
                got = np.fromfile(f.name, dtype=np.float32).reshape(logits.shape)
            lp = log_softmax(got)
            row[name] = {
                "max_abs_error": float(np.abs(got - logits).max()),
                "argmax_agreement": float((got.argmax(-1) == greedy).mean()),
                "mean_kl": float((np.exp(ref_lp) * (ref_lp - lp)).sum(-1).mean()),
            }
        report["prompts"].append(row)
        d, f = row["decode"], row["prefill"]
        print(f"prompt {len(report['prompts'])} ({len(ids)} tokens): greedy {same}/{len(greedy)} match | "
              f"decode err {d['max_abs_error']:.2g} agree {d['argmax_agreement']:.0%} kl {d['mean_kl']:.2g} | "
              f"prefill err {f['max_abs_error']:.2g} agree {f['argmax_agreement']:.0%} kl {f['mean_kl']:.2g}")

    ok = numerical_passed(weights, report["prompts"], "check") and report["tokenizer_match"]
    report["pass"] = ok
    print(f"{'PASS' if ok else 'FAIL'} ({weights} weights)")
    if json_out:
        Path(json_out).write_text(json.dumps(report, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
