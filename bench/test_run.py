"""Exercise the subprocess boundary with JSON and exit codes, never an engine."""
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from bench import run
from tools.check import PROMPT_IDS, PROMPT_LENGTHS


class Checks(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        metrics = {"argmax_agreement": 1.0, "mean_kl": 0.001, "max_abs_error": 1.2}
        prompts = [{"prompt_id": pid, "prompt_tokens": n, "greedy_tokens": 32, "greedy_match": 14,
                    "decode": metrics.copy(), "prefill": metrics.copy()}
                   for pid, n in zip(PROMPT_IDS, PROMPT_LENGTHS, strict=True)]
        self.passed = {"weights": "q8_0", "prompts": prompts, "tokenizer_match": True, "pass": True}

    def child(self, status, contents, flags=()):
        # Record the actual destination so an error cannot leave a reusable report behind.
        script = """
import sys
from pathlib import Path
path = Path(sys.argv[-1])
Path(sys.argv[1]).write_text(str(path))
if sys.argv[2]:
    path.write_text(sys.argv[2])
sys.exit(int(sys.argv[3]))
"""
        dest = self.out / "destination"
        cmd = [sys.executable, "-B", "-c", script, dest, contents, str(status)]
        try:
            return run.run_check(cmd, flags)
        finally:
            self.assertFalse(Path(dest.read_text()).exists())

    def test_success_cannot_be_inherited_when_next_child_writes_nothing(self):
        self.assertEqual(self.child(0, json.dumps(self.passed)), self.passed)
        for status in (1, 0, 2):
            with self.subTest(status=status), self.assertRaisesRegex(ValueError, f"exited {status}"):
                self.child(status, "")

    def test_real_failure_is_distinct_from_a_broken_check(self):
        failed = {**self.passed, "weights": "q4_0", "tokenizer_match": False, "pass": False}
        self.assertEqual(self.child(1, json.dumps(failed), ["--q4"]), failed)
        for status, change in [(0, {"pass": False}), (1, {}), (2, {"pass": False}), (0, {"pass": 1}),
                               (0, {"tree": "another step"}), (0, {"weights": "q4_0"}), (0, {"prompts": []})]:
            with self.subTest(status=status, change=change), self.assertRaises(ValueError):
                self.child(status, json.dumps({**self.passed, **change}))
        with self.assertRaisesRegex(ValueError, "weights"):
            self.child(0, json.dumps(self.passed), ["--q4"])
        with self.assertRaisesRegex(ValueError, "duplicate key 'pass'"):
            self.child(0, json.dumps(self.passed)[:-1] + ', "pass": false}')
        with self.assertRaisesRegex(ValueError, "check.json"):
            self.child(1, '{"pass":')

    def test_successful_child_cannot_override_bad_diagnostics(self):
        with self.assertRaisesRegex(ValueError, "contradicts"):
            self.child(0, json.dumps({**self.passed, "tokenizer_match": False}))
        self.passed["prompts"][0]["decode"]["mean_kl"] = 0.09
        with self.assertRaisesRegex(ValueError, "contradicts"):
            self.child(0, json.dumps(self.passed))

    def test_reference_cannot_drop_a_prompt_or_supply_an_unrelated_continuation(self):
        import numpy as np
        from tools.check import _check_reference
        from tools.reference import PROMPTS, TOKENIZER_CASES

        prompts = [{"text": text, "ids": [i] * PROMPT_LENGTHS[i], "greedy": [0] * 32}
                   for i, (_, text) in enumerate(PROMPTS)]
        cases = [{"text": text, "ids": [i]} for i, text in enumerate(TOKENIZER_CASES)]
        ref = {"prompts": prompts, "tokenizer": cases + prompts}
        logits = np.zeros((4, 32, 3), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "4 prompts"):
            _check_reference({**ref, "prompts": prompts[:3]}, logits[:3])
        with self.assertRaisesRegex(ValueError, "32 positions"):
            _check_reference(ref, logits[:, :31])
        with self.assertRaisesRegex(ValueError, "15 tokenizer cases"):
            _check_reference({**ref, "tokenizer": []}, logits)
        with self.assertRaisesRegex(ValueError, "unexpected reference input"):
            _check_reference({**ref, "prompts": [*prompts[:3], prompts[0]]}, logits)
        with self.assertRaisesRegex(ValueError, "unexpected tokenizer cases"):
            _check_reference({**ref, "tokenizer": [cases[1], *cases[1:], *prompts]}, logits)
        logits[-1, -1, 2] = 1
        with self.assertRaisesRegex(ValueError, "prompt 4: .*disagree"):
            _check_reference(ref, logits)

    def test_model_directory_reference_and_export_must_agree_even_before_building(self):
        directory = self.out / "Qwen3-4B"
        directory.mkdir()
        config = {"model_type": "qwen3", "hidden_size": 2560, "intermediate_size": 9728,
                  "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8,
                  "head_dim": 128, "vocab_size": 151936, "max_position_embeddings": 40960}
        (directory / "config.json").write_text(json.dumps(config))
        ref = self.out / "ref.json"
        ref.write_text(json.dumps({"model": "Qwen3-0.6B"}))
        model = self.out / "model.bin"
        header = struct.Struct("<8s9i20x")
        model.write_bytes(header.pack(b"abacus", 1, 1024, 3072, 28, 16, 8, 128, 151936, 40960))
        with self.assertRaisesRegex(ValueError, "--ref.*Qwen3-4B"):
            run.model_shape(directory, model, self.out)
        ref.write_text(json.dumps({"model": directory.name}))
        for ref_dir in (self.out, None):  # --skip-check still needs the right export
            with self.assertRaisesRegex(ValueError, "hidden_size=1024"):
                run.model_shape(directory, model, ref_dir)
        model.write_bytes(header.pack(b"abacus", 1, 2560, 9728, 36, 32, 8, 128, 151936, 40960))
        shape = run.model_shape(directory, model, self.out)
        info = "qwen3 dim=2560 hidden=9728 layers=36 heads=32/8 head_dim=128 vocab=151936 weights=q8_0"
        run.validate_info(info, shape, [])
        with self.assertRaisesRegex(ValueError, "--info"):
            run.validate_info(info.replace("32/8", "32/4"), shape, [])
        with self.assertRaisesRegex(ValueError, "weights"):
            run.validate_info(info, shape, ["--q4"])

    def test_old_output_is_preserved_even_with_skip_check(self):
        old = self.out / "check.json"
        old.write_text(json.dumps([self.passed]))
        for flags in ([], ["--skip-check"]):
            # No build tools on PATH, even if the preflight guard regresses.
            result = subprocess.run([sys.executable, "-B", run.__file__, "--out", self.out, *flags],
                                    env={"PATH": str(self.out)}, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("--out must be new or empty", result.stderr)
            self.assertEqual(json.loads(old.read_text()), [self.passed])
            self.assertEqual(list(self.out.iterdir()), [old])


class Measurements(unittest.TestCase):
    def test_scalar_cli_never_gets_a_thread_option_or_a_multithread_slot(self):
        # The options advertised by src/main.c at 4b4c4f19, before -t existed.
        scalar = "-p -n --temp --seed --raw --bench --tokenize --ids --dump-logits --from --chunk --info".split()
        def commands(options, threads, flags=()):
            return run.abacus_commands("abacus", "model.bin", options, flags, threads, 128, 128)

        self.assertEqual(commands(scalar, 1), (["abacus", "model.bin", "--info"],
                                               ["abacus", "model.bin", "--bench", "128", "128"]))
        self.assertIsNone(commands(scalar, 8))
        for t in (1, 8):
            prefix = ["abacus", "model.bin", "--q4", "-t", str(t)]
            self.assertEqual(commands([*scalar, "-t", "--q4"], t, ["--q4"]),
                             ([*prefix, "--info"], [*prefix, "--bench", "128", "128"]))

    def test_abacus_cannot_relabel_a_single_thread_or_other_workload(self):
        row = {"threads": 4, "pp": 32, "tg": 8, "prefill_tok_s": 10, "decode_tok_s": 2}
        def rates(text):
            return run.abacus_rates(text, 4, 32, 8)

        self.assertEqual(rates(json.dumps(row)), (10, 2))
        for change in ({"threads": 1}, {"pp": 8}, {"tg": 32}, {"decode_tok_s": 0}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                rates(json.dumps({**row, **change}))
        with self.assertRaisesRegex(ValueError, "duplicate key 'threads'"):
            rates('{"threads": 1, ' + json.dumps(row)[1:])

    def test_llama_requires_exactly_the_requested_prefill_and_decode(self):
        model = Path("test-Q8_0.gguf")
        pp = {"model_filename": model.name, "n_threads": 4, "n_prompt": 32, "n_gen": 0, "avg_ts": 9,
              "build_commit": run.LLAMA_COMMIT[:8]}
        tg = {**pp, "n_prompt": 0, "n_gen": 8, "avg_ts": 3}

        def rates(*rows):
            return run.llama_rates("\n".join(map(json.dumps, rows)), model, 4, 32, 8)

        self.assertEqual(rates(tg, pp), (9, 3))
        for rows in [(pp,), (pp, tg, pp), (pp, {**tg, "n_gen": 32}), ({**pp, "n_prompt": 8}, tg),
                     (pp, {**tg, "model_filename": "test-Q4_0.gguf"}), (pp, {**tg, "n_threads": 2}),
                     (pp, {**tg, "build_commit": "deadbeef"}), (pp, {**tg, "avg_ts": float("nan")})]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                rates(*rows)
