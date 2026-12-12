"""Pairing tests use small synthetic repetitions, never benchmark an engine."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from xml.etree import ElementTree

from bench import report
from tools.check import PROMPT_IDS, PROMPT_LENGTHS


def sample(job, rep, rate, *, llama=False, q4=False, threads=1):
    return {"runner": "llama.cpp" if llama else "abacus", "index": None if llama else 0,
            "tree": None if llama else "a", "flags": "--q4" if q4 and not llama else "",
            "label": ("llama.cpp Q4_0" if q4 else "llama.cpp Q8_0") if llama else "kernel",
            "run": job, "rep": rep, "threads": threads, "pp": 128, "tg": 128,
            "decode_tok_s": rate, "prefill_tok_s": 1 if llama else 2}


def prompt(index, agreement=1.0, kl=0.001, error=0.002):
    metrics = {"argmax_agreement": agreement, "mean_kl": kl, "max_abs_error": error}
    return {"prompt_id": PROMPT_IDS[index], "prompt_tokens": PROMPT_LENGTHS[index],
            "greedy_tokens": 32, "greedy_match": 32,
            "decode": metrics, "prefill": metrics.copy()}


def check():
    return {"index": 0, "tree": "a", "step": "kernel", "weights": "q8_0", "pass": True,
            "tokenizer_match": True, "prompts": [prompt(i) for i in range(4)]}


class Pairing(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.path = self.out / "raw.jsonl"

    def save(self, rows):
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def audit(self, rows):
        self.save(rows)
        before = {path: path.read_bytes() for path in self.out.iterdir()}
        with redirect_stdout(io.StringIO()) as output:
            report.main(["--pairs", str(self.out)])
        self.assertEqual({path: path.read_bytes() for path in self.out.iterdir()}, before)
        return json.loads(output.getvalue())["comparisons"]

    def render(self, cores):
        import matplotlib

        (self.out / "machine.json").write_text(json.dumps({"cpu": "test", "cores": cores}))
        # Read visible SVG text, not the renderer's comments on outlined glyphs.
        with matplotlib.rc_context({"svg.fonttype": "none"}), redirect_stdout(io.StringIO()):
            report.main([str(self.out)])
        return (self.out / "table.md").read_text(), ElementTree.parse(self.out / "ladder.svg").getroot()

    def test_duplicate_rate_is_rejected_at_the_offending_line(self):
        self.save([sample("a", 0, 2, llama=True)])
        row = json.dumps(sample("a", 0, 4))
        with self.path.open("a") as f:
            f.write(row[:-1] + ', "decode_tok_s": 0.01}\n')
        with self.assertRaisesRegex(ValueError, r"raw\.jsonl:2: duplicate key 'decode_tok_s'"):
            report._read_runs(self.path, None)

    def test_checks_cannot_cross_collections_trees_or_flags(self):
        rows = [sample("a", 0, 4), sample("a", 0, 2, llama=True)]
        passed = check()
        path = self.out / "check.json"
        self.assertEqual(self.audit(rows)[0]["abacus_check"], "unchecked")
        path.write_text(json.dumps([passed]))
        self.assertEqual(self.audit(rows)[0]["abacus_check"], "verified")
        rows = [{**r, "collection": "new", "model": "Qwen3-0.6B"} for r in rows]
        passed["model"] = "Qwen3-0.6B"
        for change in ({}, {"collection": "old"}, {"collection": "new", "tree": "other"},
                       {"collection": "new", "flags": "--q4", "weights": "q4_0"}):
            with self.subTest(change=change):
                path.write_text(json.dumps([{**passed, **change}]))
                self.assertEqual(self.audit(rows)[0]["abacus_check"], "unchecked")
        path.write_text(json.dumps([{**passed, "collection": "new"}]))
        self.assertEqual(self.audit(rows)[0]["abacus_check"], "verified")
        rows[1]["collection"] = "old"
        with self.assertRaisesRegex(ValueError, "mixed collections"):
            self.save(rows)
            report._read_runs(self.path, None)

    def test_model_cannot_change_across_engines_jobs_or_check(self):
        left = {**sample("a", 0, 4), "collection": "new", "model": "Qwen3-0.6B"}
        right = {**sample("a", 0, 2, llama=True), "collection": "new", "model": "Qwen3-4B"}
        for other in (right, {**right, "run": "b", "collection": "second"}, sample("a", 0, 2, llama=True)):
            self.save([left, other])
            with self.assertRaisesRegex(ValueError, "mixed models"):
                report._read_runs(self.path, None)
        right["model"] = left["model"]
        self.save([left, right])
        (self.out / "check.json").write_text(json.dumps([{**check(), "collection": "new", "model": "Qwen3-4B"}]))
        with self.assertRaisesRegex(ValueError, "check.json model"):
            report._read_runs(self.path, None)

    def test_complete_coverage_is_required_before_verification(self):
        item = check()
        # All other prompts pass; omitting the failed one must not buy a pass.
        item["prompts"][2]["decode"]["mean_kl"] = 0.1
        with self.assertRaisesRegex(ValueError, "contradicts"):
            report.check_passed(item, "", "check")
        item["prompts"].pop(2)
        with self.assertRaisesRegex(ValueError, "4 prompt results"):
            report.check_passed(item, "", "check")
        item = check()
        item["prompts"][1]["greedy_tokens"] = item["prompts"][1]["greedy_match"] = 15
        with self.assertRaisesRegex(ValueError, "greedy token counts"):
            report.check_passed(item, "", "check")

    def test_a_passing_prompt_cannot_replace_another(self):
        item = check()
        item["prompts"][2] = prompt(0)
        with self.assertRaisesRegex(ValueError, "prompt 3: unexpected prompt_tokens"):
            report.check_passed(item, "", "check")
        item["prompts"][2]["prompt_tokens"] = PROMPT_LENGTHS[2]
        with self.assertRaisesRegex(ValueError, "prompt 3: unexpected prompt identity"):
            report.check_passed(item, "", "check")

    def test_only_historical_records_may_omit_coverage_fields(self):
        path = self.out / "check.json"
        item = check()
        del item["tokenizer_match"]
        for ids in ({"model": "Qwen"}, {"collection": "now", "model": "Qwen"}):
            path.write_text(json.dumps([{**item, **ids}]))
            with self.assertRaisesRegex(ValueError, "tokenizer verdict"):
                report._read_checks(path)
        for row in item["prompts"]:
            del row["greedy_tokens"]
        path.write_text(json.dumps([{**item, "collection": "now", "model": "Qwen", "tokenizer_match": True}]))
        with self.assertRaisesRegex(ValueError, "greedy token counts"):
            report._read_checks(path)
        for row in item["prompts"]:
            del row["prompt_id"]
        path.write_text(json.dumps([item]))
        self.assertEqual(report._read_checks(path)[None, 0, "a", ""], ("kernel", None, True))

    def test_quantized_limits_are_inclusive_means_for_each_path(self):
        for weights, flags, low, high in (("q8_0", "", 0.8, 0.04), ("q4_0", "--q4", 0.6, 0.50)):
            for mode in ("decode", "prefill"):
                for key, delta in (("argmax_agreement", -0.001), ("mean_kl", 0.001)):
                    with self.subTest(weights=weights, mode=mode, metric=key):
                        item = {**check(), "weights": weights,
                                "prompts": [prompt(0, 1, 0), prompt(1, low, high),
                                            prompt(2, 1, 0), prompt(3, low, high)]}
                        self.assertTrue(report.check_passed(item, flags, "check"))
                        item["prompts"][1][mode][key] += delta
                        with self.assertRaisesRegex(ValueError, "contradicts"):
                            report.check_passed(item, flags, "check")

    def test_float_checks_require_every_greedy_token_and_each_error_bound(self):
        for weights in ("f32", "bf16"):
            item = {**check(), "weights": weights}
            self.assertTrue(report.check_passed(item, "", "check"))
            for change in ({"greedy_match": 31}, {"greedy_tokens": 33}, prompt(1, error=0.00201)):
                reason = "greedy token counts" if change.get("greedy_tokens", 32) != 32 else "contradicts"
                with self.subTest(weights=weights, change=change), self.assertRaisesRegex(ValueError, reason):
                    item["prompts"][1] = {**prompt(1), **change}
                    report.check_passed(item, "", "check")

    def test_malformed_diagnostics_cannot_verify_a_run(self):
        for bad in ("missing", {}, None, {"mean_kl": float("nan")}, {"argmax_agreement": True},
                    {"max_abs_error": float("inf")}, {"mean_kl": -1}, {"argmax_agreement": 1.01}):
            item = check()
            row = item["prompts"][0]
            row["prefill"] = {**row["prefill"], **bad} if bad and isinstance(bad, dict) else bad
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "prefill"):
                report.check_passed(item, "", "check")

    def test_failed_or_ambiguous_check_never_publishes_a_ratio_or_chart(self):
        self.save([sample("a", 0, 4), sample("a", 0, 2, llama=True)])
        failed = {**check(), "pass": False, "tokenizer_match": False}
        path = self.out / "check.json"
        inflated = check()
        inflated["prompts"][0]["decode"]["mean_kl"] = 0.22636  # mean 0.05734, limit 0.02
        for contents, reason in [(json.dumps([failed]), "check failed"),
                                 (json.dumps([inflated]), "contradicts"),
                                 (json.dumps([failed, check()]), "duplicate check"),
                                 (json.dumps([failed]).replace("false", 'false, "pass": true'), "duplicate key"),
                                 (json.dumps([{**failed, "pass": "false"}]), "boolean")]:
            path.write_text(contents)
            for args in (["--pairs"], []):
                with self.subTest(reason=reason, args=args), redirect_stderr(io.StringIO()) as stderr, \
                        redirect_stdout(io.StringIO()) as stdout, self.assertRaises(SystemExit) as exit:
                    report.main([*args, str(self.out)])
                self.assertNotEqual(exit.exception.code, 0)
                self.assertIn(reason, stderr.getvalue())
                self.assertEqual(stdout.getvalue(), "")
                self.assertEqual(set(self.out.iterdir()), {self.path, path})

    def test_q4_does_not_inherit_default_check_in_chart_or_table(self):
        self.save([sample("a", 0, 4), {**sample("a", 0, 6, q4=True), "label": "kernel --q4"}])
        (self.out / "check.json").write_text(json.dumps([check()]))
        table, chart = self.render(1)
        self.assertIn("| kernel | 4.00", table)
        self.assertIn("| kernel --q4 [unchecked] | 6.00", table)
        self.assertIn("abacus --q4 [unchecked]", chart.itertext())

    def test_median_of_ratios_not_ratio_of_medians(self):
        rows = [sample("a", 0, 10), sample("a", 1, 2), sample("b", 0, 24),
                sample("b", 0, 8, llama=True), sample("a", 1, 4, llama=True),
                sample("a", 0, 1, llama=True), sample("c", 0, 50), sample("d", 0, 1, llama=True)]
        result, = self.audit(rows)
        self.assertEqual((result["pairs"], result["jobs"]), (3, 2))
        self.assertEqual((result["abacus_only"], result["llama_only"]), (1, 1))
        self.assertEqual((result["decode_ratio"], result["prefill_ratio"]), (3, 2))

    def test_never_match_other_formats_threads_or_repetitions(self):
        result = self.audit([sample("a", 0, 3), sample("a", 0, 6, q4=True),
                             sample("a", 0, 2, llama=True, q4=True),
                             sample("a", 0, 7, llama=True, threads=2), sample("a", 1, 4, llama=True)])
        ratios = {(r["reference"], r["threads"]): r["decode_ratio"] for r in result}
        self.assertEqual(ratios["llama.cpp Q4_0", 1], 3)
        self.assertIsNone(ratios["llama.cpp Q8_0", 1])
        self.assertIsNone(ratios["llama.cpp Q8_0", 2])

    def test_bad_measurements_cannot_silently_change_a_pair(self):
        row = sample("a", 0, 10)
        for field in ({"rep": 0}, {"tg": 32}, {"tree": "b"}, {"decode_tok_s": 0},
                      {"prefill_tok_s": float("nan")}, {"decode_tok_s": True}):
            with self.subTest(field=field):
                self.save([row, {**row, "rep": 1, **field}])
                with self.assertRaisesRegex(ValueError, "raw.jsonl:2:"):
                    report._read_runs(self.path, None)

    def test_ambiguous_format_or_invalid_pair_keys_are_not_scored(self):
        left, right = sample("a", 0, 3), sample("a", 0, 2, llama=True)
        for bad in ({**left, "label": "kernel --q4"}, {**right, "flags": "--q4"},
                    {**right, "label": "llama.cpp Q8"}, {**left, "tree": None},
                    {**right, "run": ""}, {**left, "tg": 0}, {**right, "pp": True}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "raw.jsonl:1:"):
                self.save([bad])
                report._read_runs(self.path, None)

    def test_thread_filter_does_not_silently_drop_an_absent_count(self):
        self.save([sample("a", 0, 3)])
        with self.assertRaisesRegex(ValueError, "thread counts.*8"):
            report._read_runs(self.path, {1, 8})

    def test_wide_job_interval_overlapping_both_extremes_is_not_apart(self):
        self.save([sample("a", 0, 2), sample("b", 0, 1), sample("b", 1, 5), sample("c", 0, 4)])
        table, _ = self.render(1)
        self.assertIn("2.00 [2.00, 2.00] apart | 3.00 [1.00, 5.00] | 4.00 [4.00, 4.00] apart", table)

    def test_table_keeps_missing_jobs_and_counts_only_matched_repetitions(self):
        self.save([sample("a", 0, 3), sample("b", 0, 2, llama=True),
                   sample("b", 0, 4, threads=2), sample("b", 0, 1, llama=True, threads=2)])
        table, chart = self.render(2)
        self.assertIn("| 1 | — | — |", table)
        self.assertIn("| 2 | 4.00x [4.00, 4.00] (n=1)", table)
        self.assertIn("| kernel [unchecked] vs llama.cpp Q8_0 | 2 | — | 4.00x", table)
        self.assertIn("kernel [unchecked]", chart.itertext())
