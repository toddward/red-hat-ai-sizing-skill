"""Unit and CLI smoke tests for scripts/size.py (stdlib unittest only)."""
import contextlib
import io
import json
import unittest

from scripts import size


class FormulaTests(unittest.TestCase):
    def test_gqa_kv_bytes_per_token_llama31_8b(self):
        model = size.ModelSpec(
            name="llama31-8b", params_total_b=8, params_active_b=8,
            layers=32, attention_heads=32, kv_heads=8, head_dim=128,
            full_layers=32,
        )
        self.assertEqual(size.kv_bytes_per_token(model, "fp16"), 2 * 32 * 8 * 128 * 2)

    def test_mla_kv_bytes_per_token_deepseek_v3(self):
        model = size.ModelSpec(
            name="deepseek-v3", params_total_b=671, params_active_b=37,
            layers=61, full_layers=61, mla_rank=512, mla_rope=64,
        )
        self.assertEqual(size.kv_bytes_per_token(model, "fp16"), (512 + 64) * 61 * 2)

    def test_sliding_hybrid_gpt_oss_120b(self):
        model = size.ModelSpec(
            name="gpt-oss-120b", params_total_b=116.829, params_active_b=5.1,
            layers=36, attention_heads=64, kv_heads=8, head_dim=64,
            full_layers=18, sliding_layers=18, sliding_window=128, is_moe=True,
        )
        context = 8192
        expected = 2 * 8 * 64 * 2 * (18 * context + 18 * 128)
        self.assertEqual(size.kv_cache_bytes_for_context(model, context, "fp16"), expected)

    def test_tp_auto_selection(self):
        parser = size.build_parser()
        args = parser.parse_args([
            "inference", "--params-b", "70", "--active-params-b", "70",
            "--layers", "80", "--attention-heads", "64", "--kv-heads", "8",
            "--head-dim", "128", "--hidden-size", "8192",
            "--intermediate-size", "28672", "--gpu", "H100-80GB",
            "--input-tokens", "8000", "--output-tokens", "500",
            "--context", "16384", "--concurrent", "1", "--replicas-min", "1",
            "--headroom", "0",
        ])
        model = size.resolve_model(args)
        gpu = size.get_gpu("H100-80GB", size.FALLBACK_GPUS)
        result = size.calculate_inference(args, model, gpu, "test fallback")
        self.assertEqual(result["tp"], 4)

    def test_users_per_replica(self):
        self.assertEqual(size.users_per_replica(10 * size.GB, 2 * size.GB), 5)
        self.assertEqual(size.users_per_replica(1 * size.GB, 2 * size.GB), 0)

    def test_finetune_full_bytes_per_param(self):
        # BF16 weights + BF16 grads + FP32 master + Adam moments = 16 B/param.
        self.assertAlmostEqual(size.finetune_bytes_per_param("full", "adamw"), 16.0)


class CLISmokeTests(unittest.TestCase):
    COMMANDS = {
        "inference": [
            "inference", "--params-b", "8", "--layers", "32",
            "--attention-heads", "32", "--kv-heads", "8", "--head-dim", "128",
            "--hidden-size", "4096", "--intermediate-size", "14336",
            "--gpu", "H100-80GB", "--input-tokens", "1000",
            "--output-tokens", "250", "--context", "4096", "--concurrent", "4",
            "--replicas-min", "1", "--explain",
        ],
        "fit": [
            "fit", "--params-b", "8", "--layers", "32",
            "--attention-heads", "32", "--kv-heads", "8", "--head-dim", "128",
            "--hidden-size", "4096", "--intermediate-size", "14336",
            "--gpu", "H100-80GB", "--gpus", "2", "--input-tokens", "1000",
            "--output-tokens", "250", "--context", "4096", "--explain",
        ],
        "finetune": [
            "finetune", "--params-b", "8", "--layers", "32",
            "--attention-heads", "32", "--kv-heads", "8", "--head-dim", "128",
            "--hidden-size", "4096", "--intermediate-size", "14336",
            "--gpu", "H100-80GB", "--method", "qlora", "--seq-len", "4096",
            "--batch-per-gpu", "1", "--grad-checkpointing", "--tokens", "1000000",
            "--epochs", "1", "--explain",
        ],
        "embed": [
            "embed", "--params-b", "0.311", "--gpu", "H100-80GB",
            "--chunks", "10000", "--avg-tokens", "512", "--deadline-hours", "1",
            "--qps", "10", "--explain",
        ],
        "cost": [
            "cost", "--gpu", "H100-80GB", "--gpus", "2",
            "--provider", "lambda", "--utilization", "0.6", "--years", "5",
            "--explain",
        ],
        "gpus": ["gpus", "--explain"],
    }

    def _run(self, arguments, output_format):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            rc = size.main(list(arguments) + ["--format", output_format])
        self.assertEqual(rc, 0, stderr.getvalue())
        output = stdout.getvalue().strip()
        self.assertTrue(output)
        if output_format == "json":
            parsed = json.loads(output)
            self.assertIn("command", parsed)
        elif output_format == "md":
            self.assertTrue(output.startswith("| Metric | Value |"))
        else:
            self.assertTrue(output.startswith("sizing calculator:"))

    def test_every_subcommand_in_all_formats(self):
        for command, arguments in self.COMMANDS.items():
            for output_format in ("text", "json", "md"):
                with self.subTest(command=command, output_format=output_format):
                    self._run(arguments, output_format)


if __name__ == "__main__":
    unittest.main()
