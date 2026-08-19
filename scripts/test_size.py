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


class RoundOneFixTests(unittest.TestCase):
    @staticmethod
    def _inference(extra=None):
        arguments = [
            "inference", "--params-b", "70.554", "--active-params-b", "70.554",
            "--layers", "80", "--attention-heads", "64", "--kv-heads", "8",
            "--head-dim", "128", "--hidden-size", "8192",
            "--intermediate-size", "28672", "--gpu", "H100-80GB",
            "--concurrent", "60", "--input-tokens", "6000", "--output-tokens", "500",
            "--context", "16384", "--weight-precision", "fp8",
            "--ttft-slo-s", "2", "--tok-s-per-user", "20",
        ]
        arguments.extend(extra or [])
        args = size.build_parser().parse_args(arguments)
        model = size.resolve_model(args)
        gpu = size.get_gpu("H100-80GB", size.FALLBACK_GPUS)
        return args, model, gpu, size.calculate_inference(args, model, gpu, "test fallback")

    def test_a_steady_state_prefill_capacity_replaces_simultaneous_prefill(self):
        _, _, _, result = self._inference()
        self.assertGreater(result["users_per_replica_prefill_slo"], 3)
        self.assertLess(result["replicas"], 24)
        self.assertLessEqual(result["prefill_busy_fraction_at_batch"], 0.70)
        self.assertLessEqual(result["modeled_ttft_s_at_batch"], 2.0)

    def test_b_average_context_is_decode_only(self):
        _, model, _, result = self._inference()
        self.assertEqual(result["average_active_context"], 6250)
        expected = size.kv_cache_bytes_for_context(model, 6250, "fp16") / size.GB
        self.assertAlmostEqual(result["kv_gb_at_average_context_logical"], expected)
        self.assertEqual(result["max_memory_context"], 16384)
        self.assertLess(result["kv_gb_at_average_context_logical"],
                        result["kv_gb_per_request_logical"])

    def test_b_average_context_override(self):
        _, _, _, result = self._inference(["--avg-context", "7000"])
        self.assertEqual(result["average_active_context"], 7000)

    def test_b_and_c_fit_scenario_reports_both_contexts_and_slo_capacity(self):
        args = size.build_parser().parse_args([
            "fit", "--model", "ibm-granite/granite-4.1-8b", "--gpu", "L40S-48GB",
            "--gpus", "4", "--context", "16384", "--input-tokens", "6000",
            "--output-tokens", "300", "--tok-s-per-user", "20", "--ttft-slo-s", "3",
            "--concurrent", "1",
        ])
        result = size.calculate_fit(
            args, size.resolve_model(args),
            size.get_gpu("L40S-48GB", size.FALLBACK_GPUS), "test fallback")
        self.assertEqual(result["max_memory_context"], 16384)
        self.assertEqual(result["average_active_context"], 6150)
        self.assertEqual(result["selected"]["tp"], 1)
        self.assertEqual(result["selected"]["max_concurrent_slo_total"], 4)
        self.assertEqual(result["what_saturates_first"], "decode")

    def test_c_decode_roofline_and_mbu_sensitivity(self):
        _, _, _, result = self._inference()
        self.assertAlmostEqual(result["decode_base_roofline_step_s"], max(
            result["decode_memory_step_s"], result["decode_compute_step_s"]))
        self.assertEqual(result["decode_mbu"], 0.50)
        self.assertEqual(result["decode_mfu"], 0.40)
        for key in ("decode_mbu_0.35", "decode_mbu_0.65"):
            self.assertIn(key, result["sensitivity"])
            for field in ("users_per_replica", "replicas", "gpus"):
                self.assertIn(field, result["sensitivity"][key])

    def test_c_unattainable_single_stream_slo_still_returns_capacity(self):
        _, _, _, result = self._inference(["--tok-s-per-user", "100000"])
        self.assertIsNotNone(result["slo_unattainable_reason"])
        self.assertFalse(result["slo_target_attainable"])
        self.assertEqual(result["users_per_replica_decode_slo"],
                         result["users_per_replica_memory"])
        self.assertIsNotNone(result["replicas"])

    def test_d_flash_attention_checkpointing_and_worked_examples(self):
        model8 = size.ModelSpec(
            name="8B", params_total_b=8, params_active_b=8, layers=32,
            attention_heads=32, kv_heads=8, head_dim=128, hidden_size=4096,
            intermediate_size=14336, full_layers=32,
        )
        flash, _ = size._activation_bytes(model8, 4096, 1, False, True)
        legacy, _ = size._activation_bytes(model8, 4096, 1, False, False)
        checkpointed, _ = size._activation_bytes(model8, 4096, 1, True, True)
        self.assertLess(checkpointed, flash)
        self.assertLess(flash, legacy)

        expected_minimum_ranges = {
            (8, "full"): (2, 3), (8, "lora"): (1, 1), (8, "qlora"): (1, 1),
            (70, "full"): (15, 25), (70, "lora"): (2, 4), (70, "qlora"): (1, 1),
        }
        for params, method in expected_minimum_ranges:
            large = params == 70
            arguments = [
                "finetune", "--params-b", str(params), "--layers", "80" if large else "32",
                "--attention-heads", "64" if large else "32", "--kv-heads", "8",
                "--head-dim", "128", "--hidden-size", "8192" if large else "4096",
                "--intermediate-size", "28672" if large else "14336",
                "--gpu", "H100-80GB", "--method", method, "--seq-len", "4096",
                "--tokens", "30000000",
            ]
            args = size.build_parser().parse_args(arguments)
            self.assertTrue(args.grad_checkpointing)
            self.assertEqual(args.batch_per_gpu, 1)
            result = size.calculate_finetune(
                args, size.resolve_model(args),
                size.get_gpu("H100-80GB", size.FALLBACK_GPUS), "test fallback")
            low, high = expected_minimum_ranges[(params, method)]
            self.assertGreaterEqual(result["minimum_gpus"], low)
            self.assertLessEqual(result["minimum_gpus"], high)
            self.assertGreaterEqual(result["recommended_gpus"], result["minimum_gpus"])
            self.assertEqual(result["recommended_gpus"] & (result["recommended_gpus"] - 1), 0)
            self.assertIsNotNone(result["memory_gb_per_gpu_at_minimum"])
            self.assertIsNotNone(result["estimated_wall_clock_hours"])
            if method == "qlora":
                self.assertGreater(result["qlora_4bit_base_size_gb"], 0)

    def test_e_deploy_args_markdown_cost_note_and_external_catalog(self):
        _, _, _, result = self._inference()
        self.assertIn("--max-model-len 16384", result["recommended_vllm_args"])
        self.assertIn("--tensor-parallel-size %d" % result["tp"],
                      result["recommended_vllm_args"])
        markdown = size.render(result, "md")
        self.assertTrue(markdown.startswith("| GPU | TP | Weights GB |"))

        cost_args = size.build_parser().parse_args([
            "cost", "--gpu", "H100-80GB", "--gpus", "1", "--provider", "lambda",
            "--utilization", "0.1",
        ])
        cost = size.calculate_cost(cost_args)
        self.assertIn("reserved_cost_note", cost)

        catalog, source, fallback = size.load_gpu_catalog()
        self.assertFalse(fallback)
        self.assertEqual(source, "references/gpu-catalog.json")
        for key in ("H100-80GB", "H200-141GB", "L40S-48GB"):
            self.assertIn(key, catalog)


class RoundTwoFixTests(unittest.TestCase):
    @staticmethod
    def _scenario_args(gpu="H200-141GB", extra=None):
        arguments = [
            "inference", "--model", "meta-llama/Llama-3.3-70B-Instruct",
            "--gpu", gpu, "--concurrent", "60", "--input-tokens", "6000",
            "--output-tokens", "500", "--context", "16384",
            "--weight-precision", "fp8", "--ttft-slo-s", "2",
            "--tok-s-per-user", "20",
        ]
        arguments.extend(extra or [])
        return size.build_parser().parse_args(arguments)

    def test_1_auto_tp_minimizes_total_gpus_and_ties_to_lower_tp(self):
        args = self._scenario_args()
        result = size.calculate_inference(
            args, size.resolve_model(args),
            size.get_gpu("H200-141GB", size.FALLBACK_GPUS), "test fallback")
        self.assertEqual(result["tp"], 2)
        self.assertEqual(result["gpus"], 8)
        attempts = {row["tp"]: row for row in result["tp_attempts"]}
        self.assertEqual(set(attempts), {1, 2, 4, 8})
        self.assertEqual(attempts[1]["gpus"], 12)
        self.assertEqual(attempts[2]["gpus"], 8)
        self.assertEqual(attempts[4]["gpus"], 8)
        for row in attempts.values():
            for field in ("replicas", "gpus", "users_per_replica_slo"):
                self.assertIn(field, row)

    def test_2_activation_over_budget_is_infeasible_not_huge_fleet(self):
        args = size.build_parser().parse_args([
            "finetune", "--params-b", "70", "--layers", "80",
            "--attention-heads", "64", "--kv-heads", "8", "--head-dim", "128",
            "--hidden-size", "8192", "--intermediate-size", "28672",
            "--gpu", "H100-80GB", "--method", "qlora", "--seq-len", "4096",
            "--no-grad-checkpointing", "--tokens", "1000000",
        ])
        result = size.calculate_finetune(
            args, size.resolve_model(args),
            size.get_gpu("H100-80GB", size.FALLBACK_GPUS), "test fallback")
        self.assertEqual(result["status"], "infeasible")
        self.assertIn("activation", result["infeasible_reason"])
        self.assertIn("micro-batch 1 / seq 4096", result["infeasible_reason"])
        self.assertIsNone(result["minimum_gpus"])
        self.assertIsNone(result["recommended_gpus"])

    def test_3_decode_step_floor_caps_tiny_moe_single_stream(self):
        args = size.build_parser().parse_args([
            "inference", "--params-b", "1", "--active-params-b", "0.1",
            "--layers", "8", "--attention-heads", "8", "--kv-heads", "2",
            "--head-dim", "64", "--hidden-size", "512", "--gpu", "H100-80GB",
            "--weight-precision", "int4", "--input-tokens", "100",
            "--output-tokens", "100", "--context", "256", "--concurrent", "1",
            "--replicas-min", "1", "--headroom", "0", "--min-step-ms", "5",
        ])
        result = size.calculate_inference(
            args, size.resolve_model(args),
            size.get_gpu("H100-80GB", size.FALLBACK_GPUS), "test fallback")
        self.assertLess(result["decode_analytic_roofline_step_s"], 0.005)
        self.assertGreaterEqual(result["decode_base_roofline_step_s"], 0.005)
        self.assertTrue(result["single_stream_min_step_floor_binds"])
        self.assertLessEqual(result["single_stream_tok_s_per_user"], 200)

    def test_4_fp8_kv_hint_on_supported_gpu(self):
        args = self._scenario_args()
        result = size.calculate_inference(
            args, size.resolve_model(args),
            size.get_gpu("H200-141GB", size.FALLBACK_GPUS), "test fallback")
        hint = result["kv_fp8_hint"]
        self.assertEqual(hint["kv_precision"], "fp8")
        self.assertGreater(hint["users_per_replica"], result["users_per_replica_slo"])
        self.assertLess(hint["gpus"], result["gpus"])
        self.assertEqual(hint["vllm_arg"], "--kv-cache-dtype fp8")

    def test_5_fit_prints_vllm_args_and_saturation_reason(self):
        args = size.build_parser().parse_args([
            "fit", "--model", "ibm-granite/granite-4.1-8b", "--gpu", "L40S-48GB",
            "--gpus", "4", "--context", "16384", "--input-tokens", "6000",
            "--output-tokens", "300", "--tok-s-per-user", "20", "--ttft-slo-s", "3",
            "--concurrent", "1",
        ])
        result = size.calculate_fit(
            args, size.resolve_model(args),
            size.get_gpu("L40S-48GB", size.FALLBACK_GPUS), "test fallback")
        self.assertIn("--max-model-len 16384", result["recommended_vllm_args"])
        self.assertIn("--tensor-parallel-size 1", result["recommended_vllm_args"])
        self.assertEqual(result["what_saturates_first"], "decode")
        self.assertIn("decode throughput", result["what_saturates_first_reason"])


class RoundThreeConsistencyTests(unittest.TestCase):
    def test_1_requires_demand_and_concurrent_wins_with_note(self):
        base = [
            "inference", "--params-b", "1", "--layers", "8",
            "--attention-heads", "8", "--kv-heads", "2", "--head-dim", "64",
        ]
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            rc = size.main(base)
        self.assertEqual(rc, 2)
        self.assertIn("provide --concurrent", stderr.getvalue())

        args = size.build_parser().parse_args(
            base + ["--use-case", "chat", "--concurrent", "3", "--total-users", "100"])
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            workload = size._workload(args)
        self.assertEqual(workload["concurrent"], 3)
        self.assertIn("--concurrent wins", stderr.getvalue())

    def test_2_batch_items_deadline_and_residence_defaults(self):
        parser = size.build_parser()
        args = parser.parse_args([
            "inference", "--params-b", "1", "--layers", "8",
            "--attention-heads", "8", "--kv-heads", "2", "--head-dim", "64",
            "--use-case", "summarization", "--items", "10000", "--deadline-hours", "2",
        ])
        workload = size._workload(args)
        self.assertEqual(workload["residence_s"], 45)
        self.assertAlmostEqual(workload["raw_concurrent"], 62.5)
        self.assertEqual(workload["concurrent"], 63)

        args = parser.parse_args([
            "inference", "--params-b", "1", "--layers", "8",
            "--attention-heads", "8", "--kv-heads", "2", "--head-dim", "64",
            "--use-case", "classification", "--items", "1000", "--deadline-hours", "1",
        ])
        self.assertEqual(size._workload(args)["residence_s"], 2)

    def test_3_pcie_tp_uses_interconnect_penalty(self):
        args = size.build_parser().parse_args([
            "inference", "--params-b", "8", "--layers", "32",
            "--attention-heads", "32", "--kv-heads", "8", "--head-dim", "128",
            "--gpu", "L40S-48GB", "--tp", "2", "--concurrent", "4",
            "--input-tokens", "1000", "--output-tokens", "250", "--context", "4096",
        ])
        result = size.calculate_inference(
            args, size.resolve_model(args),
            size.get_gpu("L40S-48GB", size.FALLBACK_GPUS), "test fallback")
        self.assertTrue(result["tp_over_pcie"])
        self.assertEqual(result["tp_efficiency"], 0.80)
        self.assertIn("PCIe-only", result["tp_efficiency_basis"])

    def test_4_physical_weight_payload_constants(self):
        expected = {"fp8": 1.05, "int8": 1.05, "int4": 0.56,
                    "mxfp4": 0.56, "nvfp4": 0.58}
        for precision, value in expected.items():
            self.assertEqual(size.precision_bytes(precision), value)

    def test_5_reviewed_use_case_defaults(self):
        self.assertEqual(size.USE_CASES["internal-chatbot"]["context"], 16000)
        self.assertEqual(size.USE_CASES["developer-chat"]["context"], 32000)
        self.assertEqual(size.USE_CASES["customer-support"]["input_tokens"], 1000)
        self.assertEqual(size.USE_CASES["customer-support"]["output_tokens"], 300)
        self.assertEqual(size.USE_CASES["summarization"]["residence_s"], 45)

    def test_6_cost_planning_power_tokens_api_and_quote_fields(self):
        args = size.build_parser().parse_args([
            "cost", "--gpu", "H200-141GB", "--gpus", "8", "--tok-s", "10000",
            "--api-price", "openai/gpt-5.6-sol", "--tokens-in-per-day", "1000000000",
            "--tokens-out-per-day", "200000000",
        ])
        result = size.calculate_cost(args)
        self.assertEqual(result["on_prem_gpu_purchase_usd_each"], 32000)
        self.assertIn("planning defaults", result["on_prem_gpu_purchase_source"])
        self.assertEqual(result["node_it_power_w"], 10200)
        self.assertGreater(result["on_prem_usd_per_1m_tokens"], 0)
        self.assertGreater(result["api_cost_per_day"], result["self_host_cost_per_day"])
        self.assertGreater(result["payback_days"], 0)
        self.assertEqual(result["openshift_subscription"], "quote field")

    def test_7_host_bom_sample(self):
        args = size.build_parser().parse_args([
            "host", "--gpu", "H100-80GB", "--gpus", "16",
        ])
        catalog, source, _ = size.load_gpu_catalog()
        result = size.calculate_host(args, size.get_gpu("H100-80GB", catalog), source)
        self.assertEqual(result["nodes"], 2)
        self.assertEqual(result["host_ram_gb"]["per_node_minimum"], 1280)
        self.assertEqual(result["cpu_physical_cores"]["per_node_floor"], 48)
        self.assertEqual(result["local_nvme_tb"]["per_node_minimum"], 4)
        self.assertEqual(result["network"]["nics_cluster"], 16)
        self.assertEqual(result["node_it_power_w"]["per_node"], 10200)

    def test_8_node_ha_adds_failure_domain_capacity(self):
        args = size.build_parser().parse_args([
            "inference", "--params-b", "8", "--layers", "32",
            "--attention-heads", "32", "--kv-heads", "8", "--head-dim", "128",
            "--gpu", "H100-80GB", "--concurrent", "10", "--input-tokens", "1000",
            "--output-tokens", "250", "--context", "4096", "--ha-mode", "node",
        ])
        result = size.calculate_inference(
            args, size.resolve_model(args),
            size.get_gpu("H100-80GB", size.FALLBACK_GPUS), "test fallback")
        self.assertEqual(result["ha_mode"], "node")
        self.assertGreater(result["gpus"], result["normal_gpus"])
        self.assertEqual(result["failure_capacity"]["gpus_with_one_node_down"],
                         result["normal_gpus"])
        self.assertTrue(result["failure_capacity"]["planned_concurrent_supported"])

    def test_9_kv_int8_removed_and_weight_compatibility_warned(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            size.build_parser().parse_args([
                "inference", "--params-b", "1", "--layers", "8",
                "--attention-heads", "8", "--kv-heads", "2", "--head-dim", "64",
                "--concurrent", "1", "--kv-precision", "int8",
            ])
        h100 = size.get_gpu("H100-80GB", size.FALLBACK_GPUS)
        b200 = size.get_gpu("B200-180GB", size.FALLBACK_GPUS)
        self.assertIn("Blackwell-only", size._precision_compatibility_warnings(h100, "nvfp4")[0])
        self.assertIn("not supported on Blackwell", size._precision_compatibility_warnings(b200, "int8")[0])


class RoundFourBatchSizingTests(unittest.TestCase):
    def test_offline_summarization_uses_shared_throughput_budget(self):
        args = size.build_parser().parse_args([
            "inference", "--model", "ibm-granite/granite-4.1-8b",
            "--gpu", "H100-80GB", "--use-case", "summarization",
            "--items", "50000", "--deadline-hours", "6",
        ])
        catalog, source, _ = size.load_gpu_catalog()
        result = size.calculate_inference(
            args, size.resolve_model(args), size.get_gpu("H100-80GB", catalog), source)

        # Derived expectation: at TP1/batch38, shared prefill+decode service
        # sustains 0.7802 item/s/GPU.  The 20% throughput reserve requires
        # 2.7778 item/s, so ceil(2.7778/0.7802) = 4 H100s.
        self.assertTrue(result["batch_mode"])
        self.assertEqual(result["workload"]["context"], 8704)
        self.assertEqual(result["ha_mode"], "none")
        self.assertIsNone(result["planned_concurrent"])
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["batch_size"], 38)
        self.assertEqual(result["replicas_throughput"], 4)
        self.assertEqual(result["gpus"], 4)
        self.assertAlmostEqual(result["required_items_per_s"], 50000 / (6 * 3600))
        self.assertAlmostEqual(result["required_prefill_tok_s"], 50000 * 8000 / (6 * 3600))
        self.assertAlmostEqual(result["required_decode_tok_s"], 50000 * 500 / (6 * 3600))
        self.assertGreaterEqual(result["achievable_items_per_s"], result["planned_items_per_s"])
        self.assertLess(result["hours_to_finish"], 6)
        self.assertAlmostEqual(
            result["batch_prefill_utilization_at_capacity"] +
            result["batch_decode_utilization_at_capacity"], 0.70)
        self.assertEqual(result["binding_constraint"], "decode")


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
            "--output-tokens", "250", "--context", "4096", "--concurrent", "1", "--explain",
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
        "host": ["host", "--gpu", "H100-80GB", "--gpus", "16", "--explain"],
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
            if arguments[0] == "inference":
                self.assertTrue(output.startswith("| GPU | TP | Weights GB |"))
            else:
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
