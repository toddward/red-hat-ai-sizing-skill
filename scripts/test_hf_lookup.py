import argparse
import io
import json
import os
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from scripts import hf_lookup


def http_error(code, url="https://huggingface.co/test"):
    return urllib.error.HTTPError(url, code, "test error", {}, None)


class ProfileFromConfigTests(unittest.TestCase):
    def test_llama_3_1_8b_gqa(self):
        cfg = {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "max_position_embeddings": 131072,
            "num_attention_heads": 32,
            "num_hidden_layers": 32,
            "num_key_value_heads": 8,
            "torch_dtype": "bfloat16",
            "vocab_size": 128256,
        }

        prof = hf_lookup.profile_from_config(cfg)

        self.assertEqual(prof["num_hidden_layers"], 32)
        self.assertEqual(prof["num_attention_heads"], 32)
        self.assertEqual(prof["num_key_value_heads"], 8)
        self.assertEqual(prof["head_dim"], 128)
        self.assertEqual(prof["attention_type"], "GQA")
        self.assertEqual(prof["layers_full_attention"], 32)
        self.assertEqual(prof["layers_sliding_attention"], 0)
        self.assertEqual(prof["layers_mamba_or_linear"], 0)
        self.assertEqual(prof["max_position_embeddings"], 131072)

    def test_gpt_oss_120b_layer_types_sliding_and_moe(self):
        cfg = {
            "architectures": ["GptOssForCausalLM"],
            "model_type": "gpt_oss",
            "head_dim": 64,
            "hidden_size": 2880,
            "intermediate_size": 2880,
            "layer_types": ["sliding_attention", "full_attention"] * 18,
            "max_position_embeddings": 131072,
            "num_attention_heads": 64,
            "num_experts_per_tok": 4,
            "num_hidden_layers": 36,
            "num_key_value_heads": 8,
            "num_local_experts": 128,
            "quantization_config": {"quant_method": "mxfp4"},
            "sliding_window": 128,
        }

        prof = hf_lookup.profile_from_config(cfg)

        self.assertEqual(prof["num_hidden_layers"], 36)
        self.assertEqual(prof["layers_full_attention"], 18)
        self.assertEqual(prof["layers_sliding_attention"], 18)
        self.assertEqual(prof["layers_mamba_or_linear"], 0)
        self.assertEqual(prof["sliding_window"], 128)
        self.assertTrue(prof["is_moe"])
        self.assertEqual(prof["num_experts"], 128)
        self.assertEqual(prof["experts_per_token"], 4)
        self.assertEqual(prof["quantization"]["method"], "mxfp4")
        self.assertEqual(prof["quantization"]["bits"], 4)

    def test_gemma_4_nested_text_config_and_sliding_pattern(self):
        text_cfg = {
            "model_type": "gemma4_text",
            "head_dim": 256,
            "hidden_size": 5376,
            "intermediate_size": 21504,
            "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 5,
            "max_position_embeddings": 262144,
            "num_attention_heads": 32,
            "num_hidden_layers": 30,
            "num_key_value_heads": 16,
            "sliding_window": 1024,
            "sliding_window_pattern": 6,
        }
        cfg = {
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "text_config": text_cfg,
            "vision_config": {"num_hidden_layers": 27, "hidden_size": 1152},
        }

        prof = hf_lookup.profile_from_config(cfg)

        self.assertEqual(prof["nested_text_config"], "text_config")
        self.assertEqual(prof["model_type"], "gemma4_text")
        self.assertEqual(prof["architectures"], ["Gemma4ForConditionalGeneration"])
        self.assertEqual(prof["num_hidden_layers"], 30)
        self.assertEqual(prof["layers_full_attention"], 5)
        self.assertEqual(prof["layers_sliding_attention"], 25)
        self.assertEqual(prof["head_dim"], 256)

        # Older configs carried only the integer pattern, not the expanded list.
        del text_cfg["layer_types"]
        pattern_prof = hf_lookup.profile_from_config(cfg)
        self.assertEqual(pattern_prof["layers_full_attention"], 5)
        self.assertEqual(pattern_prof["layers_sliding_attention"], 25)

    def test_deepseek_v3_mla(self):
        cfg = {
            "architectures": ["DeepseekV3ForCausalLM"],
            "model_type": "deepseek_v3",
            "hidden_size": 7168,
            "intermediate_size": 18432,
            "kv_lora_rank": 512,
            "max_position_embeddings": 163840,
            "moe_intermediate_size": 2048,
            "n_routed_experts": 256,
            "num_attention_heads": 128,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 61,
            "num_key_value_heads": 128,
            "q_lora_rank": 1536,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
        }

        prof = hf_lookup.profile_from_config(cfg)

        self.assertEqual(prof["attention_type"], "MLA")
        self.assertEqual(prof["mla"], {"kv_lora_rank": 512, "qk_rope_head_dim": 64})
        self.assertEqual(prof["head_dim"], 192)
        self.assertIn("kv_lora_rank", prof["kv_note"])
        self.assertEqual(prof["layers_full_attention"], 61)

    def test_nemotron_h_layers_block_type_and_legacy_pattern(self):
        cfg = {
            "model_type": "nemotron_h",
            "hidden_size": 2688,
            "layers_block_type": [
                "linear_attention",
                "moe",
                "full_attention",
                "mlp",
                "linear_attention",
                "moe",
            ],
            "n_routed_experts": 128,
            "num_attention_heads": 32,
            "num_experts_per_tok": 6,
            "num_key_value_heads": 2,
        }

        prof = hf_lookup.profile_from_config(cfg)

        self.assertEqual(prof["num_hidden_layers"], 6)
        self.assertEqual(prof["layers_full_attention"], 1)
        self.assertEqual(prof["layers_mamba_or_linear"], 2)
        self.assertEqual(prof["layers_sliding_attention"], 0)
        self.assertTrue(prof["is_moe"])

        legacy = hf_lookup.profile_from_config(
            {
                "model_type": "nemotron_h",
                "hidden_size": 2688,
                "hybrid_override_pattern": "MEM*-",
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
            }
        )
        self.assertEqual(legacy["num_hidden_layers"], 5)
        self.assertEqual(legacy["layers_full_attention"], 1)
        self.assertEqual(legacy["layers_mamba_or_linear"], 2)

    def test_qwen_3_8_linear_and_full_attention_layer_types(self):
        cfg = {
            "architectures": ["Qwen3_8ForConditionalGeneration"],
            "model_type": "qwen3_8",
            "text_config": {
                "dtype": "bfloat16",
                "head_dim": 256,
                "hidden_size": 4096,
                "layer_types": ["linear_attention"] * 3 + ["full_attention"]
                + ["linear_attention"] * 3
                + ["full_attention"],
                "max_position_embeddings": 262144,
                "model_type": "qwen3_8_text",
                "num_attention_heads": 16,
                "num_hidden_layers": 8,
                "num_key_value_heads": 4,
            },
        }

        prof = hf_lookup.profile_from_config(cfg)

        self.assertEqual(prof["nested_text_config"], "text_config")
        self.assertEqual(prof["num_hidden_layers"], 8)
        self.assertEqual(prof["layers_full_attention"], 2)
        self.assertEqual(prof["layers_mamba_or_linear"], 6)
        self.assertEqual(prof["layers_sliding_attention"], 0)
        self.assertEqual(prof["attention_type"], "GQA")
        self.assertEqual(prof["torch_dtype"], "bfloat16")
        self.assertIn("hybrid Mamba/linear-attention", prof["kv_note"])


class ActiveParameterEstimateTests(unittest.TestCase):
    def test_qwen3_235b_a22b(self):
        prof = hf_lookup.profile_from_config(
            {
                "hidden_size": 4096,
                "intermediate_size": 12288,
                "moe_intermediate_size": 1536,
                "num_attention_heads": 64,
                "num_experts": 128,
                "num_experts_per_tok": 8,
                "num_hidden_layers": 94,
                "num_key_value_heads": 4,
            }
        )
        self.assertAlmostEqual(hf_lookup.estimate_active_params(235.09, prof), 22.0, delta=0.5)

    def test_llama_4_scout_17b_active(self):
        prof = hf_lookup.profile_from_config(
            {
                "model_type": "llama4",
                "text_config": {
                    "hidden_size": 5120,
                    "intermediate_size": 8192,
                    "num_attention_heads": 40,
                    "num_experts_per_tok": 1,
                    "num_hidden_layers": 48,
                    "num_key_value_heads": 8,
                    "num_local_experts": 16,
                },
            }
        )
        self.assertAlmostEqual(hf_lookup.estimate_active_params(107.77, prof), 17.0, delta=0.5)

    def test_dense_and_invalid_moe(self):
        self.assertEqual(hf_lookup.estimate_active_params(8.03, {"is_moe": False}), 8.03)
        invalid = {
            "is_moe": True,
            "num_experts": 4,
            "experts_per_token": 5,
            "num_hidden_layers": 2,
            "hidden_size": 8,
            "moe_intermediate_size": 16,
        }
        self.assertIsNone(hf_lookup.estimate_active_params(1.0, invalid))


class MetadataHelperTests(unittest.TestCase):
    def test_license_from_card_data_and_tags(self):
        self.assertEqual(
            hf_lookup.license_from({"cardData": {"license": ["apache-2.0", 17, "mit"]}}),
            "apache-2.0,mit",
        )
        self.assertEqual(
            hf_lookup.license_from(
                {
                    "cardData": {"license": "other", "license_name": "Llama 4 Community License"},
                    "tags": ["license:ignored"],
                }
            ),
            "other:Llama 4 Community License",
        )
        self.assertEqual(hf_lookup.license_from({"cardData": [], "tags": [3, "license:", "LICENSE:MIT"]}), "MIT")
        self.assertEqual(hf_lookup.license_from({}), "UNKNOWN")

    def test_gated_str(self):
        cases = [
            (None, "no"),
            (False, "no"),
            ("False", "no"),
            (True, "yes"),
            ("true", "yes"),
            ("auto", "auto"),
            ("manual", "manual"),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(hf_lookup.gated_str({"gated": value}), expected)

    def test_origin_for(self):
        origins = {
            "meta-llama": {"country": "US"},
            "Qwen": {"country": "CN"},
            "broken": "not a row",
        }
        self.assertEqual(hf_lookup.origin_for("meta-llama", origins), "US")
        self.assertEqual(hf_lookup.origin_for("META-LLAMA", origins), "US")
        self.assertEqual(hf_lookup.origin_for("  qwen/Qwen3-235B-A22B  ", origins), "CN")
        self.assertEqual(hf_lookup.origin_for("unknown", origins), "UNKNOWN")
        self.assertEqual(hf_lookup.origin_for(None, origins), "UNKNOWN")


class InspectAndHttpTests(unittest.TestCase):
    def inspect_args(self, **overrides):
        values = {
            "model_id": "meta-llama/Llama-4-Scout-17B-16E-Instruct",
            "token": None,
            "no_mirror": False,
            "check_tools": False,
            "format": "json",
        }
        values.update(overrides)
        return argparse.Namespace(**values)

    def test_gated_original_uses_nested_mirror_but_original_metadata(self):
        meta = {
            "author": "meta-llama",
            "cardData": {"license": "llama4"},
            "gated": "manual",
            "safetensors": {"total": 107_770_000_000},
        }
        mirror_cfg = {
            "architectures": ["Llama4ForConditionalGeneration"],
            "model_type": "llama4",
            "text_config": {
                "hidden_size": 5120,
                "intermediate_size": 8192,
                "model_type": "llama4_text",
                "num_attention_heads": 40,
                "num_experts_per_tok": 1,
                "num_hidden_layers": 48,
                "num_key_value_heads": 8,
                "num_local_experts": 16,
            },
        }

        def fake_get(url, token=None, retries=3):
            if url.startswith(hf_lookup.HF_API):
                return meta
            if "/meta-llama/" in url:
                raise http_error(403, url)
            if "/unsloth/" in url:
                return mirror_cfg
            self.fail(f"unexpected URL: {url}")

        stdout = io.StringIO()
        with mock.patch.object(hf_lookup, "_get", side_effect=fake_get), mock.patch.object(
            hf_lookup, "load_origins", return_value={"meta-llama": {"country": "US"}}
        ), redirect_stdout(stdout):
            rc = hf_lookup.cmd_inspect(self.inspect_args())

        result = json.loads(stdout.getvalue())
        self.assertEqual(rc, 0)
        self.assertEqual(result["origin"], "US")
        self.assertEqual(result["license"], "llama4")
        self.assertEqual(result["gated"], "manual")
        self.assertEqual(result["architecture"]["nested_text_config"], "text_config")
        self.assertIn("/unsloth/Llama-4-Scout-17B-16E-Instruct/", result["urls"]["config_used"])
        self.assertIn("HTTP 403", result["config_error"])

    def test_invalid_raw_config_falls_back_to_api_config(self):
        meta = {
            "author": "openai",
            "config": {
                "hidden_size": 2880,
                "num_attention_heads": 64,
                "num_hidden_layers": 36,
                "num_key_value_heads": 8,
            },
        }
        calls = []

        def fake_get(url, token=None, retries=3):
            calls.append(url)
            return meta if url.startswith(hf_lookup.HF_API) else "<!doctype html>"

        stdout = io.StringIO()
        with mock.patch.object(hf_lookup, "_get", side_effect=fake_get), mock.patch.object(
            hf_lookup, "load_origins", return_value={}
        ), redirect_stdout(stdout):
            rc = hf_lookup.cmd_inspect(
                self.inspect_args(model_id="openai/gpt-oss-120b", no_mirror=True)
            )

        result = json.loads(stdout.getvalue())
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(result["architecture"]["num_hidden_layers"], 36)
        self.assertEqual(result["urls"]["config_used"], f"{hf_lookup.HF_API}/models/openai/gpt-oss-120b#config")
        self.assertIn("no usable architecture config", result["config_error"])

    def test_metadata_http_statuses_map_to_documented_exit_codes(self):
        for status, expected in ((401, 4), (403, 4), (404, 4), (500, 3)):
            with self.subTest(status=status), mock.patch.object(
                hf_lookup, "_get", side_effect=http_error(status)
            ), mock.patch.object(hf_lookup, "load_origins", return_value={}), redirect_stderr(io.StringIO()):
                self.assertEqual(hf_lookup.cmd_inspect(self.inspect_args()), expected)

    def test_unexpected_metadata_response_is_api_error(self):
        with mock.patch.object(hf_lookup, "_get", return_value=[]), mock.patch.object(
            hf_lookup, "load_origins", return_value={}
        ), redirect_stderr(io.StringIO()):
            self.assertEqual(hf_lookup.cmd_inspect(self.inspect_args()), 3)

    def test_url_error_retries_without_sleeping_after_last_attempt(self):
        for error in (urllib.error.URLError("offline"), TimeoutError("timed out")):
            with self.subTest(error=type(error).__name__), mock.patch.object(
                hf_lookup.urllib.request, "urlopen", side_effect=error
            ), mock.patch.object(hf_lookup.time, "sleep") as sleep:
                with self.assertRaises(RuntimeError):
                    hf_lookup._get("https://example.invalid/config.json", retries=3)
                self.assertEqual(sleep.call_count, 2)

    def test_nonpositive_limit_is_bad_args(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                hf_lookup.main(["survey", "--limit", "0"])
        self.assertEqual(raised.exception.code, 2)


@unittest.skipUnless(os.environ.get("HF_LIVE_TESTS") == "1", "set HF_LIVE_TESTS=1 to run live HF smoke tests")
class LiveNetworkSmokeTests(unittest.TestCase):
    def test_public_config_profile(self):
        cfg = hf_lookup._get("https://huggingface.co/openai/gpt-oss-20b/raw/main/config.json")
        prof = hf_lookup.profile_from_config(cfg)
        self.assertEqual(prof["model_type"], "gpt_oss")
        self.assertGreater(prof["num_hidden_layers"], 0)
        self.assertTrue(prof["is_moe"])

    def test_survey_json(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            rc = hf_lookup.main(
                ["survey", "--author", "openai", "--search", "gpt-oss", "--limit", "1", "--format", "json"]
            )
        payload = json.loads(stdout.getvalue())
        self.assertEqual(rc, 0)
        self.assertLessEqual(payload["count"], 1)


if __name__ == "__main__":
    unittest.main()
