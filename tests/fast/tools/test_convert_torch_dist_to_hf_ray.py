import argparse
import json
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest
import safetensors.torch
import torch
import torch.distributed.checkpoint as dist_cp


def test_managed_gpu_workers_use_ray_reservations(local_ray_converter, monkeypatch):
    captured = local_ray_converter.conversion_worker_options(4, 0.5)
    assert captured["num_cpus"] == 4 and captured["num_gpus"] == 0.5
    assert "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES" not in captured["runtime_env"]["env_vars"]
    monkeypatch.setenv("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", "1")
    local_ray_converter.configure_worker_visibility(0.5)
    assert "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES" not in os.environ


def test_masked_cuda_worker_uses_local_zero(local_ray_converter, monkeypatch):
    selected = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", selected.append)
    config = {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}
    for global_actor in (0, 1, 15, 31, 63):
        assert local_ray_converter.initialize_worker_cuda_device(global_actor, config, "cuda") == 0
    assert selected == [0] * 5


def test_cpu_export_does_not_initialize_cuda(local_ray_converter, monkeypatch):
    def unexpected_cuda():
        raise AssertionError("CPU export touched CUDA")

    monkeypatch.setattr(torch.cuda, "is_available", unexpected_cuda)
    config = {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}
    assert local_ray_converter.initialize_worker_cuda_device(0, config, "cpu") is None
    with pytest.raises(ValueError, match="CPU export supports"):
        local_ray_converter.initialize_worker_cuda_device(0, {"quant_method": "fp8"}, "cpu")


def test_native_embedded_checkpoint_exports_k3_mxfp4_on_cpu(local_ray_converter, tmp_path):
    from miles.utils.mxfp4 import quantize_mxfp4

    source = tmp_path / "native"
    reference = tmp_path / "reference"
    reference.mkdir()
    config = {
        "model_type": "llama",
        "vocab_size": 32,
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "mxfp4-pack-quantized",
            "config_groups": {
                "group_0": {
                    "weights": {
                        "group_size": 32,
                        "type": "float",
                        "num_bits": 4,
                        "scale_dtype": "torch.uint8",
                        "symmetric": True,
                    }
                }
            },
        },
    }
    (reference / "config.json").write_text(json.dumps(config))
    packed_prefix = "language_model.model.layers.2.block_sparse_moe.experts.0"
    (reference / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    f"{packed_prefix}.w1.weight_packed": "original.safetensors",
                    f"{packed_prefix}.w3.weight_packed": "original.safetensors",
                }
            }
        )
    )
    expert = torch.arange(2 * 8 * 32, dtype=torch.float32).reshape(2, 8, 32).to(torch.bfloat16) / 128
    router = torch.arange(64, dtype=torch.bfloat16).reshape(2, 32)
    backend = argparse.Namespace(num_layers=3, num_experts=2, hf_checkpoint=None)
    dist_cp.save(
        {
            "common_state/shard_0_1": [{"args": backend, "iteration": 159}],
            "decoder.layers.2.mlp.experts.experts.linear_fc1.weight": expert,
            "decoder.layers.2.mlp.router.weight": router,
            "decoder.layers.0.self_attention.linear_attn.weight_layout_version": torch.tensor([1], dtype=torch.int32),
        },
        checkpoint_id=str(source),
        planner=dist_cp.DefaultSavePlanner(flatten_state_dict=False),
    )
    output = tmp_path / "hf"
    args = local_ray_converter.Args(
        input_dir=str(source),
        output_dir=str(output),
        origin_hf_dir=str(reference),
        model_name="kimi_k3",
        force=False,
        max_file_bytes=1024,
        concurrency=1,
        task_group_bytes=1024,
        source_key_regex=None,
        dry_run_plan=False,
        progress=False,
        progress_interval_seconds=1,
        device="cpu",
    )
    local_ray_converter.convert_torch_dist_to_hf_ray(args)
    index = json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}
    for shard in set(index.values()):
        tensors.update(safetensors.torch.load_file(output / shard))
    for projection, value in zip(["w1", "w3"], expert[0].chunk(2, dim=0), strict=True):
        weight, scale = quantize_mxfp4(value, 32)
        assert torch.equal(tensors[f"{packed_prefix}.{projection}.weight_packed"], weight)
        assert torch.equal(tensors[f"{packed_prefix}.{projection}.weight_scale"], scale)
    other_prefix = packed_prefix.replace("experts.0", "experts.1")
    assert torch.equal(tensors[f"{other_prefix}.w1.weight"], expert[1, :4])
    assert torch.equal(tensors[f"{other_prefix}.w3.weight"], expert[1, 4:])
    assert torch.equal(tensors["language_model.model.layers.2.block_sparse_moe.gate.weight"], router)
    assert not any("weight_layout_version" in key for key in tensors)


@pytest.mark.parametrize("model_name", ["inkling", "qwen3"])
@pytest.mark.parametrize("provide_origin", [False, True])
def test_ray_conversion_uses_saved_hf_config_and_copies_explicit_assets(
    local_ray_converter: ModuleType, tmp_path: Path, model_name: str, provide_origin: bool
) -> None:
    """Workers retain the saved HF configuration independently of the explicitly copied assets."""
    input_dir = tmp_path / "checkpoint"
    saved_hf = tmp_path / "saved-hf"
    assets_hf = tmp_path / "assets-hf"
    for directory, intermediate_size in [(saved_hf, 2), (assets_hf, 99)]:
        directory.mkdir()
        (directory / "config.json").write_text(
            json.dumps({"model_type": "llama", "intermediate_size": intermediate_size, "vocab_size": 8})
        )
    tensor = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    source_name = (
        "decoder.layers.0.mlp.experts.linear_fc1.weight0"
        if model_name == "inkling"
        else "embedding.word_embeddings.weight"
    )
    dist_cp.save({source_name: tensor}, checkpoint_id=str(input_dir))
    torch.save(
        {"args": argparse.Namespace(num_layers=1, num_experts=1, hf_checkpoint=str(saved_hf))},
        input_dir / "common.pt",
    )
    output_dir = tmp_path / "output"
    args = local_ray_converter.Args(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        origin_hf_dir=str(assets_hf) if provide_origin else None,
        model_name=model_name,
        force=False,
        max_file_bytes=1024,
        concurrency=1,
        task_group_bytes=1024,
        source_key_regex=None,
        dry_run_plan=False,
        progress=False,
        progress_interval_seconds=1,
    )

    assert local_ray_converter.convert_torch_dist_to_hf_ray(args) == str(output_dir)

    index = json.loads((output_dir / "model.safetensors.index.json").read_text())
    tensors = {}
    for shard in sorted(set(index["weight_map"].values())):
        tensors.update(safetensors.torch.load_file(output_dir / shard))
    if model_name == "inkling":
        assert set(tensors) == {
            "model.llm.layers.0.mlp.experts.0.gate_proj.weight",
            "model.llm.layers.0.mlp.experts.0.up_proj.weight",
        }
        torch.testing.assert_close(tensors["model.llm.layers.0.mlp.experts.0.gate_proj.weight"], tensor[:2])
        torch.testing.assert_close(tensors["model.llm.layers.0.mlp.experts.0.up_proj.weight"], tensor[2:])
    else:
        assert set(tensors) == {"model.embed_tokens.weight"}
        torch.testing.assert_close(tensors["model.embed_tokens.weight"], tensor)
    if provide_origin:
        assert (output_dir / "config.json").read_bytes() == (assets_hf / "config.json").read_bytes()


class TestExportExpertScaleSelection:
    @pytest.mark.parametrize(
        ("legacy", "flags", "expected"),
        [
            ({"sglang_moe_runner_backend": "deep_gemm"}, [], "ue8m0"),
            ({"sglang_moe_runner_backend": "auto", "sglang_moe_a2a_backend": "deepep"}, [], "ue8m0"),
            ({"sglang_moe_runner_backend": "triton"}, [], None),
            ({"sglang_moe_runner_backend": "deep_gemm"}, ["--moe-runner-backend", "triton"], None),
            ({}, ["--moe-runner-backend", "deep_gemm"], "ue8m0"),
            (
                {"sglang_moe_runner_backend": "auto", "sglang_moe_a2a_backend": "none"},
                ["--moe-a2a-backend", "mooncake"],
                "ue8m0",
            ),
        ],
    )
    def test_explicit_export_target_overrides_legacy_checkpoint_values(
        self,
        local_ray_converter: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        legacy: dict[str, str],
        flags: list[str],
        expected: str | None,
    ) -> None:
        """Expert scale selection preserves old targets and honors explicit export targets."""
        from miles.backends.megatron_utils.megatron_to_hf.processors import quantizer_fp8

        monkeypatch.setattr(sys, "argv", ["convert", "--input-dir", "/input", "--output-dir", "/output", *flags])
        args = local_ray_converter.parse_args()
        conversion = local_ray_converter._make_conversion_args(args=args, megatron_args=argparse.Namespace(**legacy))
        monkeypatch.setattr(quantizer_fp8, "should_deepgemm_weight_requant_ue8m0", lambda **kwargs: True)

        assert (
            quantizer_fp8._get_scale_format(conversion, "model.layers.0.mlp.experts.0.gate_proj.weight", [128, 128])
            == expected
        )

    @pytest.mark.parametrize(
        ("deepgemm", "name", "flags", "missing", "expected"),
        [
            (False, "model.layers.0.mlp.experts.0.gate_proj.weight", [], None, None),
            (True, "model.layers.0.self_attn.q_proj.weight", [], None, "ue8m0"),
            (True, "model.layers.0.mlp.experts.0.gate_proj.weight", [], "moe_runner_backend", None),
            (
                True,
                "model.layers.0.mlp.experts.0.gate_proj.weight",
                ["--moe-runner-backend", "auto"],
                "moe_a2a_backend",
                None,
            ),
        ],
    )
    def test_missing_target_is_required_only_when_scale_selection_reads_it(
        self,
        local_ray_converter: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        deepgemm: bool,
        name: str,
        flags: list[str],
        missing: str | None,
        expected: str | None,
    ) -> None:
        """Modern checkpoints require explicit expert targets only on the DeepGEMM expert path."""
        from miles.backends.megatron_utils.megatron_to_hf.processors import quantizer_fp8

        monkeypatch.setattr(sys, "argv", ["convert", "--input-dir", "/input", "--output-dir", "/output", *flags])
        conversion = local_ray_converter._make_conversion_args(
            args=local_ray_converter.parse_args(), megatron_args=argparse.Namespace()
        )
        monkeypatch.setattr(quantizer_fp8, "should_deepgemm_weight_requant_ue8m0", lambda **kwargs: deepgemm)

        if missing is not None:
            with pytest.raises(AttributeError, match=f"No common field {missing!r}"):
                quantizer_fp8._get_scale_format(conversion, name, [128, 128])
        else:
            assert quantizer_fp8._get_scale_format(conversion, name, [128, 128]) == expected


class TestExportHighPrecisionLayers:
    @pytest.mark.parametrize("method", ["mxfp8", "nvfp4"])
    @pytest.mark.parametrize(
        ("saved", "flags", "expected"),
        [
            ({"extra_high_precision_layers_megatron": ["linear_fc1"]}, [], ["linear_fc1"]),
            ({"extra_high_precision_layers_megatron": None}, [], None),
            ({}, [], None),
            ({}, ["--extra-high-precision-layers-megatron", "linear_fc1"], ["linear_fc1"]),
            (
                {"extra_high_precision_layers_megatron": ["linear_fc2"]},
                ["--extra-high-precision-layers-megatron", "linear_fc1"],
                ["linear_fc1"],
            ),
            (
                {"extra_high_precision_layers_megatron": ["linear_fc1"]},
                ["--extra-high-precision-layers-megatron"],
                [],
            ),
            ({}, ["--extra-high-precision-layers-megatron"], []),
        ],
    )
    def test_export_preserves_explicit_and_legacy_precision_choices(
        self,
        local_ray_converter: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        method: str,
        saved: dict[str, list[str] | None],
        flags: list[str],
        expected: list[str] | None,
    ) -> None:
        """CLI precision choices override legacy metadata and matched layers bypass real quantizers."""
        from miles.backends.megatron_utils.megatron_to_hf.processors import quantize_params

        monkeypatch.setattr(sys, "argv", ["convert", "--input-dir", "/input", "--output-dir", "/output", *flags])
        quantization_config = {"quant_method": method}
        conversion = local_ray_converter._make_conversion_args(
            args=local_ray_converter.parse_args(),
            megatron_args=argparse.Namespace(**saved),
        )
        assert conversion.extra_high_precision_layers_megatron == expected
        if expected:
            tensor = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
            tensors = [("model.layers.0.mlp.gate_proj.weight", tensor)]
            result = quantize_params(
                conversion, "decoder.layers.0.mlp.linear_fc1.weight", tensors, quantization_config
            )
            assert result is tensors
            assert result[0][1] is tensor
