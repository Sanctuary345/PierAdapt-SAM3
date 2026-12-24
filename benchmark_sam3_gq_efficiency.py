#!/usr/bin/env python3
"""FLOPs, inference latency and peak training memory at 1008x1008, batch size 2."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.profiler import ProfilerActivity, profile


GIB = 1024**3
DEFAULT_ROOT = Path("/root/autodl-tmp/PierAdapt-SAM3")


class TeeStream:
    def __init__(self, terminal, log_handle) -> None:
        self.terminal = terminal
        self.log_handle = log_handle

    def write(self, text: str) -> int:
        self.terminal.write(text)
        self.terminal.flush()
        self.log_handle.write(text)
        self.log_handle.flush()
        return len(text)

    def flush(self) -> None:
        self.terminal.flush()
        self.log_handle.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark FLOPs, inference latency and training memory."
    )
    parser.add_argument("--project-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/root/autodl-tmp/sam3/checkpoints/sam3.pt"),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--warmup-iters", type=int, default=10)
    parser.add_argument("--inference-iters", type=int, default=30)
    parser.add_argument("--train-warmup-iters", type=int, default=1)
    parser.add_argument("--train-measure-iters", type=int, default=1)
    parser.add_argument("--skip-flops", action="store_true")
    parser.add_argument("--skip-inference-speed", action="store_true")
    parser.add_argument("--skip-training-memory", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Start a GPU instance first.")
    if not args.project_root.is_dir():
        raise FileNotFoundError(args.project_root)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if args.warmup_iters < 0 or args.inference_iters < 1:
        raise ValueError("Inference iteration counts are invalid")
    if args.train_warmup_iters < 0 or args.train_measure_iters < 1:
        raise ValueError("Training iteration counts are invalid")


def amp_context():
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)


def is_lora_parameter(name: str) -> bool:
    return (
        name.endswith((".base_lora_A", ".base_lora_B", ".res_lora_A", ".res_lora_B"))
        or ".res_lora_A." in name
        or ".res_lora_B." in name
    )


def parameter_counts(model: torch.nn.Module) -> dict[str, Any]:
    total = sum(parameter.numel() for parameter in model.parameters())
    groups = {
        "simple_adapter": 0,
        "base_qkv_lora": 0,
        "global_q_residual_lora": 0,
        "feature_source_and_decoder": 0,
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.endswith((".base_lora_A", ".base_lora_B")):
            group = "base_qkv_lora"
        elif name.endswith((".res_lora_A", ".res_lora_B")) or ".res_lora_" in name:
            group = "global_q_residual_lora"
        elif ".prompt_learn." in name:
            group = "simple_adapter"
        elif not name.startswith("sam3_vit."):
            group = "feature_source_and_decoder"
        else:
            raise RuntimeError(f"Unexpected trainable parameter: {name}")
        groups[group] += parameter.numel()
    trainable = sum(groups.values())
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": total - trainable,
        "trainable_ratio": trainable / total if total else 0.0,
        "simple_adapter_trainable_parameters": groups["simple_adapter"],
        "base_qkv_lora_trainable_parameters": groups["base_qkv_lora"],
        "global_q_residual_lora_trainable_parameters": groups[
            "global_q_residual_lora"
        ],
        "feature_source_decoder_trainable_parameters": groups[
            "feature_source_and_decoder"
        ],
    }


def assert_output(logits: torch.Tensor, images: torch.Tensor) -> None:
    expected = (images.shape[0], 4, images.shape[2], images.shape[3])
    if tuple(logits.shape) != expected:
        raise RuntimeError(
            f"Unexpected output shape {tuple(logits.shape)}; expected {expected}"
        )


@torch.inference_mode()
def measure_flops(model: torch.nn.Module, images: torch.Tensor) -> dict[str, Any]:
    model.eval()
    torch.cuda.synchronize()
    with profile(
        activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_flops=True,
    ) as profiler:
        with amp_context():
            logits = model(images)
        assert_output(logits, images)
        torch.cuda.synchronize()
    flops = int(sum(int(event.flops or 0) for event in profiler.key_averages()))
    return {
        "forward_flops_per_batch": flops,
        "forward_gflops_per_batch": flops / 1e9,
        "forward_flops_per_image": flops / images.shape[0],
        "forward_gflops_per_image": flops / images.shape[0] / 1e9,
        "flops_method": (
            "torch.profiler with_flops=True; sum of FLOPs reported for "
            "supported operators in one inference forward"
        ),
    }


@torch.inference_mode()
def measure_inference_speed(
    model: torch.nn.Module,
    images: torch.Tensor,
    *,
    warmup_iters: int,
    measure_iters: int,
) -> dict[str, Any]:
    model.eval()
    for _ in range(warmup_iters):
        with amp_context():
            logits = model(images)
    assert_output(logits, images)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(measure_iters):
        with amp_context():
            model(images)
    end.record()
    end.synchronize()
    latency_ms = start.elapsed_time(end) / measure_iters
    return {
        "inference_latency_ms_per_batch": latency_ms,
        "inference_ms_per_image": latency_ms / images.shape[0],
        "inference_images_per_second": images.shape[0] * 1000.0 / latency_ms,
        "inference_warmup_iterations": warmup_iters,
        "inference_measure_iterations": measure_iters,
    }


def training_step(
    model: torch.nn.Module,
    images: torch.Tensor,
    targets: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    segmentation_loss,
) -> None:
    optimizer.zero_grad(set_to_none=True)
    with amp_context():
        logits = model(images)
        loss, _, _ = segmentation_loss(logits, targets)
    assert_output(logits, images)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()


def measure_training_memory(
    model: torch.nn.Module,
    images: torch.Tensor,
    targets: torch.Tensor,
    *,
    model_args: argparse.Namespace,
    segmentation_loss,
    build_optimizer_groups,
    warmup_iters: int,
    measure_iters: int,
) -> dict[str, Any]:
    model.train()
    optimizer_groups, _ = build_optimizer_groups(model, model_args)
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=5e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    for _ in range(warmup_iters):
        training_step(model, images, targets, optimizer, scaler, segmentation_loss)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline_allocated = torch.cuda.memory_allocated()
    baseline_reserved = torch.cuda.memory_reserved()
    for _ in range(measure_iters):
        training_step(model, images, targets, optimizer, scaler, segmentation_loss)
    torch.cuda.synchronize()
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    result = {
        "training_peak_allocated_bytes": int(peak_allocated),
        "training_peak_allocated_gib": peak_allocated / GIB,
        "training_peak_reserved_bytes": int(peak_reserved),
        "training_peak_reserved_gib": peak_reserved / GIB,
        "training_baseline_allocated_gib": baseline_allocated / GIB,
        "training_baseline_reserved_gib": baseline_reserved / GIB,
        "training_warmup_iterations": warmup_iters,
        "training_measure_iterations": measure_iters,
        "training_memory_scope": (
            "model + synthetic 1008x1008 batch + focal/Lovasz loss + gradients "
            "+ original three-group AdamW state; CUDA max_memory_allocated/reserved"
        ),
    }
    optimizer.zero_grad(set_to_none=True)
    del optimizer, scaler
    return result


def write_outputs(output_dir: Path, metadata: dict[str, Any], result: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "sam3_gq_efficiency.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump({"metadata": metadata, "results": [result]}, handle, indent=2)
    with (output_dir / "sam3_gq_efficiency.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result))
        writer.writeheader()
        writer.writerow(result)


def main() -> None:
    args = parse_args()
    validate_args(args)
    if args.output_dir is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        args.output_dir = args.project_root / "benchmark_results" / stamp
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_handle = (args.output_dir / "benchmark.log").open(
        "w", encoding="utf-8", buffering=1
    )
    sys.stdout = TeeStream(sys.stdout, log_handle)
    sys.stderr = TeeStream(sys.stderr, log_handle)

    sys.path.insert(0, str(args.project_root))
    from segmentation_utils import segmentation_loss
    from train_projection import (
        build_model,
        build_optimizer_groups,
        build_parser,
        seed_everything,
    )

    seed_everything(1024)
    device = torch.device("cuda:0")
    model_args = build_parser().parse_args(
        [
            "--projection", "q",
            "--adapter_dim", "32",
            "--fusion_dim", "128",
            "--base_rank", "8",
            "--base_alpha", "16",
            "--residual_rank", "16",
            "--residual_alpha", "32.0",
            "--lora_dropout", "0",
            "--sam3_path", str(args.checkpoint),
            "--epoch", "30",
            "--img_size", "1008",
            "--batch_size", "2",
            "--val_batch_size", "1",
            "--lr_decoder", "0.0002",
            "--lr_adapter", "0.0002",
            "--lr_lora", "0.0001",
            "--weight_decay", "0.0005",
            "--grad_clip", "0",
            "--seed", "1024",
            "--amp",
        ]
    )
    print(
        "[build] GQ: F3(B15+B31), adapter32, base-QKV r8/a16, "
        "Global-Q residual r16/a32, AMP=float16",
        flush=True,
    )
    model = build_model(model_args).to(device)
    images = torch.randn(2, 3, 1008, 1008, device=device)
    targets = torch.randint(0, 4, (2, 1008, 1008), device=device, dtype=torch.long)
    gpu = torch.cuda.get_device_properties(device)
    result: dict[str, Any] = {
        "method": "SAM3-UNet FeatureSource GPSR GQ",
        "model_configuration": (
            "F3=B15+B31 fixed mean; Simple Adapter; base fused-QKV LoRA r8/a16; "
            "Global-Q residual LoRA r16/a32 on B7/B15/B23/B31"
        ),
        "image_height": 1008,
        "image_width": 1008,
        "batch_size": 2,
        "amp_enabled": True,
        "amp_dtype": "float16",
        "activation_checkpointing": True,
        "checkpoint": str(args.checkpoint),
        **parameter_counts(model),
    }
    if not args.skip_flops:
        print("[measure] forward FLOPs", flush=True)
        result.update(measure_flops(model, images))
    if not args.skip_inference_speed:
        print("[measure] inference speed", flush=True)
        result.update(
            measure_inference_speed(
                model,
                images,
                warmup_iters=args.warmup_iters,
                measure_iters=args.inference_iters,
            )
        )
    if not args.skip_training_memory:
        print("[measure] peak training allocated/reserved memory", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        result.update(
            measure_training_memory(
                model,
                images,
                targets,
                model_args=model_args,
                segmentation_loss=segmentation_loss,
                build_optimizer_groups=build_optimizer_groups,
                warmup_iters=args.train_warmup_iters,
                measure_iters=args.train_measure_iters,
            )
        )
    metadata = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu_name": gpu.name,
        "gpu_total_memory_gib": gpu.total_memory / GIB,
        "project_root": str(args.project_root),
        "speed_definition": "CUDA-event model forward only; no data loading or H2D copy",
        "training_peak_note": "one warm-up step then measured step(s); no full training",
    }
    write_outputs(args.output_dir, metadata, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print(f"[done] Results: {args.output_dir}", flush=True)
    del targets, images, model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
