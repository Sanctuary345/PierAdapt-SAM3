from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from collections import Counter
from pathlib import Path
from typing import Mapping

if os.environ.get("OMP_NUM_THREADS") == "0":
    os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from SAM3FeatureSource_GPSR import SAM3FeatureSourceGPSR
from segmentation_utils import NUM_CLASSES


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "work_dir"
    / "feature_source_F3_GQ_4class_1008x1008"
    / "FeatureSource-F3-GQ-best.pth"
)
DEFAULT_IMAGE_DIR = PROJECT_ROOT / "Bridge_Defect_Data" / "val" / "images"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

CLASS_NAMES = (
    "background",
    "crack",
    "exposed_rebar",
    "spalling",
)
CLASS_COLORS = np.asarray(
    [
        [0, 0, 0],
        [255, 0, 0],
        [0, 255, 0],
        [255, 255, 0],
    ],
    dtype=np.uint8,
)


def build_palette() -> list[int]:
    palette = CLASS_COLORS.flatten().tolist()
    palette.extend([0] * (256 * 3 - len(palette)))
    return palette


PNG_PALETTE = build_palette()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the SAM3 FeatureSource F3 Global-Q model on validation images "
            "and save four-class indexed masks plus image overlays."
        )
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Default: <checkpoint directory>/val_predictions",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use CUDA float16 autocast (default: enabled).",
    )
    parser.add_argument("--overlay-alpha", type=float, default=0.45)
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Process the first N images; 0 processes the full directory.",
    )
    return parser


def resolve_path(path: Path, *, base: Path = PROJECT_ROOT) -> Path:
    path = path.expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def read_run_config(checkpoint: Path) -> dict:
    config_path = checkpoint.parent / "run_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Missing run_config.json required to restore GQ: {config_path}"
        )
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise TypeError(f"Expected a JSON object: {config_path}")
    return config


def validate_run_config(config: dict) -> dict:
    projection = str(config.get("projection", "")).lower()
    if projection != "q":
        raise ValueError(f"This script is GQ-only, got projection={projection!r}")
    model_type = str(config.get("model_type", ""))
    if model_type != "sam3_feature_source_gpsr":
        raise ValueError(
            "This script requires model_type='sam3_feature_source_gpsr', "
            f"got {model_type!r}"
        )
    num_classes = int(config.get("num_classes", NUM_CLASSES))
    if num_classes != 4 or NUM_CLASSES != 4:
        raise ValueError(
            f"Expected four classes, got config={num_classes}, code={NUM_CLASSES}"
        )
    model_args = {
        "img_size": int(config.get("img_size", 1008)),
        "num_classes": num_classes,
        "adapter_dim": int(config.get("adapter_dim", 32)),
        "fusion_dim": int(config.get("fusion_dim", 128)),
        "projection": projection,
        "base_rank": int(config.get("base_rank", 8)),
        "base_alpha": float(config.get("base_alpha", 16.0)),
        "residual_rank": int(config.get("residual_rank", 16)),
        "residual_alpha": float(config.get("residual_alpha", 32.0)),
        "lora_dropout": float(config.get("lora_dropout", 0.0)),
    }
    expected = {
        "base_rank": 8,
        "base_alpha": 16.0,
        "residual_rank": 16,
        "residual_alpha": 32.0,
    }
    for key, expected_value in expected.items():
        if model_args[key] != expected_value:
            raise ValueError(
                f"GQ configuration mismatch: {key}={model_args[key]}, "
                f"expected {expected_value}"
            )
    return model_args


def safe_load_state_dict(path: Path) -> Mapping[str, torch.Tensor]:
    kwargs = {"map_location": "cpu"}
    try:
        loaded = torch.load(path, weights_only=True, mmap=True, **kwargs)
    except TypeError:
        loaded = torch.load(path, **kwargs)
    if not isinstance(loaded, Mapping):
        raise TypeError(f"Expected checkpoint mapping, got {type(loaded).__name__}")
    for key in ("model", "state_dict", "model_state_dict"):
        wrapped = loaded.get(key)
        if isinstance(wrapped, Mapping):
            loaded = wrapped
            break
    keys = list(loaded)
    if keys and all(key.startswith("module.") for key in keys):
        loaded = {key.removeprefix("module."): value for key, value in loaded.items()}
    return loaded


def collect_images(image_dir: Path) -> list[Path]:
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {image_dir}")
    paths = sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise ValueError(f"No supported images found in {image_dir}")
    duplicate_stems = [
        stem for stem, count in Counter(path.stem for path in paths).items() if count > 1
    ]
    if duplicate_stems:
        raise ValueError(
            "Multiple images would produce the same PNG name: "
            + ", ".join(duplicate_stems[:10])
        )
    return paths


def save_index_mask(mask: np.ndarray, output_path: Path) -> None:
    mask = np.asarray(mask, dtype=np.uint8)
    unique_values = np.unique(mask)
    if not np.all(np.isin(unique_values, np.arange(4, dtype=np.uint8))):
        raise ValueError(f"Prediction contains invalid class IDs: {unique_values}")
    indexed = Image.fromarray(mask, mode="P")
    indexed.putpalette(PNG_PALETTE)
    indexed.save(output_path)


def save_overlay(
    image: Image.Image,
    mask: np.ndarray,
    output_path: Path,
    alpha: float,
) -> None:
    image_array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    color_mask = CLASS_COLORS[mask]
    overlay = image_array.copy()
    foreground = mask > 0
    if np.any(foreground):
        blended = (
            image_array.astype(np.float32) * (1.0 - alpha)
            + color_mask.astype(np.float32) * alpha
        )
        overlay[foreground] = np.clip(blended[foreground], 0, 255).astype(np.uint8)
    Image.fromarray(overlay).save(output_path, quality=95)


def main(args: argparse.Namespace) -> None:
    checkpoint = resolve_path(args.checkpoint)
    image_dir = resolve_path(args.image_dir)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    if not 0.0 <= args.overlay_alpha <= 1.0:
        raise ValueError("--overlay-alpha must be between 0 and 1")
    if args.max_images < 0:
        raise ValueError("--max-images must be non-negative")

    output_root = (
        resolve_path(args.output_root)
        if args.output_root is not None
        else checkpoint.parent / "val_predictions"
    )
    index_mask_dir = output_root / "index_masks"
    overlay_dir = output_root / "overlays"
    index_mask_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_root / "prediction_summary.csv"

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    use_amp = bool(args.amp and device.type == "cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    config = read_run_config(checkpoint)
    model_args = validate_run_config(config)
    print(f"Checkpoint: {checkpoint}")
    print(
        "Model: SAM3 FeatureSource F3 Global-Q | "
        f"img_size={model_args['img_size']} | classes={CLASS_NAMES}"
    )

    model = SAM3FeatureSourceGPSR(
        checkpoint_path=None,
        use_act_checkpoint=False,
        **model_args,
    )
    state_dict = safe_load_state_dict(checkpoint)
    model.load_state_dict(state_dict, strict=True)
    del state_dict
    gc.collect()
    model.to(device).eval()

    img_size = int(model_args["img_size"])
    image_transform = transforms.Compose(
        [
            transforms.Resize(
                (img_size, img_size),
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    images = collect_images(image_dir)
    if args.max_images:
        images = images[: args.max_images]
    print(f"Images: {len(images)} from {image_dir}")
    print(f"Output: {output_root}")

    records: list[dict] = []
    for index, image_path in enumerate(images, start=1):
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
        width, height = image.size
        input_tensor = image_transform(image).unsqueeze(0).to(device)

        with torch.inference_mode(), torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            logits = model(input_tensor)
            logits = F.interpolate(
                logits,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
        mask = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        del input_tensor, logits

        mask_path = index_mask_dir / f"{image_path.stem}.png"
        overlay_path = overlay_dir / f"{image_path.stem}_overlay.jpg"
        save_index_mask(mask, mask_path)
        save_overlay(image, mask, overlay_path, args.overlay_alpha)

        total_pixels = int(mask.size)
        pixel_counts = np.bincount(mask.ravel(), minlength=4)
        print(
            f"[{index:03d}/{len(images):03d}] {image_path.name} | "
            f"background={pixel_counts[0]}, crack={pixel_counts[1]}, "
            f"exposed_rebar={pixel_counts[2]}, spalling={pixel_counts[3]}"
        )
        for class_id, class_name in enumerate(CLASS_NAMES):
            count = int(pixel_counts[class_id])
            records.append(
                {
                    "image": image_path.name,
                    "class_id": class_id,
                    "class_name": class_name,
                    "predicted_pixels": count,
                    "predicted_ratio": count / total_pixels,
                }
            )

    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "image",
                "class_id",
                "class_name",
                "predicted_pixels",
                "predicted_ratio",
            ),
        )
        writer.writeheader()
        writer.writerows(records)

    print("Inference completed.")
    print(f"Indexed masks: {index_mask_dir}")
    print(f"Overlays: {overlay_dir}")
    print(f"Summary: {csv_path}")


if __name__ == "__main__":
    main(build_parser().parse_args())
