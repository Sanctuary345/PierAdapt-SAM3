import os
import random

import numpy as np
import torch
import torchvision.transforms.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode


NUM_CLASSES = 4
IGNORE_INDEX = 255
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def _collect_files(root, extensions):
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    paths = [
        os.path.join(root, name)
        for name in os.listdir(root)
        if os.path.isfile(os.path.join(root, name))
        and name.lower().endswith(extensions)
    ]
    return sorted(paths)


def _pair_images_and_masks(image_root, mask_root):
    images = _collect_files(image_root, IMAGE_EXTENSIONS)
    masks = _collect_files(mask_root, (".png",))
    image_by_stem = {os.path.splitext(os.path.basename(path))[0]: path for path in images}
    mask_by_stem = {os.path.splitext(os.path.basename(path))[0]: path for path in masks}

    missing_masks = sorted(set(image_by_stem) - set(mask_by_stem))
    missing_images = sorted(set(mask_by_stem) - set(image_by_stem))
    if missing_masks or missing_images:
        raise ValueError(
            "Image/mask filenames do not match. "
            f"Missing masks: {missing_masks[:10]}; "
            f"missing images: {missing_images[:10]}"
        )
    if not image_by_stem:
        raise ValueError(f"No image/mask pairs found in {image_root} and {mask_root}")

    stems = sorted(image_by_stem)
    return [image_by_stem[stem] for stem in stems], [mask_by_stem[stem] for stem in stems]


def _load_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def _load_class_index_mask(path):
    with Image.open(path) as mask:
        array = np.asarray(mask)
        if array.ndim != 2:
            raise ValueError(
                f"Semantic mask must be single-channel or palette-indexed: {path}, "
                f"shape={array.shape}, mode={mask.mode}"
            )
        unique = np.unique(array)
        invalid = unique[
            ~np.isin(unique, np.asarray([0, 1, 2, 3, IGNORE_INDEX]))
        ]
        if invalid.size:
            raise ValueError(
                f"Mask {path} contains invalid class IDs: {invalid.tolist()}"
            )
        # Keep palette (P-mode) indices intact. Converting these masks to L
        # maps palette colors to luminance values and corrupts labels 1/2/3.
        return mask.copy()


class ToTensor:
    def __call__(self, data):
        image = F.to_tensor(data["image"])
        label = torch.from_numpy(
            np.array(data["label"], dtype=np.int64, copy=True)
        ).long()
        return {"image": image, "label": label}


class Resize:
    def __init__(self, size):
        self.size = size

    def __call__(self, data):
        return {
            "image": F.resize(
                data["image"],
                self.size,
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            ),
            "label": F.resize(
                data["label"],
                self.size,
                interpolation=InterpolationMode.NEAREST,
            ),
        }


class RandomResizeAndPad:
    """Match SAM3's square random-resize and random PadToSize pipeline."""

    def __init__(self, output_size, min_size=480, stride=32):
        first_size = stride * ((min_size + stride - 1) // stride)
        self.scales = list(range(first_size, output_size + 1, stride))
        if not self.scales:
            raise ValueError(
                f"No resize scale available for output_size={output_size}, "
                f"min_size={min_size}"
            )
        self.output_size = output_size

    def __call__(self, data):
        resize_size = random.choice(self.scales)
        image = F.resize(
            data["image"],
            (resize_size, resize_size),
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        label = F.resize(
            data["label"],
            (resize_size, resize_size),
            interpolation=InterpolationMode.NEAREST,
        )

        pad_width = self.output_size - resize_size
        pad_height = self.output_size - resize_size
        pad_left = random.randint(0, pad_width)
        pad_top = random.randint(0, pad_height)
        padding = [
            pad_left,
            pad_top,
            pad_width - pad_left,
            pad_height - pad_top,
        ]
        return {
            "image": F.pad(image, padding, fill=0),
            "label": F.pad(label, padding, fill=0),
        }


class Normalize:
    def __init__(
        self,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    ):
        self.mean = mean
        self.std = std

    def __call__(self, data):
        return {
            "image": F.normalize(data["image"], self.mean, self.std),
            "label": data["label"],
        }


class FullDataset(Dataset):
    def __init__(self, image_root, gt_root, size, mode="train"):
        if mode not in ("train", "val"):
            raise ValueError(f"mode must be 'train' or 'val', got {mode!r}")
        self.images, self.gts = _pair_images_and_masks(image_root, gt_root)
        if mode == "train":
            transforms_list = [RandomResizeAndPad(size)]
        else:
            transforms_list = [Resize((size, size))]
        transforms_list.extend([ToTensor(), Normalize()])
        self.transform = transforms.Compose(transforms_list)
        print(f"[Dataset] mode={mode}, images={len(self.images)}, size={size}x{size}")

    def __getitem__(self, index):
        data = {
            "image": _load_rgb(self.images[index]),
            "label": _load_class_index_mask(self.gts[index]),
        }
        return self.transform(data)

    def __len__(self):
        return len(self.images)


class TestDataset:
    def __init__(self, image_root, gt_root, size):
        self.images, self.gts = _pair_images_and_masks(image_root, gt_root)
        self.image_transform = transforms.Compose(
            [
                transforms.Resize(
                    (size, size),
                    interpolation=InterpolationMode.BILINEAR,
                    antialias=True,
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.5, 0.5, 0.5),
                    (0.5, 0.5, 0.5),
                ),
            ]
        )
        self.size = len(self.images)
        self.index = 0

    def load_data(self):
        if self.index >= self.size:
            raise IndexError("TestDataset has no more samples")
        image_path = self.images[self.index]
        mask_path = self.gts[self.index]
        image = self.image_transform(_load_rgb(image_path)).unsqueeze(0)
        gt = np.array(_load_class_index_mask(mask_path), dtype=np.int64, copy=True)
        name = os.path.basename(image_path)
        self.index += 1
        return image, gt, name
