import argparse
import os

import numpy as np
import torch
from PIL import Image

from segmentation_utils import (
    IGNORE_INDEX,
    NUM_CLASSES,
    format_metrics,
    metrics_from_confusion,
    update_confusion_matrix,
)


def build_parser():
    parser = argparse.ArgumentParser("Evaluate four-class semantic masks")
    parser.add_argument("--pred_path", required=True)
    parser.add_argument("--gt_path", required=True)
    return parser


def collect_pngs(root):
    if not os.path.isdir(root):
        raise FileNotFoundError(root)
    return {
        os.path.splitext(name)[0]: os.path.join(root, name)
        for name in os.listdir(root)
        if os.path.isfile(os.path.join(root, name)) and name.lower().endswith(".png")
    }


def read_label_map(path, allow_ignore):
    with Image.open(path) as image:
        array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError(f"Expected a single-channel label map: {path}, shape={array.shape}")
    valid_values = list(range(NUM_CLASSES))
    if allow_ignore:
        valid_values.append(IGNORE_INDEX)
    unexpected = np.unique(array)[~np.isin(np.unique(array), valid_values)]
    if unexpected.size:
        raise ValueError(f"Invalid class IDs in {path}: {unexpected.tolist()}")
    return np.asarray(array, dtype=np.int64)


def main(args):
    predictions = collect_pngs(args.pred_path)
    ground_truths = collect_pngs(args.gt_path)
    missing_predictions = sorted(set(ground_truths) - set(predictions))
    extra_predictions = sorted(set(predictions) - set(ground_truths))
    if missing_predictions or extra_predictions:
        raise ValueError(
            f"Prediction/GT mismatch. Missing predictions: {missing_predictions[:10]}; "
            f"extra predictions: {extra_predictions[:10]}"
        )
    if not ground_truths:
        raise ValueError("No PNG ground-truth masks found")

    confusion_matrix = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64)
    for index, stem in enumerate(sorted(ground_truths)):
        target = read_label_map(ground_truths[stem], allow_ignore=True)
        prediction = read_label_map(predictions[stem], allow_ignore=False)
        if prediction.shape != target.shape:
            raise ValueError(
                f"Shape mismatch for {stem}: pred={prediction.shape}, gt={target.shape}"
            )
        update_confusion_matrix(
            confusion_matrix,
            torch.from_numpy(prediction).unsqueeze(0),
            torch.from_numpy(target).unsqueeze(0),
        )
        print(f"[{index + 1}/{len(ground_truths)}] Evaluated {stem}.png")

    metrics = metrics_from_confusion(confusion_matrix)
    print("\n" + format_metrics(metrics, include_loss=False))


if __name__ == "__main__":
    main(build_parser().parse_args())
