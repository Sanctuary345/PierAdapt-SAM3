# PierAdapt-SAM3

PierAdapt-SAM3 adapts the SAM3 vision foundation model to four-class semantic
segmentation of pier surface defects. The SAM3 image encoder stays frozen;
adaptation is carried out by 32 Simple Adapters, a shared feature-source
projection head, and low-rank updates on the attention projections.

Classes: `background`, `crack`, `exposed_rebar`, `spalling`.

## Method

The head reads two native feature maps from the encoder, B15 and B31 (F3 source,
1024 x 72 x 72 at 1008 input). Both go through the same 1x1 projection from
1024 to 128 channels and are combined by a fixed arithmetic mean. The resulting
map is decoded by `ProgressiveDiagnosticDecoder` (72 -> 126 -> 252 -> 504 -> 1008).

On the encoder side, a fused-QKV LoRA of rank 8 (alpha 16) is attached to all
32 ViT blocks. The four native global-attention blocks B7, B15, B23 and B31
additionally receive a Q-only residual LoRA of rank 16 (alpha 32). Both
branches use alpha/r = 2, and the total LoRA parameter count is 1,179,648.

Training uses Focal + Lovasz loss at 1008 x 1008 with batch size 2 for 30 epochs,
seed 1024, AMP enabled, and separate learning rates for the decoder (2e-4),
Simple Adapters (2e-4) and LoRA (1e-4).

## Setup

Python 3.12 and CUDA 12.6 are assumed. Install the CUDA build of PyTorch first,
then the remaining dependencies:

```bash
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

The `sam3/` package ships with the project. A few of its optional training and
evaluation toolkits need extra packages (detectron2, flash-attn, decord, tidecv);
they are not required by the workflow below.

## Data

The dataset ships as `Bridge_Defect_Data.zip`, a password-protected WinRAR
archive. Extract it into the project root to obtain the layout below; masks are
single-channel indexed PNGs with class ids 0-3:

```
Bridge_Defect_Data/
├── train/{images,masks}
└── val/{images,masks}
```

The archive password will be made public once the paper is accepted.

The SAM3 checkpoint defaults to `/root/tf-logs/sam3/checkpoints/sam3.pt` and can
be overridden with `--sam3_path`. All dataset paths are command-line arguments.

## Training

```bash
bash train_gq.sh
```

The script calls `train_projection.py` with the full hyperparameter set. Extra
arguments are forwarded, and `PYTHON_BIN` / `CUDA_VISIBLE_DEVICES` can be set
in the environment:

```bash
bash train_gq.sh --dry_run                      # single-batch smoke test
bash train_gq.sh --save_path work_dir/my_run    # custom output directory
```

Checkpoints and metrics land in `work_dir/feature_source_F3_GQ_4class_1008x1008/`:
`FeatureSource-F3-GQ-best.pth`, `best_result.json`, `best_result.txt` and
`run_config.json`. A full training log is kept in `logs/GQ.log`
(best epoch 28, mIoU 0.8052).

## Evaluation

```bash
# Inference on the validation set: indexed masks, overlays and a per-image summary
python infer_bridge_gq_val.py \
  --checkpoint work_dir/feature_source_F3_GQ_4class_1008x1008/FeatureSource-F3-GQ-best.pth \
  --image-dir Bridge_Defect_Data/val/images

# mIoU, mDice, per-class IoU and pixel accuracy
python eval.py \
  --pred_path work_dir/feature_source_F3_GQ_4class_1008x1008/val_predictions/index_masks \
  --gt_path   Bridge_Defect_Data/val/masks

# Optional: FLOPs, inference latency and peak training memory
python benchmark_sam3_gq_efficiency.py --project-root /root/autodl-tmp/PierAdapt-SAM3
```

Inference writes `index_masks/`, `overlays/` and `prediction_summary.csv` under
`<checkpoint directory>/val_predictions/` by default; `--output-root` changes it.
`infer_bridge_gq_val.py` checks that `run_config.json` describes a Q projection
before loading the checkpoint.

## Layout

```
PierAdapt-SAM3/
├── train_gq.sh                     training entry point
├── train_projection.py             training / validation loop
├── infer_bridge_gq_val.py          validation inference
├── eval.py                         mask metrics
├── benchmark_sam3_gq_efficiency.py efficiency benchmark
├── SAM3FeatureSource_GPSR.py       feature-source head and model
├── projection_residual_lora.py     residual LoRA injection
├── dataset.py, segmentation_utils.py
├── sam3/                           SAM3 model and utilities
├── benchmark_results/              efficiency measurements
├── logs/GQ.log
├── Bridge_Defect_Data.zip           encrypted dataset archive
└── requirements.txt, LICENSE.txt
```
Note: Dataset link: https://pan.baidu.com/s/1-HrAo1Da0g1CCMcthbrkfQ? When the paper is accepted, the password will be made public.