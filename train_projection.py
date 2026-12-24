import argparse
import json
import os
import random

import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from dataset import FullDataset
from segmentation_utils import (
    CLASS_NAMES, NUM_CLASSES, format_metrics, metrics_from_confusion,
    metrics_to_serializable, segmentation_loss, update_confusion_matrix,
)
from SAM3FeatureSource_GPSR import SAM3FeatureSourceGPSR, VALID_EXPERIMENTS


def build_parser():
    parser = argparse.ArgumentParser("PierAdapt-SAM3: FeatureSource F3 + Global-Q residual LoRA")
    parser.add_argument("--projection", choices=("q",), default="q")
    parser.add_argument("--adapter_dim", type=int, default=32)
    parser.add_argument("--fusion_dim", type=int, default=128)
    parser.add_argument("--base_rank", type=int, default=8)
    parser.add_argument("--base_alpha", type=float, default=16.0)
    parser.add_argument("--residual_rank", type=int, default=16)
    parser.add_argument("--residual_alpha", type=float, default=32.0)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--sam3_path", default="/root/tf-logs/sam3/checkpoints/sam3.pt")
    parser.add_argument("--train_image_path", default="Bridge_Defect_Data/train/images")
    parser.add_argument("--train_mask_path", default="Bridge_Defect_Data/train/masks")
    parser.add_argument("--val_image_path", default="Bridge_Defect_Data/val/images")
    parser.add_argument("--val_mask_path", default="Bridge_Defect_Data/val/masks")
    parser.add_argument("--save_path", default=None)
    parser.add_argument("--epoch", type=int, default=30)
    parser.add_argument("--lr_decoder", type=float, default=2e-4)
    parser.add_argument("--lr_adapter", type=float, default=2e-4)
    parser.add_argument("--lr_lora", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--val_batch_size", type=int, default=1)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--img_size", type=int, default=1008)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--grad_clip", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--no_act_checkpoint", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def seed_everything(seed=1024):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_autocast(device, enabled):
    return torch.autocast(device_type=device.type, dtype=torch.float16,
                          enabled=enabled and device.type == "cuda")


def build_model(args):
    expected = {
        "base_rank": 8, "base_alpha": 16.0,
        "residual_rank": 16, "residual_alpha": 32.0,
    }
    for key, value in expected.items():
        if getattr(args, key) != value:
            raise ValueError(f"Architecture requires {key}={value}, got {getattr(args,key)}")
    return SAM3FeatureSourceGPSR(
        checkpoint_path=args.sam3_path,
        img_size=args.img_size, num_classes=NUM_CLASSES,
        use_act_checkpoint=not args.no_act_checkpoint,
        adapter_dim=args.adapter_dim, fusion_dim=args.fusion_dim,
        projection=args.projection,
        base_rank=args.base_rank, base_alpha=args.base_alpha,
        residual_rank=args.residual_rank, residual_alpha=args.residual_alpha,
        lora_dropout=args.lora_dropout,
    )


def default_save_path(args):
    return os.path.join("work_dir", f"feature_source_F3_G{args.projection.upper()}_4class_{args.img_size}x{args.img_size}")


def checkpoint_filename(args):
    return f"FeatureSource-F3-G{args.projection.upper()}-best.pth"


@torch.no_grad()
def validate(model, val_loader, device, use_amp=False, max_batches=None):
    model.eval()
    confusion_matrix = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64, device=device)
    total_loss = 0.0
    total_samples = 0
    for batch_index, batch in enumerate(val_loader):
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True).long()
        with make_autocast(device, use_amp):
            logits = model(images)
            loss, _, _ = segmentation_loss(logits, targets)
        update_confusion_matrix(confusion_matrix, logits.argmax(dim=1), targets)
        bs = images.shape[0]
        total_loss += loss.item() * bs
        total_samples += bs
        if max_batches is not None and batch_index + 1 >= max_batches:
            break
    metrics = metrics_from_confusion(confusion_matrix)
    metrics["val_loss"] = total_loss / max(total_samples, 1)
    return metrics


def print_validation_results(epoch, metrics):
    print("\n" + "=" * 78)
    print(f"Validation Results - Epoch {epoch}")
    print("=" * 78)
    print(format_metrics(metrics))
    print("=" * 78 + "\n")


def save_best_result(save_path, epoch, metrics, run_metadata, model):
    result = {
        "best_epoch": epoch, "selection_metric": "all_miou",
        **metrics_to_serializable(metrics), "classes": list(CLASS_NAMES),
        **run_metadata, "adaptation_profile": model.adaptation_profile(),
    }
    with open(os.path.join(save_path, "best_result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(os.path.join(save_path, "best_result.txt"), "w", encoding="utf-8") as f:
        f.write(f"Best Epoch: {epoch}\n")
        f.write(format_metrics(metrics)); f.write("\n")


def is_lora_parameter(name):
    return (name.endswith((".base_lora_A", ".base_lora_B", ".res_lora_A", ".res_lora_B"))
            or ".res_lora_A." in name or ".res_lora_B." in name)


def print_trainable_summary(model):
    groups = {"simple_adapter":[0,0], "base_qkv_lora":[0,0],
              "projection_residual_lora":[0,0], "feature_source_head":[0,0], "other":[0,0]}
    all_params = list(model.parameters())
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        if name.endswith((".base_lora_A", ".base_lora_B")):
            group = "base_qkv_lora"
        elif (name.endswith((".res_lora_A", ".res_lora_B")) or ".res_lora_A." in name or ".res_lora_B." in name):
            group = "projection_residual_lora"
        elif ".prompt_learn." in name:
            group = "simple_adapter"
        elif not name.startswith("sam3_vit."):
            group = "feature_source_head"
        else:
            group = "other"
        groups[group][0] += 1; groups[group][1] += p.numel()
    trainable = [p for p in all_params if p.requires_grad]
    tcount = sum(p.numel() for p in trainable); total = sum(p.numel() for p in all_params)
    print("\n========== Parameter Summary ==========")
    print(f"Trainable parameters: {tcount:,}")
    print(f"Frozen parameters:    {total-tcount:,}")
    print(f"Total parameters:     {total:,}")
    for k,(nt,np_) in groups.items():
        if nt: print(f"  - {k}: tensors={nt:,}, parameters={np_:,}")
    if groups["other"][0]:
        raise RuntimeError("Unexpected trainable parameters inside frozen SAM3")
    print("Architecture summary:", model.parameter_summary())
    print("=======================================\n")
    return trainable


def build_optimizer_groups(model, args):
    buckets = {"decoder":[], "simple_adapter":[], "lora":[]}
    for name,p in model.named_parameters():
        if not p.requires_grad: continue
        if is_lora_parameter(name): bucket="lora"
        elif ".prompt_learn." in name: bucket="simple_adapter"
        elif not name.startswith("sam3_vit."): bucket="decoder"
        else: raise RuntimeError(f"Unclassified trainable parameter: {name}")
        buckets[bucket].append(p)
    specs = (
        ("decoder", args.lr_decoder, "F3 shared source projection + unchanged progressive decoder"),
        ("simple_adapter", args.lr_adapter, "32 original Simple Adapters"),
        ("lora", args.lr_lora, "base fused-QKV r8 + Global projection-specific residual LoRA"),
    )
    groups=[]; reports=[]
    for key,lr,desc in specs:
        params=buckets[key]
        groups.append({"params":params,"lr":lr,"group_name":key})
        reports.append((key,desc,len(params),sum(p.numel() for p in params),lr))
    return groups,reports


def main(args):
    if args.save_path is None: args.save_path = default_save_path(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    print("\nPIERADAPT-SAM3 | FEATURE-SOURCE F3 + GLOBAL-Q RESIDUAL LORA")
    print(f"Experiment: G-{args.projection.upper()}")
    print("Feature source: F3 = B15+B31")
    print("Fusion: one SHARED 1024->128 projection + fixed 0.5/0.5 mean")
    print("Decoder: unchanged ProgressiveDiagnosticDecoder 72->126->252->504->1008")
    print("Encoder: frozen SAM3 + 32 original Simple Adapters")
    print("LoRA: base fused-QKV r8 on all blocks + Global projection-specific residual")
    print("Initialization: official sam3.pt only; no task checkpoint warm-start")
    print(f"LR: decoder={args.lr_decoder:g}, adapter={args.lr_adapter:g}, LoRA={args.lr_lora:g}")
    print(f"Output: {args.save_path}\n")

    train_dataset=FullDataset(args.train_image_path,args.train_mask_path,args.img_size,mode="train")
    val_dataset=FullDataset(args.val_image_path,args.val_mask_path,args.img_size,mode="val")
    loader_kwargs={"num_workers":args.num_workers,"pin_memory":device.type=="cuda",
                   "persistent_workers":args.num_workers>0}
    train_loader=DataLoader(train_dataset,batch_size=args.batch_size,shuffle=True,**loader_kwargs)
    val_loader=DataLoader(val_dataset,batch_size=args.val_batch_size,shuffle=False,**loader_kwargs)
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    model=build_model(args).to(device)
    if model.head.out_channels != NUM_CLASSES:
        raise RuntimeError(f"Expected {NUM_CLASSES} output channels, got {model.head.out_channels}")
    trainable_parameters=print_trainable_summary(model)
    optimizer_groups,reports=build_optimizer_groups(model,args)
    optimizer=optim.AdamW(optimizer_groups,weight_decay=args.weight_decay)
    scheduler=CosineAnnealingLR(optimizer,T_max=args.epoch,eta_min=1e-7)
    scaler=torch.amp.GradScaler("cuda",enabled=use_amp)
    for i,(name,desc,nt,np_,lr) in enumerate(reports):
        print(f"Optimizer group {i} ({name}): {desc} | tensors={nt:,} | parameters={np_:,} | lr={lr:g}")

    os.makedirs(args.save_path,exist_ok=True)
    run_metadata={
        "model_type":"sam3_feature_source_gpsr",
        "method":f"F3_B15_B31_global_{args.projection}_projection_residual_lora",
        "projection":args.projection,
        "source_mode":"F3_B15_B31",
        "source_blocks":[15,31],
        "fusion":"shared_1x1_projection_then_fixed_mean",
        "fusion_dim":args.fusion_dim,
        "decoder":"fixed_progressive_72_126_252_504_1008",
        "encoder_adaptation":"original_simple_adapter_plus_base_fused_qkv_plus_global_projection_residual_lora",
        "base_rank":args.base_rank,"base_alpha":args.base_alpha,
        "residual_rank":args.residual_rank,"residual_alpha":args.residual_alpha,
        "total_lora_parameters":1_179_648,
        "img_size":args.img_size,"num_classes":NUM_CLASSES,
        "loss":"focal_plus_lovasz","lr_decoder":args.lr_decoder,
        "lr_adapter":args.lr_adapter,"lr_lora":args.lr_lora,
    }
    with open(os.path.join(args.save_path,"run_config.json"),"w",encoding="utf-8") as f:
        json.dump({**vars(args),**run_metadata,"classes":list(CLASS_NAMES)},f,indent=2,ensure_ascii=False)

    best_path=os.path.join(args.save_path,checkpoint_filename(args))
    best_miou=-float("inf"); best_epoch=-1
    for epoch in range(args.epoch):
        model.train(); total_loss=total_focal=total_lovasz=0.0; total_samples=0
        for bi,batch in enumerate(train_loader):
            images=batch["image"].to(device,non_blocking=True)
            targets=batch["label"].to(device,non_blocking=True).long()
            optimizer.zero_grad(set_to_none=True)
            with make_autocast(device,use_amp):
                logits=model(images); loss,focal,lovasz=segmentation_loss(logits,targets)
            if epoch==0 and bi==0:
                expected=(images.shape[0],NUM_CLASSES,images.shape[2],images.shape[3])
                print("First-batch output:",tuple(logits.shape),"expected:",expected)
                if tuple(logits.shape)!=expected: raise RuntimeError("Output-shape mismatch")
            scaler.scale(loss).backward()
            if args.grad_clip>0:
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(trainable_parameters,args.grad_clip)
            scaler.step(optimizer); scaler.update()
            bs=images.shape[0]; total_samples+=bs
            total_loss+=loss.item()*bs; total_focal+=focal.item()*bs; total_lovasz+=lovasz.item()*bs
            if bi%args.log_interval==0:
                print(f"Epoch [{epoch+1:02d}/{args.epoch:02d}] Iter [{bi+1:04d}/{len(train_loader):04d}] | Loss: {loss.item():.6f} | Focal: {focal.item():.6f} | Lovasz: {lovasz.item():.6f}")
            if args.dry_run: break
        print(f"\nEpoch {epoch+1} Training Finished\nTrain Loss: {total_loss/max(total_samples,1):.6f}\nFocal Loss: {total_focal/max(total_samples,1):.6f}\nLovasz Loss: {total_lovasz/max(total_samples,1):.6f}")
        metrics=validate(model,val_loader,device,use_amp,max_batches=1 if args.dry_run else None)
        print_validation_results(epoch+1,metrics)
        if args.dry_run:
            print("Dry run passed."); return metrics
        if metrics["all_miou"]>best_miou:
            best_miou=metrics["all_miou"]; best_epoch=epoch+1
            torch.save(model.state_dict(),best_path)
            save_best_result(args.save_path,best_epoch,metrics,run_metadata,model)
            print(f"New best: G-{args.projection.upper()}, epoch={best_epoch}, mIoU={best_miou:.4f}, saved to {best_path}")
        scheduler.step()
        print("Learning rates after epoch",epoch+1,":",", ".join(f"{g.get('group_name',i)}={g['lr']:.8f}" for i,g in enumerate(optimizer.param_groups)))
    print(f"Training completed: G-{args.projection.upper()} best_epoch={best_epoch}, best mIoU={best_miou:.4f}")
    return best_miou


if __name__ == "__main__":
    args=build_parser().parse_args(); seed_everything(args.seed); main(args)
