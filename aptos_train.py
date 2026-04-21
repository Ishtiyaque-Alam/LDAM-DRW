"""
aptos_train.py
==============
Train LDAM-DRW (ResNet-32) on the APTOS 2019 Blindness Detection dataset.

Key features
------------
* Supports CE / Focal / LDAM loss
* Supports None / Resample / Reweight / DRW training rules
* 50-epoch schedule with cosine-style lr-warmup in first 5 epochs,
  then step decay at epoch 40 and 47
* Final test-set evaluation prints:
    - Per-class and macro TP, TN, FP, FN
    - Accuracy, Precision, Recall, F1  (macro-averaged)
    - Full confusion matrix

Usage (Kaggle notebook cell)
-----------------------------
!python aptos_train.py \\
    --loss_type LDAM \\
    --train_rule DRW \\
    --epochs 50 \\
    --batch-size 32 \\
    --lr 0.01 \\
    --gpu 0
"""

import argparse
import os
import random
import time
import warnings
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.multiprocessing as mp
import torch.utils.data
import torchvision.models as tv_models

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from utils import (
    AverageMeter, ImbalancedDatasetSampler,
    prepare_folders, save_checkpoint,
)
from aptos_dataset import AptosDataset, NUM_CLASSES
from losses import LDAMLoss, FocalLoss

# ── paths (Kaggle) ──────────────────────────────────────────────────────────
DATA_ROOT    = "/kaggle/input/datasets/mariaherrerot/aptos2019"
TRAIN_CSV    = f"{DATA_ROOT}/train_1.csv"
TEST_CSV     = f"{DATA_ROOT}/test.csv"
TRAIN_IMG_DIR = f"{DATA_ROOT}/train_images/train_images"
TEST_IMG_DIR  = f"{DATA_ROOT}/test_images/test_images"

# ── arg parser ───────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="LDAM-DRW on APTOS 2019")
parser.add_argument("--loss_type",  default="LDAM", type=str,
                    choices=["CE", "Focal", "LDAM"])
parser.add_argument("--train_rule", default="DRW",  type=str,
                    choices=["None", "Resample", "Reweight", "DRW"])
parser.add_argument("--epochs",     default=50,     type=int)
parser.add_argument("--start_epoch",default=0,      type=int)
parser.add_argument("-b", "--batch-size", default=32, type=int)
parser.add_argument("--lr",         default=0.01,   type=float)
parser.add_argument("--momentum",   default=0.9,    type=float)
parser.add_argument("--wd",         default=2e-4,   type=float)
parser.add_argument("--workers",    default=4,      type=int)
parser.add_argument("--print-freq", default=20,     type=int)
parser.add_argument("--seed",       default=42,     type=int)
parser.add_argument("--gpu",        default=None,   type=int)
parser.add_argument("--resume",     default="",     type=str)
parser.add_argument("--exp_str",    default="aptos_run1", type=str)
parser.add_argument("--root_log",   default="log",  type=str)
parser.add_argument("--root_model", default="checkpoint", type=str)
# allow overriding paths from CLI (useful for local testing)
parser.add_argument("--train_csv",      default=TRAIN_CSV)
parser.add_argument("--test_csv",       default=TEST_CSV)
parser.add_argument("--train_img_dir",  default=TRAIN_IMG_DIR)
parser.add_argument("--test_img_dir",   default=TEST_IMG_DIR)
# validation split ratio from training set (0 → use the same CSV for val)
parser.add_argument("--val_split",  default=0.15, type=float,
                    help="fraction of training set to hold out as validation")

best_acc1 = 0.0


# ═══════════════════════════════════════════════════════════════════════════
# helpers
# ═══════════════════════════════════════════════════════════════════════════

def make_resnet50_aptos(num_classes=NUM_CLASSES, use_norm=False):
    """
    ResNet-50 feature extractor with a custom classifier head.
    Pretrained weights are NOT loaded (train from scratch as requested).
    """
    model = tv_models.resnet50(weights=None)
    in_features = model.fc.in_features
    if use_norm:
        from models.resnet_cifar import NormedLinear
        model.fc = NormedLinear(in_features, num_classes)
    else:
        model.fc = nn.Linear(in_features, num_classes)
    return model


def adjust_learning_rate(optimizer, epoch, args):
    """
    Warm-up for 5 epochs then:
      epoch < 40  → lr
      40 ≤ epoch < 47 → lr * 0.1
      epoch ≥ 47  → lr * 0.01
    """
    e = epoch + 1
    if e <= 5:
        lr = args.lr * e / 5
    elif e >= 47:
        lr = args.lr * 0.01
    elif e >= 40:
        lr = args.lr * 0.1
    else:
        lr = args.lr
    for pg in optimizer.param_groups:
        pg["lr"] = lr


def build_criterion(loss_type, cls_num_list, per_cls_weights, gpu):
    if loss_type == "CE":
        return nn.CrossEntropyLoss(weight=per_cls_weights).cuda(gpu)
    elif loss_type == "LDAM":
        return LDAMLoss(cls_num_list=cls_num_list,
                        max_m=0.5, s=30,
                        weight=per_cls_weights).cuda(gpu)
    elif loss_type == "Focal":
        return FocalLoss(weight=per_cls_weights, gamma=1).cuda(gpu)
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")


# ═══════════════════════════════════════════════════════════════════════════
# train / validate loops
# ═══════════════════════════════════════════════════════════════════════════

def train_one_epoch(loader, model, criterion, optimizer, epoch, args, log):
    batch_time = AverageMeter("Time", ":6.3f")
    losses     = AverageMeter("Loss", ":.4e")
    top1       = AverageMeter("Acc@1", ":6.2f")

    model.train()
    end = time.time()

    for i, (images, targets) in enumerate(loader):
        if args.gpu is not None:
            images = images.cuda(args.gpu, non_blocking=True)
        targets = targets.cuda(args.gpu, non_blocking=True)

        output = model(images)
        loss   = criterion(output, targets)

        _, pred = torch.max(output, 1)
        correct = pred.eq(targets).sum().item()
        acc1 = 100.0 * correct / images.size(0)

        losses.update(loss.item(), images.size(0))
        top1.update(acc1, images.size(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            msg = (
                f"Epoch [{epoch}][{i}/{len(loader)}]  "
                f"lr={optimizer.param_groups[-1]['lr']:.5f}  "
                f"Loss={losses.val:.4f} ({losses.avg:.4f})  "
                f"Acc@1={top1.val:.2f} ({top1.avg:.2f})"
            )
            print(msg)
            if log:
                log.write(msg + "\n")
                log.flush()

    return top1.avg


@torch.no_grad()
def validate(loader, model, criterion, epoch, args, log=None, flag="val"):
    batch_time = AverageMeter("Time", ":6.3f")
    losses     = AverageMeter("Loss", ":.4e")
    top1       = AverageMeter("Acc@1", ":6.2f")

    all_preds   = []
    all_targets = []

    model.eval()
    end = time.time()

    for i, (images, targets) in enumerate(loader):
        if args.gpu is not None:
            images = images.cuda(args.gpu, non_blocking=True)
        targets = targets.cuda(args.gpu, non_blocking=True)

        output = model(images)
        loss   = criterion(output, targets)

        _, pred = torch.max(output, 1)
        correct = pred.eq(targets).sum().item()
        acc1 = 100.0 * correct / images.size(0)

        losses.update(loss.item(), images.size(0))
        top1.update(acc1, images.size(0))
        batch_time.update(time.time() - end)
        end = time.time()

        all_preds.extend(pred.cpu().numpy())
        all_targets.extend(targets.cpu().numpy())

        if i % args.print_freq == 0:
            msg = (
                f"[{flag}][{i}/{len(loader)}]  "
                f"Loss={losses.val:.4f}  Acc@1={top1.val:.2f}"
            )
            print(msg)

    # per-class accuracy via confusion matrix
    cf      = confusion_matrix(all_targets, all_preds).astype(float)
    cls_cnt = cf.sum(axis=1)
    cls_hit = np.diag(cf)
    cls_acc = cls_hit / (cls_cnt + 1e-8)

    summary = (
        f"\n{flag} results  |  Acc@1={top1.avg:.3f}  Loss={losses.avg:.5f}\n"
        f"Per-class accuracy: {np.array2string(cls_acc, separator=',', formatter={'float_kind': lambda x: f'{x:.3f}'})}"
    )
    print(summary)
    if log:
        log.write(summary + "\n")
        log.flush()

    return top1.avg, all_preds, all_targets


# ═══════════════════════════════════════════════════════════════════════════
# final test-set evaluation with full metrics
# ═══════════════════════════════════════════════════════════════════════════

def print_full_metrics(all_targets, all_preds, class_names=None):
    """
    Print per-class TP/TN/FP/FN and macro-averaged
    Accuracy / Precision / Recall / F1.
    """
    nc = NUM_CLASSES
    if class_names is None:
        class_names = [f"DR Grade {c}" for c in range(nc)]

    cf = confusion_matrix(all_targets, all_preds, labels=list(range(nc)))

    sep  = "=" * 72
    sep2 = "-" * 72
    print(f"\n{sep}")
    print("  FINAL TEST-SET METRICS")
    print(sep)

    # ── per-class TP / FP / FN / TN ──────────────────────────────────────
    print(f"\n{'Class':<15} {'TP':>6} {'FP':>6} {'FN':>6} {'TN':>6}"
          f"  {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print(sep2)

    per_tp, per_fp, per_fn, per_tn = [], [], [], []
    for c in range(nc):
        tp = int(cf[c, c])
        fp = int(cf[:, c].sum()) - tp
        fn = int(cf[c, :].sum()) - tp
        tn = int(cf.sum()) - tp - fp - fn

        prec = tp / (tp + fp + 1e-8)
        rec  = tp / (tp + fn + 1e-8)
        f1c  = 2 * prec * rec / (prec + rec + 1e-8)

        per_tp.append(tp); per_fp.append(fp)
        per_fn.append(fn); per_tn.append(tn)

        print(f"{class_names[c]:<15} {tp:>6} {fp:>6} {fn:>6} {tn:>6}"
              f"  {prec:>10.4f} {rec:>8.4f} {f1c:>8.4f}")

    # ── totals ────────────────────────────────────────────────────────────
    print(sep2)
    print(f"{'TOTAL':<15} {sum(per_tp):>6} {sum(per_fp):>6} "
          f"{sum(per_fn):>6} {sum(per_tn):>6}")

    # ── macro-averaged scalars ────────────────────────────────────────────
    acc  = accuracy_score(all_targets, all_preds)
    prec = precision_score(all_targets, all_preds, average="macro",
                           zero_division=0)
    rec  = recall_score(all_targets, all_preds, average="macro",
                        zero_division=0)
    f1   = f1_score(all_targets, all_preds, average="macro", zero_division=0)

    print(f"\n{sep}")
    print(f"  Accuracy  (macro): {acc * 100:.4f} %")
    print(f"  Precision (macro): {prec:.4f}")
    print(f"  Recall    (macro): {rec:.4f}")
    print(f"  F1        (macro): {f1:.4f}")
    print(sep)

    # ── confusion matrix ──────────────────────────────────────────────────
    print("\nConfusion Matrix (rows=True, cols=Predicted):")
    header = "       " + "  ".join(f"Pred{c}" for c in range(nc))
    print(header)
    for c in range(nc):
        row = "  ".join(f"{int(cf[c, j]):6d}" for j in range(nc))
        print(f"True{c}  {row}")
    print(sep)


# ═══════════════════════════════════════════════════════════════════════════
# main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    global best_acc1
    args = parser.parse_args()

    # store name for log / checkpoint dirs
    args.store_name = "_".join([
        "aptos", "resnet50", args.loss_type, args.train_rule, args.exp_str
    ])
    prepare_folders(args)

    # reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    cudnn.benchmark = True

    # ── dataset ──────────────────────────────────────────────────────────
    from aptos_dataset import AptosDataset, get_transforms, NUM_CLASSES
    import pandas as pd

    full_df = pd.read_csv(args.train_csv)

    # stratified train/val split
    if args.val_split > 0:
        from sklearn.model_selection import train_test_split
        train_df, val_df = train_test_split(
            full_df, test_size=args.val_split,
            stratify=full_df["diagnosis"], random_state=args.seed
        )
        train_df = train_df.reset_index(drop=True)
        val_df   = val_df.reset_index(drop=True)
    else:
        train_df = full_df
        val_df   = full_df

    # write temp CSVs so AptosDataset can read them
    _tmp_train = "/tmp/aptos_train_split.csv"
    _tmp_val   = "/tmp/aptos_val_split.csv"
    train_df.to_csv(_tmp_train, index=False)
    val_df.to_csv(_tmp_val,   index=False)

    train_dataset = AptosDataset(_tmp_train, args.train_img_dir,
                                 split="train")
    val_dataset   = AptosDataset(_tmp_val,   args.train_img_dir,
                                 split="val")
    test_dataset  = AptosDataset(args.test_csv, args.test_img_dir,
                                 split="test")

    cls_num_list = train_dataset.get_cls_num_list()
    args.cls_num_list = cls_num_list
    print("Train class distribution:", cls_num_list)

    # ── model ────────────────────────────────────────────────────────────
    use_norm = (args.loss_type == "LDAM")
    model = make_resnet50_aptos(num_classes=NUM_CLASSES, use_norm=use_norm)

    if args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model = model.cuda(args.gpu)
    else:
        model = torch.nn.DataParallel(model).cuda()

    # ── optimizer ────────────────────────────────────────────────────────
    optimizer = torch.optim.SGD(
        model.parameters(), args.lr,
        momentum=args.momentum, weight_decay=args.wd
    )

    # ── optional resume ──────────────────────────────────────────────────
    if args.resume and os.path.isfile(args.resume):
        print(f"=> loading checkpoint '{args.resume}'")
        ckpt = torch.load(args.resume, map_location="cuda:0")
        args.start_epoch = ckpt["epoch"]
        best_acc1 = ckpt["best_acc1"]
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        print(f"=> loaded checkpoint (epoch {ckpt['epoch']})")

    # ── log files ────────────────────────────────────────────────────────
    log_train = open(os.path.join(args.root_log, args.store_name, "log_train.csv"), "w")
    log_val   = open(os.path.join(args.root_log, args.store_name, "log_val.csv"),   "w")

    # ════════════════════════════════════════════════════════════════════
    # training loop
    # ════════════════════════════════════════════════════════════════════
    for epoch in range(args.start_epoch, args.epochs):
        adjust_learning_rate(optimizer, epoch, args)

        # ── build per-cls weights for this epoch ──────────────────────
        if args.train_rule == "None":
            train_sampler    = None
            per_cls_weights  = None
        elif args.train_rule == "Resample":
            train_sampler   = ImbalancedDatasetSampler(train_dataset)
            per_cls_weights = None
        elif args.train_rule == "Reweight":
            train_sampler = None
            beta = 0.9999
            eff  = 1.0 - np.power(beta, cls_num_list)
            per_cls_weights = (1.0 - beta) / np.array(eff)
            per_cls_weights = per_cls_weights / per_cls_weights.sum() * NUM_CLASSES
            per_cls_weights = torch.FloatTensor(per_cls_weights).cuda(args.gpu)
        elif args.train_rule == "DRW":
            train_sampler = None
            # switch re-weighting ON at the halfway point (epoch 25 of 50)
            drw_start = args.epochs // 2
            idx  = 1 if epoch >= drw_start else 0
            betas = [0, 0.9999]
            eff   = 1.0 - np.power(betas[idx], cls_num_list)
            per_cls_weights = (1.0 - betas[idx]) / np.array(eff)
            per_cls_weights = per_cls_weights / per_cls_weights.sum() * NUM_CLASSES
            per_cls_weights = torch.FloatTensor(per_cls_weights).cuda(args.gpu)
        else:
            raise ValueError(f"Unknown train_rule: {args.train_rule}")

        # ── dataloaders (rebuilt each epoch for Resample) ─────────────
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=(train_sampler is None),
            num_workers=args.workers,
            pin_memory=True,
            sampler=train_sampler,
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=args.batch_size * 2,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=True,
        )

        criterion = build_criterion(args.loss_type, cls_num_list,
                                    per_cls_weights, args.gpu)

        # ── train ─────────────────────────────────────────────────────
        train_acc = train_one_epoch(train_loader, model, criterion,
                                    optimizer, epoch, args, log_train)

        # ── validate ──────────────────────────────────────────────────
        val_acc, _, _ = validate(val_loader, model, criterion,
                                 epoch, args, log_val, flag="val")

        is_best = val_acc > best_acc1
        best_acc1 = max(val_acc, best_acc1)
        print(f"Best Val Acc@1 so far: {best_acc1:.3f}\n")

        save_checkpoint(args, {
            "epoch":      epoch + 1,
            "arch":       "resnet50",
            "state_dict": model.state_dict(),
            "best_acc1":  best_acc1,
            "optimizer":  optimizer.state_dict(),
        }, is_best)

    log_train.close()
    log_val.close()

    # ════════════════════════════════════════════════════════════════════
    # FINAL TEST SET INFERENCE
    # ════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 72)
    print("  LOADING BEST CHECKPOINT FOR TEST INFERENCE")
    print("=" * 72)

    best_ckpt_path = os.path.join(
        args.root_model, args.store_name, "ckpt.best.pth.tar"
    )
    if os.path.isfile(best_ckpt_path):
        ckpt = torch.load(best_ckpt_path, map_location="cuda:0")
        model.load_state_dict(ckpt["state_dict"])
        print(f"Loaded best checkpoint from epoch {ckpt['epoch']}")
    else:
        print("Best checkpoint not found — using final epoch weights.")

    # Use test set (which has labels via test.csv if it has 'diagnosis')
    # If test.csv has NO labels, we fall back to the held-out val split
    if test_dataset.has_labels:
        inference_dataset = test_dataset
        inference_loader  = torch.utils.data.DataLoader(
            inference_dataset,
            batch_size=args.batch_size * 2,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=True,
        )
        print("\nRunning inference on test.csv (has labels)…")

        # build a dummy criterion for val call (CE, no weighting)
        dummy_criterion = nn.CrossEntropyLoss().cuda(args.gpu)
        _, all_preds, all_targets = validate(
            inference_loader, model, dummy_criterion,
            epoch=0, args=args, log=None, flag="test"
        )
        print_full_metrics(all_targets, all_preds)
    else:
        # test.csv has no labels → evaluate on the held-out val split
        print("\ntest.csv has no 'diagnosis' column → evaluating on validation split…")
        dummy_criterion = nn.CrossEntropyLoss().cuda(args.gpu)
        val_loader_final = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=args.batch_size * 2,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=True,
        )
        _, all_preds, all_targets = validate(
            val_loader_final, model, dummy_criterion,
            epoch=0, args=args, log=None, flag="val_final"
        )
        print_full_metrics(all_targets, all_preds)

    print("\nDone!")


if __name__ == "__main__":
    main()
