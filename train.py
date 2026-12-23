from __future__ import annotations

import argparse
import json
import os
import random
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import xlsxwriter
from torch.utils.data import DataLoader

from model.model import Net as CDNet
from utils.dataset import MyDataset, build_mixed_granularity_split, load_split, save_split
from utils.func import AvgMeter, clip_gradient
from utils.Loss import LossWeights, compute_training_loss
from utils.lr_scheduler import get_scheduler
from utils.metric_tool import BinarySegMetrics
from thop import profile

torch.autograd.set_detect_anomaly(False)
torch.backends.cudnn.benchmark = True
warnings.filterwarnings("ignore")


def seed_torch(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def parse_option():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batchsize", type=int, default=8)
    parser.add_argument("--trainsize", type=int, default=256)
    parser.add_argument("--data_dir", type=str, default=r"E:\3.AllData\1.CD_data\GZCD\ABLabel")
    # parser.add_argument("--data_dir", type=str, default=r"E:\3.AllData\1.CD_data\LEVIR\ABLabel")
    # parser.add_argument("--data_dir", type=str, default=r"E:\3.AllData\1.CD_data\SYSU\ABLable")

    parser.add_argument("--split_file", type=str, default="")
    parser.add_argument("--pixel_ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--method", type=str, default="cgs",
                        choices=["pixel_sup", "mixed", "pooling", "cgs"])

    parser.add_argument("--epochs", type=int, default=100, help="epoch number")
    parser.add_argument("--warmup_epoch", type=int, default=5)
    parser.add_argument("--optim", type=str, default="adamW")
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--min_lr", type=float, default=0.000001)
    parser.add_argument("--lr_scheduler", type=str, default="cosine", choices=["cosine"])
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--clip", type=float, default=0.5)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")

    parser.add_argument("--backbone", type=str, default="resnet34", choices=["resnet34"])
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lambda_pix", type=float, default=1.0)
    parser.add_argument("--lambda_img", type=float, default=0.3)
    parser.add_argument("--lambda_cg", type=float, default=0.1)
    parser.add_argument("--pooling", type=str, default="gap_gmp")
    parser.add_argument("--pool_alpha", type=float, default=0.5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output_dir", type=str, default="./output")

    opt = parser.parse_args()
    opt.output_dir = os.path.join(opt.output_dir, f"{opt.method}_{time.time_ns()}")
    return opt


def prepare_split(opt):
    if opt.split_file:
        split = load_split(opt.split_file)
        if split.get("pixel_ratio") != opt.pixel_ratio:
            raise ValueError("Split pixel_ratio does not match --pixel_ratio.")
        opt.source_split_file = str(Path(opt.split_file).resolve())
    else:
        split = build_mixed_granularity_split(opt.data_dir, opt.pixel_ratio, opt.seed)
    opt.data_dir = split.get("data_path", opt.data_dir)
    split_path = Path(opt.output_dir) / f"split_pixel_{int(opt.pixel_ratio * 100)}_seed_{opt.seed}.json"
    save_split(split, split_path)
    opt.split_file = str(split_path)
    return split

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)

def build_loader(opt, split):
    data_root = split.get("data_path", opt.data_dir)
    train_data = MyDataset(data_root, "train", samples=split["train"], trainsize=opt.trainsize)
    val_data = MyDataset(data_root, "val", samples=split["val"], trainsize=opt.trainsize)
    train_loader = DataLoader(train_data, batch_size=opt.batchsize, shuffle=True, num_workers=opt.num_workers,
        pin_memory=True, generator=torch.Generator().manual_seed(opt.seed), worker_init_fn=seed_worker)
    val_loader = DataLoader(val_data, batch_size=opt.batchsize, shuffle=False, num_workers=opt.num_workers,
        pin_memory=True, generator=torch.Generator().manual_seed(opt.seed), worker_init_fn=seed_worker)
    return train_loader, val_loader

def main(opt):
    os.makedirs(opt.output_dir, exist_ok=True)
    split = prepare_split(opt)
    opt.fusion = "ssim"
    opt.data_protocol = "all training images; pixel loss only on labeled samples"
    opt.scheduler_protocol = "step on successful optimizer updates"
    with open(Path(opt.output_dir) / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(opt), f, indent=2, ensure_ascii=False)
    train_loader, val_loader = build_loader(opt, split)
    print(f"length of training dataset: {len(train_loader.dataset)}")
    print(f"method: {opt.method}, pixel_ratio: {opt.pixel_ratio}")

    device = torch.device(opt.device if opt.device == "cpu" or torch.cuda.is_available() else "cpu")
    model = CDNet(backbone=opt.backbone, pretrained=opt.pretrained)
    print("Backbone: {}, ImageNet pretrained: {}".format(opt.backbone, opt.pretrained))

    model = model.to(device)

    if opt.optim == "adam":
        optimizer = torch.optim.Adam(model.parameters(), opt.lr, weight_decay=opt.weight_decay)
    elif opt.optim == "adamW":
        optimizer = torch.optim.AdamW(model.parameters(), opt.lr, weight_decay=opt.weight_decay)
    else:
        raise NotImplementedError

    scheduler = get_scheduler(optimizer, len(train_loader), opt)
    weights = LossWeights(
        lambda_pix=opt.lambda_pix,
        lambda_img=opt.lambda_img,
        lambda_cg=opt.lambda_cg,
        # lambda_aux=opt.lambda_aux,
        pooling=opt.pooling,
        pool_alpha=opt.pool_alpha)

    train_hook = xlsxwriter.Workbook(os.path.join(opt.output_dir, "train.xlsx"))
    train_record = train_hook.add_worksheet("train")
    val_hook = xlsxwriter.Workbook(os.path.join(opt.output_dir, "val.xlsx"))
    val_record = val_hook.add_worksheet("val")
    write_metric_header(train_record)
    write_metric_header(test_record)

    best_score = [0.0, 0]
    try:
        for epoch in range(1, opt.epochs + 1):
            tic = time.time()
            print("---------------------------------------------")
            active_method = "pixel_sup" if epoch <= opt.warmup_epoch else opt.method
            train_scores = train(train_loader, model, optimizer, scheduler, epoch, active_method, weights, device, opt)
            print("begin val")
            val_scores, best_score = val(val_loader, model, epoch, weights, device, opt, best_score)
            # if epoch >= 0:
            #     torch.save(model.state_dict(), os.path.join(opt.output_dir, f"model_{epoch}_ckpt.pth"))

            write_metric_row(train_record, epoch, train_scores)
            write_metric_row(test_record, epoch, test_scores)
            with open(Path(opt.output_dir) / "history.jsonl", "a", encoding="utf-8") as f:
                json.dump({"epoch": epoch, "active_method": active_method,
                           "train": train_scores, "val": test_scores,
                           "lr": optimizer.param_groups[0]["lr"]}, f)
                f.write("\n")
            print("epoch {}, total time {:.2f}".format(epoch, (time.time() - tic)))
    finally:
        train_hook.close()
        val_hook.close()


def train(train_loader, model, optimizer, scheduler, epoch, method, weights, device, opt):
    model.train()
    loss_record = AvgMeter()
    metric = BinarySegMetrics()
    component_sums = {key: 0.0 for key in ("loss_seg", "loss_img", "loss_cg")}
    component_counts = dict.fromkeys(component_sums, 0)
    optimizer_steps = skipped_batches = 0
    for i, pack in enumerate(train_loader, start=1):
        pack = move_to_device(pack, device)

        flops, params = profile(model, (pack["a"], pack["b"]))
        print('flops:', flops, 'params:', params)
        print('flops: %.2f M, params: %.2f M' % (flops / 1000000000.0, params / 1000000.0))

        outputs = model(pack["a"], pack["b"])
        loss, logs = compute_training_loss(outputs, pack, method, weights)
        if loss is None:
            skipped_batches += 1
            continue

        for key in component_sums:
            if key in logs:
                component_sums[key] += logs[key]
                component_counts[key] += 1

        optimizer.zero_grad()
        loss.backward()
        clip_gradient(optimizer, opt.clip)
        optimizer.step()
        optimizer_steps += 1
        scheduler.step()

        batch_size = pack["a"].shape[0]
        loss_record.update(loss, batch_size)
        metric.update(outputs["seg_logits"].detach().cpu(), pack["mask"].detach().cpu(), opt.threshold)
        if i % 200 == 0 or i == len(train_loader):
            print(
                "Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], Loss: {:.4f}".format(
                    epoch, opt.epochs, i, len(train_loader), loss_record.show()
                ))
    scores = metric.compute()
    print(f"Active method: {method}; optimizer steps: {optimizer_steps}; skipped batches: {skipped_batches}")
    # print("F1 for epoch {} is {}".format(epoch, scores["f1"]))
    # print("IoU for epoch {} is {}".format(epoch, scores["iou"]))
    # print("loss for epoch {} is {}".format(epoch, loss_record.show()))
    return {
        "precision": scores["precision"],
        "recall": scores["recall"],
        "F1": scores["f1"],
        "IoU": scores["iou"],
        "Loss": loss_record.show(),
        "active_method": method,
        "optimizer_steps": optimizer_steps,
        "skipped_batches": skipped_batches,
        **{name: component_sums[key] / component_counts[key] if component_counts[key] else None
           for name, key in (("loss_pix", "loss_seg"), ("loss_img", "loss_img"), ("loss_cg", "loss_cg"))},
    }


def val(val_loader, model, epoch, weights, device, opt, best_score):
    model.eval()
    loss_record = AvgMeter()
    metric = BinarySegMetrics()
    with torch.no_grad():
        for i, pack in enumerate(val_loader, start=1):
            pack = move_to_device(pack, device)
            outputs = model(pack["a"], pack["b"])
            loss, _ = compute_training_loss(outputs, pack, opt.method, weights)
            if loss is not None:
                batch_size = pack["a"].shape[0]
                loss_record.update(loss, batch_size)
            metric.update(outputs["seg_logits"], pack["mask"], opt.threshold)

            if i % 200 == 0 or i == len(val_loader):
                print("Epoch [{:03d}/{:03d}], Step [{:04d}/{:04d}], Loss: {:.4f}"
                      .format(epoch, opt.epochs, i, len(val_loader), loss_record.show()))

    scores = metric.compute()
    print("F1 for epoch {} is {}".format(epoch, scores["f1"]))
    print("IoU for epoch {} is {}".format(epoch, scores["iou"]))
    print("---------------------------------------------")
    if scores["f1"] > best_score[0]:
        torch.save(model.state_dict(), os.path.join(opt.output_dir, "model_best.pth"))
        # print("model saved {}!".format(os.path.join(opt.output_dir, "model_best.pth")))
        best_score[0] = scores["f1"]
        best_score[1] = epoch
    print("Current Best Score is {}".format(best_score[0]))
    print("Best Epoch is {}".format(best_score[1]))
    return {"precision": scores["precision"],
            "recall": scores["recall"],
            "F1": scores["f1"],
            "IoU": scores["iou"],
            "Loss": loss_record.show()}, best_score


def write_metric_header(sheet):
    headers = ["epoch", "Pre", "Recall", "F1", "IoU", "Loss",
               "active_method", "loss_pix", "loss_img", "loss_cg", "optimizer_steps", "skipped_batches"]
    for col, name in enumerate(headers):
        sheet.write(0, col, name)


def write_metric_row(sheet, epoch, scores):
    row = epoch
    sheet.write(row, 0, epoch)
    sheet.write(row, 1, scores["precision"])
    sheet.write(row, 2, scores["recall"])
    sheet.write(row, 3, scores["F1"])
    sheet.write(row, 4, scores["IoU"])
    sheet.write(row, 5, scores["Loss"])
    for col, key in enumerate(("active_method", "loss_pix", "loss_img", "loss_cg", "optimizer_steps", "skipped_batches"), start=6):
        sheet.write(row, col, scores.get(key) if scores.get(key) is not None else "N/A")


def move_to_device(pack, device):
    out = {}
    for k, v in pack.items():
        out[k] = v.to(device).float() if hasattr(v, "to") and k != "has_pixel_label" else v
    if hasattr(out.get("has_pixel_label"), "to"):
        out["has_pixel_label"] = out["has_pixel_label"].to(device)
    return out


if __name__ == "__main__":
    opt = parse_option()
    seed_torch(opt.seed)
    os.makedirs(opt.output_dir, exist_ok=True)
    main(opt)
