from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader

from model.model import Net as CDNet
from utils.dataset import MyDataset
from utils.metric_tool import BinarySegMetrics


def parse_option():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        "--model_path",
        dest="checkpoint",
        type=str,
        default=r"F:\Comparison Experiments\2.CrossGranularity\output\GZCD_5%\model_best_ckpt.pth",
    )
    parser.add_argument("--data_dir", type=str, default=r"E:\3.AllData\1.CD_data\GZCD\ABLabel")
    parser.add_argument("--batchsize", type=int, default=1)
    parser.add_argument("--trainsize", type=int, default=None)
    parser.add_argument("--backbone", type=str, default="", choices=["", "resnet34"])
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--pred_dir", type=str,
                        default=r"E:\1.Article\1.TGRS\\NG\2.GZCD")
    return parser.parse_args()


def read_train_config(checkpoint_path):
    config_path = checkpoint_path.parent / "config.json"
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def fill_args_from_config(args, config):
    args.data_dir = args.data_dir or config.get("data_dir", "")
    args.trainsize = args.trainsize if args.trainsize is not None else config.get("trainsize", 256)
    args.backbone = args.backbone or config.get("backbone", "resnet18")
    args.threshold = args.threshold if args.threshold is not None else config.get("threshold", 0.5)
    return args


def build_test_loader(args):
    if not args.data_dir:
        raise ValueError("Please provide --data_dir for testing.")
    test_data = MyDataset(args.data_dir, "test", samples=None, trainsize=args.trainsize)
    test_loader = DataLoader(
        test_data,
        batch_size=args.batchsize,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    return test_loader


def load_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    state_dict = {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

    if missing_keys:
        print("Missing keys: {}. First keys: {}".format(len(missing_keys), missing_keys[:8]))
    if unexpected_keys:
        print("Unexpected keys: {}. First keys: {}".format(len(unexpected_keys), unexpected_keys[:8]))


def move_to_device(batch, device):
    return {
        key: value.to(device).float() if key in ["a", "b", "mask"] else value
        for key, value in batch.items()
    }


def save_predictions(logits, names, threshold, pred_dir):
    pred_dir.mkdir(parents=True, exist_ok=True)
    probs = torch.sigmoid(logits.detach().cpu())
    preds = (probs >= threshold).to(torch.uint8).numpy() * 255
    for index, name in enumerate(names):
        save_name = Path(name).name
        Image.fromarray(preds[index, 0]).save(pred_dir / save_name)


def evaluate(model, test_loader, device, threshold, pred_dir=None):
    model.eval()
    metric = BinarySegMetrics()

    with torch.no_grad():
        for step, batch in enumerate(test_loader, start=1):
            batch = move_to_device(batch, device)
            outputs = model(batch["a"], batch["b"])
            metric.update(outputs["seg_logits"], batch["mask"], threshold)

            if pred_dir is not None:
                save_predictions(outputs["seg_logits"], batch["name"], threshold, pred_dir)

            if step % 100 == 0 or step == len(test_loader):
                print("Test Step [{:04d}/{:04d}]".format(step, len(test_loader)))

    return metric.compute()


def save_metrics(scores, args, checkpoint_path):
    metrics_file = checkpoint_path.parent / "test_metrics_bs{}_thr{:.2f}.json".format(
        args.batchsize, args.threshold)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint": str(checkpoint_path),
        "data_dir": args.data_dir,
        "batchsize": args.batchsize,
        "trainsize": args.trainsize,
        "backbone": args.backbone,
        "threshold": args.threshold,
        "precision": scores["precision"],
        "recall": scores["recall"],
        "f1": scores["f1"],
        "iou": scores["iou"],
        "acc": scores["acc"],
    }
    with metrics_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return metrics_file


def main():
    args = parse_option()
    checkpoint_path = Path(args.checkpoint).resolve()
    config = read_train_config(checkpoint_path)
    args = fill_args_from_config(args, config)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    test_loader = build_test_loader(args)

    model = CDNet(backbone=args.backbone, pretrained=False).to(device)
    load_checkpoint(model, checkpoint_path, device)

    pred_dir = Path(args.pred_dir) if args.pred_dir else None
    scores = evaluate(
        model,
        test_loader,
        device,
        threshold=args.threshold,
        pred_dir=pred_dir,
    )
    metrics_file = save_metrics(scores, args, checkpoint_path)

    print("---------------------------------------------")
    print("Precision: {:.6f}".format(scores["precision"]))
    print("Recall:    {:.6f}".format(scores["recall"]))
    print("F1:        {:.6f}".format(scores["f1"]))
    print("IoU:       {:.6f}".format(scores["iou"]))
    print("Acc:       {:.6f}".format(scores["acc"]))
    print("Metrics saved to {}".format(metrics_file))
    if pred_dir is not None:
        print("Predictions saved to {}".format(pred_dir))


if __name__ == "__main__":
    main()
