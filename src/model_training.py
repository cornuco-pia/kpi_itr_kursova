import argparse
import time
from pathlib import Path

import albumentations as A
import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from data_preparation import RellisDataset, groups, groups_dir, make_datasets, make_transforms, size, splits_dir

root = Path(__file__).parent.parent
checkpoints_dir = root / "checkpoints"
runs_dir = root / "runs"
device = "cuda"

traversable = [1, 2, 3]
not_traversable = [0, 4, 5]

models = {
    "unet_r18": lambda: smp.Unet("resnet18", encoder_weights="imagenet", classes=len(groups)),
    "segformer_b0": lambda: smp.Segformer("mit_b0", encoder_weights="imagenet", classes=len(groups)),
    "segformer_b2": lambda: smp.Segformer("mit_b2", encoder_weights="imagenet", classes=len(groups)),
}

corruptions = {
    "темно": A.ColorJitter(brightness=(0.4, 0.4), contrast=0, saturation=0, hue=0, p=1),
    "розмиття": A.MotionBlur(blur_limit=(15, 15), p=1),
    "шум": A.GaussNoise(std_range=(0.1, 0.1), p=1),
    "туман": A.RandomFog(fog_coef_range=(0.5, 0.5), p=1),
}


def build_model(name):
    return models[name]().to(device)


def class_weights():
    counts = np.zeros(256, dtype=np.int64)
    for name in (splits_dir / "train.txt").read_text().split("\n"):
        counts += np.bincount(np.array(Image.open(groups_dir / name)).ravel(), minlength=256)
    freq = counts[:len(groups)] / counts[:len(groups)].sum()
    weights = 1 / np.sqrt(freq)
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def confusion(pred, target):
    keep = target != 255
    index = target[keep] * len(groups) + pred[keep]
    return torch.bincount(index, minlength=len(groups) ** 2).reshape(len(groups), len(groups))


def metrics_from_confusion(cm):
    cm = cm.double()
    tp = cm.diag()
    iou = tp / (cm.sum(0) + cm.sum(1) - tp)
    f1 = 2 * tp / (cm.sum(0) + cm.sum(1))
    return {
        "miou": iou.nanmean().item(),
        "miou_no_bg": iou[1:].nanmean().item(),
        "danger": (cm[not_traversable][:, traversable].sum() / cm[not_traversable].sum()).item(),
        "accuracy": (tp.sum() / cm.sum()).item(),
        "iou": dict(zip(groups, iou.tolist())),
        "f1": dict(zip(groups, f1.tolist())),
        "confusion": cm.long().tolist(),
    }


def confusion_table(cm):
    cm = np.array(cm)
    share = cm / cm.sum(1, keepdims=True)
    lines = ["| справжня \\ передбачена | " + " | ".join(groups) + " |", "|---" * (len(groups) + 1) + "|"]
    for group, row in zip(groups, share):
        lines.append(f"| {group} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
    return "\n".join(lines)


def log_metrics(writer, prefix, result, step):
    for key in ["loss", "miou", "miou_no_bg", "danger", "accuracy"]:
        writer.add_scalar(f"{prefix}/{key}", result[key], step)
    for group, value in result["iou"].items():
        writer.add_scalar(f"{prefix}_iou/{group}", value, step)
    writer.add_text(f"{prefix}/confusion", confusion_table(result["confusion"]), step)


def evaluate(model, loader, loss_fn):
    model.eval()
    cm = torch.zeros(len(groups), len(groups), dtype=torch.long, device=device)
    total_loss = 0
    with torch.no_grad(), torch.autocast(device, dtype=torch.float16):
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            total_loss += loss_fn(logits, masks).item()
            cm += confusion(logits.argmax(1), masks)
    result = metrics_from_confusion(cm)
    result["loss"] = total_loss / len(loader)
    return result


def train_one_epoch(model, loader, loss_fn, optimizer, scheduler, scaler):
    model.train()
    total_loss = 0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        with torch.autocast(device, dtype=torch.float16):
            loss = loss_fn(model(images), masks)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def train(model, train_loader, val_loader, loss_fn, epochs, patience, checkpoint, writer, lr=1e-4, select="best"):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_loader))
    scaler = torch.amp.GradScaler()
    best = -1
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, scheduler, scaler)
        val = evaluate(model, val_loader, loss_fn)
        seconds = time.time() - start
        writer.add_scalar("train/loss", train_loss, epoch)
        log_metrics(writer, "val", val, epoch)
        print(f"епоха {epoch}: train loss {train_loss:.3f}, val loss {val['loss']:.3f}, "
              f"val miou {val['miou']:.3f}, небезпечна помилка {val['danger']:.3f}, {seconds:.0f} с")
        if val["miou"] > best:
            best = val["miou"]
            best_epoch = epoch
            if select == "best":
                torch.save(model.state_dict(), checkpoint)
        elif epoch - best_epoch >= patience:
            print(f"зупиняю: val miou не росте {patience} епох, найкраща епоха {best_epoch}")
            break
    if select == "last":
        torch.save(model.state_dict(), checkpoint)


def measure_speed(model, runs=100):
    model.eval()
    x = torch.randn(1, 3, *size, device=device)
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.autocast(device, dtype=torch.float16):
        for _ in range(10):
            model(x)
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(runs):
            model(x)
        torch.cuda.synchronize()
    latency = (time.time() - start) / runs
    return {
        "latency_ms": 1000 * latency,
        "fps": 1 / latency,
        "params_m": sum(p.numel() for p in model.parameters()) / 1e6,
        "gpu_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
    }


def main(name, epochs, patience, start_checkpoint, lr, weighting, seed, select):
    torch.manual_seed(seed)
    train_ds, val_ds, test_ds = make_datasets()
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=8, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=8, num_workers=8)
    test_loader = DataLoader(test_ds, batch_size=8, num_workers=8)

    weights = class_weights()
    print(dict(zip(groups, weights.numpy().round(2))))
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device) if weighting == "sqrt" else None, ignore_index=255)

    run = f"{name}_{time.strftime('%Y-%m-%d_%H-%M')}"
    checkpoints_dir.mkdir(exist_ok=True)
    checkpoint = checkpoints_dir / f"{run}.pt"
    writer = SummaryWriter(runs_dir / run)
    writer.add_text("params", f"модель {name}, lr {lr}, епох {epochs}, patience {patience}, ваги {weighting}, seed {seed}, ваги з епохи {select}")

    model = build_model(name)
    if start_checkpoint:
        model.load_state_dict(torch.load(start_checkpoint))
    if epochs > 0:
        train(model, train_loader, val_loader, loss_fn, epochs, patience, checkpoint, writer, lr, select)
        model.load_state_dict(torch.load(checkpoint))

    test = evaluate(model, test_loader, loss_fn)
    test.update(measure_speed(model))
    log_metrics(writer, "test", test, 0)
    for key in ["latency_ms", "fps", "params_m", "gpu_mb"]:
        writer.add_scalar(f"speed/{key}", test[key], 0)

    print(f"test miou {test['miou']:.3f}, без фону {test['miou_no_bg']:.3f}, небезпечна помилка {test['danger']:.3f}")
    print(f"{test['fps']:.0f} fps, {test['latency_ms']:.1f} мс, {test['params_m']:.1f} млн параметрів, {test['gpu_mb']:.0f} MB gpu")
    print({g: round(v, 3) for g, v in test["iou"].items()})

    eval_transform = make_transforms()[1]
    for corruption, transform in corruptions.items():
        loader = DataLoader(RellisDataset("test", A.Compose([transform, eval_transform])), batch_size=8, num_workers=8)
        result = evaluate(model, loader, loss_fn)
        log_metrics(writer, f"test_{corruption}", result, 0)
        print(f"{corruption}: test miou {result['miou']:.3f}, небезпечна помилка {result['danger']:.3f}")
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=models)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weights", choices=["sqrt", "none"], default="sqrt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--select", choices=["best", "last"], default="best")
    args = parser.parse_args()
    main(args.model, args.epochs, args.patience, args.checkpoint, args.lr, args.weights, args.seed, args.select)
