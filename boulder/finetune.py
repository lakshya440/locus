"""Fine-tune the HF boulder detector (Mirali33/mars-bench-boulder-detection).

Changes vs. the released model (which was trained with a *frozen* backbone on 224 px resizes):
  * native 500 px input, upsampled 2x by torchvision (min_size=1000) - boulders are 4-20 px
  * smaller anchors (8..128 px) matched to boulder sizes
  * full backbone training (layers 2-4 + FPN + heads)
  * augmentation: flips, 90-degree rotations (any sun azimuth), brightness/contrast/gamma
Model selection uses val AP50. The test split is never touched here.
"""
from __future__ import annotations

import argparse
import random
import time

import numpy as np
import torch

from .detector import (DEFAULT_CKPT, FINETUNED_CKPT, Detections, _safe_load, build_model,
                       ensure_checkpoint, pick_device)
from .evaluate import coco_ap, load_split, prf_curve

ANCHORS = (8, 16, 32, 64, 128)
MIN_SIZE = 1000      # inference: 500 px chip -> 1000 px (2x)
CROP = 256           # training: random 256 px crops -> 512 px (same 2x scale), ~3.5x faster
CROPS_PER_IMAGE = 4


def random_crop(img, boxes, rng, size=CROP):
    H, W = img.shape
    y = rng.randrange(0, H - size + 1); x = rng.randrange(0, W - size + 1)
    c = (boxes[:, :2] + boxes[:, 2:]) / 2
    k = (c[:, 0] >= x) & (c[:, 0] < x + size) & (c[:, 1] >= y) & (c[:, 1] < y + size)
    b = boxes[k] - [x, y, x, y]
    b = np.clip(b, 0, size)
    return img[y:y + size, x:x + size], b


def augment(img: np.ndarray, boxes: np.ndarray, rng: random.Random):
    H, W = img.shape
    b = boxes.copy()
    if rng.random() < 0.5:
        img = img[:, ::-1]; b[:, [0, 2]] = W - b[:, [2, 0]]
    if rng.random() < 0.5:
        img = img[::-1, :]; b[:, [1, 3]] = H - b[:, [3, 1]]
    k = rng.randrange(4)
    for _ in range(k):  # rotate 90 deg counter-clockwise: (x,y) -> (y, W-x)
        H, W = img.shape
        img = np.rot90(img)
        b = np.stack([b[:, 1], W - b[:, 2], b[:, 3], W - b[:, 0]], 1)
    f = img.astype(np.float32) / 255.0
    f = np.clip((f - 0.5) * rng.uniform(0.7, 1.4) + 0.5 + rng.uniform(-0.12, 0.12), 0, 1)
    f = f ** rng.uniform(0.7, 1.5)
    return (f * 255).astype(np.uint8), b


def to_tensor(img):
    t = torch.from_numpy(np.ascontiguousarray(img)).float()[None] / 255.0
    return t.repeat(3, 1, 1)


@torch.inference_mode()
def evaluate(model, items, device):
    model.eval(); res = []
    model.transform.min_size, model.transform.max_size = (MIN_SIZE,), MIN_SIZE
    for _, img, gt in items:
        o = model([to_tensor(img).to(device)])[0]
        res.append((Detections(o["boxes"].cpu().numpy(), o["scores"].cpu().numpy()), gt))
    model.transform.min_size, model.transform.max_size = (2 * CROP,), 2 * CROP
    c = prf_curve(res)
    return coco_ap(res)["AP50"], float(c.f1.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed); rng = random.Random(args.seed)

    device = pick_device()
    train, val = load_split("train"), load_split("val")
    sd = _safe_load(ensure_checkpoint(DEFAULT_CKPT))["state_dict"]
    sd = {k.removeprefix("model."): v for k, v in sd.items()}
    model = build_model(min_size=MIN_SIZE, max_size=MIN_SIZE, anchor_sizes=ANCHORS)
    model.load_state_dict(sd, strict=True)
    model.roi_heads.fg_bg_sampler.batch_size_per_image = 512
    model.rpn.fg_bg_sampler.batch_size_per_image = 512
    for n, p in model.backbone.body.named_parameters():   # freeze stem + layer1 only
        p.requires_grad = n.startswith(("layer2", "layer3", "layer4"))
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    model.transform.min_size, model.transform.max_size = (2 * CROP,), 2 * CROP
    steps_per_epoch = (len(train) * CROPS_PER_IMAGE + args.batch - 1) // args.batch
    total = args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.1)

    ap50, f1 = evaluate(model, val, device)
    print(f"epoch 0 (HF weights, new preprocessing): val AP50={ap50:.3f} F1={f1:.3f}", flush=True)
    best = -1
    FINETUNED_CKPT.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); losses = []
        order = list(range(len(train))) * CROPS_PER_IMAGE; rng.shuffle(order)
        for i in range(0, len(order), args.batch):
            imgs, tgts = [], []
            for j in order[i:i + args.batch]:
                _, img, gt = train[j]
                im, b = augment(img, gt, rng)
                im, b = random_crop(im, b, rng)
                b = b[(b[:, 2] - b[:, 0] >= 1) & (b[:, 3] - b[:, 1] >= 1)]
                imgs.append(to_tensor(im).to(device))
                tgts.append(dict(boxes=torch.tensor(b, dtype=torch.float32, device=device),
                                 labels=torch.ones(len(b), dtype=torch.int64, device=device)))
            loss = sum(model(imgs, tgts).values())
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step(); sched.step(); losses.append(loss.item())
        msg = f"epoch {ep:3d} loss={np.mean(losses):.3f} ({time.time() - t0:.0f}s)"
        if ep % 3 == 0 or ep == args.epochs:
            ap50, f1 = evaluate(model, val, device)
            msg += f"  val AP50={ap50:.3f} F1={f1:.3f}"
            if ap50 > best:
                best = ap50
                torch.save(dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                                min_size=MIN_SIZE, anchor_sizes=list(ANCHORS), epoch=ep, val_AP50=ap50,
                                base="Mirali33/mars-bench-boulder-detection"), FINETUNED_CKPT)
                msg += "  *saved*"
        print(msg, flush=True)
    print(f"best val AP50={best:.3f} -> {FINETUNED_CKPT}")


if __name__ == "__main__":
    main()
