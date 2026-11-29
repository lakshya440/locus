"""Train a lunar crater detector (Faster R-CNN R50-FPN) on Darshleen01/crater-boulder-moon-coco-format-small.

Despite its name, that dataset has a single category (0 = crater); there is no separate
"crater-boulder" class, so this model detects craters only. Boulders stay with the boulder model.

  python -m boulder.train_craters --minutes 45        # -> models/craters/crater_frcnn.pt

Protocol (same as the boulder model): train on `train`, pick the checkpoint on `validation`,
report `test` once at the end. The test split comes from a different source (Roboflow "Lunar_A"
chips), so it also measures how well the model transfers.
Initialised from the fine-tuned boulder checkpoint (grey-scale planetary imagery), with anchors
16-256 px because craters in these chips are ~10-200 px across.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .detector import FINETUNED_CKPT, ROOT, Detections, build_model, pick_device
from .evaluate import coco_ap, prf_curve
from .finetune import augment

REPO = "Darshleen01/crater-boulder-moon-coco-format-small"
DATA = ROOT / "data" / "craters"
CKPT = ROOT / "models" / "craters" / "crater_frcnn.pt"
ANCHORS = (16, 32, 64, 128, 256)
CROP = 384
MIN_SIZE = 640           # inference size for a 640 px tile (native scale)


PARQUET = "https://huggingface.co/api/datasets/" + REPO + "/parquet/default/{split}/0.parquet"


def download(tries: int = 6):
    """One Parquet file per split (HF's auto-conversion); far faster than 10k loose files."""
    import shutil
    import ssl
    import urllib.request

    import certifi
    DATA.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        dst = DATA / f"{split}.parquet"
        if dst.exists():
            continue
        for i in range(tries):
            try:
                req = urllib.request.Request(PARQUET.format(split=split), headers={"User-Agent": "locus/1.0"})
                ctx = ssl.create_default_context(cafile=certifi.where())   # python.org macOS builds lack CA certs
                with urllib.request.urlopen(req, timeout=120, context=ctx) as r, open(dst.with_suffix(".part"), "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 22)
                dst.with_suffix(".part").rename(dst)
                print(f"downloaded {split}: {dst.stat().st_size / 1e6:.0f} MB", flush=True)
                break
            except Exception as e:
                print(f"{split} attempt {i + 1} failed: {e}", flush=True)
                time.sleep(5 * (i + 1))
        else:
            raise RuntimeError(f"could not download {split}")


def load_split(split: str, limit: int | None = None, seed: int = 0):
    import pandas as pd
    df = pd.read_parquet(DATA / f"{split}.parquet")
    if limit and len(df) > limit:
        df = df.sample(n=limit, random_state=seed)
    items = []
    for _, r in df.iterrows():
        img = np.array(Image.open(io.BytesIO(r["image"]["bytes"])).convert("L"))
        bb = r["objects"]["bbox"]
        b = np.array([list(x) for x in bb], np.float32).reshape(-1, 4) if len(bb) else np.zeros((0, 4), np.float32)
        b[:, 2:] += b[:, :2]                       # COCO xywh -> xyxy
        b = b[(b[:, 2] - b[:, 0] >= 2) & (b[:, 3] - b[:, 1] >= 2)]
        items.append((str(r.get("image_id", len(items))), img, b))
    return items


def to_tensor(img):
    return torch.from_numpy(np.ascontiguousarray(img)).float()[None].repeat(3, 1, 1) / 255.0


def crop(img, b, rng, size=CROP):
    H, W = img.shape
    if H <= size and W <= size:
        return img, b
    y = rng.randrange(0, H - size + 1); x = rng.randrange(0, W - size + 1)
    c = (b[:, :2] + b[:, 2:]) / 2
    k = (c[:, 0] >= x) & (c[:, 0] < x + size) & (c[:, 1] >= y) & (c[:, 1] < y + size)
    return img[y:y + size, x:x + size], np.clip(b[k] - [x, y, x, y], 0, size)


@torch.inference_mode()
def evaluate(model, items, device, thr: float | None = None):
    """AP via COCO; P/R/F1 at `thr` when given (frozen from validation), else at the best-F1 threshold."""
    model.eval()
    model.transform.min_size, model.transform.max_size = (MIN_SIZE,), MIN_SIZE
    res = []
    for _, img, gt in items:
        o = model([to_tensor(img).to(device)])[0]
        res.append((Detections(o["boxes"].cpu().numpy(), o["scores"].cpu().numpy()), gt))
    model.transform.min_size, model.transform.max_size = (CROP,), CROP
    c = prf_curve(res)
    best = c.loc[c.f1.idxmax()] if thr is None else c.loc[(c.thr - thr).abs().idxmin()]
    return dict(**coco_ap(res), f1=float(best.f1), precision=float(best.precision),
                recall=float(best.recall), threshold=float(best.thr) if "thr" in c else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=45, help="training time budget")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--val-n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed); rng = random.Random(a.seed)

    download()
    train = load_split("train"); val = load_split("validation", a.val_n, a.seed)
    print(f"train {len(train)} images, val {len(val)}", flush=True)

    device = pick_device()
    model = build_model(min_size=CROP, max_size=CROP, anchor_sizes=ANCHORS, detections_per_img=500)
    init = "COCO-free random"
    if FINETUNED_CKPT.exists():   # backbone/FPN/heads from the lunar-tuned boulder model (same shapes)
        sd = torch.load(FINETUNED_CKPT, map_location="cpu", weights_only=True)["state_dict"]
        model.load_state_dict(sd, strict=True); init = "boulder fine-tune"
    model.roi_heads.fg_bg_sampler.batch_size_per_image = 512
    for n, p in model.backbone.body.named_parameters():
        p.requires_grad = n.startswith(("layer2", "layer3", "layer4"))
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=1e-4)

    # time-budgeted cosine schedule: estimate steps from the first 20 steps
    budget = a.minutes * 60; t_start = time.time(); step = 0; best = -1.0; losses = []
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    order = []; total_steps = None; next_eval = None
    while True:
        if not order:
            order = list(range(len(train))); rng.shuffle(order)
        model.train()
        imgs, tgts = [], []
        for _ in range(a.batch):
            _, img, gt = train[order.pop()] if order else train[rng.randrange(len(train))]
            im, b = augment(img, gt, rng)
            im, b = crop(im, b, rng)
            b = b[(b[:, 2] - b[:, 0] >= 2) & (b[:, 3] - b[:, 1] >= 2)]
            imgs.append(to_tensor(im).to(device))
            tgts.append(dict(boxes=torch.tensor(b, dtype=torch.float32, device=device).reshape(-1, 4),
                             labels=torch.ones(len(b), dtype=torch.int64, device=device)))
        loss = sum(model(imgs, tgts).values())
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 10.0); opt.step()
        losses.append(loss.item()); step += 1
        el = time.time() - t_start
        if step == 20:
            total_steps = int(budget / (el / 20) * 0.85)   # leave time for evaluation
            next_eval = total_steps // 4
            print(f"~{el / 20:.2f}s/step -> {total_steps} steps", flush=True)
        if total_steps:
            for g in opt.param_groups:
                g["lr"] = a.lr * 0.5 * (1 + np.cos(np.pi * min(1.0, step / total_steps)))
        if step % 100 == 0:
            print(f"step {step} loss={np.mean(losses[-100:]):.3f} ({el / 60:.1f} min)", flush=True)
        done = total_steps and step >= total_steps
        if total_steps and (step >= next_eval or done):
            r = evaluate(model, val, device)
            msg = f"step {step}: val AP50={r['AP50']:.3f} F1={r['f1']:.3f}"
            if r["AP50"] > best:
                best = r["AP50"]
                torch.save(dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                                min_size=MIN_SIZE, anchor_sizes=list(ANCHORS), step=step, val=r,
                                classes=["crater"], dataset=REPO, init=init), CKPT)
                msg += "  *saved*"
            print(msg, flush=True)
            next_eval += total_steps // 4
        if done:
            break

    # final, one-off test evaluation of the selected checkpoint
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["state_dict"]); model.to(device)
    test = load_split("test")
    r = evaluate(model, test, device, thr=ck["val"]["threshold"])   # threshold frozen from validation
    ck["test"] = r; torch.save(ck, CKPT)
    out = ROOT / "outputs" / "eval" / "craters.json"; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(dataset=REPO, init=init, val=ck["val"], test=r, test_images=len(test),
                                   test_craters=int(sum(len(g) for _, _, g in test))), indent=2))
    print(f"TEST AP50={r['AP50']:.3f} F1={r['f1']:.3f} P={r['precision']:.2f} R={r['recall']:.2f} -> {CKPT}", flush=True)


if __name__ == "__main__":
    main()
