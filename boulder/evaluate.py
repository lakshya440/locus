"""Accuracy of the HF boulder detector on images it never trained on.

Data: Mirali33/mb-boulder_det (HiRISE, 500x500 chips, expert boulder boxes).
The model (Mirali33/mars-bench-boulder-detection) was trained on the `train` split; `val`
was only used for early stopping. We:
  1. choose inference scale + confidence threshold on `val` (max F1 @ IoU 0.5),
  2. report the frozen settings on the held-out `test` split.
Metrics: COCO AP50 / AP50:95 (pycocotools), precision / recall / F1 at the chosen threshold
(greedy one-to-one matching), and diameter error of matched boulders in metres.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou
import torch

from .detector import BoulderDetector, ROOT

DATA = ROOT / "data" / "mb_boulder_det" / "data"
HIRISE_M_PER_PX = 0.25  # HiRISE RED map-projected products used by the dataset


def load_split(split: str):
    if not (DATA / f"{split}-00000-of-00001.parquet").exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download("Mirali33/mb-boulder_det", f"data/{split}-00000-of-00001.parquet",
                        repo_type="dataset", local_dir=DATA.parent)
    df = pd.read_parquet(DATA / f"{split}-00000-of-00001.parquet")
    items = []
    for _, r in df.iterrows():
        img = np.array(Image.open(io.BytesIO(r.image["bytes"])).convert("L"))
        bb = r.pascal_voc_annotation["objects"]["bbox"]
        gt = np.array([[b["xmin"], b["ymin"], b["xmax"], b["ymax"]] for b in bb], dtype=float)
        items.append((r.pascal_voc_annotation["filename"], img, gt))
    return items


def match(pred_b, pred_s, gt, iou_thr=0.5):
    """Greedy, score-ordered one-to-one matching. Returns tp flags and matched pairs."""
    order = np.argsort(-pred_s)
    pred_b, pred_s = pred_b[order], pred_s[order]
    tp = np.zeros(len(pred_b), bool)
    pairs = []
    if len(gt) and len(pred_b):
        iou = box_iou(torch.tensor(pred_b), torch.tensor(gt)).numpy()
        used = np.zeros(len(gt), bool)
        for i in range(len(pred_b)):
            cand = np.where(~used & (iou[i] >= iou_thr))[0]
            if len(cand):
                j = cand[np.argmax(iou[i, cand])]
                used[j] = True; tp[i] = True; pairs.append((i, j))
    return pred_s, tp, pairs, pred_b


def prf_curve(results, iou_thr=0.5):
    S, T, n_gt = [], [], 0
    for preds, gt in results:
        s, tp, _, _ = match(preds.boxes, preds.scores, gt, iou_thr)
        S.append(s); T.append(tp); n_gt += len(gt)
    S = np.concatenate(S); T = np.concatenate(T)
    thr = np.round(np.arange(0.05, 0.96, 0.01), 2)
    rows = []
    for t in thr:
        k = S >= t
        tp = T[k].sum(); fp = k.sum() - tp; fn = n_gt - tp
        p = tp / max(tp + fp, 1); r = tp / max(n_gt, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        rows.append(dict(thr=float(t), tp=int(tp), fp=int(fp), fn=int(fn), precision=p, recall=r, f1=f1))
    return pd.DataFrame(rows)


def coco_ap(results):
    images, anns, dets = [], [], []
    aid = 1
    for i, (preds, gt) in enumerate(results):
        images.append(dict(id=i, width=500, height=500))
        for b in gt:
            w, h = b[2] - b[0], b[3] - b[1]
            anns.append(dict(id=aid, image_id=i, category_id=1, bbox=[b[0], b[1], w, h], area=w * h, iscrowd=0)); aid += 1
        for b, s in zip(preds.boxes, preds.scores):
            dets.append(dict(image_id=i, category_id=1, bbox=[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])], score=float(s)))
    gt = COCO(); gt.dataset = dict(images=images, annotations=anns, categories=[dict(id=1, name="boulder")])
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        dt = gt.loadRes(dets) if dets else COCO()
        ev = COCOeval(gt, dt, "bbox"); ev.params.maxDets = [100, 300, 1000]
        ev.evaluate(); ev.accumulate(); ev.summarize()
    return dict(AP50_95=float(ev.stats[0]), AP50=float(ev.stats[1]), AP75=float(ev.stats[2]))


def size_error(results, thr, iou_thr=0.5, m_per_px=HIRISE_M_PER_PX):
    """Diameter error of matched detections (diameter = mean of box w,h)."""
    d_pred, d_gt = [], []
    for preds, gt in results:
        k = preds.scores >= thr
        s, tp, pairs, pb = match(preds.boxes[k], preds.scores[k], gt, iou_thr)
        for i, j in pairs:
            d_pred.append(((pb[i, 2] - pb[i, 0]) + (pb[i, 3] - pb[i, 1])) / 2)
            d_gt.append(((gt[j, 2] - gt[j, 0]) + (gt[j, 3] - gt[j, 1])) / 2)
    d_pred = np.array(d_pred) * m_per_px; d_gt = np.array(d_gt) * m_per_px
    err = d_pred - d_gt
    return dict(n_matched=int(len(err)), mean_gt_diam_m=float(d_gt.mean()), bias_m=float(err.mean()),
                mae_m=float(np.abs(err).mean()), mape_pct=float(np.mean(np.abs(err) / d_gt) * 100))


def run(detector, items):
    return [(detector.predict(img), gt) for _, img, gt in items]


CONFIGS = {
    # the released HF model, preprocessing exactly as in Mars-Bench (Resize 224 + Normalize, then torchvision)
    "hf_original": dict(weights="hf", pre_resize=224, min_size=800),
    # the released HF model, native 500 px chip (no 224 downscale) - best variant found on val
    "hf_native": dict(weights="hf", pre_resize=0, min_size=800),
    # the same network fine-tuned here on the train split (boulder/finetune.py)
    "finetuned": dict(weights="finetuned"),
}


def evaluate_config(name, cfg, val, test, out):
    det = BoulderDetector(score_floor=0.01, **cfg)
    res_val, res_test = run(det, val), run(det, test)
    cv = prf_curve(res_val); thr = float(cv.loc[cv.f1.idxmax()].thr)   # operating point chosen on val only
    rep = dict(config=cfg, conf_thr_from_val=thr)
    for split, res, items in (("val", res_val, val), ("test", res_test, test)):
        c50, c30 = prf_curve(res), prf_curve(res, iou_thr=0.3)
        pick = lambda c: {k: (float(v) if not isinstance(v, str) else v) for k, v in c.loc[(c.thr - thr).abs().idxmin()].items()}
        per = []
        for (fn, _, gt), (pd_, _) in zip(items, res):
            c = prf_curve([(pd_, gt)]); r = c.loc[(c.thr - thr).abs().idxmin()]
            per.append(dict(file=fn, n_gt=len(gt), precision=float(r.precision), recall=float(r.recall), f1=float(r.f1)))
        rep[split] = dict(n_images=len(res), n_gt=int(sum(len(g) for _, g in res)), **coco_ap(res),
                          iou50=pick(c50), iou30=pick(c30), size=size_error(res, thr), per_image=per)
        c50.to_csv(out / f"pr_{name}_{split}.csv", index=False)
    return rep, res_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "eval"))
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    val, test = load_split("val"), load_split("test")
    print(f"val: {len(val)} chips / {sum(len(g) for *_, g in val)} boulders | "
          f"test (held out): {len(test)} chips / {sum(len(g) for *_, g in test)} boulders")
    report = dict(dataset="Mirali33/mb-boulder_det (HiRISE, 0.25 m/px)",
                  base_model="Mirali33/mars-bench-boulder-detection", results={})
    from PIL import ImageDraw
    for name in args.configs:
        rep, res_test = evaluate_config(name, CONFIGS[name], val, test, out)
        report["results"][name] = rep
        t = rep["test"]; r = t["iou50"]; r3 = t["iou30"]; sz = t["size"]
        print(f"\n== {name}  (conf >= {rep['conf_thr_from_val']:.2f}, chosen on val)")
        print(f"   TEST AP50={t['AP50']:.3f} AP75={t['AP75']:.3f} AP50:95={t['AP50_95']:.3f}")
        print(f"   TEST IoU>=0.5: P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} "
              f"(TP={r['tp']:.0f} FP={r['fp']:.0f} FN={r['fn']:.0f})")
        print(f"   TEST IoU>=0.3: P={r3['precision']:.3f} R={r3['recall']:.3f} F1={r3['f1']:.3f}")
        print(f"   size of matched boulders: n={sz['n_matched']} mean GT diam={sz['mean_gt_diam_m']:.2f} m, "
              f"bias={sz['bias_m']:+.2f} m, MAE={sz['mae_m']:.2f} m ({sz['mape_pct']:.0f}%)")
        thr = rep["conf_thr_from_val"]
        for (fn, img, gt), (p, _) in zip(test, res_test):
            im = Image.fromarray(img).convert("RGB").resize((1000, 1000), Image.NEAREST); d = ImageDraw.Draw(im)
            for b in gt: d.rectangle([v * 2 for v in b], outline=(0, 160, 255), width=2)
            for b, s_ in zip(p.boxes, p.scores):
                if s_ >= thr: d.rectangle([v * 2 for v in b], outline=(255, 140, 0), width=2)
            im.save(out / f"test_{name}_{Path(fn).stem}.jpg", quality=88)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\nwrote {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
