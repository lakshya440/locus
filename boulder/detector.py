"""Boulder detector: Mirali33/mars-bench-boulder-detection (torchvision Faster R-CNN R50-FPN).

The checkpoint is a PyTorch-Lightning pickle. It is loaded with ``weights_only=True`` and an
explicit allowlist of the (audited) OmegaConf/collection classes it references, so no
arbitrary code from the file is executed.
"""
from __future__ import annotations

import collections
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.ops import nms

HF_REPO = "Mirali33/mars-bench-boulder-detection"
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = ROOT / "models" / "marsbench_boulder" / "model.ckpt"
FINETUNED_CKPT = ROOT / "models" / "finetuned" / "boulder_frcnn_ft.pt"
_IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def _safe_load(path: Path) -> dict:
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.dictconfig import DictConfig
    from omegaconf.listconfig import ListConfig
    from omegaconf.nodes import AnyNode

    allow = [dict, list, int, collections.OrderedDict, collections.defaultdict,
             ContainerMetadata, Metadata, DictConfig, ListConfig, AnyNode, typing.Any]
    with torch.serialization.safe_globals(allow):
        return torch.load(path, map_location="cpu", weights_only=True)


def ensure_checkpoint(path: Path = DEFAULT_CKPT) -> Path:
    if not path.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download(HF_REPO, "model.ckpt", local_dir=path.parent)
    return path


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(min_size=800, max_size=1333, score_floor=0.05, detections_per_img=1000,
                anchor_sizes=None):
    kw = {}
    if anchor_sizes:  # same 3 aspect ratios per location -> RPN head shapes unchanged
        from torchvision.models.detection.anchor_utils import AnchorGenerator
        kw["rpn_anchor_generator"] = AnchorGenerator(tuple((a,) for a in anchor_sizes),
                                                     ((0.5, 1.0, 2.0),) * len(anchor_sizes))
    return fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=2, **kw,
                                   min_size=min_size, max_size=max_size,
                                   box_score_thresh=score_floor,
                                   box_detections_per_img=detections_per_img,
                                   rpn_pre_nms_top_n_test=3000, rpn_post_nms_top_n_test=2000)


def suppress_nested(B: torch.Tensor, S: torch.Tensor, frac: float = 0.7):
    """Drop a box when >= frac of the smaller box's area overlaps a higher-scoring box.
    Plain NMS keeps a small box nested inside a large one (low IoU), double-counting a boulder."""
    order = torch.argsort(S, descending=True); B, S = B[order], S[order]
    if len(B) == 0:
        return B, S
    x1 = torch.maximum(B[:, None, 0], B[None, :, 0]); y1 = torch.maximum(B[:, None, 1], B[None, :, 1])
    x2 = torch.minimum(B[:, None, 2], B[None, :, 2]); y2 = torch.minimum(B[:, None, 3], B[None, :, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    ratio = inter / torch.minimum(area[:, None], area[None, :]).clamp(min=1e-6)
    keep = torch.ones(len(B), dtype=torch.bool)
    for i in range(len(B)):
        if keep[i]:
            dup = (ratio[i] >= frac); dup[: i + 1] = False
            keep &= ~dup
    return B[keep], S[keep]


@dataclass
class Detections:
    boxes: np.ndarray   # (N,4) x1,y1,x2,y2 in pixels of the full image
    scores: np.ndarray  # (N,)


class BoulderDetector:
    """weights="hf":        the Hugging Face checkpoint with its exact Mars-Bench preprocessing
                           (albumentations Resize(224) + ImageNet Normalize, then torchvision's
                           own transform: resize to min_size=800 + a second normalisation).
       weights="finetuned": the same network fine-tuned here (models/finetuned), native-resolution
                           input with torchvision's standard normalisation.
    """

    def __init__(self, weights: str = "hf", ckpt: Path | None = None, device: torch.device | None = None,
                 min_size: int = 800, max_size: int = 1333, score_floor: float = 0.05,
                 detections_per_img: int = 1000, pre_resize: int | None = None):
        self.weights = weights
        anchor_sizes = None
        if weights == "hf":
            sd = _safe_load(ensure_checkpoint(ckpt or DEFAULT_CKPT))["state_dict"]
            sd = {k.removeprefix("model."): v for k, v in sd.items()}
            self.prenorm = True
            self.pre_resize = 224 if pre_resize is None else (pre_resize or None)
        elif weights == "finetuned":
            ck = torch.load(ckpt or FINETUNED_CKPT, map_location="cpu", weights_only=True)
            sd = ck["state_dict"]; min_size = int(ck.get("min_size", min_size))
            max_size = max(max_size, min_size)
            anchor_sizes = tuple(int(a) for a in ck["anchor_sizes"]) if "anchor_sizes" in ck else None
            self.prenorm = False
            self.pre_resize = pre_resize or None
        else:
            raise ValueError(weights)
        m = build_model(min_size=min_size, max_size=max_size, score_floor=score_floor,
                        detections_per_img=detections_per_img, anchor_sizes=anchor_sizes)
        m.load_state_dict(sd, strict=True)
        self.model = m.eval()
        self.device = device or pick_device()
        self.model.to(self.device)

    def _to_tensor(self, img: np.ndarray) -> torch.Tensor:
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, axis=2)
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        if self.pre_resize:
            t = torch.nn.functional.interpolate(t[None], size=(self.pre_resize, self.pre_resize),
                                                mode="bilinear", align_corners=False)[0]
        if self.prenorm:
            t = (t - _IMNET_MEAN) / _IMNET_STD
        return t

    def _unscale(self, boxes: torch.Tensor, h: int, w: int) -> torch.Tensor:
        if self.pre_resize:
            boxes = boxes.clone()
            boxes[:, [0, 2]] *= w / self.pre_resize
            boxes[:, [1, 3]] *= h / self.pre_resize
        return boxes

    @torch.inference_mode()
    def predict(self, img: np.ndarray) -> Detections:
        """Run on a single image tile (H,W) or (H,W,3) uint8."""
        out = self.model([self._to_tensor(img).to(self.device)])[0]
        b = self._unscale(out["boxes"].cpu(), *img.shape[:2])
        return Detections(b.numpy(), out["scores"].cpu().numpy())

    @torch.inference_mode()
    def predict_tiled(self, img: np.ndarray, tile: int = 500, overlap: int = 64,
                      batch: int = 4, nms_iou: float = 0.4, progress=False, nested: bool = True) -> Detections:
        """Sliding-window inference over a large image, merged with NMS.

        tile=500 matches the 500x500 HiRISE chips the model was trained on.
        """
        H, W = img.shape[:2]
        step = tile - overlap
        ys = list(range(0, max(H - tile, 0) + 1, step)) or [0]
        xs = list(range(0, max(W - tile, 0) + 1, step)) or [0]
        if ys[-1] + tile < H: ys.append(H - tile)
        if xs[-1] + tile < W: xs.append(W - tile)
        origins = [(y, x) for y in ys for x in xs]
        all_b, all_s = [], []
        for i in range(0, len(origins), batch):
            chunk = origins[i:i + batch]
            tens = [self._to_tensor(img[y:y + tile, x:x + tile]).to(self.device) for y, x in chunk]
            outs = self.model(tens)
            for (y, x), o in zip(chunk, outs):
                b = self._unscale(o["boxes"].cpu(), tile, tile)
                s = o["scores"].cpu()
                # drop boxes cut by an interior tile edge (they are re-detected in the neighbour)
                m = 8
                keep = torch.ones(len(b), dtype=torch.bool)
                if x > 0: keep &= b[:, 0] > m
                if y > 0: keep &= b[:, 1] > m
                if x + tile < W: keep &= b[:, 2] < tile - m
                if y + tile < H: keep &= b[:, 3] < tile - m
                b, s = b[keep], s[keep]
                b[:, [0, 2]] += x
                b[:, [1, 3]] += y
                all_b.append(b); all_s.append(s)
            done = min(i + batch, len(origins))
            if callable(progress):
                progress(done, len(origins))
            elif progress and (i // batch) % 20 == 0:
                print(f"  tiles {done}/{len(origins)}", flush=True)
        if not all_b:
            return Detections(np.zeros((0, 4)), np.zeros(0))
        B = torch.cat(all_b); S = torch.cat(all_s)
        k = nms(B, S, nms_iou)
        B, S = B[k], S[k]
        if nested:  # boulders: drop small boxes inside bigger ones. Craters keep them (nested craters are real).
            B, S = suppress_nested(B, S)
        return Detections(B.numpy(), S.numpy())
