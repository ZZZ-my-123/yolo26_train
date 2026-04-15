
import os
import json
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.sam import Predictor as SAMPredictor

import hashlib

import logging
logging.getLogger("ultralytics").setLevel(logging.WARNING)

# =========================================================
#  YOLO-World + SAM / SAM2（Ultralytics Predictor）实例分割
#  - segment_all_instances(): 检测图中所有类别与实例，并输出每个实例 mask
#  - 返回 instances(list) + overlay_bgr(可点击选择)
# =========================================================

# COCO-80 类别（用于 YOLO-World 的 set_classes）
COCO80 = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
    "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
    "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle",
    "wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange",
    "broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed",
    "dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven",
    "toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
]

# 全局缓存（避免每次重新加载模型）
_YOLO_WORLD = None
_SAM_PRED = None


def _load_yolo_world():
    global _YOLO_WORLD
    if _YOLO_WORLD is None:
        weights = os.environ.get("YOLO_WORLD_WEIGHTS", "yolov8s-world.pt")
        _YOLO_WORLD = YOLO(weights)
        # 检测全部 COCO80 类别（也可自行改为自定义 prompt 列表）
        try:
            _YOLO_WORLD.set_classes(COCO80)
        except Exception:
            # 某些版本 YOLO-World 可能不需要 set_classes
            pass
    return _YOLO_WORLD


def _load_sam_predictor():
    global _SAM_PRED
    if _SAM_PRED is None:
        # 你可以用环境变量 SAM_WEIGHTS 指定 sam2_b.pt / sam_b.pt 等
        sam_weights = os.environ.get("SAM_WEIGHTS", "sam_b.pt")
        overrides = dict(
            task="segment",
            mode="predict",
            model=sam_weights,
            conf=0.01,
            save=False,
            verbose=False
        )
        _SAM_PRED = SAMPredictor(overrides=overrides)
    return _SAM_PRED


def _to_bgr(image_or_path):
    if isinstance(image_or_path, str):
        bgr = cv2.imread(image_or_path)
        if bgr is None:
            raise ValueError(f"Failed to read image: {image_or_path}")
        return bgr
    if isinstance(image_or_path, np.ndarray):
        return image_or_path
    raise TypeError("image_or_path must be a path(str) or a BGR numpy.ndarray")


def _draw_instance_overlay(bgr, instances, alpha=0.45):
    """在图上画 mask + bbox + id/cls/conf"""
    if bgr is None:
        return None
    vis = bgr.copy()

    def color_for_id(i):
        # 稳定的伪随机颜色（不依赖运行顺序）
        h = hashlib.md5(str(i).encode("utf-8")).hexdigest()
        r = int(h[0:2], 16)
        g = int(h[2:4], 16)
        b = int(h[4:6], 16)
        return (b, g, r)

    for inst in instances:
        mask = inst["mask"]
        x1, y1, x2, y2 = [int(v) for v in inst["bbox"]]
        cid = int(inst["id"])
        c = color_for_id(cid)

        # mask overlay
        if mask is not None:
            colored = np.zeros_like(vis, dtype=np.uint8)
            colored[:] = c
            m = mask.astype(bool)
            vis[m] = (vis[m] * (1 - alpha) + colored[m] * alpha).astype(np.uint8)

        # bbox + label
        cv2.rectangle(vis, (x1, y1), (x2, y2), c, 2)
        label = f"id={cid} {inst['cls']} {inst['conf']:.2f}"
        cv2.putText(vis, label, (x1, max(0, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2, cv2.LINE_AA)
    return vis


def segment_all_instances(image_or_path, out_dir="seg_out", det_conf_thres=0.25, max_instances=50):
    """
    检测图中所有类别与实例（YOLO-World），并用 SAM/SAM2 对每个 bbox 做精细分割。
    返回：
      - instances: list[dict]，每个 dict 包含 id/cls/conf/bbox/mask/area
      - overlay_bgr: 带 bbox+mask 的可视化图（用于点击选择）
    同时会在 out_dir 下保存：
      - overlay.png
      - instances.json
      - mask_idXX_class.png（每个实例一个 mask）
    """
    os.makedirs(out_dir, exist_ok=True)

    yolo = _load_yolo_world()
    sam = _load_sam_predictor()

    bgr = _to_bgr(image_or_path)
    # YOLO-World 推理（BGR 直接可用）
    yres = yolo.predict(bgr, conf=det_conf_thres, verbose=False)
    r0 = yres[0]
    boxes = getattr(r0, "boxes", None)
    names = getattr(r0, "names", {})

    detections = []
    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            conf = float(box.conf.item())
            cls_id = int(box.cls.item())
            cls_name = names.get(cls_id, str(cls_id))
            xyxy = box.xyxy[0].detach().cpu().numpy().tolist()
            detections.append(dict(cls=cls_name, conf=conf, bbox=xyxy))
    # 限制最大实例数（按置信度）
    detections.sort(key=lambda d: d["conf"], reverse=True)
    detections = detections[:max_instances]

    # SAM 分割：对每个 bbox 做一张 mask
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    sam.set_image(rgb)

    instances = []
    if len(detections) > 0:
        bboxes = [d["bbox"] for d in detections]
        sam_results = sam(bboxes=bboxes)

        # Ultralytics SAM Predictor: results[0].masks.data -> (N,H,W)
        masks = None
        if sam_results and sam_results[0].masks is not None:
            masks = sam_results[0].masks.data.detach().cpu().numpy()
        if masks is None:
            masks = np.zeros((len(detections), bgr.shape[0], bgr.shape[1]), dtype=np.float32)

        for i, det in enumerate(detections):
            m = masks[i]
            m = (m > 0).astype(np.uint8) * 255  # uint8 0/255
            area = int((m > 0).sum())
            inst = dict(
                id=i + 1,
                cls=det["cls"],
                conf=float(det["conf"]),
                bbox=[float(v) for v in det["bbox"]],
                mask=m,
                area=area
            )
            instances.append(inst)

            # save each mask
            mask_path = os.path.join(out_dir, f"mask_id{inst['id']:02d}_{inst['cls']}.png")
            cv2.imwrite(mask_path, m)

    overlay = _draw_instance_overlay(bgr, instances)
    if overlay is not None:
        cv2.imwrite(os.path.join(out_dir, "overlay.png"), overlay)

    # save instances meta (mask 不直接写 json，写成单独 png；这里保存路径即可)
    meta = []
    for inst in instances:
        meta.append(dict(
            id=inst["id"],
            cls=inst["cls"],
            conf=inst["conf"],
            bbox=inst["bbox"],
            area=inst["area"],
            mask_path=f"mask_id{inst['id']:02d}_{inst['cls']}.png"
        ))
    with open(os.path.join(out_dir, "instances.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return instances, overlay


# 兼容旧接口：只返回“最高置信度实例”的 mask（不建议再用）
def segment_image(image_or_path, output_mask="mask1.png"):
    instances, overlay = segment_all_instances(image_or_path, out_dir=os.path.dirname(output_mask) or "seg_out")
    if not instances:
        return None
    best = max(instances, key=lambda d: d["conf"])
    cv2.imwrite(output_mask, best["mask"])
    return best["mask"]