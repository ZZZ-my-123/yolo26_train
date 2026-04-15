import cv2
import numpy as np
import gc
import torch
from ultralytics import YOLO
from ultralytics.models.sam import Predictor as SAMPredictor
import logging

# 禁用 Ultralytics 的日志输出
logging.getLogger("ultralytics").setLevel(logging.WARNING)

# -----------------------------
# Global model caches
# -----------------------------
_SAM_PREDICTOR = None
_YOLO_MODEL_CACHE = {}


# -----------------------------
# Basic helpers
# -----------------------------
def _read_bgr_image(image_or_path):
    """
    image_or_path: str(path) or BGR np.ndarray
    return: uint8 BGR image
    """
    if isinstance(image_or_path, str):
        bgr_img = cv2.imread(image_or_path)
        if bgr_img is None:
            raise ValueError(f"Failed to read image from path: {image_or_path}")
    else:
        bgr_img = image_or_path.copy()

    if bgr_img.dtype != np.uint8:
        bgr_img = np.clip(bgr_img, 0, 255).astype(np.uint8)

    return bgr_img


def choose_model():
    """Initialize SAM predictor with proper parameters."""
    model_weight = 'mobile_sam.pt'
    overrides = dict(
        task='segment',
        mode='predict',
        model=model_weight,
        conf=0.25,
        save=False,
    )
    return SAMPredictor(overrides=overrides)


def get_sam_predictor():
    """Load SAM predictor once and reuse it."""
    global _SAM_PREDICTOR
    if _SAM_PREDICTOR is None:
        _SAM_PREDICTOR = choose_model()
    return _SAM_PREDICTOR


def set_classes(model, target_class):
    """Set YOLO-World model to detect specific class."""
    model.set_classes([target_class])


def get_yolo_model(target_class=None):
    """
    Cache YOLO-World models.
    - target_class is None: full default vocabulary
    - otherwise: cache one model per target class
    """
    key = "__all__" if target_class is None else str(target_class).strip().lower()
    if key not in _YOLO_MODEL_CACHE:
        model = YOLO("yolov8s-world.pt")
        if target_class:
            set_classes(model, target_class)
        _YOLO_MODEL_CACHE[key] = model
    return _YOLO_MODEL_CACHE[key]


def release_vision_model_caches():
    """Release cached YOLO/SAM models so GraspNet can reclaim GPU memory."""
    global _SAM_PREDICTOR, _YOLO_MODEL_CACHE

    sam_obj = _SAM_PREDICTOR
    _SAM_PREDICTOR = None
    if sam_obj is not None:
        try:
            if hasattr(sam_obj, "model") and hasattr(sam_obj.model, "to"):
                sam_obj.model.to("cpu")
        except Exception:
            pass
        del sam_obj

    for _, model in list(_YOLO_MODEL_CACHE.items()):
        try:
            if hasattr(model, "model") and hasattr(model.model, "to"):
                model.model.to("cpu")
        except Exception:
            pass
    _YOLO_MODEL_CACHE = {}

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


# -----------------------------
# Detection / SAM core routines
# -----------------------------
def detect_objects(image_or_path, target_class=None, conf_thresh=0.25):
    """
    Detect objects with YOLO-World.

    Args:
        image_or_path: file path or BGR np.ndarray
        target_class: None -> detect all classes, str -> detect specific class only
        conf_thresh: confidence threshold

    Returns:
        valid_boxes: [
            {"xyxy": [x1,y1,x2,y2], "conf": float, "cls": str}, ...
        ]
        vis_img: visualization image
    """
    model = get_yolo_model(target_class)
    results = model.predict(image_or_path, verbose=False)

    boxes = results[0].boxes
    vis_img = results[0].plot()

    valid_boxes = []
    for box in boxes:
        conf = float(box.conf.item())
        if conf > conf_thresh:
            cls_id = int(box.cls.item())
            valid_boxes.append({
                "xyxy": box.xyxy[0].tolist(),
                "conf": conf,
                "cls": results[0].names[cls_id],
            })

    return valid_boxes, vis_img


def process_sam_results(results):
    """
    Process SAM results to get mask and center point.
    If SAM returns multiple masks, choose the largest one.
    """
    if not results or not results[0].masks:
        return None, None

    masks_data = results[0].masks.data
    if masks_data is None or len(masks_data) == 0:
        return None, None

    masks_np = masks_data.cpu().numpy()
    if masks_np.ndim == 2:
        masks_np = masks_np[None, ...]

    areas = [int(np.count_nonzero(m > 0)) for m in masks_np]
    best_idx = int(np.argmax(areas))
    mask = (masks_np[best_idx] > 0).astype(np.uint8) * 255

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, mask

    contour = max(contours, key=cv2.contourArea)
    M = cv2.moments(contour)
    if M["m00"] == 0:
        return None, mask

    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    return (cx, cy), mask


def infer_instances_yolo_sam(image_or_path,
                             target_class=None,
                             output_vis_path=None,
                             conf_thresh=0.25):
    """
    通用实例推理函数：
    1) YOLO 检测
    2) 对每个检测框用 SAM 做实例分割
    3) 返回所有实例

    Returns:
        instances: [
            {
                "label": str,
                "score": float,
                "xyxy": np.ndarray(4,),
                "mask": np.ndarray(H,W) uint8,
                "center": tuple or None,
            },
            ...
        ]
        vis_img: detection visualization
    """
    bgr_img = _read_bgr_image(image_or_path)
    image_rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

    detections, vis_img = detect_objects(
        image_or_path=bgr_img,
        target_class=target_class,
        conf_thresh=conf_thresh,
    )

    if output_vis_path is not None and vis_img is not None:
        cv2.imwrite(output_vis_path, vis_img)

    predictor = get_sam_predictor()
    predictor.set_image(image_rgb)

    instances = []
    for det in detections:
        xyxy = det.get("xyxy", None)
        if xyxy is None:
            continue

        results = predictor(bboxes=[xyxy])
        center, mask = process_sam_results(results)
        if mask is None:
            continue

        instances.append({
            "label": str(det.get("cls", "unknown")),
            "score": float(det.get("conf", 0.0)),
            "xyxy": np.array(xyxy, dtype=np.float32),
            "mask": mask.astype(np.uint8),
            "center": center,
        })

    instances.sort(
        key=lambda x: (x["score"], np.count_nonzero(x["mask"])),
        reverse=True,
    )

    return instances, vis_img


# -----------------------------
# Manual fallback
# -----------------------------
def _manual_click_segment(image_or_path, vis_img=None):
    """Fallback segmentation by manual click + SAM point prompt."""
    bgr_img = _read_bgr_image(image_or_path)
    image_rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

    predictor = get_sam_predictor()
    predictor.set_image(image_rgb)

    show_img = vis_img if vis_img is not None else bgr_img
    cv2.imshow('Select Object', show_img)

    point = []
    clicked = False

    def click_handler(event, x, y, flags, param):
        nonlocal clicked
        if event == cv2.EVENT_LBUTTONDOWN:
            print(f"Clicked at ({x}, {y})")
            point[:] = [x, y]
            clicked = True

    cv2.setMouseCallback('Select Object', click_handler)
    print("Waiting for user click...")

    while not clicked:
        key = cv2.waitKey(10)
        if key == 27:
            cv2.destroyAllWindows()
            raise ValueError("User cancelled selection")

    cv2.destroyAllWindows()

    if len(point) != 2:
        raise ValueError("No selection made")

    results = predictor(points=[point], labels=[1])
    center, mask = process_sam_results(results)
    if mask is None:
        raise ValueError("SAM could not generate mask from manual click")
    return center, mask


# -----------------------------
# Task-level APIs
# -----------------------------
def segment_image(image_or_path,
                  output_mask='mask1.png',
                  target_class=None,
                  interactive=True,
                  allow_manual_click=True,
                  conf_thresh=0.25):
    """
    目标实例分割函数。

    Args:
        image_or_path: file path or BGR image
        output_mask: saved mask file name
        target_class: 指定类别；None 时可在 interactive=True 下人工输入
        interactive: 是否允许命令行输入类别
        allow_manual_click: 无检测结果时是否允许人工点击
        conf_thresh: YOLO confidence threshold

    Returns:
        mask: np.ndarray(H,W) uint8 or None
    """
    if target_class is None and interactive:
        target_class = input("\n===============\nEnter class name: ").strip()
    elif target_class is not None:
        target_class = str(target_class).strip()

    instances, vis_img = infer_instances_yolo_sam(
        image_or_path=image_or_path,
        target_class=target_class,
        output_vis_path='detection_visualization.jpg',
        conf_thresh=conf_thresh,
    )

    if len(instances) > 0:
        best = instances[0]
        center, mask = best["center"], best["mask"]
        print(f"Auto-selected {best['label']} with confidence {best['score']:.2f}")
    else:
        if not allow_manual_click:
            raise ValueError("No detections and manual click disabled.")
        print("No detections - click on target object")
        center, mask = _manual_click_segment(image_or_path, vis_img=vis_img)

    if mask is not None:
        cv2.imwrite(output_mask, mask, [cv2.IMWRITE_PNG_BILEVEL, 1])
    else:
        print("[WARNING] Could not generate mask")

    return mask


def detect_context_instances_center_view(image_or_path,
                                         target_mask,
                                         conf_thresh=0.25,
                                         context_classes=None,
                                         output_vis_path='context_detection_visualization.jpg',
                                         exclude_target_overlap=0.30):
    """
    检测目标周边物体实例。返回 YOLO+SAM 的所有周边实例，供后续 3D scene context 构建。

    Args:
        image_or_path: file path or BGR image
        target_mask: target object mask
        conf_thresh: YOLO confidence threshold
        context_classes: None -> keep all classes; set/list -> only keep these classes
        output_vis_path: visualization path
        exclude_target_overlap: overlap ratio threshold to reject target itself

    Returns:
        context_instances: [
            {
                "label": str,
                "score": float,
                "xyxy": np.ndarray(4,),
                "mask": np.ndarray(H,W),
                "center": tuple or None,
            },
            ...
        ]
    """
    instances, _ = infer_instances_yolo_sam(
        image_or_path=image_or_path,
        target_class=None,
        output_vis_path=output_vis_path,
        conf_thresh=conf_thresh,
    )

    tgt = (target_mask > 0).astype(np.uint8)

    if context_classes is not None:
        context_classes = {str(c).lower() for c in context_classes}

    out = []
    for inst in instances:
        label = str(inst["label"]).lower()
        if context_classes is not None and label not in context_classes:
            continue

        m = (inst["mask"] > 0).astype(np.uint8)
        inter = np.count_nonzero((m > 0) & (tgt > 0))
        denom = max(np.count_nonzero(m), 1)
        overlap_ratio = inter / float(denom)

        # 与目标大面积重叠的实例，认为就是目标本体，不作为周边环境
        if overlap_ratio > exclude_target_overlap:
            continue

        out.append(inst)

    return out


if __name__ == '__main__':
    # 示例：交互输入目标类别，返回目标 mask
    seg_mask = segment_image('color_img_path.jpg')
    print("Segmentation result mask shape:", seg_mask.shape if seg_mask is not None else None)
