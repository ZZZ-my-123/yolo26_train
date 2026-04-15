import gc
import logging
import os

import cv2
import numpy as np
import torch
from ultralytics import YOLO


logging.getLogger("ultralytics").setLevel(logging.WARNING)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
_YOLO26_SEG_MODEL = None
_LAST_SELECTED_INSTANCE = None


def _read_bgr_image(image_or_path):
    """
    image_or_path: str(path) or BGR np.ndarray
    return: uint8 BGR image
    """
    if isinstance(image_or_path, str):
        bgr_img = cv2.imread(image_or_path)
        if bgr_img is None:
            raise ValueError(f"Failed to read image from path: {image_or_path}")
    elif isinstance(image_or_path, np.ndarray):
        bgr_img = image_or_path.copy()
    else:
        raise TypeError("image_or_path must be a file path or BGR numpy array")

    if bgr_img.dtype != np.uint8:
        bgr_img = np.clip(bgr_img, 0, 255).astype(np.uint8)
    return bgr_img


def _resolve_yolo26seg_weights():
    weights = os.environ.get("YOLO26_SEG_WEIGHTS", "").strip()
    if weights:
        return weights

    for candidate in (
        os.path.join(ROOT_DIR, "yolo26n-seg.pt"),
        "/home/zgj/yolo26n-seg.pt",
        "yolo26n-seg.pt",
    ):
        if os.path.exists(candidate) or candidate == "yolo26n-seg.pt":
            return candidate

    return "yolo26n-seg.pt"


def get_yolo26seg_model():
    global _YOLO26_SEG_MODEL
    if _YOLO26_SEG_MODEL is None:
        _YOLO26_SEG_MODEL = YOLO(_resolve_yolo26seg_weights())
    return _YOLO26_SEG_MODEL


def get_last_selected_instance():
    return None if _LAST_SELECTED_INSTANCE is None else dict(_LAST_SELECTED_INSTANCE)


def release_vision_model_caches():
    """Release cached YOLO26-seg model so GraspNet can reclaim GPU memory."""
    global _YOLO26_SEG_MODEL

    model = _YOLO26_SEG_MODEL
    _YOLO26_SEG_MODEL = None
    if model is not None:
        try:
            if hasattr(model, "model") and hasattr(model.model, "to"):
                model.model.to("cpu")
        except Exception:
            pass
        del model

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def _mask_center(mask):
    mask = (np.asarray(mask) > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return None

    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])
    return cx, cy


def _class_matches(label, target_class):
    if target_class is None or str(target_class).strip() == "":
        return True
    label_norm = str(label).strip().lower().replace("_", " ")
    target_norm = str(target_class).strip().lower().replace("_", " ")
    return label_norm == target_norm or target_norm in label_norm or label_norm in target_norm


def _resize_mask(mask, width, height):
    mask = np.asarray(mask)
    if mask.shape[:2] != (height, width):
        mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.uint8) * 255


def _safe_name(text):
    out = []
    for ch in str(text):
        if ch.isalnum() or ch in ("-", "_"):
            out.append(ch)
        elif ch.isspace():
            out.append("_")
    return "".join(out) or "unknown"


def _mask_overlay(image_bgr, instances, alpha=0.45):
    canvas = image_bgr.copy()
    for idx, inst in enumerate(instances):
        mask = (np.asarray(inst["mask"]) > 0)
        color = (
            int((37 * (idx + 3)) % 255),
            int((97 * (idx + 5)) % 255),
            int((173 * (idx + 7)) % 255),
        )
        if np.any(mask):
            color_img = np.zeros_like(canvas, dtype=np.uint8)
            color_img[:] = color
            canvas[mask] = (canvas[mask] * (1.0 - alpha) + color_img[mask] * alpha).astype(np.uint8)

        x0, y0, x1, y1 = [int(round(v)) for v in np.asarray(inst["xyxy"], dtype=float).reshape(4,)]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
        label = f"{idx}:{inst['label']} {float(inst['score']):.2f}"
        cv2.putText(canvas, label, (x0, max(18, y0 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return canvas


def _debug_dir():
    path = os.environ.get("YOLO26_SEG_DEBUG_DIR", os.path.join(ROOT_DIR, "dbg_yolo26seg"))
    os.makedirs(path, exist_ok=True)
    return path


def _debug_prefix(output_mask=None, target_class=None, tag="detect"):
    base = os.path.splitext(os.path.basename(str(output_mask or tag)))[0]
    cls = "all" if target_class is None or str(target_class).strip() == "" else _safe_name(target_class)
    return f"{base}_{cls}"


def save_yolo26seg_debug(image_bgr, instances, prefix, selected_index=None):
    out_dir = _debug_dir()
    overlay = _mask_overlay(image_bgr, instances)
    cv2.imwrite(os.path.join(out_dir, f"{prefix}_overlay.png"), overlay)

    for idx, inst in enumerate(instances):
        mask_name = f"{prefix}_mask_{idx:02d}_{_safe_name(inst['label'])}.png"
        cv2.imwrite(os.path.join(out_dir, mask_name), np.asarray(inst["mask"], dtype=np.uint8))

    print(f"[YOLO26Debug] saved {len(instances)} instances to {out_dir}/{prefix}_*")


def infer_instances_yolo26seg(image_or_path,
                              target_class=None,
                              output_vis_path=None,
                              conf_thresh=0.25):
    """
    YOLO26 instance segmentation replacement for YOLOWorld+SAM.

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
        vis_img: visualization image
    """
    bgr_img = _read_bgr_image(image_or_path)
    height, width = bgr_img.shape[:2]

    model = get_yolo26seg_model()
    imgsz = int(os.environ.get("YOLO26_SEG_IMGSZ", "640"))
    results = model.predict(
        bgr_img,
        conf=float(conf_thresh),
        imgsz=imgsz,
        retina_masks=True,
        verbose=False,
    )

    result = results[0]
    vis_img = result.plot() if hasattr(result, "plot") else bgr_img.copy()
    if output_vis_path is not None and vis_img is not None:
        cv2.imwrite(output_vis_path, vis_img)

    boxes = getattr(result, "boxes", None)
    masks = getattr(result, "masks", None)
    if boxes is None or masks is None or masks.data is None or len(boxes) == 0:
        return [], vis_img

    masks_np = masks.data.detach().cpu().numpy()
    names = getattr(result, "names", {}) or {}
    instances = []

    for i, box in enumerate(boxes):
        conf = float(box.conf.item())
        cls_id = int(box.cls.item())
        label = str(names.get(cls_id, cls_id))
        if conf < float(conf_thresh) or not _class_matches(label, target_class):
            continue
        if i >= len(masks_np):
            continue

        mask = _resize_mask(masks_np[i], width, height)
        if int(np.count_nonzero(mask)) == 0:
            continue

        instances.append({
            "label": label,
            "score": conf,
            "xyxy": box.xyxy[0].detach().cpu().numpy().astype(np.float32),
            "mask": mask,
            "center": _mask_center(mask),
        })

    instances.sort(
        key=lambda x: (x["score"], np.count_nonzero(x["mask"])),
        reverse=True,
    )
    return instances, vis_img


def detect_objects(image_or_path, target_class=None, conf_thresh=0.25):
    """
    Detect objects with YOLO26-seg.

    Returns the same box-oriented structure as cv_process_updated.detect_objects().
    """
    instances, vis_img = infer_instances_yolo26seg(
        image_or_path=image_or_path,
        target_class=target_class,
        output_vis_path=None,
        conf_thresh=conf_thresh,
    )

    valid_boxes = []
    for inst in instances:
        valid_boxes.append({
            "xyxy": np.asarray(inst["xyxy"], dtype=np.float32).tolist(),
            "conf": float(inst["score"]),
            "cls": str(inst["label"]),
        })

    return valid_boxes, vis_img


def _manual_click_select_instance(image_or_path, instances, vis_img=None, return_index=False):
    """Fallback target selection by clicking one YOLO26-seg instance mask."""
    bgr_img = _read_bgr_image(image_or_path)
    show_img = vis_img if vis_img is not None else bgr_img
    cv2.imshow("Select Object", show_img)

    point = []
    clicked = False

    def click_handler(event, x, y, flags, param):
        nonlocal clicked
        if event == cv2.EVENT_LBUTTONDOWN:
            print(f"Clicked at ({x}, {y})")
            point[:] = [x, y]
            clicked = True

    cv2.setMouseCallback("Select Object", click_handler)
    print("Waiting for user click on a YOLO26-seg instance...")

    while not clicked:
        key = cv2.waitKey(10)
        if key == 27:
            cv2.destroyAllWindows()
            raise ValueError("User cancelled selection")

    cv2.destroyAllWindows()

    if len(point) != 2:
        raise ValueError("No selection made")

    x, y = point
    ranked = []
    for idx, inst in enumerate(instances):
        mask = (np.asarray(inst["mask"]) > 0).astype(np.uint8)
        if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x] > 0:
            ranked.append((idx, inst))

    if not ranked:
        fallback = []
        for idx, inst in enumerate(instances):
            x0, y0, x1, y1 = [float(v) for v in np.asarray(inst["xyxy"], dtype=float).reshape(4,)]
            dx = max(x0 - float(x), 0.0, float(x) - x1)
            dy = max(y0 - float(y), 0.0, float(y) - y1)
            bbox_dist = float(np.hypot(dx, dy))
            center = inst.get("center", None)
            if center is None:
                cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            else:
                cx, cy = float(center[0]), float(center[1])
            center_dist = float(np.hypot(float(x) - cx, float(y) - cy))
            fallback.append((bbox_dist, center_dist, idx, inst))

        if not fallback:
            raise ValueError("No YOLO26-seg instances available for click selection")

        max_dist = float(os.environ.get("YOLO26_CLICK_FALLBACK_MAX_DIST", "120"))
        fallback.sort(key=lambda item: (item[0], item[1]))
        bbox_dist, center_dist, best_idx, best = fallback[0]
        if bbox_dist > max_dist:
            raise ValueError(
                f"Click did not hit any YOLO26-seg instance mask, nearest bbox is {bbox_dist:.1f}px away "
                f"(limit={max_dist:.1f}px)"
            )
        print(
            f"[TargetSelect] click missed masks; fallback to nearest instance "
            f"idx={best_idx} label={best['label']} score={float(best['score']):.2f} "
            f"bbox_dist={bbox_dist:.1f}px center_dist={center_dist:.1f}px"
        )
        if return_index:
            return best["center"], best["mask"], int(best_idx)
        return best["center"], best["mask"]

    ranked.sort(key=lambda item: (item[1]["score"], np.count_nonzero(item[1]["mask"])), reverse=True)
    best_idx, best = ranked[0]
    if return_index:
        return best["center"], best["mask"], int(best_idx)
    return best["center"], best["mask"]


def segment_image(image_or_path,
                  output_mask='mask1.png',
                  target_class=None,
                  interactive=True,
                  allow_manual_click=True,
                  conf_thresh=0.25,
                  force_manual_click=False):
    """
    Target instance segmentation.

    This keeps the old cv_process_updated.segment_image() signature, but uses
    YOLO26-seg masks directly instead of YOLOWorld boxes + SAM masks.
    """
    global _LAST_SELECTED_INSTANCE
    _LAST_SELECTED_INSTANCE = None

    if target_class is None and interactive:
        target_class = input("\n===============\nEnter class name: ").strip()
    elif target_class is not None:
        target_class = str(target_class).strip()

    force_manual_click = bool(force_manual_click)
    if target_class is not None and str(target_class).strip().lower() in {"click", "manual", "select", "__manual_click__"}:
        force_manual_click = True
        target_class = None

    instances, vis_img = infer_instances_yolo26seg(
        image_or_path=image_or_path,
        target_class=target_class,
        output_vis_path='detection_visualization.jpg',
        conf_thresh=conf_thresh,
    )

    selected_idx = None
    if force_manual_click:
        all_instances = instances
        all_vis = vis_img
        if not all_instances:
            all_instances, all_vis = infer_instances_yolo26seg(
                image_or_path=image_or_path,
                target_class=None,
                output_vis_path='detection_visualization.jpg',
                conf_thresh=conf_thresh,
            )
        if not all_instances:
            raise ValueError("No YOLO26-seg instance masks available for click selection.")
        save_yolo26seg_debug(
            _read_bgr_image(image_or_path),
            all_instances,
            prefix=_debug_prefix(output_mask=output_mask, target_class="click_candidates", tag="segment"),
            selected_index=None,
        )
        print("Click one YOLO26-seg instance")
        center, mask, selected_idx = _manual_click_select_instance(
            image_or_path,
            all_instances,
            vis_img=all_vis,
            return_index=True,
        )
        instances = all_instances
        _LAST_SELECTED_INSTANCE = instances[int(selected_idx)]
        print(f"Selected {instances[int(selected_idx)]['label']} with confidence {instances[int(selected_idx)]['score']:.2f}")
    elif len(instances) > 0:
        selected_idx = 0
        best = instances[0]
        center, mask = best["center"], best["mask"]
        _LAST_SELECTED_INSTANCE = best
        print(f"Auto-selected {best['label']} with confidence {best['score']:.2f}")
    else:
        if not allow_manual_click:
            raise ValueError("No YOLO26-seg detections and manual click disabled.")

        all_instances, all_vis = infer_instances_yolo26seg(
            image_or_path=image_or_path,
            target_class=None,
            output_vis_path='detection_visualization.jpg',
            conf_thresh=conf_thresh,
        )
        if not all_instances:
            raise ValueError("No YOLO26-seg instance masks available for click selection.")

        save_yolo26seg_debug(
            _read_bgr_image(image_or_path),
            all_instances,
            prefix=_debug_prefix(output_mask=output_mask, target_class="click_candidates", tag="segment"),
            selected_index=None,
        )
        print("No matching detection - click one YOLO26-seg instance")
        center, mask, selected_idx = _manual_click_select_instance(
            image_or_path,
            all_instances,
            vis_img=all_vis,
            return_index=True,
        )
        instances = all_instances
        _LAST_SELECTED_INSTANCE = instances[int(selected_idx)]
        print(f"Selected {instances[int(selected_idx)]['label']} with confidence {instances[int(selected_idx)]['score']:.2f}")

    if mask is not None:
        cv2.imwrite(output_mask, mask, [cv2.IMWRITE_PNG_BILEVEL, 1])
        save_yolo26seg_debug(
            _read_bgr_image(image_or_path),
            instances,
            prefix=_debug_prefix(output_mask=output_mask, target_class=target_class, tag="segment"),
            selected_index=selected_idx,
        )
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
    Detect surrounding object instances with YOLO26-seg.

    Returns the same instance structure as cv_process_updated, so the obstacle
    pipeline can build its 3D scene context without other changes.
    """
    instances, _ = infer_instances_yolo26seg(
        image_or_path=image_or_path,
        target_class=None,
        output_vis_path=output_vis_path,
        conf_thresh=conf_thresh,
    )

    tgt = (target_mask > 0).astype(np.uint8)

    if context_classes is not None:
        context_classes = {str(c).lower().replace("_", " ") for c in context_classes}

    out = []
    for inst in instances:
        label = str(inst["label"]).lower().replace("_", " ")
        if context_classes is not None and label not in context_classes:
            continue

        m = (inst["mask"] > 0).astype(np.uint8)
        inter = np.count_nonzero((m > 0) & (tgt > 0))
        denom = max(np.count_nonzero(m), 1)
        overlap_ratio = inter / float(denom)

        if overlap_ratio > exclude_target_overlap:
            continue

        out.append(inst)

    save_yolo26seg_debug(
        _read_bgr_image(image_or_path),
        out,
        prefix=_debug_prefix(output_mask=output_vis_path, target_class="context", tag="context"),
        selected_index=None,
    )

    return out
