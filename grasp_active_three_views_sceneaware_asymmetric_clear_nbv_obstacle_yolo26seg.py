import os
import sys
import gc
from collections import deque
import numpy as np
import open3d as o3d
import scipy.io as scio
from scipy.spatial import cKDTree
import torch
from PIL import Image
import spatialmath as sm


import inspect
import cv2
import mujoco

from graspnetAPI import GraspGroup

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(ROOT_DIR, 'graspnet-baseline', 'models'))
sys.path.append(os.path.join(ROOT_DIR, 'graspnet-baseline', 'dataset'))
sys.path.append(os.path.join(ROOT_DIR, 'graspnet-baseline', 'utils'))
sys.path.append(os.path.join(ROOT_DIR, 'manipulator_grasp'))

from graspnet import GraspNet, pred_decode
from graspnet_dataset import GraspNetDataset
from collision_detector import ModelFreeCollisionDetector
from data_utils import CameraInfo, create_point_cloud_from_depth_image

from manipulator_grasp.arm.motion_planning import *
from manipulator_grasp.env.ur5_grasp_env import UR5GraspEnv

from cv_process_updated_yolo26seg import segment_image, detect_context_instances_center_view, detect_objects, release_vision_model_caches, get_last_selected_instance

# 抓取末端测试
def mat_from_xmat(xmat_9):
    # mujoco: row-major 3x3 flattened
    return np.array(xmat_9, dtype=float).reshape(3, 3)

def rot_angle(Ra, Rb):
    # angle between rotations
    R = Ra.T @ Rb
    tr = np.clip((np.trace(R) - 1) / 2.0, -1.0, 1.0)
    return float(np.arccos(tr))

def pose_from_robot_SE3(T):
    # 兼容 spatialmath SE3：T.R / T.t
    R = np.array(T.R, dtype=float)
    t = np.array(T.t, dtype=float).reshape(3,)
    return R, t

def find_best_mujoco_frame_match(model, data, T_robot, topk=10):
    Rr, tr = pose_from_robot_SE3(T_robot)

    candidates = []
    # Sites
    for sid in range(model.nsite):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, sid)
        ts = np.array(data.site_xpos[sid], dtype=float)
        Rs = mat_from_xmat(data.site_xmat[sid])
        dp = np.linalg.norm(ts - tr)
        da = rot_angle(Rs, Rr)
        candidates.append(("site", name, dp, da))

    # Bodies
    for bid in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        tb = np.array(data.xpos[bid], dtype=float)
        Rb = mat_from_xmat(data.xmat[bid])
        dp = np.linalg.norm(tb - tr)
        da = rot_angle(Rb, Rr)
        candidates.append(("body", name, dp, da))

    # 排序：先位置误差，再角度误差
    candidates.sort(key=lambda x: (x[2], x[3]))
    return candidates[:topk]

def get_T_wc_from_camera(env, cam_name: str):
    """Compute T_wc (camera->world) in a *CV-style* camera frame.

    Notes:
      - MuJoCo camera frame: +X right, +Y up, camera looks along -Z.
      - CV/OpenCV frame (used by GraspNet + pointcloud projection): +X right, +Y down, +Z forward.
      - Conversion between CV->MuJoCo camera axes: R_mj_cv = diag(1, -1, -1)

    Therefore, for a vector expressed in CV camera coordinates v_cv:
        v_w = R_w_mj @ (R_mj_cv @ v_cv)
    so:
        R_w_cv = R_w_mj @ R_mj_cv
    """
    model, data = _get_mj_model_data(env)
    cid = _cam_id(model, cam_name)

    t_wc = np.array(data.cam_xpos[cid], dtype=float).reshape(3,)
    R_w_mj = np.array(data.cam_xmat[cid], dtype=float).reshape(3, 3)

    # CV -> MuJoCo
    R_mj_cv = np.diag([1.0, -1.0, -1.0])

    # CV -> World
    R_w_cv = R_w_mj @ R_mj_cv

    # Orthonormalize (numerical safety)
    U, _, Vt = np.linalg.svd(R_w_cv)
    R_w_cv = U @ Vt
    if np.linalg.det(R_w_cv) < 0:
        U[:, -1] *= -1
        R_w_cv = U @ Vt

    return sm.SE3.Rt(R_w_cv, t_wc)

def goto_observation_pose(env,
                          pos_w=(1.35, 0.6, 1.35),
                          rpy_w=(np.pi, 0.0, 0.0),
                          duration: float = 1.5,
                          fallback_joint_candidates=None):
    """Move EE to a high observation pose (top-down-ish) for YOLO26-seg.

    - First tries Cartesian motion (may fail due to IK).
    - If Cartesian IK fails, fall back to several joint-space target poses and
      execute a smooth joint trajectory (so you can *see* the arm moving).
    """
    if fallback_joint_candidates is None:
        fallback_joint_candidates = [
            np.array([0.0, 0, 1.30, 0.3, -1.57,0.0]),
            np.array([0.30, -1.30, 1.70, -1.90, -1.57, 0.0]),
            np.array([-0.30, -1.30, 1.70, -1.90, -1.57, 0.0]),
            np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0]),
        ]

    robot = env.robot
    action = np.zeros(7)

    q_cur = np.array(robot.get_joint(), dtype=float)
    print(f"[ObsPose] current q = {np.round(q_cur, 3)}")

    # --- Try Cartesian trajectory (keeps your intended world pose) ---
    try:
        T_start = robot.get_cartesian()
        T_target = sm.SE3.Trans(*pos_w) * sm.SE3(sm.SO3.RPY(list(rpy_w), order="xyz"))

        position_parameter = LinePositionParameter(T_start.t, T_target.t)
        attitude_parameter = OneAttitudeParameter(sm.SO3(T_start.R), sm.SO3(T_target.R))
        cartesian_parameter = CartesianParameter(position_parameter, attitude_parameter)
        velocity_parameter = QuinticVelocityParameter(duration)
        trajectory_parameter = TrajectoryParameter(cartesian_parameter, velocity_parameter)
        planner = TrajectoryPlanner(trajectory_parameter)

        total_time = duration
        time_step_num = round(total_time / 0.002) + 1
        times = np.linspace(0.0, total_time, time_step_num)

        for timei in times:
            if timei == 0.0:
                continue
            cart = planner.interpolate(timei)
            robot.move_cartesian(cart)  # may assert on IK failure
            joint = robot.get_joint()
            action[:6] = joint
            env.step(action)

        q_after = np.array(robot.get_joint(), dtype=float)
        print(f"[ObsPose] reached cart pose. q = {np.round(q_after, 3)}")
        return True

    except AssertionError:
        print("[ObsPose] Cartesian IK failed. Trying joint-space fallbacks...")

    # --- Joint-space fallbacks (guaranteed smooth & visible motion) ---
    q_start = np.array(robot.get_joint(), dtype=float)

    for q_tgt in fallback_joint_candidates:
        if np.linalg.norm(q_tgt - q_start) < 0.05:
            print(f"[ObsPose] skip fallback (already there): {np.round(q_tgt, 3)}")
            continue
        try:
            # Smooth joint trajectory to q_tgt
            parameter = JointParameter(q_start, q_tgt)
            velocity_parameter = QuinticVelocityParameter(duration)
            traj_param = TrajectoryParameter(parameter, velocity_parameter)
            planner = TrajectoryPlanner(traj_param)

            total_time = duration
            time_step_num = round(total_time / 0.002) + 1
            times = np.linspace(0.0, total_time, time_step_num)

            for timei in times:
                if timei == 0.0:
                    continue
                q = planner.interpolate(timei)
                robot.move_joint(q)
                action[:6] = q
                env.step(action)

            # settle a bit
            action[:6] = q_tgt
            for _ in range(150):
                env.step(action)

            q_after = np.array(robot.get_joint(), dtype=float)
            print(f"[ObsPose] fallback joint pose succeeded: {np.round(q_tgt, 3)} ; now q={np.round(q_after,3)}")
            return True

        except Exception as e:
            print(f"[ObsPose] fallback failed: {np.round(q_tgt, 3)} ; err={type(e).__name__}")
            continue

    print("[ObsPose] All fallbacks failed. Using current pose for detection.")
    return False


def _prompt_target_class(prev_target_class=None):
    env_target_class = os.environ.get("YOLO26_TARGET_CLASS", "").strip()
    if env_target_class:
        return env_target_class

    prompt = "\n===============\nEnter class name (Enter/click=detect all YOLO26-seg instances, then click target)"
    if prev_target_class:
        prompt += f" [{prev_target_class}]"
    prompt += ": "
    value = input(prompt).strip()
    if value:
        if value.lower() in {"click", "manual", "select"}:
            return "__manual_click__"
        return value
    print("[TargetSelect] Empty class: detect all YOLO26-seg instances first, then click the target.")
    return "__manual_click__"


EE_CAM_NAME = "ee_side_depth_cam"
def _cam_id(model, cam_name: str) -> int:
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cid < 0:
        raise ValueError(f"[render] camera '{cam_name}' not found in model.")
    return cid


def _get_mj_model_data(env):
    """Best-effort fetch mujoco model/data from env."""
    if hasattr(env, "model") and hasattr(env, "data"):
        return env.model, env.data
    if hasattr(env, "mj_model") and hasattr(env, "mj_data"):
        return env.mj_model, env.mj_data
    if hasattr(env, "sim") and hasattr(env.sim, "model") and hasattr(env.sim, "data"):
        return env.sim.model, env.sim.data
    raise AttributeError("Cannot find mujoco model/data on env. Please expose env.model/env.data in UR5GraspEnv.")


def _renderer_get_ctx(renderer):
    """Try to fetch internal MjrContext from mujoco.Renderer across versions."""
    for name in ("ctx", "_ctx", "context", "_context", "_mjr_context", "mjr_context", "con", "_con"):
        if hasattr(renderer, name):
            return getattr(renderer, name)
    return None

def get_cam_fovy_rad(model, cam_name: str) -> float:
    """Return camera fovy in radians (robust to deg/rad conventions)."""
    cid = _cam_id(model, cam_name)
    fovy_raw = float(model.cam_fovy[cid])
    # Heuristic: if it looks like degrees, convert to rad.
    # (Typical rad fovy is < ~3.0; typical deg is 30~120)
    return np.deg2rad(fovy_raw) if fovy_raw > 3.2 else fovy_raw


def _depthbuf_to_meters(model, depth01: np.ndarray) -> np.ndarray:
    """OpenGL z-buffer (0..1 非线性) -> meters"""
    d = np.asarray(depth01, dtype=np.float32)
    d = np.clip(d, 0.0, 1.0)  # 关键：防止 >1 导致分母接近0炸飞
    znear = float(model.stat.extent) * float(model.vis.map.znear)
    zfar  = float(model.stat.extent) * float(model.vis.map.zfar)

    z_ndc = 2.0 * d - 1.0
    denom = (zfar + znear) - z_ndc * (zfar - znear)
    denom = np.maximum(denom, 1e-6)  # 放大一点，避免天文数字
    z = (2.0 * znear * zfar) / denom
    return z.astype(np.float32)

def render_from_camera(env, cam_name: str,
                       width: int = 640, height: int = 480,
                       depth_mode: str = "auto",
                       debug: bool = False):
    """
    Return:
      {"img": rgb_uint8(H,W,3), "depth": depth_meters(H,W)}
    """
    model, data = _get_mj_model_data(env)

    # cache renderer
    if not hasattr(env, "_mj_renderer") or env._mj_renderer is None:
        env._mj_renderer = mujoco.Renderer(model, height=height, width=width)
    r = env._mj_renderer

    cam = _cam_id(model, cam_name)

    # --- RGB ---
    if hasattr(r, "disable_depth_rendering"):
        r.disable_depth_rendering()
    if hasattr(r, "disable_segmentation_rendering"):
        r.disable_segmentation_rendering()

    r.update_scene(data, camera=cam)
    rgb = r.render()  # (H,W,3) uint8

    # --- DEPTH (MuJoCo official) ---
    r.enable_depth_rendering()
    r.update_scene(data, camera=cam)
    depth_raw = r.render().astype(np.float32)  # 官方 Renderer 的 depth 通常就是 meters
    r.disable_depth_rendering()

    mode = (depth_mode or "auto").lower()

    # ✅ 关键策略：用 Renderer 的 depth 时，auto 就当 meters（别再乱猜）
    if mode in ("auto", "meters", "m", "metric"):
        depth_m = depth_raw
    elif mode in ("zbuffer", "zbuf", "opengl"):
        depth_m = _depthbuf_to_meters(model, depth_raw)
    elif mode in ("zbuffer_rev", "zbuf_rev", "reversed"):
        depth_m = _depthbuf_to_meters(model, 1.0 - depth_raw)
    else:
        # 兜底
        depth_m = depth_raw

    # 简单的 sanity clamp（避免后面 percentile 反转）
    depth_m = np.where(np.isfinite(depth_m), depth_m, 0.0).astype(np.float32)
    depth_m = np.clip(depth_m, 0.0, 20.0)  # 20m 够用了

    if debug:
        print(f"[render] rgb={rgb.shape} "
              f"depth_raw(min/max)={float(depth_raw.min()):.6f}/{float(depth_raw.max()):.6f} "
              f"depth_m(min/max)={float(depth_m.min()):.6f}/{float(depth_m.max()):.6f} mode={depth_mode}")

    return {"img": rgb, "depth": depth_m}

def get_and_process_data(color_path, depth_path, mask_path, fovy_rad: float = None):
    """
    根据给定的 RGB 图、深度图、掩码图（可以是 文件路径 或 NumPy 数组），生成输入点云及其它必要数据

    修复点：
    - fovy 不能写死（以前是 pi/4），必须用真实相机 fovy（你 XML 里是 58°）
    - depth 必须是米单位（render_from_camera 已负责把 depth buffer 转成米）
    - 强制 GPU（pointnet2 不支持 CPU）
    """
#---------------------------------------
    # 1. 加载 color（可能是路径，也可能是数组）
    if isinstance(color_path, str):
        color = np.array(Image.open(color_path), dtype=np.float32) / 255.0
    elif isinstance(color_path, np.ndarray):
        color = color_path.astype(np.float32) / 255.0
    else:
        raise TypeError("color_path 既不是字符串路径也不是 NumPy 数组！")

    # 2. 加载 depth（可能是路径，也可能是数组）
    if isinstance(depth_path, str):
        depth = np.array(Image.open(depth_path), dtype=np.float32)
    elif isinstance(depth_path, np.ndarray):
        depth = depth_path.astype(np.float32)
    else:
        raise TypeError("depth_path 既不是字符串路径也不是 NumPy 数组！")

    # 3. 加载 mask（可能是路径，也可能是数组）
    if isinstance(mask_path, str):
        workspace_mask = np.array(Image.open(mask_path))
    elif isinstance(mask_path, np.ndarray):
        workspace_mask = mask_path
    else:
        raise TypeError("mask_path 既不是字符串路径也不是 NumPy 数组！")

    # 二值化 mask（0/255 或 0/1）
    if workspace_mask.ndim == 3:
        workspace_mask = workspace_mask[..., 0]
    workspace_mask = (workspace_mask > 0).astype(np.uint8)

    # --- 关键：确保 RGB / depth / mask 分辨率一致（不一致会直接导致点云“整体/局部偏移”） ---
    height, width = color.shape[0], color.shape[1]

    if depth.ndim == 3:
        depth = depth[..., 0]
    # 如果来自真实相机的 uint16 深度图（单位通常是 mm），这里统一转成 meters
    if np.issubdtype(depth.dtype, np.integer):
        depth = depth.astype(np.float32) / 1000.0
    if depth.shape != (height, width):
        depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)

    if workspace_mask.shape != (height, width):
        workspace_mask = cv2.resize(workspace_mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)

    # 可选：mask 轻微腐蚀，减少边缘处的“飞点/混合像素”进入点云
    # 注意：对小目标（像苹果）盲目腐蚀会把有效像素吃掉，导致点云稀疏甚至“看起来像平面”。
    mask_area = int(np.count_nonzero(workspace_mask))
    kernel = np.ones((3, 3), np.uint8)
    if mask_area > 800:
        workspace_mask = cv2.erode(workspace_mask, kernel, iterations=1)

    # depth sanity check（如果还是 0..1 的 buffer，会导致尺度塌）
    dmin, dmax = float(np.nanmin(depth)), float(np.nanmax(depth))
    if (dmax <= 1.0 + 1e-3) and (dmin >= -1e-3) and (dmax < 0.05):
        raise RuntimeError(
            f"[get_and_process_data] depth 看起来仍是 depth buffer（未转米）。depth(min/max)={dmin:.4f}/{dmax:.4f}。"
            f"请检查 render_from_camera 是否在 env.render 分支也执行了 buffer->meters。"
        )
# 构造相机内参矩阵
    # 用真实 fovy（来自 model.cam_fovy / XML）
    if fovy_rad is None:
        fovy = np.pi / 4
    else:
        fovy = float(fovy_rad)

    # --- Intrinsics from MuJoCo camera fovy ---
    # MuJoCo's cam_fovy is *vertical* field of view.
    # So: fy from image height; fx adjusted by aspect ratio.
    fy = height / (2.0 * np.tan(fovy / 2.0))
    fx = fy * (width / float(height))
    c_x = width / 2.0
    c_y = height / 2.0
    intrinsic = np.array([
        [fx, 0.0, c_x],
        [0.0, fy, c_y],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)

    factor_depth = 1.0  # depth 已是米
    camera = CameraInfo(width, height, intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2], factor_depth)

    # 利用深度图生成点云 (H,W,3) 并保留组织结构
    cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)

        # 过滤：mask + 合理深度 + 深度不连续(飞点)剔除
    valid = (workspace_mask > 0) & np.isfinite(depth) & (depth > 0)

    # 依据 mask 内部的深度分布做自适应截断（比固定 <2.0 更稳）
    if int(np.count_nonzero(valid)) > 0:
        dvals = depth[valid]
        lo, hi = [float(x) for x in np.percentile(dvals, [1, 99])]
        lo = max(0.05, lo - 0.02)
        hi = min(2.0, hi + 0.02)
    else:
        lo, hi = 0.05, 2.0

    # Depth discontinuity filter (edge / flying pixels)
    # 只在 mask 边界附近做“深度不连续”过滤，避免把曲面目标内部误删导致“空洞”。
    edge = np.zeros_like(depth, dtype=bool)
    dzdx = np.abs(depth[:, 1:] - depth[:, :-1])
    edge[:, 1:] |= (dzdx > 0.03)
    edge[:, :-1] |= (dzdx > 0.03)
    dzdy = np.abs(depth[1:, :] - depth[:-1, :])
    edge[1:, :] |= (dzdy > 0.03)
    edge[:-1, :] |= (dzdy > 0.03)

    boundary = cv2.dilate(workspace_mask.astype(np.uint8), kernel, iterations=1) ^                cv2.erode(workspace_mask.astype(np.uint8), kernel, iterations=1)
    boundary = boundary.astype(bool)

    mask = valid & (depth >= lo) & (depth <= hi) & (~(edge & boundary))
    # Debug：检查 mask 内深度是否“几乎是常数”（常见于 depth 语义/尺度错误 或 mask 与 depth 分辨率不一致）
    d_in = depth[mask]
    if d_in.size > 0:
        d_std = float(np.std(d_in))
        d_rng = float(np.max(d_in) - np.min(d_in))
        if d_std < 1e-4 and d_rng < 5e-4:
            print(
                f"[Warn] mask 内深度几乎不变：std={d_std:.6f} range={d_rng:.6f}。"
                "如果重建像平面/透视拉伸，请优先检查 render_from_camera 的 depth_mode。"
            )

    if int(np.count_nonzero(mask)) == 0:
        raise RuntimeError(
            f"[get_and_process_data] 有效点为0：mask可能为空 / 深度异常 / 深度边缘(飞点)过滤过严。"
            f" mask_sum={int(np.count_nonzero(workspace_mask))}, valid_sum={int(np.count_nonzero(valid))}, "
            f"depth(min/max)={dmin:.4f}/{dmax:.4f}, depth_clip=[{lo:.3f},{hi:.3f}]"
        )

    cloud_masked = cloud[mask]
    color_masked = color[mask]

    # Open3D 统计离群点剔除：能有效去掉那种“偏移很远的孤立点簇”
    # (这些点往往来自深度不连续/边缘混合像素/少量错误深度)
    if len(cloud_masked) >= 50:
        _pcd_tmp = o3d.geometry.PointCloud()
        _pcd_tmp.points = o3d.utility.Vector3dVector(cloud_masked.astype(np.float32))
        _pcd_tmp.colors = o3d.utility.Vector3dVector(color_masked.astype(np.float32))
        _, ind = _pcd_tmp.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        ind = np.asarray(ind, dtype=np.int64)
        if ind.size > 0:
            cloud_masked = cloud_masked[ind]
            color_masked = color_masked[ind]

    NUM_POINT = 3000
    if len(cloud_masked) >= NUM_POINT:
        idxs = np.random.choice(len(cloud_masked), NUM_POINT, replace=False)
    else:
        idxs1 = np.arange(len(cloud_masked))
        idxs2 = np.random.choice(len(cloud_masked), NUM_POINT - len(cloud_masked), replace=True)
        idxs = np.concatenate([idxs1, idxs2], axis=0)

    cloud_sampled = cloud_masked[idxs]
    color_sampled = color_masked[idxs]

    cloud_o3d = o3d.geometry.PointCloud()
    cloud_o3d.points = o3d.utility.Vector3dVector(cloud_masked.astype(np.float32))
    cloud_o3d.colors = o3d.utility.Vector3dVector(color_masked.astype(np.float32))

    # 强制 GPU（pointnet2 不支持 CPU）
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA不可用：GraspNet(pointnet2)算子不支持CPU。请确认 torch.cuda.is_available()==True。")
    device = torch.device("cuda:0")

    cloud_sampled = torch.from_numpy(cloud_sampled[np.newaxis].astype(np.float32)).contiguous().to(device, non_blocking=True)
    color_sampled = torch.from_numpy(color_sampled[np.newaxis].astype(np.float32)).contiguous().to(device, non_blocking=True)

    end_points = dict()
    end_points['point_clouds'] = cloud_sampled
    end_points['cloud_colors'] = color_sampled

    return end_points, cloud_o3d


# ================= Active top-view NBV helpers =================
def _clamp01(x):
    return np.clip(x, 0.0, 1.0)


def _estimate_normals_and_curvature(points_w: np.ndarray, radius: float = 0.02, max_nn: int = 30):
    if len(points_w) < 20:
        normals = np.zeros((len(points_w), 3), dtype=np.float32)
        curv = np.zeros((len(points_w),), dtype=np.float32)
        return normals, curv
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_w.astype(np.float64))
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=float(radius), max_nn=int(max_nn)))
    normals = np.asarray(pcd.normals, dtype=np.float32)
    kdt = o3d.geometry.KDTreeFlann(pcd)
    pts = np.asarray(pcd.points)
    curv = np.zeros((len(pts),), dtype=np.float32)
    for i in range(len(pts)):
        _, idx, _ = kdt.search_hybrid_vector_3d(pts[i], radius=float(radius), max_nn=int(max_nn))
        if len(idx) < 5:
            continue
        nb = pts[idx]
        mu = nb.mean(axis=0, keepdims=True)
        X = nb - mu
        C = (X.T @ X) / max(len(nb) - 1, 1)
        w, _ = np.linalg.eigh(C)
        w = np.maximum(w, 1e-12)
        curv[i] = float(w.min() / w.sum())
    return normals, curv


def _local_density_score(points_w: np.ndarray, k: int = 20):
    if len(points_w) < max(5, k + 1):
        return np.ones((len(points_w),), dtype=np.float32)
    tree = cKDTree(points_w)
    d, _ = tree.query(points_w, k=int(k))
    dk = d[:, -1]
    dk = (dk - dk.min()) / max(dk.max() - dk.min(), 1e-9)
    return dk.astype(np.float32)


def _mask_edge_weight(mask: np.ndarray, ksize: int = 5):
    m = (mask > 0).astype(np.uint8) * 255
    kernel = np.ones((ksize, ksize), np.uint8)
    er = cv2.erode(m, kernel, iterations=1)
    di = cv2.dilate(m, kernel, iterations=1)
    edge = ((di - er) > 0).astype(np.float32)
    return edge


def _depth_discontinuity_weight(depth: np.ndarray, mask: np.ndarray, ksize: int = 3):
    d = depth.astype(np.float32).copy()
    d[mask <= 0] = 0.0
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=ksize)
    g = np.sqrt(gx * gx + gy * gy)
    if float(np.max(g)) > 1e-8:
        g = g / float(np.max(g))
    return g.astype(np.float32)


def _build_cam_intrinsics_from_fovy(width: int, height: int, fovy_rad: float) -> np.ndarray:
    fy = height / (2.0 * np.tan(float(fovy_rad) / 2.0))
    fx = fy * (width / float(height))
    cx = width / 2.0
    cy = height / 2.0
    return np.array([[fx, 0.0, cx],
                     [0.0, fy, cy],
                     [0.0, 0.0, 1.0]], dtype=np.float32)


def _sample_image_weight_for_points(weight_img: np.ndarray, mask: np.ndarray, depth_m: np.ndarray, fovy_rad: float):
    # Use the same organized point creation as get_and_process_data, then sample with the same valid mask.
    h, w = mask.shape[:2]
    K = _build_cam_intrinsics_from_fovy(w, h, float(fovy_rad))
    camera = CameraInfo(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2], 1.0)
    cloud = create_point_cloud_from_depth_image(depth_m.astype(np.float32), camera, organized=True)
    valid = (mask > 0) & np.isfinite(depth_m) & (depth_m > 0)
    pts = cloud[valid].astype(np.float32)
    vals = weight_img[valid].astype(np.float32)
    return pts, vals


def build_grasp_sensitive_heatmap(points_w: np.ndarray,
                                  normals_w: np.ndarray,
                                  curvature: np.ndarray,
                                  edge_w_pts: np.ndarray = None,
                                  sparse_score: np.ndarray = None,
                                  coarse_grasps=None):
    curv = curvature.astype(np.float32).copy()
    if len(curv) > 0 and float(np.max(curv)) > 1e-8:
        curv = curv / float(np.max(curv))
    edge = np.zeros((len(points_w),), dtype=np.float32) if edge_w_pts is None else _clamp01(edge_w_pts.astype(np.float32))
    sparse = np.zeros((len(points_w),), dtype=np.float32) if sparse_score is None else _clamp01(sparse_score.astype(np.float32))
    heat = 0.55 * curv + 0.25 * edge + 0.20 * sparse
    return _clamp01(heat).astype(np.float32)


def _pca_main_axes_xy(points_w: np.ndarray):
    if len(points_w) < 10:
        return np.array([1.0, 0.0], dtype=np.float32), np.array([0.0, 1.0], dtype=np.float32)
    pts_xy = points_w[:, :2]
    mu = pts_xy.mean(axis=0, keepdims=True)
    X = pts_xy - mu
    C = (X.T @ X) / max(len(pts_xy) - 1, 1)
    w, V = np.linalg.eigh(C)
    idx = np.argsort(w)[::-1]
    major = V[:, idx[0]]
    minor = V[:, idx[1]]
    major = major / (np.linalg.norm(major) + 1e-9)
    minor = minor / (np.linalg.norm(minor) + 1e-9)
    return major.astype(np.float32), minor.astype(np.float32)


def _predict_visibility_from_viewdir(normals_w: np.ndarray, view_dir_w: np.ndarray):
    v = np.asarray(view_dir_w, dtype=np.float32)
    v = v / (np.linalg.norm(v) + 1e-9)
    vis = np.sum(normals_w * v[None, :], axis=1)
    return _clamp01(vis).astype(np.float32)


def predict_best_view_pair_from_topview(points_obj_w: np.ndarray,
                                        normals_obj_w: np.ndarray,
                                        curvature: np.ndarray,
                                        uncertainty: np.ndarray,
                                        grasp_heat: np.ndarray,
                                        prefer_surface_ratio: float = 0.4,
                                        occlusion_ratio: float = 0.3,
                                        grasp_ratio: float = 0.25,
                                        diversity_ratio: float = 0.05,
                                        debug: bool = True):
    major_xy, minor_xy = _pca_main_axes_xy(points_obj_w)
    front_dir = np.array([major_xy[0], major_xy[1], 0.0], dtype=np.float32)
    back_dir  = -front_dir
    left_dir  = np.array([minor_xy[0], minor_xy[1], 0.0], dtype=np.float32)
    right_dir = -left_dir

    vf = _predict_visibility_from_viewdir(normals_obj_w, front_dir)
    vb = _predict_visibility_from_viewdir(normals_obj_w, back_dir)
    vl = _predict_visibility_from_viewdir(normals_obj_w, left_dir)
    vr = _predict_visibility_from_viewdir(normals_obj_w, right_dir)

    U = _clamp01(uncertainty.astype(np.float32))
    G = _clamp01(grasp_heat.astype(np.float32))

    def _score_pair(va, vb):
        occ = float(np.mean(U * va) + np.mean(U * vb))
        gra = float(np.mean(G * U * va) + np.mean(G * U * vb))
        surf = float(np.mean(va) + np.mean(vb))
        div = 1.0
        score = occlusion_ratio * occ + grasp_ratio * gra + prefer_surface_ratio * surf + diversity_ratio * div
        return score, {'occ': occ, 'grasp': gra, 'surf': surf, 'div': div}

    s_fb, d_fb = _score_pair(vf, vb)
    s_lr, d_lr = _score_pair(vl, vr)

    best = 'front_back' if s_fb >= s_lr else 'left_right'
    labels = ('front', 'back') if best == 'front_back' else ('left', 'right')

    if debug:
        print(f"[ActiveNBV] major_xy={np.round(major_xy,4)} minor_xy={np.round(minor_xy,4)}")
        print(f"[ActiveNBV] score_front_back={s_fb:.4f} detail={d_fb}")
        print(f"[ActiveNBV] score_left_right={s_lr:.4f} detail={d_lr}")
        print(f"[ActiveNBV] best_pair={best}")

    return {
        'best_pair_name': best,
        'selected_labels': labels,
        'pair_scores': {'front_back': float(s_fb), 'left_right': float(s_lr)},
        'pair_details': {'front_back': d_fb, 'left_right': d_lr},
        'major_dir_xy': major_xy,
        'minor_dir_xy': minor_xy,
    }


def predict_best_view_pair_scene_aware(points_obj_w,
                                       normals_obj_w,
                                       curvature,
                                       uncertainty,
                                       grasp_heat,
                                       scene_context,
                                       candidate_num=8,
                                       debug=True):
    U = _clamp01(uncertainty.astype(np.float32))
    G = _clamp01(grasp_heat.astype(np.float32))

    center_w = scene_context["target_center_w"]
    ctx_pts = scene_context["context_points_w"]
    ctx_wts = scene_context["context_weights"]

    candidate_angles = np.linspace(0.0, 2.0 * np.pi, candidate_num, endpoint=False)

    if debug:
        print(f"[ActiveNBV][scene-aware] ctx_pts={ctx_pts.shape}, ctx_wts={ctx_wts.shape}")
        if ctx_pts.shape[0] == 0:
            print("[ActiveNBV][scene-aware] WARNING: scene context is empty; occlusion term will not affect view selection.")

    best_score = -1e9
    best_dir_xy = None
    records = []

    for ang in candidate_angles:
        d = np.array([np.cos(ang), np.sin(ang), 0.0], dtype=np.float32)
        d2 = -d

        v1 = _predict_visibility_from_viewdir(normals_obj_w, d)
        v2 = _predict_visibility_from_viewdir(normals_obj_w, d2)

        surf = float(np.mean(v1) + np.mean(v2))
        unc_gain = float(np.mean(U * v1) + np.mean(U * v2))
        grasp_gain = float(np.mean(G * U * v1) + np.mean(G * U * v2))

        occ1, clr1 = direction_context_penalty(center_w, ctx_pts, ctx_wts, d[:2])
        occ2, clr2 = direction_context_penalty(center_w, ctx_pts, ctx_wts, d2[:2])

        occ_pen = 0.5 * (occ1 + occ2)
        clearance = 0.5 * (clr1 + clr2)

        score = (
            0.30 * surf +
            0.22 * unc_gain +
            0.20 * grasp_gain +
            0.15 * clearance -
            0.30 * occ_pen
        )

        records.append({
            "name": f"pair_{int(np.rad2deg(ang)) % 360:03d}",
            "score": float(score),
            "dir_xy": d[:2].copy(),
            "detail": {
                "surf": float(surf),
                "unc_gain": float(unc_gain),
                "grasp_gain": float(grasp_gain),
                "clearance": float(clearance),
                "occ_penalty": float(occ_pen),
            }
        })

        if score > best_score:
            best_score = score
            best_dir_xy = d[:2].copy()

    if debug:
        recs = sorted(records, key=lambda x: x["score"], reverse=True)
        print("[ActiveNBV][scene-aware] top candidates:")
        for r in recs[:4]:
            print(r["name"], r["score"], r["detail"])
        max_occ = max((r["detail"]["occ_penalty"] for r in records), default=0.0)
        if max_occ <= 1e-6:
            print("[ActiveNBV][scene-aware] WARNING: all occ_penalty values are 0.0; surrounding-object influence is likely absent in this frame.")

    return {
        "best_pair_name": "scene_aware_pair",
        "orbit_horizontal_dir_xy": best_dir_xy,
        "candidate_records": records,
    }
# ================= Multi-view fusion helpers =================

# ---- Verification / alignment helpers (added) ----
def _nn_stats(src_pts: np.ndarray, tgt_pts: np.ndarray):
    """Nearest-neighbor distance stats from src -> tgt (meters)."""
    src = np.asarray(src_pts, dtype=np.float32).reshape(-1, 3)
    tgt = np.asarray(tgt_pts, dtype=np.float32).reshape(-1, 3)
    if src.size == 0 or tgt.size == 0:
        return {"median": float("nan"), "p95": float("nan"), "max": float("nan"), "inlier@1cm": 0.0}
    tree = cKDTree(tgt)
    d, _ = tree.query(src, k=1, workers=-1)
    d = np.asarray(d, dtype=np.float32)
    return {
        "median": float(np.median(d)),
        "p95": float(np.quantile(d, 0.95)),
        "max": float(np.max(d)),
        "inlier@1cm": float(np.mean(d < 0.01)),
    }

def _apply_T(pts: np.ndarray, T4: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
    T4 = np.asarray(T4, dtype=np.float64).reshape(4, 4)
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    ph = np.concatenate([pts.astype(np.float64), ones], axis=1)
    out = (ph @ T4.T)[:, :3]
    return out.astype(np.float32)

def _icp_multiscale(src_pts: np.ndarray,
                    tgt_pts: np.ndarray,
                    voxel: float = 0.003,
                    thr_list=(0.06, 0.04, 0.025, 0.015),
                    max_iter: int = 40):
    """Multi-scale point-to-point ICP.

    Important: Open3D's `fitness` is computed w.r.t the *current threshold*.
    If you end with a very small threshold, fitness can drop to ~0 even though
    earlier coarse stages aligned well. We therefore keep the best stage result.
    Returns (T_best, fitness_best, rmse_best).
    """
    src_pts = np.asarray(src_pts, dtype=np.float32).reshape(-1, 3)
    tgt_pts = np.asarray(tgt_pts, dtype=np.float32).reshape(-1, 3)
    if src_pts.shape[0] < 30 or tgt_pts.shape[0] < 30:
        return np.eye(4), 0.0, 0.0

    src = o3d.geometry.PointCloud()
    src.points = o3d.utility.Vector3dVector(src_pts.astype(np.float64))
    tgt = o3d.geometry.PointCloud()
    tgt.points = o3d.utility.Vector3dVector(tgt_pts.astype(np.float64))

    if voxel is not None and voxel > 0:
        src_d = src.voxel_down_sample(voxel_size=float(voxel))
        tgt_d = tgt.voxel_down_sample(voxel_size=float(voxel))
    else:
        src_d, tgt_d = src, tgt

    T = np.eye(4, dtype=np.float64)

    best_T = T.copy()
    best_fit = -1.0
    best_rmse = 0.0

    for thr in thr_list:
        reg = o3d.pipelines.registration.registration_icp(
            src_d, tgt_d,
            max_correspondence_distance=float(thr),
            init=T,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=int(max_iter)),
        )
        T = reg.transformation

        # track the best stage by fitness (coarse-to-fine)
        if float(reg.fitness) > best_fit:
            best_fit = float(reg.fitness)
            best_rmse = float(reg.inlier_rmse)
            best_T = T.copy()

    if best_fit < 0:
        return np.eye(4), 0.0, 0.0
    return best_T.astype(np.float64), float(best_fit), float(best_rmse)

def _nn_gate(src_pts: np.ndarray, tgt_pts: np.ndarray, thr: float):
    """Keep src points whose NN distance to tgt is <= thr."""
    src = np.asarray(src_pts, dtype=np.float32).reshape(-1, 3)
    tgt = np.asarray(tgt_pts, dtype=np.float32).reshape(-1, 3)
    if src.size == 0 or tgt.size == 0:
        return src, np.zeros((src.shape[0],), dtype=bool)
    tree = cKDTree(tgt)
    d, _ = tree.query(src, k=1, workers=-1)
    keep = (d <= float(thr))
    return src[keep], keep

def _se3_Rt(T: sm.SE3):
    R = np.array(T.R, dtype=np.float32)
    t = np.array(T.t, dtype=np.float32).reshape(3,)
    return R, t

def _cam_to_world_points(T_wc: sm.SE3, pts_c: np.ndarray) -> np.ndarray:
    """Row-vector convention: p_w = p_c @ R^T + t"""
    R, t = _se3_Rt(T_wc)
    pts_c = np.asarray(pts_c, dtype=np.float32).reshape(-1, 3)
    return pts_c @ R.T + t[None, :]

def _world_to_cam_points(T_wc: sm.SE3, pts_w: np.ndarray) -> np.ndarray:
    """Row-vector convention: p_c = (p_w - t) @ R"""
    R, t = _se3_Rt(T_wc)
    pts_w = np.asarray(pts_w, dtype=np.float32).reshape(-1, 3)
    return (pts_w - t[None, :]) @ R


def _detect_cartesian_is_world(env) -> bool:
    """Best-effort check whether robot.get_cartesian()/move_cartesian use world or base frame."""
    robot = env.robot
    T_wb = robot.base
    model, data = _get_mj_model_data(env)
    try:
        T_now = robot.get_cartesian()
        best_a = find_best_mujoco_frame_match(model, data, T_now, topk=1)[0]
        best_b = find_best_mujoco_frame_match(model, data, T_wb * T_now, topk=1)[0]
        return bool(best_a[2] <= best_b[2])
    except Exception:
        return True


def _build_frame_converters(env):
    robot = env.robot
    T_wb = robot.base
    cartesian_is_world = _detect_cartesian_is_world(env)

    def to_cmd(T_world: sm.SE3) -> sm.SE3:
        return T_world if cartesian_is_world else (T_wb.inv() * T_world)

    def to_world(T_cmd: sm.SE3) -> sm.SE3:
        return T_cmd if cartesian_is_world else (T_wb * T_cmd)

    return cartesian_is_world, to_cmd, to_world


def _move_cartesian_smooth(env, T_target_cmd: sm.SE3, duration: float = 1.0, settle_steps: int = 80):
    """Smooth Cartesian motion in the frame expected by robot.move_cartesian()."""
    robot = env.robot
    action = np.zeros(7)
    action[-1] = float(getattr(env, "_last_gripper_cmd", 0.0))
    T_start = robot.get_cartesian()

    position_parameter = LinePositionParameter(T_start.t, T_target_cmd.t)
    attitude_parameter = OneAttitudeParameter(sm.SO3(T_start.R), sm.SO3(T_target_cmd.R))
    cartesian_parameter = CartesianParameter(position_parameter, attitude_parameter)
    velocity_parameter = QuinticVelocityParameter(duration)
    trajectory_parameter = TrajectoryParameter(cartesian_parameter, velocity_parameter)
    planner = TrajectoryPlanner(trajectory_parameter)

    time_step_num = round(duration / 0.002) + 1
    times = np.linspace(0.0, duration, time_step_num)
    for timei in times:
        if timei == 0.0:
            continue
        cart = planner.interpolate(timei)
        robot.move_cartesian(cart)
        joint = robot.get_joint()
        action[:6] = joint
        env.step(action)

    action[:6] = robot.get_joint()
    for _ in range(int(settle_steps)):
        env.step(action)


def _pose_error_metrics(T_ref: sm.SE3, T_act: sm.SE3):
    t_ref = np.asarray(T_ref.t, dtype=np.float32).reshape(3,)
    t_act = np.asarray(T_act.t, dtype=np.float32).reshape(3,)
    pos_err = float(np.linalg.norm(t_ref - t_act))
    ang_err_deg = float(np.rad2deg(rot_angle(np.asarray(T_ref.R, dtype=float), np.asarray(T_act.R, dtype=float))))
    return pos_err, ang_err_deg


def _move_camera_pose_closed_loop(env,
                                  cam_name: str,
                                  T_wc_des: sm.SE3,
                                  duration: float = 1.0,
                                  settle_steps: int = 120,
                                  pos_tol: float = 0.004,
                                  ang_tol_deg: float = 1.5,
                                  max_iters: int = 3,
                                  third_iter_pos_trigger: float = 0.006,
                                  third_iter_ang_trigger: float = 1.5,
                                  debug: bool = True):
    """Closed-loop camera-pose execution using measured MuJoCo camera pose."""
    global _CAM_SERVO_CONFIG_PRINTED
    robot = env.robot
    _, to_cmd, to_world = _build_frame_converters(env)

    if debug and not _CAM_SERVO_CONFIG_PRINTED:
        print(
            f"[CamServoConfig] max_iters={int(max_iters)} pos_tol={float(pos_tol):.4f}m "
            f"ang_tol={float(ang_tol_deg):.2f}deg third_iter_if_pos_gt={float(third_iter_pos_trigger):.4f}m "
            f"or_ang_gt={float(third_iter_ang_trigger):.2f}deg"
        )
        _CAM_SERVO_CONFIG_PRINTED = True

    final_T_wc = get_T_wc_from_camera(env, cam_name)
    final_pos_err, final_ang_err = _pose_error_metrics(T_wc_des, final_T_wc)
    converged = False

    for it in range(int(max(max_iters, 1))):
        T_wc_now = get_T_wc_from_camera(env, cam_name)
        T_we_now_world = to_world(robot.get_cartesian())
        T_ec = T_we_now_world.inv() * T_wc_now
        T_we_des_world = T_wc_des * T_ec.inv()
        T_we_cmd = to_cmd(T_we_des_world)

        move_dur = float(duration if it == 0 else max(0.25, 0.5 * duration))
        _move_cartesian_smooth(env, T_we_cmd, duration=move_dur, settle_steps=settle_steps)

        final_T_wc = get_T_wc_from_camera(env, cam_name)
        final_pos_err, final_ang_err = _pose_error_metrics(T_wc_des, final_T_wc)
        if debug:
            print(
                f"[CamServo][{cam_name}] iter={it + 1}/{int(max(max_iters, 1))} "
                f"pos_err={final_pos_err:.4f}m ang_err={final_ang_err:.2f}deg"
            )
        if final_pos_err <= float(pos_tol) and final_ang_err <= float(ang_tol_deg):
            converged = True
            break
        if (
            int(max_iters) >= 3 and
            it == 1 and
            final_pos_err <= float(third_iter_pos_trigger) and
            final_ang_err <= float(third_iter_ang_trigger)
        ):
            if debug:
                print(
                    f"[CamServo][{cam_name}] skip iter=3 "
                    f"(pos_err={final_pos_err:.4f}m, ang_err={final_ang_err:.2f}deg)"
                )
            break

    return {
        "T_wc_actual": final_T_wc,
        "pos_err": float(final_pos_err),
        "ang_err_deg": float(final_ang_err),
        "iters": int(it + 1),
        "converged": bool(converged),
    }


def _look_at_T_wc(cam_pos_w: np.ndarray, target_w: np.ndarray, x_ref_w=(1.0, 0.0, 0.0), up_w=(0.0, 0.0, 1.0)) -> sm.SE3:
    """Build a CV-style camera pose T_wc that looks at target_w from cam_pos_w."""
    cam_pos_w = np.asarray(cam_pos_w, dtype=float).reshape(3,)
    target_w = np.asarray(target_w, dtype=float).reshape(3,)
    x_ref_w = np.asarray(x_ref_w, dtype=float).reshape(3,)
    up_w = np.asarray(up_w, dtype=float).reshape(3,)

    z = target_w - cam_pos_w
    nz = np.linalg.norm(z)
    if nz < 1e-9:
        raise ValueError('[look_at] cam_pos_w and target_w are too close.')
    z /= nz

    x = x_ref_w - z * float(np.dot(x_ref_w, z))
    nx = np.linalg.norm(x)
    if nx < 1e-6:
        if abs(float(np.dot(z, up_w))) > 0.98:
            up_w = np.array([0.0, 1.0, 0.0], dtype=float)
        x = np.cross(z, up_w)
        x /= (np.linalg.norm(x) + 1e-9)
    else:
        x /= nx

    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=1)
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return sm.SE3.Rt(R, cam_pos_w)


def _rodrigues_rotate(v: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate vector v around unit axis by angle_rad."""
    v = np.asarray(v, dtype=np.float64).reshape(3,)
    k = np.asarray(axis, dtype=np.float64).reshape(3,)
    k = k / (np.linalg.norm(k) + 1e-12)
    c = np.cos(float(angle_rad))
    s = np.sin(float(angle_rad))
    return (v * c + np.cross(k, v) * s + k * np.dot(k, v) * (1.0 - c)).astype(np.float64)


def _make_circle_orbit_pose(object_center_w: np.ndarray,
                            T_wc_center: sm.SE3,
                            orbit_horizontal_dir_xy: np.ndarray,
                            side_sign: float,
                            orbit_angle_rad: float,
                            min_radius: float = 0.10) -> sm.SE3:
    """
    Strict spherical-orbit pose generation around object center.

    Compared with the previous version:
      - Do NOT keep camera height fixed
      - Rotate the full 3D vector (camera - object_center)
      - Keep the full 3D radius constant
      - This makes the camera truly move from top-view toward side-view

    Args:
        object_center_w:
            object center in world
        T_wc_center:
            center-view camera pose
        orbit_horizontal_dir_xy:
            selected horizontal direction from NBV (2D)
        side_sign:
            +1 / -1 for the two symmetric side views
        orbit_angle_rad:
            orbit angle magnitude
        min_radius:
            lower bound for 3D radius
    """
    c = np.asarray(object_center_w, dtype=np.float64).reshape(3,)
    p0 = np.asarray(T_wc_center.t, dtype=np.float64).reshape(3,)

    # full 3D radius vector from object center to current camera
    v0 = p0 - c
    r = float(np.linalg.norm(v0))
    if r < min_radius:
        v0 = v0 / (np.linalg.norm(v0) + 1e-12) * float(min_radius)
        r = float(min_radius)

    # desired horizontal exploration direction
    h = np.array([orbit_horizontal_dir_xy[0], orbit_horizontal_dir_xy[1], 0.0], dtype=np.float64)
    nh = np.linalg.norm(h)
    if nh < 1e-9:
        h = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        h = h / nh

    # build a rotation axis so that the top-view ray tilts toward +/- h
    # for a top-down center view, this will create a true side exploration
    axis = np.cross(v0, h)
    na = np.linalg.norm(axis)
    if na < 1e-9:
        # fallback: choose an axis orthogonal to v0
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        axis = np.cross(z_axis, v0)
        na = np.linalg.norm(axis)
        if na < 1e-9:
            axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            axis = axis / na
    else:
        axis = axis / na

    theta = float(side_sign) * float(orbit_angle_rad)

    # rotate the full 3D vector -> keep full 3D radius constant
    v_new = _rodrigues_rotate(v0, axis, theta)
    p_new = c + v_new

    T_new = _look_at_T_wc(p_new, c, x_ref_w=(1.0, 0.0, 0.0))
    return T_new


def _make_front_occluder_confirm_pose(occluder_center_w: np.ndarray,
                                      target_center_w: np.ndarray,
                                      front_dir_w: np.ndarray,
                                      T_wc_ref: sm.SE3,
                                      forward_offset: float = 0.11,
                                      lateral_offset: float = 0.10,
                                      up_offset: float = 0.16) -> sm.SE3:
    """
    Build a side-above confirmation pose for a front occluder.

    The target-view occluder center is usually biased toward the visible portion
    only. A side-above confirmation view separates obstacle/target before we
    trust that center for obstacle multiview.
    """
    occ = np.asarray(occluder_center_w, dtype=np.float64).reshape(3,)
    tgt = np.asarray(target_center_w, dtype=np.float64).reshape(3,)
    front = np.asarray(front_dir_w, dtype=np.float64).reshape(3,)
    cam_now = np.asarray(T_wc_ref.t, dtype=np.float64).reshape(3,)

    front[2] = 0.0
    n_front = np.linalg.norm(front)
    if n_front < 1e-8:
        front = occ - tgt
        front[2] = 0.0
        n_front = np.linalg.norm(front)
    if n_front < 1e-8:
        front = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        front = front / n_front

    lateral = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), front)
    n_lat = np.linalg.norm(lateral)
    if n_lat < 1e-8:
        lateral = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        lateral = lateral / n_lat

    to_target_xy = tgt - occ
    to_target_xy[2] = 0.0
    target_span_xy = float(np.linalg.norm(to_target_xy))
    forward = max(float(forward_offset), 0.55 * target_span_xy)
    lateral_mag = max(float(lateral_offset), 0.45 * target_span_xy)
    up = max(float(up_offset), 0.12)

    cand_offsets = [
        front * forward + lateral * lateral_mag,
        front * forward - lateral * lateral_mag,
    ]
    cand_offsets = sorted(cand_offsets, key=lambda off: np.linalg.norm((occ + off)[:2] - cam_now[:2]))

    cam_pos_w = occ + cand_offsets[0]
    cam_pos_w[2] = max(occ[2] + up, cam_now[2] - 0.02)
    return _look_at_T_wc(cam_pos_w, occ, x_ref_w=(1.0, 0.0, 0.0))


def _confirm_front_occluder_from_side_view(env,
                                           occ_center_seed_w,
                                           target_center_w,
                                           front_dir_w,
                                           fovy_rad,
                                           cam_name: str,
                                           debug: bool = True,
                                           debug_dir: str = None,
                                           iter_tag: str = "clear_confirm"):
    occ_center_seed_w = np.asarray(occ_center_seed_w, dtype=np.float32).reshape(3,)
    target_center_w = np.asarray(target_center_w, dtype=np.float32).reshape(3,)
    front_dir_w = np.asarray(front_dir_w, dtype=np.float32).reshape(3,)

    T_wc_ref = get_T_wc_from_camera(env, cam_name)
    T_wc_confirm = _make_front_occluder_confirm_pose(
        occ_center_seed_w,
        target_center_w,
        front_dir_w,
        T_wc_ref=T_wc_ref,
    )
    if debug:
        print(
            f"[FrontOcc] side-confirm seed_center={np.round(occ_center_seed_w, 4)} "
            f"target_center={np.round(target_center_w, 4)} "
            f"cam_pos={np.round(np.asarray(T_wc_confirm.t, dtype=float), 4)}"
        )
    _move_camera_pose_closed_loop(
        env,
        cam_name=cam_name,
        T_wc_des=T_wc_confirm,
        duration=1.0,
        settle_steps=60,
        pos_tol=0.004,
        ang_tol_deg=1.8,
        max_iters=3,
        third_iter_pos_trigger=0.006,
        third_iter_ang_trigger=1.5,
        debug=debug,
    )

    imgs_occ = render_from_camera(env, cam_name, depth_mode='auto', debug=debug)
    rgb_occ = imgs_occ["img"]
    depth_occ = imgs_occ["depth"]
    T_wc_occ = get_T_wc_from_camera(env, cam_name)
    bgr_occ = cv2.cvtColor(rgb_occ, cv2.COLOR_RGB2BGR)
    if debug_dir is not None:
        save_debug_image(
            bgr_occ,
            _debug_iter_path(debug_dir, iter_tag, "rgb"),
            title=f"{iter_tag}: rgb",
        )

    h_occ, w_occ = bgr_occ.shape[:2]
    K_occ = _build_cam_intrinsics_from_fovy(w_occ, h_occ, fovy_rad)
    camera_occ = CameraInfo(w_occ, h_occ, K_occ[0, 0], K_occ[1, 1], K_occ[0, 2], K_occ[1, 2], 1.0)
    uv_occ, valid_occ = _project_world_points_to_image(occ_center_seed_w[None, :], T_wc_occ, camera_occ)
    if not np.any(valid_occ):
        return None

    click_uv = tuple(int(round(v)) for v in uv_occ[0])
    if debug:
        print(f"[FrontOcc] side-confirm click_uv={click_uv}")
    try:
        occ_inst = create_instance_from_click(bgr_occ, depth_occ, click_uv, camera_occ, T_wc_occ, role="target")
    except Exception:
        return None

    occ_mask = occ_inst.get("mask", None)
    pts_w = np.asarray(occ_inst.get("points_w", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
    if occ_mask is None or int(np.count_nonzero(occ_mask)) == 0 or pts_w.shape[0] < 80:
        return None

    occ_center_refined_w = occ_inst.get("bbox_center", None)
    if occ_center_refined_w is None:
        occ_center_refined_w = np.median(pts_w, axis=0).astype(np.float32)
    occ_center_refined_w = np.asarray(occ_center_refined_w, dtype=np.float32).reshape(3,)
    if debug:
        print(
            f"[FrontOcc] side-confirm refined_center={np.round(occ_center_refined_w, 4)} "
            f"points={pts_w.shape[0]}"
        )

    return {
        "bgr": bgr_occ,
        "depth": depth_occ,
        "T_wc": T_wc_occ,
        "camera": camera_occ,
        "click_uv": click_uv,
        "instance": occ_inst,
        "center_w": occ_center_refined_w,
    }


def estimate_object_center_from_mask(bgr: np.ndarray,
                                     depth_m: np.ndarray,
                                     mask: np.ndarray,
                                     T_wc: sm.SE3,
                                     fovy_rad: float):
    """Estimate object center from the segmented object.

    Returns a dict with:
      - center_uv: mask centroid in image pixels (u, v)
      - center_c : robust 3D center in camera frame
      - center_w : robust 3D center in world frame
      - cloud_center: masked object cloud (Open3D, camera frame)
    """
    if mask is None:
        raise RuntimeError('[object-center] segmentation mask is None.')

    if mask.ndim == 3:
        mask_bin = (mask[..., 0] > 0).astype(np.uint8)
    else:
        mask_bin = (mask > 0).astype(np.uint8)

    ys, xs = np.nonzero(mask_bin)
    if len(xs) == 0:
        raise RuntimeError('[object-center] empty segmentation mask.')

    u = float(np.mean(xs))
    v = float(np.mean(ys))

    _, cloud_center = get_and_process_data(bgr, depth_m, mask_bin, fovy_rad=fovy_rad)
    pts_c = np.asarray(cloud_center.points, dtype=np.float32)
    if pts_c.shape[0] == 0:
        raise RuntimeError('[object-center] masked point cloud is empty.')

    center_c = np.median(pts_c, axis=0).astype(np.float32)
    center_w = _cam_to_world_points(T_wc, center_c[None, :])[0].astype(np.float32)

    return {
        'center_uv': np.array([u, v], dtype=np.float32),
        'center_c': center_c,
        'center_w': center_w,
        'cloud_center': cloud_center,
    }

def goto_object_centered_observation_pose(env,
                                          object_center_w: np.ndarray,
                                          cam_name: str = EE_CAM_NAME,
                                          hover_height: float = 0.3,
                                          duration: float = 1.2,
                                          settle_steps: int = 80,
                                          debug: bool = True):
    """Move the EE-camera to a top-down observation pose above the segmented object center.

    Note:
      - This project uses MuJoCo world Z-up. So "directly above the object" means
        aligning camera x/y with the object center and placing camera z above it by
        `hover_height`.
      - If you truly want the camera to stay at the same z as the object center, set
        hover_height=0.0, but that is usually not a valid "top" observation pose.
    """
    object_center_w = np.asarray(object_center_w, dtype=float).reshape(3,)

    cam_pos_w = object_center_w.copy()
    cam_pos_w[2] = float(object_center_w[2] + hover_height)
    if np.linalg.norm(cam_pos_w - object_center_w) < 1e-6:
        cam_pos_w[2] += 0.15

    T_wc_des = _look_at_T_wc(cam_pos_w, object_center_w, x_ref_w=(1.0, 0.0, 0.0))

    if debug:
        print(f"[ObjCenter] object_center_w={np.round(object_center_w, 4)}")
        print(f"[ObjCenter] desired_cam_pos_w={np.round(cam_pos_w, 4)} hover_height={hover_height:.3f}")

    result = _move_camera_pose_closed_loop(
        env,
        cam_name=cam_name,
        T_wc_des=T_wc_des,
        duration=duration,
        settle_steps=max(int(settle_steps), 90),
        pos_tol=0.004,
        ang_tol_deg=1.8,
        max_iters=3,
        debug=debug,
    )
    return result["T_wc_actual"]


def refine_object_centered_observation_pose(env,
                                            cam_name: str = EE_CAM_NAME,
                                            hover_height: float = 0.22,
                                            duration: float = 0.8,
                                            settle_steps: int = 60,
                                            xy_tol: float = 0.01,
                                            z_tol: float = 0.01,
                                            debug: bool = True,
                                            target_class=None):
    """Closed-loop refinement after the coarse 'move above object' stage.

    Procedure:
      1) Capture once at the current 'top' pose.
      2) Re-segment the object and re-estimate the object center in world coordinates.
      3) If the current camera position is not centered above the refined object center
         (XY) or hover height is off (Z), perform one more Cartesian correction.

    Returns:
        dict with refined object center and the current/final desired camera pose.
    """
    model, _ = _get_mj_model_data(env)
    fovy_cam = get_cam_fovy_rad(model, cam_name)

    imgs = render_from_camera(env, cam_name, depth_mode='auto', debug=False)
    rgb = imgs['img']
    depth = imgs['depth']
    T_wc_now = get_T_wc_from_camera(env, cam_name)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    try:
        mask = segment_image(
            bgr,
            output_mask='mask_refine.png',
            target_class=target_class,
            interactive=False,
            allow_manual_click=False,
            conf_thresh=0.10,
        )
    except Exception as e:
        if debug:
            print(f"[ObjCenter][refine] skip refinement: YOLO26-seg did not find target from refined view ({type(e).__name__}: {e})")
        return {
            'object_center_w': None,
            'center_uv': None,
            'T_wc_before_refine': T_wc_now,
            'T_wc_des': T_wc_now,
            'desired_cam_pos_w': None,
            'xy_err': float("inf"),
            'z_err': float("inf"),
            'moved': False,
            'skipped': True,
            'reason': str(e),
        }

    obj_info = estimate_object_center_from_mask(
        bgr=bgr,
        depth_m=depth,
        mask=mask,
        T_wc=T_wc_now,
        fovy_rad=fovy_cam,
    )
    object_center_w = np.asarray(obj_info['center_w'], dtype=float).reshape(3,)
    cam_pos_now = np.asarray(T_wc_now.t, dtype=float).reshape(3,)

    desired_cam_pos_w = object_center_w.copy()
    desired_cam_pos_w[2] = float(object_center_w[2] + hover_height)

    xy_err = float(np.linalg.norm(cam_pos_now[:2] - desired_cam_pos_w[:2]))
    z_err = float(abs(cam_pos_now[2] - desired_cam_pos_w[2]))

    if debug:
        print(f"[ObjCenter][refine] uv={np.round(obj_info['center_uv'], 2)} center_w={np.round(object_center_w, 4)}")
        print(f"[ObjCenter][refine] cam_pos_now={np.round(cam_pos_now, 4)} desired_cam_pos_w={np.round(desired_cam_pos_w, 4)} "
              f"xy_err={xy_err:.4f} z_err={z_err:.4f}")

    moved = False
    T_wc_des = T_wc_now
    if (xy_err > float(xy_tol)) or (z_err > float(z_tol)):
        T_wc_des = goto_object_centered_observation_pose(
            env,
            object_center_w=object_center_w,
            cam_name=cam_name,
            hover_height=hover_height,
            duration=duration,
            settle_steps=settle_steps,
            debug=debug,
        )
        moved = True

    return {
        'object_center_w': object_center_w.astype(np.float32),
        'center_uv': np.asarray(obj_info['center_uv'], dtype=np.float32),
        'T_wc_before_refine': T_wc_now,
        'T_wc_des': T_wc_des,
        'desired_cam_pos_w': desired_cam_pos_w.astype(np.float32),
        'xy_err': xy_err,
        'z_err': z_err,
        'moved': moved,
    }

def cloud_from_rgbd_no_mask(color_bgr: np.ndarray, depth_m: np.ndarray, fovy_rad: float,
                           max_depth: float = 2.0):
    """Create an *unmasked* point cloud in the CV camera frame from RGB-D (MuJoCo rendered).
    Returns:
        pts_c (N,3), cols (N,3 in [0,1])
    """
    if color_bgr.dtype != np.float32:
        color = color_bgr.astype(np.float32) / 255.0
    else:
        color = np.clip(color_bgr, 0.0, 1.0).astype(np.float32)

    depth = depth_m.astype(np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]

    h, w = color.shape[:2]
    if depth.shape != (h, w):
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)

    K = _build_cam_intrinsics_from_fovy(w, h, fovy_rad)
    camera = CameraInfo(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2], 1.0)

    cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)  # (H,W,3)
    valid = np.isfinite(depth) & (depth > 0.0) & (depth < float(max_depth))
    pts_c = cloud[valid].astype(np.float32)
    cols = color[valid].astype(np.float32)
    return pts_c, cols


def _voxel_downsample_xyzrgb(pts: np.ndarray, cols: np.ndarray = None, voxel_size: float = 0.0):
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
    if pts.shape[0] == 0 or voxel_size is None or voxel_size <= 0:
        return pts, None if cols is None else np.asarray(cols, dtype=np.float32).reshape(-1, 3)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float32))
    if cols is not None:
        cols = np.asarray(cols, dtype=np.float32).reshape(-1, 3)
        if cols.shape[0] == pts.shape[0]:
            pcd.colors = o3d.utility.Vector3dVector(cols.astype(np.float32))
    pcd = pcd.voxel_down_sample(voxel_size=float(voxel_size))
    pts_ds = np.asarray(pcd.points, dtype=np.float32)
    cols_ds = np.asarray(pcd.colors, dtype=np.float32) if pcd.has_colors() else None
    return pts_ds, cols_ds


def _points_inside_instance_obb(points_w: np.ndarray, instance, margin: float = 0.02):
    pts_w = np.asarray(points_w, dtype=np.float32).reshape(-1, 3)
    if pts_w.shape[0] == 0 or instance is None:
        return np.zeros((pts_w.shape[0],), dtype=bool)
    center = np.asarray(instance.get("bbox_center", np.zeros((3,), dtype=np.float32)), dtype=np.float32).reshape(3,)
    R = np.asarray(instance.get("bbox_R", np.eye(3, dtype=np.float32)), dtype=np.float32).reshape(3, 3)
    extent = np.asarray(instance.get("bbox_extent", np.full((3,), 0.02, dtype=np.float32)), dtype=np.float32).reshape(3,)
    rel = (pts_w - center[None, :]) @ R
    half = 0.5 * extent + float(margin)
    return np.all(np.abs(rel) <= half[None, :], axis=1)


def _extract_side_target_point_sets(color_bgr: np.ndarray,
                                    depth_m: np.ndarray,
                                    T_wc: sm.SE3,
                                    fovy_rad: float,
                                    target_instance,
                                    target_class: str = None,
                                    bbox_margin: float = 0.03,
                                    max_dist_to_centroid: float = 0.20,
                                    debug_mask_path: str = None):
    color = np.asarray(color_bgr, dtype=np.uint8)
    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    h, w = depth.shape[:2]
    K = _build_cam_intrinsics_from_fovy(w, h, fovy_rad)
    camera = CameraInfo(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2], 1.0)
    cloud_org = create_point_cloud_from_depth_image(depth.astype(np.float32), camera, organized=True)
    valid = np.isfinite(depth) & (depth > 0.03) & (depth < 2.0)
    pts_c_valid = cloud_org[valid].astype(np.float32)
    pts_w_valid = _cam_to_world_points(T_wc, pts_c_valid)
    cols_valid = (color.astype(np.float32) / 255.0)[valid].astype(np.float32)

    if pts_w_valid.shape[0] == 0:
        mask = np.zeros((h, w), dtype=np.uint8)
        if debug_mask_path is not None:
            cv2.imwrite(debug_mask_path, mask)
        return {
            "mask": mask,
            "pts_c": np.zeros((0, 3), dtype=np.float32),
            "pts_w": np.zeros((0, 3), dtype=np.float32),
            "cols": np.zeros((0, 3), dtype=np.float32),
        }

    if target_instance is not None:
        center = np.asarray(target_instance.get("bbox_center", np.median(pts_w_valid, axis=0)), dtype=np.float32).reshape(3,)
        obb_keep = _points_inside_instance_obb(pts_w_valid, target_instance, margin=float(bbox_margin))
        proj_box = _project_instance_bbox_xyxy(target_instance, T_wc, camera, image_shape=(h, w))
    else:
        center = np.median(pts_w_valid, axis=0).astype(np.float32)
        obb_keep = np.ones((pts_w_valid.shape[0],), dtype=bool)
        proj_box = None

    keep_ctr = np.linalg.norm(pts_w_valid - center[None, :], axis=1) <= float(max_dist_to_centroid)

    box_keep = np.ones((pts_w_valid.shape[0],), dtype=bool)
    if proj_box is not None:
        pad = 10.0
        x0 = max(int(np.floor(proj_box[0] - pad)), 0)
        y0 = max(int(np.floor(proj_box[1] - pad)), 0)
        x1 = min(int(np.ceil(proj_box[2] + pad)), w - 1)
        y1 = min(int(np.ceil(proj_box[3] + pad)), h - 1)
        ys, xs = np.nonzero(valid)
        box_keep = (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)

    keep = obb_keep & keep_ctr & box_keep
    seg_mask = None
    if target_class is not None:
        try:
            seg_mask = segment_image(
                color,
                output_mask='mask_side_tmp.png',
                target_class=str(target_class),
                interactive=False,
                allow_manual_click=False,
                conf_thresh=0.15,
            )
        except Exception:
            seg_mask = None
    if seg_mask is not None:
        seg_mask = (np.asarray(seg_mask) > 0).astype(np.uint8)
        ys_valid, xs_valid = np.nonzero(valid)
        seg_keep = seg_mask[ys_valid, xs_valid] > 0
        seg_combined = seg_keep & keep_ctr
        if target_instance is not None:
            seg_combined = seg_combined & obb_keep
        if int(np.count_nonzero(seg_combined)) >= 60:
            keep = seg_combined

    candidate_idx = np.flatnonzero(keep)
    if target_instance is not None and candidate_idx.size >= 80:
        pts_candidate = pts_w_valid[candidate_idx].astype(np.float32)
        pts_refined = extract_instance_points_from_candidates(
            target_instance,
            pts_candidate,
            bbox_margin=min(float(bbox_margin), 0.022),
            max_seed_radius=min(float(max_dist_to_centroid), 0.14),
            cluster_eps=0.012,
            min_cluster_points=20,
        )
        if pts_refined.shape[0] >= 40:
            tree = cKDTree(pts_candidate.astype(np.float64))
            dists, nn_idx = tree.query(pts_refined.astype(np.float64), k=1)
            nn_idx = np.asarray(nn_idx[np.asarray(dists) < 1e-5], dtype=np.int64)
            if nn_idx.size >= 40:
                refined_keep = np.zeros((candidate_idx.shape[0],), dtype=bool)
                refined_keep[np.unique(nn_idx)] = True
                keep = np.zeros_like(keep)
                keep[candidate_idx[refined_keep]] = True
                candidate_idx = np.flatnonzero(keep)

    candidate_mask = np.zeros((h, w), dtype=np.uint8)
    ys, xs = np.nonzero(valid)
    candidate_mask[ys[keep], xs[keep]] = 255
    if debug_mask_path is not None:
        cv2.imwrite(debug_mask_path, candidate_mask)

    return {
        "mask": candidate_mask,
        "pts_c": pts_c_valid[keep].astype(np.float32),
        "pts_w": pts_w_valid[keep].astype(np.float32),
        "cols": cols_valid[keep].astype(np.float32),
    }


def mask_to_world_points(mask, depth_m, T_wc, fovy_rad, depth_min=0.03, depth_max=2.0):
    if mask.ndim == 3:
        mask = mask[..., 0]
    mask = (mask > 0).astype(np.uint8)

    h, w = mask.shape[:2]
    K = _build_cam_intrinsics_from_fovy(w, h, fovy_rad)
    camera = CameraInfo(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2], 1.0)

    cloud = create_point_cloud_from_depth_image(depth_m.astype(np.float32), camera, organized=True)
    valid = (mask > 0) & np.isfinite(depth_m) & (depth_m > depth_min) & (depth_m < depth_max)

    pts_c = cloud[valid].astype(np.float32)
    pts_w = _cam_to_world_points(T_wc, pts_c)
    return pts_w


scene_instances = []
_SCENE_INSTANCE_ID = 0
_CAM_SERVO_CONFIG_PRINTED = False


def _next_scene_instance_id():
    global _SCENE_INSTANCE_ID
    _SCENE_INSTANCE_ID += 1
    return int(_SCENE_INSTANCE_ID)


def reset_scene_instances():
    global scene_instances, _SCENE_INSTANCE_ID
    scene_instances = []
    _SCENE_INSTANCE_ID = 0


def _query_click_depth(depth_m: np.ndarray, u: int, v: int, search_radius: int = 6):
    h, w = depth_m.shape[:2]
    u = int(np.clip(u, 0, w - 1))
    v = int(np.clip(v, 0, h - 1))
    d0 = float(depth_m[v, u])
    if np.isfinite(d0) and d0 > 0.03:
        return d0, u, v
    for r in range(1, int(max(search_radius, 1)) + 1):
        u0 = max(0, u - r)
        u1 = min(w, u + r + 1)
        v0 = max(0, v - r)
        v1 = min(h, v + r + 1)
        patch = depth_m[v0:v1, u0:u1]
        valid = np.isfinite(patch) & (patch > 0.03)
        if np.any(valid):
            idx = np.argwhere(valid)[0]
            vv = int(v0 + idx[0])
            uu = int(u0 + idx[1])
            return float(depth_m[vv, uu]), uu, vv
    raise RuntimeError(f"[click-init] invalid depth around click ({u}, {v}).")


def _camera_point_from_uvd(u, v, depth_m, camera):
    fx = float(camera.fx)
    fy = float(camera.fy)
    cx = float(camera.cx)
    cy = float(camera.cy)
    x = (float(u) - cx) * float(depth_m) / max(fx, 1e-6)
    y = (float(v) - cy) * float(depth_m) / max(fy, 1e-6)
    return np.array([x, y, float(depth_m)], dtype=np.float32)


def _region_grow_depth_mask(depth_m: np.ndarray,
                            seed_u: int,
                            seed_v: int,
                            seed_depth: float,
                            max_search_radius: int = 120,
                            abs_depth_thresh: float = 0.012,
                            rel_depth_thresh: float = 0.06,
                            local_smooth_thresh: float = 0.008,
                            min_pixels: int = 40,
                            max_pixels: int = 25000):
    h, w = depth_m.shape[:2]
    seed_u = int(np.clip(seed_u, 0, w - 1))
    seed_v = int(np.clip(seed_v, 0, h - 1))
    seed_depth = float(seed_depth)
    grow_thresh = max(float(abs_depth_thresh), float(rel_depth_thresh) * max(seed_depth, 1e-3))
    smooth_thresh = max(float(local_smooth_thresh), 0.5 * grow_thresh)

    mask = np.zeros((h, w), dtype=np.uint8)
    visited = np.zeros((h, w), dtype=np.uint8)
    q = deque([(seed_u, seed_v)])
    visited[seed_v, seed_u] = 1
    accepted = 0

    while q and accepted < int(max_pixels):
        u, v = q.popleft()
        d = float(depth_m[v, u])
        if (not np.isfinite(d)) or d <= 0.03:
            continue
        if abs(d - seed_depth) > grow_thresh:
            continue
        if max(abs(u - seed_u), abs(v - seed_v)) > int(max_search_radius):
            continue

        mask[v, u] = 1
        accepted += 1
        for dv in (-1, 0, 1):
            for du in (-1, 0, 1):
                if du == 0 and dv == 0:
                    continue
                uu = u + du
                vv = v + dv
                if uu < 0 or uu >= w or vv < 0 or vv >= h or visited[vv, uu]:
                    continue
                visited[vv, uu] = 1
                dn = float(depth_m[vv, uu])
                if (not np.isfinite(dn)) or dn <= 0.03:
                    continue
                if abs(dn - seed_depth) <= grow_thresh and abs(dn - d) <= smooth_thresh:
                    q.append((uu, vv))

    if accepted < int(min_pixels):
        return np.zeros((h, w), dtype=np.uint8)

    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_cc <= 1:
        return mask
    seed_label = int(labels[seed_v, seed_u])
    if seed_label > 0:
        return (labels == seed_label).astype(np.uint8)
    best_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == best_label).astype(np.uint8)


def _bbox_corners_world(instance):
    center = np.asarray(instance.get("bbox_center", np.zeros((3,), dtype=np.float32)), dtype=np.float32).reshape(3,)
    R = np.asarray(instance.get("bbox_R", np.eye(3, dtype=np.float32)), dtype=np.float32).reshape(3, 3)
    extent = np.asarray(instance.get("bbox_extent", np.full((3,), 0.02, dtype=np.float32)), dtype=np.float32).reshape(3,)
    half = 0.5 * extent
    signs = np.array([
        [-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
        [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1],
    ], dtype=np.float32)
    return center[None, :] + (signs * half[None, :]) @ R.T


def _project_world_points_to_image(pts_w, T_wc, camera):
    pts_w = np.asarray(pts_w, dtype=np.float32).reshape(-1, 3)
    if pts_w.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=bool)
    pts_c = _world_to_cam_points(T_wc, pts_w)
    z = pts_c[:, 2]
    valid = z > 1e-5
    uv = np.zeros((pts_c.shape[0], 2), dtype=np.float32)
    uv[:, 0] = float(camera.fx) * (pts_c[:, 0] / np.maximum(z, 1e-6)) + float(camera.cx)
    uv[:, 1] = float(camera.fy) * (pts_c[:, 1] / np.maximum(z, 1e-6)) + float(camera.cy)
    return uv, valid


def _project_instance_bbox_xyxy(instance, T_wc, camera, image_shape=None):
    corners_w = _bbox_corners_world(instance)
    uv, valid = _project_world_points_to_image(corners_w, T_wc, camera)
    if not np.any(valid):
        return None
    uv = uv[valid]
    x0, y0 = np.min(uv, axis=0)
    x1, y1 = np.max(uv, axis=0)
    if image_shape is not None:
        h, w = image_shape[:2]
        x0 = float(np.clip(x0, 0, w - 1))
        x1 = float(np.clip(x1, 0, w - 1))
        y0 = float(np.clip(y0, 0, h - 1))
        y1 = float(np.clip(y1, 0, h - 1))
    if x1 <= x0 or y1 <= y0:
        return None
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def _bbox_overlap_ratio_xyxy(box_a, box_b):
    if box_a is None or box_b is None:
        return 0.0
    ax0, ay0, ax1, ay1 = [float(v) for v in box_a]
    bx0, by0, bx1, by1 = [float(v) for v in box_b]
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max((ax1 - ax0) * (ay1 - ay0), 1e-6)
    return float(inter / area_a)


def _bbox_area_ratio_xyxy(box, image_shape):
    if box is None or image_shape is None:
        return 0.0
    h, w = image_shape[:2]
    x0, y0, x1, y1 = [float(v) for v in box]
    area = max(x1 - x0, 0.0) * max(y1 - y0, 0.0)
    return float(area / max(float(h * w), 1.0))


def _compute_projected_bbox_view_metrics(target_instance,
                                         scene_instances,
                                         T_wc_view,
                                         camera,
                                         image_shape,
                                         T_wc_current=None):
    if target_instance is None or camera is None or image_shape is None:
        return {
            "target_bbox_area": 0.0,
            "target_bbox_gain": 0.5,
            "bbox_overlap_penalty": 0.0,
            "bbox_separation": 1.0,
            "bbox_visibility": 0.0,
        }
    target_xyxy = _project_instance_bbox_xyxy(target_instance, T_wc_view, camera, image_shape=image_shape)
    if target_xyxy is None:
        return {
            "target_bbox_area": 0.0,
            "target_bbox_gain": 0.0,
            "bbox_overlap_penalty": 1.0,
            "bbox_separation": 0.0,
            "bbox_visibility": 0.0,
        }
    target_area = _bbox_area_ratio_xyxy(target_xyxy, image_shape)
    current_area = target_area
    if T_wc_current is not None:
        current_xyxy = _project_instance_bbox_xyxy(target_instance, T_wc_current, camera, image_shape=image_shape)
        if current_xyxy is not None:
            current_area = _bbox_area_ratio_xyxy(current_xyxy, image_shape)
    area_gain = float(np.clip((target_area - current_area) / max(current_area, 1e-6), -1.0, 1.0))
    area_gain_01 = float(np.clip(0.5 + 0.5 * area_gain, 0.0, 1.0))
    bbox_visibility = float(np.clip(target_area / max(current_area, 1e-6), 0.0, 1.0))
    cam_pos = np.asarray(T_wc_view.t, dtype=np.float32).reshape(3,)
    target_center = np.asarray(target_instance.get("bbox_center", np.zeros((3,), dtype=np.float32)), dtype=np.float32).reshape(3,)
    target_depth = float(np.linalg.norm(target_center - cam_pos))
    occ_penalties = []
    for inst in scene_instances or []:
        if int(inst.get("id", -1)) == int(target_instance.get("id", -999)):
            continue
        inst_xyxy = _project_instance_bbox_xyxy(inst, T_wc_view, camera, image_shape=image_shape)
        overlap = _bbox_overlap_ratio_xyxy(target_xyxy, inst_xyxy)
        if overlap <= 1e-6:
            continue
        inst_center = np.asarray(inst.get("bbox_center", np.zeros((3,), dtype=np.float32)), dtype=np.float32).reshape(3,)
        inst_depth = float(np.linalg.norm(inst_center - cam_pos))
        depth_factor = float(np.clip((target_depth - inst_depth) / max(target_depth, 1e-6), 0.0, 1.0))
        role_weight = 1.0 if str(inst.get("role", "unknown")) == "obstacle" else 0.8
        occ_penalties.append(float(overlap * max(depth_factor, 0.35) * role_weight))
    overlap_pen = float(np.clip(max(occ_penalties) if len(occ_penalties) > 0 else 0.0, 0.0, 1.0))
    return {
        "target_bbox_area": float(target_area),
        "target_bbox_gain": float(area_gain_01),
        "bbox_overlap_penalty": float(overlap_pen),
        "bbox_separation": float(1.0 - overlap_pen),
        "bbox_visibility": float(bbox_visibility),
    }


def _mask_xyxy(mask):
    if mask is None:
        return None
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[..., 0]
    ys, xs = np.nonzero(m > 0)
    if xs.size == 0:
        return None
    return np.array([float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())], dtype=np.float32)


def _draw_xyxy(img, box, color, thickness=2, label=None):
    if box is None:
        return
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    cv2.rectangle(img, (x0, y0), (x1, y1), color, int(thickness))
    if label:
        cv2.putText(img, str(label), (x0, max(18, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def save_debug_image(image_bgr, output_path, title=None):
    if image_bgr is None:
        return
    canvas = np.asarray(image_bgr, dtype=np.uint8).copy()
    if title:
        cv2.putText(canvas, str(title), (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.putText(canvas, str(title), (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 1, cv2.LINE_AA)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, canvas)


def save_yolo_detection_debug_overlay(image_bgr,
                                      output_path,
                                      target_class=None,
                                      conf_thresh=0.15,
                                      title=None):
    if image_bgr is None:
        return
    try:
        _, vis_img = detect_objects(
            image_or_path=image_bgr,
            target_class=target_class,
            conf_thresh=conf_thresh,
        )
        canvas = np.asarray(vis_img, dtype=np.uint8) if vis_img is not None else np.asarray(image_bgr, dtype=np.uint8).copy()
    except Exception as e:
        canvas = np.asarray(image_bgr, dtype=np.uint8).copy()
        cv2.putText(canvas, f"YOLO debug failed: {type(e).__name__}", (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    if title:
        cv2.putText(canvas, str(title), (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.putText(canvas, str(title), (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 1, cv2.LINE_AA)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, canvas)


def save_scene_instance_debug_overlay(image_bgr,
                                      instances,
                                      T_wc,
                                      camera,
                                      output_path,
                                      title=None,
                                      image_shape=None):
    if image_bgr is None:
        return
    canvas = np.asarray(image_bgr, dtype=np.uint8).copy()
    img_shape = canvas.shape[:2] if image_shape is None else image_shape
    colors = {
        "target": (40, 60, 230),
        "obstacle": (30, 200, 240),
        "unknown": (180, 220, 60),
    }
    for inst in instances:
        role = str(inst.get("role", "unknown"))
        color = colors.get(role, colors["unknown"])
        label = str(inst.get("label", role))
        mask = inst.get("mask", None)
        if mask is not None:
            m = np.asarray(mask, dtype=np.uint8)
            if m.ndim == 3:
                m = m[..., 0]
            m = (m > 0).astype(np.uint8)
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, color, 1)
            _draw_xyxy(canvas, _mask_xyxy(m), color, thickness=1, label=f"{label}:mask")
        proj_box = None if (T_wc is None or camera is None) else _project_instance_bbox_xyxy(inst, T_wc, camera, image_shape=img_shape)
        _draw_xyxy(canvas, proj_box, color, thickness=2, label=f"{label}:{role}")
    if title:
        cv2.putText(canvas, str(title), (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.putText(canvas, str(title), (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 1, cv2.LINE_AA)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, canvas)


def _debug_iter_path(debug_dir, iter_tag, stem, ext=".png"):
    os.makedirs(debug_dir, exist_ok=True)
    return os.path.join(debug_dir, f"{iter_tag}_{stem}{ext}")


def _instance_from_points(points_w: np.ndarray,
                          seed_w: np.ndarray,
                          role: str = "unknown",
                          instance_id: int = None,
                          full_points_w: np.ndarray = None):
    pts = np.asarray(points_w, dtype=np.float32).reshape(-1, 3)
    if pts.shape[0] == 0:
        raise RuntimeError("[instance] empty point set.")
    mu = pts.mean(axis=0, keepdims=True)
    X = pts - mu
    if pts.shape[0] >= 3:
        _, _, Vt = np.linalg.svd(X.astype(np.float64), full_matrices=False)
        R = Vt.T.astype(np.float32)
    else:
        R = np.eye(3, dtype=np.float32)
    proj = X @ R
    pmin = proj.min(axis=0)
    pmax = proj.max(axis=0)
    extent = np.maximum((pmax - pmin).astype(np.float32), 1e-3)
    center_local = 0.5 * (pmin + pmax)
    bbox_center = (mu.reshape(3,) + R @ center_local.astype(np.float32)).astype(np.float32)

    visible_ratio = 1.0
    if full_points_w is not None and np.asarray(full_points_w).reshape(-1, 3).shape[0] > 0:
        full_pts = np.asarray(full_points_w, dtype=np.float32).reshape(-1, 3)
        rel = (full_pts - bbox_center[None, :]) @ R
        inside = np.all(np.abs(rel) <= (0.5 * extent[None, :] + 0.01), axis=1)
        denom = int(np.count_nonzero(inside))
        if denom > 0:
            visible_ratio = float(np.clip(pts.shape[0] / float(denom), 0.0, 1.0))

    return {
        "id": int(_next_scene_instance_id() if instance_id is None else instance_id),
        "seed": np.asarray(seed_w, dtype=np.float32).reshape(3,),
        "points": pts.astype(np.float32),
        "bbox_center": bbox_center.astype(np.float32),
        "bbox_R": R.astype(np.float32),
        "bbox_extent": extent.astype(np.float32),
        "visible_ratio": float(visible_ratio),
        "role": str(role),
    }


def create_instance_from_click(rgb, depth, click_uv, camera, T_wc, role="unknown"):
    if depth.ndim == 3:
        depth = depth[..., 0]
    depth = depth.astype(np.float32)
    u, v = int(click_uv[0]), int(click_uv[1])
    depth_seed, uu, vv = _query_click_depth(depth, u, v)
    seed_c = _camera_point_from_uvd(uu, vv, depth_seed, camera)
    seed_w = _cam_to_world_points(T_wc, seed_c[None, :])[0].astype(np.float32)
    cloud = create_point_cloud_from_depth_image(depth.astype(np.float32), camera, organized=True)
    valid = np.isfinite(depth) & (depth > 0.03) & (depth < 2.0)
    pts_c = cloud[valid].astype(np.float32)
    pts_w = _cam_to_world_points(T_wc, pts_c)
    if pts_w.shape[0] == 0:
        raise RuntimeError("[click-init] no valid points in depth image.")

    click_mask = _region_grow_depth_mask(depth, uu, vv, depth_seed)
    inst_pts = np.zeros((0, 3), dtype=np.float32)
    if np.count_nonzero(click_mask) > 0:
        inst_pts = _cam_to_world_points(T_wc, cloud[click_mask > 0].astype(np.float32))

    if inst_pts.shape[0] < 40:
        local_radius = max(0.04, 0.05 * float(depth_seed))
        d = np.linalg.norm(pts_w - seed_w[None, :], axis=1)
        local_pts = pts_w[d <= float(local_radius)]
        if local_pts.shape[0] < 20:
            local_pts = pts_w[d <= float(local_radius * 1.6)]
        if local_pts.shape[0] == 0:
            raise RuntimeError("[click-init] local neighborhood around click is empty.")
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(local_pts.astype(np.float64))
        labels = np.asarray(pcd.cluster_dbscan(eps=max(0.010, 0.016 * float(depth_seed)), min_points=20, print_progress=False), dtype=np.int32)
        if labels.size == 0 or np.all(labels < 0):
            inst_pts = local_pts
        else:
            best_label, best_dist = -1, float("inf")
            for lb in np.unique(labels[labels >= 0]):
                cluster_pts = local_pts[labels == lb]
                dist_seed = float(np.linalg.norm(cluster_pts.mean(axis=0) - seed_w))
                if dist_seed < best_dist:
                    best_label, best_dist = int(lb), dist_seed
            inst_pts = local_pts[labels == best_label] if best_label >= 0 else local_pts

    inst = _instance_from_points(inst_pts, seed_w=seed_w, role=role, full_points_w=pts_w)
    inst["mask"] = click_mask.astype(np.uint8) if np.count_nonzero(click_mask) > 0 else None
    inst["click_uv"] = np.array([uu, vv], dtype=np.int32)
    inst["xyxy"] = _mask_xyxy(inst["mask"]) if inst["mask"] is not None else None
    inst["label"] = role
    return inst


def extract_instance_points_from_candidates(instance,
                                            candidate_points_w,
                                            bbox_margin: float = 0.018,
                                            max_seed_radius: float = 0.14,
                                            cluster_eps: float = 0.014,
                                            min_cluster_points: int = 25):
    pts = np.asarray(candidate_points_w, dtype=np.float32).reshape(-1, 3)
    if pts.shape[0] == 0:
        return pts
    center = np.asarray(instance.get("bbox_center", np.median(pts, axis=0)), dtype=np.float32).reshape(3,)
    R = np.asarray(instance.get("bbox_R", np.eye(3, dtype=np.float32)), dtype=np.float32).reshape(3, 3)
    extent = np.asarray(instance.get("bbox_extent", np.full((3,), 0.04, dtype=np.float32)), dtype=np.float32).reshape(3,)
    seed = np.asarray(instance.get("seed", center), dtype=np.float32).reshape(3,)
    rel_local = (pts - center[None, :]) @ R
    inside_bbox = np.all(np.abs(rel_local) <= (0.5 * extent[None, :] + float(bbox_margin)), axis=1)
    near_seed = np.linalg.norm(pts - seed[None, :], axis=1) <= float(max_seed_radius)
    keep = inside_bbox & near_seed
    if np.count_nonzero(keep) < max(int(min_cluster_points), 20):
        keep = near_seed
    pts_keep = pts[keep]
    if pts_keep.shape[0] == 0:
        return pts_keep
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_keep.astype(np.float64))
    labels = np.asarray(pcd.cluster_dbscan(eps=float(max(cluster_eps, 1e-3)), min_points=int(max(min_cluster_points, 5)), print_progress=False), dtype=np.int32)
    if labels.size == 0 or np.all(labels < 0):
        return pts_keep
    seed_idx = int(np.argmin(np.linalg.norm(pts_keep - seed[None, :], axis=1)))
    seed_label = int(labels[seed_idx])
    if seed_label >= 0:
        return pts_keep[labels == seed_label]
    best_label, best_dist = -1, float("inf")
    for lb in np.unique(labels[labels >= 0]):
        cluster_pts = pts_keep[labels == lb]
        dist_seed = float(np.linalg.norm(cluster_pts.mean(axis=0) - seed))
        if dist_seed < best_dist:
            best_label, best_dist = int(lb), dist_seed
    return pts_keep[labels == best_label] if best_label >= 0 else pts_keep


def _extract_instance_points_adaptive(instance,
                                      candidate_points_w,
                                      strict_params=None,
                                      loose_params=None,
                                      min_keep_ratio: float = 0.20,
                                      min_keep_points: int = 300,
                                      debug_label: str = None):
    pts_raw = np.asarray(candidate_points_w, dtype=np.float32).reshape(-1, 3)
    if pts_raw.shape[0] == 0:
        return pts_raw

    strict_defaults = dict(bbox_margin=0.024, max_seed_radius=0.16, cluster_eps=0.015, min_cluster_points=20)
    loose_defaults = dict(bbox_margin=0.045, max_seed_radius=0.24, cluster_eps=0.020, min_cluster_points=12)
    if strict_params is not None:
        strict_defaults.update(strict_params)
    if loose_params is not None:
        loose_defaults.update(loose_params)

    pts_strict = extract_instance_points_from_candidates(instance, pts_raw, **strict_defaults)
    keep_thr = max(int(min_keep_points), int(np.ceil(float(min_keep_ratio) * pts_raw.shape[0])))
    if pts_strict.shape[0] >= keep_thr:
        return pts_strict

    pts_loose = extract_instance_points_from_candidates(instance, pts_raw, **loose_defaults)
    if pts_loose.shape[0] > pts_strict.shape[0]:
        if debug_label is not None:
            print(
                f"[{debug_label}] relaxed instance extraction "
                f"{pts_strict.shape[0]} -> {pts_loose.shape[0]} from raw={pts_raw.shape[0]}"
            )
        return pts_loose
    return pts_strict


def update_instance_with_new_view(instance, new_points, voxel_size: float = 0.0020):
    pts_old = np.asarray(instance.get("points", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
    pts_new_raw = np.asarray(new_points, dtype=np.float32).reshape(-1, 3)
    pts_new = _extract_instance_points_adaptive(
        instance,
        pts_new_raw,
        strict_params=dict(bbox_margin=0.028, max_seed_radius=0.18, cluster_eps=0.016, min_cluster_points=16),
        loose_params=dict(bbox_margin=0.055, max_seed_radius=0.28, cluster_eps=0.022, min_cluster_points=8),
        min_keep_ratio=0.12,
        min_keep_points=180,
        debug_label="InstanceUpdate",
    )
    if pts_new.shape[0] == 0:
        return instance
    pts = np.concatenate([pts_old, pts_new], axis=0) if pts_old.shape[0] > 0 else pts_new
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    if voxel_size is not None and voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size=float(voxel_size))
    merged = np.asarray(pcd.points, dtype=np.float32)
    updated = _instance_from_points(merged, seed_w=np.asarray(instance.get("seed", merged.mean(axis=0)), dtype=np.float32), role=str(instance.get("role", "unknown")), instance_id=int(instance.get("id", _next_scene_instance_id())), full_points_w=merged)
    old_vis = float(instance.get("visible_ratio", 0.0))
    old_extent = np.asarray(instance.get("bbox_extent", np.zeros((3,), dtype=np.float32)), dtype=np.float32).reshape(3,)
    new_extent = np.asarray(updated.get("bbox_extent", np.zeros((3,), dtype=np.float32)), dtype=np.float32).reshape(3,)
    point_gain = float(np.clip((merged.shape[0] - max(pts_old.shape[0], 1)) / max(float(max(pts_old.shape[0], 1)), 1.0), 0.0, 1.0))
    span_gain = float(np.clip((np.linalg.norm(new_extent) - np.linalg.norm(old_extent)) / max(np.linalg.norm(old_extent), 1e-6), 0.0, 1.0))
    updated["visible_ratio"] = float(np.clip(max(old_vis, old_vis + (1.0 - old_vis) * (0.45 * point_gain + 0.55 * span_gain)), 0.0, 1.0))
    for key in ("label", "mask", "xyxy", "center"):
        if key in instance and key not in updated:
            updated[key] = instance[key]
    return updated


def _replace_scene_instance(instances, updated_instance):
    out, replaced = [], False
    updated_id = int(updated_instance.get("id", -1))
    for inst in instances:
        if int(inst.get("id", -999)) == updated_id:
            out.append(updated_instance)
            replaced = True
        else:
            out.append(inst)
    if not replaced:
        out.append(updated_instance)
    return out


def assess_instance_observation(instance, min_visible_ratio: float = 0.68, min_points: int = 1200):
    pts = np.asarray(instance.get("points", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
    visible_ratio = float(instance.get("visible_ratio", 0.0))
    extent = np.asarray(instance.get("bbox_extent", np.zeros((3,), dtype=np.float32)), dtype=np.float32).reshape(3,)
    span = float(np.linalg.norm(extent))
    return {
        "visible_ratio": visible_ratio,
        "num_points": int(pts.shape[0]),
        "bbox_extent": extent,
        "bbox_span": span,
        "well_observed": bool((visible_ratio >= float(min_visible_ratio)) and (pts.shape[0] >= int(min_points))),
    }


def compute_occluders(target, scene_instances, camera_pos, T_wc=None, camera=None, image_shape=None, min_projected_overlap: float = 0.08):
    target_center = np.asarray(target["bbox_center"], dtype=np.float32).reshape(3,)
    cam = np.asarray(camera_pos, dtype=np.float32).reshape(3,)
    rt = target_center - cam
    dt = float(np.linalg.norm(rt))
    if dt < 1e-6:
        return []
    rt_dir = rt / dt
    target_radius = 0.5 * float(np.linalg.norm(np.asarray(target["bbox_extent"], dtype=np.float32)))
    target_xyxy = None if (T_wc is None or camera is None) else _project_instance_bbox_xyxy(target, T_wc, camera, image_shape=image_shape)
    out = []
    for inst in scene_instances:
        if int(inst.get("id", -1)) == int(target.get("id", -999)):
            continue
        ci = np.asarray(inst["bbox_center"], dtype=np.float32).reshape(3,)
        ri = ci - cam
        di = float(np.linalg.norm(ri))
        if di < 1e-6 or di >= dt or float(np.dot(ri, rt)) <= 0.0:
            continue
        ri_dir = ri / di
        occ_radius = 0.5 * float(np.linalg.norm(np.asarray(inst["bbox_extent"], dtype=np.float32)))
        ang = float(np.arccos(np.clip(np.dot(ri_dir, rt_dir), -1.0, 1.0)))
        overlap_ang = np.arctan2(target_radius + occ_radius, max(dt, 1e-6))
        if ang > overlap_ang:
            continue
        inst_copy = dict(inst)
        proj_overlap = 0.0
        if target_xyxy is not None and T_wc is not None and camera is not None:
            occ_xyxy = _project_instance_bbox_xyxy(inst, T_wc, camera, image_shape=image_shape)
            proj_overlap = _bbox_overlap_ratio_xyxy(target_xyxy, occ_xyxy)
            if proj_overlap < float(min_projected_overlap):
                continue
            inst_copy["projected_xyxy"] = occ_xyxy
        inst_copy["projected_overlap"] = float(proj_overlap)
        inst_copy["target_depth_gap"] = float(dt - di)
        out.append(inst_copy)
    out.sort(key=lambda x: (-float(x.get("projected_overlap", 0.0)), x["target_depth_gap"], -float(x.get("visible_ratio", 0.0))))
    return out


def _dir_xy_from_world_vector(vec_w):
    v = np.asarray(vec_w, dtype=np.float32).reshape(3,)
    d = v[:2]
    n = float(np.linalg.norm(d))
    if n < 1e-8:
        return np.array([1.0, 0.0], dtype=np.float32)
    return (d / n).astype(np.float32)


def generate_occlusion_aware_nbv(target, occluders, camera_pos=None):
    center = np.asarray(target["bbox_center"], dtype=np.float32).reshape(3,)
    R = np.asarray(target["bbox_R"], dtype=np.float32).reshape(3, 3)
    major_xy = _dir_xy_from_world_vector(R[:, 0])
    minor_xy = _dir_xy_from_world_vector(R[:, 1])
    candidates, seen = [], []

    def _add(dir_xy, reason):
        d = _normalize_dir_xy(dir_xy)
        key = tuple(np.round(d, 3))
        if key in seen:
            return
        seen.append(key)
        candidates.append({"dir_xy": d.astype(np.float32), "reason": str(reason)})

    if len(occluders) == 0:
        _add(major_xy, "default_major")
        _add(-major_xy, "default_major_opposite")
        _add(minor_xy, "default_minor")
        return candidates

    for occ in occluders:
        rel = np.asarray(occ["bbox_center"], dtype=np.float32).reshape(3,) - center
        rel_local = R.T @ rel
        if rel[2] > 0.03 and abs(rel[2]) >= max(abs(rel[0]), abs(rel[1])):
            _add(minor_xy, "occluder_above_side")
            _add(-minor_xy, "occluder_above_side_opposite")
        elif abs(rel_local[1]) >= abs(rel_local[0]):
            sign = 1.0 if rel_local[1] >= 0.0 else -1.0
            _add(-sign * minor_xy, "occluder_lateral_opposite")
            _add(sign * major_xy, "occluder_lateral_secondary")
        else:
            occ_dir = _dir_xy_from_world_vector(rel)
            side = np.array([-occ_dir[1], occ_dir[0]], dtype=np.float32)
            _add(side, "occluder_front_side")
            _add(-side, "occluder_front_side_opposite")
    return candidates[:3]


def score_occlusion_aware_views(candidate_views, target, occluders, camera_pos):
    cam = np.asarray(camera_pos, dtype=np.float32).reshape(3,)
    target_center = np.asarray(target["bbox_center"], dtype=np.float32).reshape(3,)
    cur_dir = _dir_xy_from_world_vector(target_center - cam)
    scored = []
    for cand in candidate_views:
        d = _normalize_dir_xy(cand["dir_xy"])
        sep = 0.0
        for occ in occluders:
            occ_dir = _dir_xy_from_world_vector(np.asarray(occ["bbox_center"], dtype=np.float32) - target_center)
            sep += float(np.clip(0.5 * (1.0 - np.dot(d, occ_dir)), 0.0, 1.0))
        sep = sep / max(len(occluders), 1)
        visible_gain = float(np.clip(0.4 + 0.6 * sep, 0.0, 1.0))
        bbox_gain = float(np.clip(0.3 + 0.7 * sep, 0.0, 1.0))
        motion_penalty = float(np.clip(0.5 * (1.0 - np.dot(d, cur_dir)), 0.0, 1.0))
        item = dict(cand)
        item.update({
            "target_visible_area": visible_gain,
            "target_bbox_gain": bbox_gain,
            "occluder_separation": sep,
            "large_motion_penalty": motion_penalty,
            "score": float(0.38 * visible_gain + 0.28 * bbox_gain + 0.24 * sep - 0.10 * motion_penalty),
        })
        scored.append(item)
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored


def select_occlusion_aware_view_dirs(target, scene_instances, camera_pos, top_k: int = 2, debug: bool = True, T_wc=None, camera=None, image_shape=None):
    occluders = compute_occluders(target, scene_instances, camera_pos, T_wc=T_wc, camera=camera, image_shape=image_shape)
    if len(occluders) == 0:
        return None, occluders, []
    cand_views = generate_occlusion_aware_nbv(target, occluders, camera_pos=camera_pos)
    scored_views = score_occlusion_aware_views(cand_views, target, occluders, camera_pos)
    if debug and len(scored_views) > 0:
        print("[ClickNBV] top candidates:")
        for item in scored_views[: min(3, len(scored_views))]:
            print(
                f"  dir={np.round(item['dir_xy'],4)} score={item['score']:.4f} "
                f"vis={item['target_visible_area']:.4f} bbox={item['target_bbox_gain']:.4f} "
                f"sep={item['occluder_separation']:.4f} motion_pen={item['large_motion_penalty']:.4f} reason={item['reason']}"
            )
    picked = [np.asarray(item["dir_xy"], dtype=np.float32) for item in scored_views[: max(int(top_k), 1)]]
    if len(picked) == 1:
        picked.append(-picked[0])
    return picked[:2], occluders, scored_views


def build_o3d_cloud_from_world_points(points_w, T_wc_center, color_rgb=(0.7, 0.7, 0.7), voxel_size: float = 0.0015):
    pts_w = np.asarray(points_w, dtype=np.float32).reshape(-1, 3)
    if pts_w.shape[0] == 0:
        raise RuntimeError("[instance-cloud] empty world points.")
    pts_c = _world_to_cam_points(T_wc_center, pts_w)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_c.astype(np.float32))
    cols = np.tile(np.asarray(color_rgb, dtype=np.float32).reshape(1, 3), (pts_c.shape[0], 1))
    pcd.colors = o3d.utility.Vector3dVector(cols)
    if voxel_size is not None and voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size=float(voxel_size))
    try:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    except Exception:
        pass
    return pcd


def build_scene_instances_from_view(target_mask, context_dets, depth0, T_wc0, fovy_rad):
    h, w = target_mask.shape[:2]
    K = _build_cam_intrinsics_from_fovy(w, h, fovy_rad)
    camera = CameraInfo(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2], 1.0)
    full_pts_w = _cam_to_world_points(T_wc0, cloud_from_rgbd_no_mask(np.zeros((h, w, 3), dtype=np.uint8), depth0, fovy_rad)[0])
    instances = []
    target_pts_w = mask_to_world_points(target_mask, depth0, T_wc0, fovy_rad)
    if target_pts_w.shape[0] > 0:
        target_seed = np.median(target_pts_w, axis=0).astype(np.float32)
        target_inst = _instance_from_points(target_pts_w, seed_w=target_seed, role="target", full_points_w=full_pts_w)
        target_inst["label"] = "target"
        target_inst["mask"] = (target_mask > 0).astype(np.uint8)
        target_inst["xyxy"] = _mask_xyxy(target_mask)
        instances.append(target_inst)
    for det in context_dets:
        mask = det.get("mask", None)
        if mask is None:
            continue
        pts_w = mask_to_world_points(mask, depth0, T_wc0, fovy_rad)
        if pts_w.shape[0] == 0:
            continue
        seed = np.median(pts_w, axis=0).astype(np.float32)
        inst = _instance_from_points(pts_w, seed_w=seed, role="obstacle", full_points_w=full_pts_w)
        inst["label"] = str(det.get("label", "unknown"))
        inst["mask"] = mask.astype(np.uint8)
        inst["xyxy"] = _mask_xyxy(mask)
        instances.append(inst)
    return instances, camera


def _collect_single_click_uv(image_bgr, window_name="Click Instance"):
    show_img = image_bgr.copy()
    clicked = {"pt": None}
    cv2.imshow(window_name, show_img)

    def _cb(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked["pt"] = (int(x), int(y))

    cv2.setMouseCallback(window_name, _cb)
    while clicked["pt"] is None:
        key = cv2.waitKey(10)
        if key == 27:
            cv2.destroyWindow(window_name)
            return None
    cv2.destroyWindow(window_name)
    return clicked["pt"]


def maybe_collect_click_instances(center_bgr, depth0, camera, T_wc0):
    created = []
    while True:
        role = input("[ClickInit] add instance role [target/obstacle/unknown/done]: ").strip().lower()
        if role in ("", "done", "finish", "no", "n"):
            break
        if role not in ("target", "obstacle", "unknown"):
            print("[ClickInit] invalid role.")
            continue
        click_uv = _collect_single_click_uv(center_bgr, window_name=f"Click {role}")
        if click_uv is None:
            break
        inst = create_instance_from_click(center_bgr, depth0, click_uv, camera, T_wc0, role=role)
        created.append(inst)
        print(f"[ClickInit] created instance id={inst['id']} role={inst['role']} center={np.round(inst['bbox_center'],4)} extent={np.round(inst['bbox_extent'],4)}")
    return created


def inject_scene_instances_into_context(scene_context, extra_instances, default_weight: float = 1.1):
    extra_instances = list(extra_instances)
    if "_base_context_points_w" not in scene_context:
        scene_context["_base_context_points_w"] = np.asarray(scene_context.get("context_points_w", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3).copy()
        scene_context["_base_context_weights"] = np.asarray(scene_context.get("context_weights", np.zeros((0,), dtype=np.float32)), dtype=np.float32).reshape(-1,).copy()
        scene_context["_base_context_instance_clouds"] = list(scene_context.get("context_instance_clouds", []))
        scene_context["_base_context_instances"] = list(scene_context.get("context_instances", []))
        scene_context["_base_context_labels"] = list(scene_context.get("context_labels", []))
    target_instances = [inst for inst in extra_instances if str(inst.get("role", "unknown")) == "target"]
    if len(target_instances) > 0:
        target_inst = target_instances[-1]
        scene_context["target_center_w"] = np.asarray(target_inst.get("bbox_center", scene_context.get("target_center_w", np.zeros((3,), dtype=np.float32))), dtype=np.float32).reshape(3,)
        scene_context["target_points_w"] = np.asarray(target_inst.get("points", scene_context.get("target_points_w", np.zeros((0, 3), dtype=np.float32))), dtype=np.float32).reshape(-1, 3)
        scene_context["target_instance"] = target_inst

    ctx_pts = np.asarray(scene_context.get("_base_context_points_w", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3).copy()
    ctx_wts = np.asarray(scene_context.get("_base_context_weights", np.zeros((0,), dtype=np.float32)), dtype=np.float32).reshape(-1,).copy()
    clouds = list(scene_context.get("_base_context_instance_clouds", []))
    infos = list(scene_context.get("_base_context_instances", []))
    labels = list(scene_context.get("_base_context_labels", []))
    seen_ids = set()
    for inst in extra_instances:
        inst_id = int(inst.get("id", -1))
        if inst_id in seen_ids:
            continue
        seen_ids.add(inst_id)
        if str(inst.get("role", "unknown")) == "target":
            continue
        pts = np.asarray(inst.get("points", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
        if pts.shape[0] == 0:
            continue
        w = float(default_weight)
        ctx_pts = np.concatenate([ctx_pts, pts], axis=0) if ctx_pts.shape[0] > 0 else pts
        ctx_wts = np.concatenate([ctx_wts, np.full((pts.shape[0],), w, dtype=np.float32)], axis=0) if ctx_wts.shape[0] > 0 else np.full((pts.shape[0],), w, dtype=np.float32)
        lbl = f"click_{inst.get('role', 'unknown')}"
        labels.extend([lbl] * pts.shape[0])
        infos.append({"label": lbl, "score": 1.0, "num_points": int(pts.shape[0]), "weight": w})
        clouds.append({
            "label": lbl,
            "score": 1.0,
            "weight": w,
            "id": int(inst.get("id", -1)),
            "role": str(inst.get("role", "unknown")),
            "seed": np.asarray(inst.get("seed", np.median(pts, axis=0)), dtype=np.float32).reshape(3,),
            "bbox_center": np.asarray(inst.get("bbox_center", np.median(pts, axis=0)), dtype=np.float32).reshape(3,),
            "bbox_R": np.asarray(inst.get("bbox_R", np.eye(3, dtype=np.float32)), dtype=np.float32).reshape(3, 3),
            "bbox_extent": np.asarray(inst.get("bbox_extent", np.full((3,), 0.04, dtype=np.float32)), dtype=np.float32).reshape(3,),
            "points_w": pts.astype(np.float32),
            "mask": inst.get("mask", None),
            "xyxy": inst.get("xyxy", None),
            "click_uv": inst.get("click_uv", None),
            "center": None,
        })
    scene_context["context_points_w"] = ctx_pts.astype(np.float32)
    scene_context["context_weights"] = ctx_wts.astype(np.float32)
    scene_context["context_instance_clouds"] = clouds
    scene_context["context_instances"] = infos
    scene_context["context_labels"] = labels
    scene_context["obstacle_points_w"] = ctx_pts.astype(np.float32)
    scene_context["obstacle_weights"] = ctx_wts.astype(np.float32)
    scene_context["scene_instances"] = list(extra_instances)
    return scene_context


def build_scene_context_from_center_view(bgr0, depth0, target_mask, context_dets, T_wc0, fovy_rad,
                                         local_radius=0.35,
                                         debug=False,
                                         use_geometric_fallback=True):
    h_img, w_img = bgr0.shape[:2]
    K_ctx = _build_cam_intrinsics_from_fovy(w_img, h_img, fovy_rad)
    camera_ctx = CameraInfo(w_img, h_img, K_ctx[0, 0], K_ctx[1, 1], K_ctx[0, 2], K_ctx[1, 2], 1.0)
    target_pts_w = mask_to_world_points(target_mask, depth0, T_wc0, fovy_rad)
    if target_pts_w.shape[0] == 0:
        raise RuntimeError("[scene-context] target points empty.")

    center_w = np.median(target_pts_w, axis=0).astype(np.float32)

    ctx_pts, ctx_wts, ctx_lbls, inst_infos = [], [], [], []
    instance_clouds = []

    class_weight_map = {
        "wall": 1.6, "robot": 1.6, "arm": 1.6, "gripper": 1.6,
        "box": 1.2, "bottle": 1.1, "cup": 1.1, "mug": 1.1, "bowl": 1.0,
        "table": 0.15, "desk": 0.15, "unknown": 1.0,
    }

    for det in context_dets:
        label = str(det.get("label", "unknown")).lower()
        score = float(det.get("score", 1.0))
        mask = det.get("mask", None)
        if mask is None:
            continue

        pts_w = mask_to_world_points(mask, depth0, T_wc0, fovy_rad)
        if pts_w.shape[0] == 0:
            continue

        dist = np.linalg.norm(pts_w - center_w[None, :], axis=1)
        pts_w = pts_w[dist <= float(local_radius)]
        if pts_w.shape[0] == 0:
            continue

        w = float(class_weight_map.get(label, 1.0)) * score

        ctx_pts.append(pts_w)
        ctx_wts.append(np.full((pts_w.shape[0],), w, dtype=np.float32))
        ctx_lbls.extend([label] * pts_w.shape[0])
        inst_infos.append({
            "label": label,
            "score": score,
            "num_points": int(pts_w.shape[0]),
            "weight": w,
        })
        instance_clouds.append({
            "label": label,
            "score": score,
            "weight": w,
            "id": int(_next_scene_instance_id()),
            "role": "obstacle",
            "seed": np.median(pts_w, axis=0).astype(np.float32),
            "bbox_center": np.median(pts_w, axis=0).astype(np.float32),
            "bbox_R": np.eye(3, dtype=np.float32),
            "bbox_extent": np.maximum(np.max(pts_w, axis=0) - np.min(pts_w, axis=0), 1e-3).astype(np.float32),
            "points_w": pts_w.astype(np.float32),
            "mask": mask.astype(np.uint8),
            "xyxy": None if det.get("xyxy", None) is None else np.asarray(det.get("xyxy"), dtype=np.float32),
            "center": det.get("center", None),
        })

    if len(ctx_pts) == 0 and use_geometric_fallback:
        target_mask_u8 = (target_mask > 0).astype(np.uint8)
        h, w = target_mask_u8.shape[:2]
        K = _build_cam_intrinsics_from_fovy(w, h, fovy_rad)
        camera = CameraInfo(w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2], 1.0)
        organized = create_point_cloud_from_depth_image(depth0.astype(np.float32), camera, organized=True)
        valid = np.isfinite(depth0) & (depth0 > 0.03) & (depth0 < 2.0) & (target_mask_u8 == 0)
        non_target_pts_c = organized[valid].astype(np.float32)
        non_target_pts_w = _cam_to_world_points(T_wc0, non_target_pts_c)
        if non_target_pts_w.shape[0] > 0:
            dist = np.linalg.norm(non_target_pts_w - center_w[None, :], axis=1)
            keep = dist <= float(local_radius)
            geo_pts = non_target_pts_w[keep]
            if geo_pts.shape[0] > 0:
                ctx_pts.append(geo_pts.astype(np.float32))
                ctx_wts.append(np.full((geo_pts.shape[0],), 0.6, dtype=np.float32))
                ctx_lbls.extend(["geometry"] * geo_pts.shape[0])
                inst_infos.append({
                    "label": "geometry_fallback",
                    "score": 1.0,
                    "num_points": int(geo_pts.shape[0]),
                    "weight": 0.6,
                })
                instance_clouds.append({
                    "label": "geometry_fallback",
                    "score": 1.0,
                    "weight": 0.6,
                    "id": -1,
                    "role": "unknown",
                    "seed": np.median(geo_pts, axis=0).astype(np.float32),
                    "bbox_center": np.median(geo_pts, axis=0).astype(np.float32),
                    "bbox_R": np.eye(3, dtype=np.float32),
                    "bbox_extent": np.maximum(np.max(geo_pts, axis=0) - np.min(geo_pts, axis=0), 1e-3).astype(np.float32),
                    "points_w": geo_pts.astype(np.float32),
                    "mask": None,
                    "xyxy": None,
                    "center": None,
                })

    if len(ctx_pts) > 0:
        ctx_pts = np.concatenate(ctx_pts, axis=0).astype(np.float32)
        ctx_wts = np.concatenate(ctx_wts, axis=0).astype(np.float32)
    else:
        ctx_pts = np.zeros((0, 3), dtype=np.float32)
        ctx_wts = np.zeros((0,), dtype=np.float32)

    if debug:
        print(f"[SceneContext][build] local_radius={local_radius:.3f} target_pts={target_pts_w.shape[0]} context_pts={ctx_pts.shape[0]}")
        if len(inst_infos) == 0:
            print("[SceneContext][build] no valid context instances survived 3D projection / filtering.")
        else:
            print(f"[SceneContext][build] instance infos = {inst_infos}")

    # Pre-build a height-filtered obstacle cloud for view selection / avoidance.
    if target_pts_w.shape[0] > 0 and ctx_pts.shape[0] > 0:
        target_z_lo = float(np.percentile(target_pts_w[:, 2], 10))
        target_z_hi = float(np.percentile(target_pts_w[:, 2], 90))
        obstacle_keep = ctx_pts[:, 2] >= (target_z_lo - 0.005)
        obstacle_pts = ctx_pts[obstacle_keep].astype(np.float32)
        obstacle_wts = ctx_wts[obstacle_keep].astype(np.float32)
    else:
        target_z_lo = float(center_w[2] - 0.03)
        target_z_hi = float(center_w[2] + 0.03)
        obstacle_pts = ctx_pts.astype(np.float32)
        obstacle_wts = ctx_wts.astype(np.float32)

    return {
        "target_center_w": center_w,
        "target_points_w": target_pts_w.astype(np.float32),
        "target_instance": None,
        "context_points_w": ctx_pts,
        "context_weights": ctx_wts,
        "context_labels": ctx_lbls,
        "context_instances": inst_infos,
        "context_instance_clouds": instance_clouds,
        "obstacle_points_w": obstacle_pts,
        "obstacle_weights": obstacle_wts,
        "target_z_lo": float(target_z_lo),
        "target_z_hi": float(target_z_hi),
        "image_shape": bgr0.shape[:2],
        "camera_info": camera_ctx,
        "T_wc": T_wc0,
    }

def direction_context_penalty(center_w, context_points_w, context_weights, dir_xy, sigma_deg=28.0, near_radius=0.30):
    if context_points_w.shape[0] == 0:
        return 0.0, 1.0

    rel = context_points_w[:, :2] - center_w[None, :2]
    rr = np.linalg.norm(rel, axis=1)
    keep = rr > 1e-6
    rel = rel[keep]
    rr = rr[keep]
    ww = context_weights[keep]
    if rel.shape[0] == 0:
        return 0.0, 1.0

    theta = np.arctan2(dir_xy[1], dir_xy[0])
    phi = np.arctan2(rel[:, 1], rel[:, 0])
    dang = (phi - theta + np.pi) % (2 * np.pi) - np.pi

    sigma = np.deg2rad(float(sigma_deg))
    ang_w = np.exp(-0.5 * (dang / max(sigma, 1e-6)) ** 2)
    dist_w = np.clip(1.0 - rr / float(near_radius), 0.0, 1.0)

    raw = ang_w * dist_w * ww
    occ = float(np.sum(raw) / max(np.sum(ww), 1e-6))
    occ = float(np.clip(occ, 0.0, 1.0))
    clearance = 1.0 - occ
    return occ, clearance


def _prepare_obstacle_cloud(scene_context,
                            min_height_margin: float = -0.005,
                            max_xy_radius: float = 0.40):
    """Prepare a height-aware obstacle cloud from real depth points.

    This is the point-cloud based complement to the semantic/YOLO context term.
    Low table-plane points are suppressed, while points overlapping the target's
    vertical extent receive larger weights.
    """
    center_w = np.asarray(scene_context.get("target_center_w", np.zeros(3, dtype=np.float32)), dtype=np.float32).reshape(3,)
    target_pts = np.asarray(scene_context.get("target_points_w", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
    obstacle_pts = np.asarray(scene_context.get("obstacle_points_w", scene_context.get("context_points_w", np.zeros((0, 3), dtype=np.float32))), dtype=np.float32).reshape(-1, 3)
    obstacle_wts = np.asarray(scene_context.get("obstacle_weights", scene_context.get("context_weights", np.zeros((0,), dtype=np.float32))), dtype=np.float32).reshape(-1,)

    if obstacle_pts.shape[0] == 0:
        return obstacle_pts, obstacle_wts, {
            "target_z_lo": float(center_w[2] - 0.03),
            "target_z_hi": float(center_w[2] + 0.03),
            "height_keep_z": float(center_w[2] - 0.035),
        }

    if obstacle_wts.shape[0] != obstacle_pts.shape[0]:
        obstacle_wts = np.ones((obstacle_pts.shape[0],), dtype=np.float32)

    if target_pts.shape[0] > 0:
        target_z_lo = float(np.percentile(target_pts[:, 2], 10))
        target_z_hi = float(np.percentile(target_pts[:, 2], 90))
    else:
        target_z_lo = float(center_w[2] - 0.03)
        target_z_hi = float(center_w[2] + 0.03)

    xy_dist = np.linalg.norm(obstacle_pts[:, :2] - center_w[None, :2], axis=1)
    z_keep_thresh = float(target_z_lo + min_height_margin)
    keep = (xy_dist <= float(max_xy_radius)) & (obstacle_pts[:, 2] >= z_keep_thresh)

    pts = obstacle_pts[keep]
    wts = obstacle_wts[keep]
    if pts.shape[0] == 0:
        pts = obstacle_pts
        wts = obstacle_wts

    denom = max((target_z_hi - target_z_lo) + 0.02, 0.02)
    height_norm = np.clip((pts[:, 2] - z_keep_thresh) / denom, 0.0, 2.0)
    height_w = (1.0 + 0.75 * height_norm).astype(np.float32)
    wts = (wts.astype(np.float32) * height_w).astype(np.float32)

    return pts.astype(np.float32), wts.astype(np.float32), {
        "target_z_lo": float(target_z_lo),
        "target_z_hi": float(target_z_hi),
        "height_keep_z": float(z_keep_thresh),
    }


def _candidate_camera_pose_from_dir(center_w, T_wc_center, dir_xy, orbit_angle_rad):
    T_wc_cand = _make_circle_orbit_pose(
        object_center_w=np.asarray(center_w, dtype=np.float64).reshape(3,),
        T_wc_center=T_wc_center,
        orbit_horizontal_dir_xy=np.asarray(dir_xy, dtype=np.float64).reshape(2,),
        side_sign=1.0,
        orbit_angle_rad=float(orbit_angle_rad),
        min_radius=0.10,
    )
    return T_wc_cand


def _line_of_sight_occlusion_penalty(cam_pos_w,
                                     target_center_w,
                                     obstacle_points_w,
                                     obstacle_weights,
                                     corridor_radius: float = 0.045,
                                     min_axial_margin: float = 0.015):
    pts = np.asarray(obstacle_points_w, dtype=np.float32).reshape(-1, 3)
    wts = np.asarray(obstacle_weights, dtype=np.float32).reshape(-1,)
    if pts.shape[0] == 0:
        return 0.0, 1.0, {"los_count": 0, "los_ratio": 0.0, "nearest": float("inf"), "weighted_count": 0.0}
    if wts.shape[0] != pts.shape[0]:
        wts = np.ones((pts.shape[0],), dtype=np.float32)

    cam = np.asarray(cam_pos_w, dtype=np.float32).reshape(3,)
    target = np.asarray(target_center_w, dtype=np.float32).reshape(3,)
    ray = target - cam
    dist = float(np.linalg.norm(ray))
    if dist < 1e-8:
        return 0.0, 1.0, {"los_count": 0, "los_ratio": 0.0, "nearest": float("inf"), "weighted_count": 0.0}
    ray = ray / dist

    rel = pts - cam[None, :]
    axial = rel @ ray
    perp = np.linalg.norm(rel - axial[:, None] * ray[None, :], axis=1)
    keep = (axial > float(min_axial_margin)) & (axial < float(max(dist - 0.01, min_axial_margin))) & (perp < float(corridor_radius))

    if not np.any(keep):
        return 0.0, 1.0, {"los_count": 0, "los_ratio": 0.0, "nearest": float("inf"), "weighted_count": 0.0}

    axial_k = axial[keep]
    wts_k = wts[keep]
    nearest = float(np.min(axial_k))
    weighted_count = float(np.sum(wts_k))
    ratio = float(np.mean(keep))

    near_norm = min(0.20, dist * 0.70)
    near_risk = float(np.clip((near_norm - nearest) / max(near_norm, 1e-6), 0.0, 1.0))
    density_risk = float(np.clip(weighted_count / 350.0, 0.0, 1.0))
    ratio_risk = float(np.clip(ratio / 0.05, 0.0, 1.0))
    occ = float(np.clip(0.45 * near_risk + 0.35 * density_risk + 0.20 * ratio_risk, 0.0, 1.0))
    return occ, (1.0 - occ), {
        "los_count": int(np.count_nonzero(keep)),
        "los_ratio": float(ratio),
        "nearest": float(nearest),
        "weighted_count": float(weighted_count),
    }


def _candidate_camera_clearance_penalty(cam_pos_w,
                                        obstacle_points_w,
                                        obstacle_weights=None,
                                        safe_clearance: float = 0.10):
    pts = np.asarray(obstacle_points_w, dtype=np.float32).reshape(-1, 3)
    if pts.shape[0] == 0:
        return 0.0, 1.0, {"nearest": float("inf")}

    tree = cKDTree(pts)
    nearest, _ = tree.query(np.asarray(cam_pos_w, dtype=np.float32).reshape(1, 3), k=1, workers=-1)
    nearest = float(np.asarray(nearest).reshape(-1)[0])
    occ = float(np.clip((safe_clearance - nearest) / max(safe_clearance, 1e-6), 0.0, 1.0))
    return occ, (1.0 - occ), {"nearest": float(nearest)}


def _candidate_trajectory_penalty(cam_pos_from_w,
                                  cam_pos_to_w,
                                  obstacle_points_w,
                                  safe_clearance: float = 0.08,
                                  sample_num: int = 7):
    pts = np.asarray(obstacle_points_w, dtype=np.float32).reshape(-1, 3)
    if pts.shape[0] == 0:
        return 0.0, 1.0, {"nearest": float("inf")}

    p0 = np.asarray(cam_pos_from_w, dtype=np.float32).reshape(3,)
    p1 = np.asarray(cam_pos_to_w, dtype=np.float32).reshape(3,)
    ts = np.linspace(0.0, 1.0, int(max(sample_num, 2)), dtype=np.float32)
    path_pts = p0[None, :] * (1.0 - ts[:, None]) + p1[None, :] * ts[:, None]
    tree = cKDTree(pts)
    d, _ = tree.query(path_pts, k=1, workers=-1)
    nearest = float(np.min(np.asarray(d, dtype=np.float32)))
    occ = float(np.clip((safe_clearance - nearest) / max(safe_clearance, 1e-6), 0.0, 1.0))
    return occ, (1.0 - occ), {"nearest": float(nearest)}



def _normalize_dir_xy(dir_xy):
    d = np.asarray(dir_xy, dtype=np.float32).reshape(2,)
    n = float(np.linalg.norm(d))
    if n < 1e-8:
        return np.array([1.0, 0.0], dtype=np.float32)
    return d / n


def _dir_from_angle_rad(ang):
    return np.array([np.cos(float(ang)), np.sin(float(ang))], dtype=np.float32)


def _angle_from_dir_xy(dir_xy):
    d = _normalize_dir_xy(dir_xy)
    return float(np.arctan2(float(d[1]), float(d[0])))


def _smallest_angle_diff_deg(a_rad, b_rad):
    d = (float(a_rad) - float(b_rad) + np.pi) % (2.0 * np.pi) - np.pi
    return abs(np.rad2deg(d))


def score_single_view_scene_aware(normals_obj_w,
                                  uncertainty,
                                  grasp_heat,
                                  center_w,
                                  ctx_pts,
                                  ctx_wts,
                                  dir_xy,
                                  scene_context=None,
                                  T_wc_center=None,
                                  orbit_angle_rad=np.deg2rad(30.0),
                                  target_instance=None,
                                  scene_instances_local=None,
                                  camera=None,
                                  image_shape=None,
                                  preferred_dirs_xy=None):
    d3 = np.array([float(dir_xy[0]), float(dir_xy[1]), 0.0], dtype=np.float32)
    v = _predict_visibility_from_viewdir(normals_obj_w, d3)
    surf = float(np.mean(v))
    unc_gain = float(np.mean(uncertainty * v))
    grasp_gain = float(np.mean(grasp_heat * uncertainty * v))

    occ_sem, clr_sem = direction_context_penalty(center_w, ctx_pts, ctx_wts, dir_xy)

    occ_los, clr_los = 0.0, 1.0
    occ_cam, clr_cam = 0.0, 1.0
    occ_traj, clr_traj = 0.0, 1.0
    los_detail = {"los_count": 0, "los_ratio": 0.0, "nearest": float("inf"), "weighted_count": 0.0}
    cam_detail = {"nearest": float("inf")}
    traj_detail = {"nearest": float("inf")}
    candidate_cam_pos_w = None
    obstacle_meta = None
    bbox_metrics = {
        "target_bbox_area": 0.0,
        "target_bbox_gain": 0.5,
        "bbox_overlap_penalty": 0.0,
        "bbox_separation": 1.0,
        "bbox_visibility": 0.0,
    }
    preferred_dir_bonus = 0.0

    if scene_context is not None and T_wc_center is not None:
        obstacle_pts, obstacle_wts, obstacle_meta = _prepare_obstacle_cloud(scene_context)
        T_wc_cand = _candidate_camera_pose_from_dir(center_w, T_wc_center, dir_xy, orbit_angle_rad)
        cam_now = np.asarray(T_wc_center.t, dtype=np.float32).reshape(3,)
        candidate_cam_pos_w = np.asarray(T_wc_cand.t, dtype=np.float32).reshape(3,)

        occ_los, clr_los, los_detail = _line_of_sight_occlusion_penalty(
            cam_pos_w=candidate_cam_pos_w,
            target_center_w=center_w,
            obstacle_points_w=obstacle_pts,
            obstacle_weights=obstacle_wts,
            corridor_radius=0.045,
            min_axial_margin=0.015,
        )
        occ_cam, clr_cam, cam_detail = _candidate_camera_clearance_penalty(
            cam_pos_w=candidate_cam_pos_w,
            obstacle_points_w=obstacle_pts,
            obstacle_weights=obstacle_wts,
            safe_clearance=0.10,
        )
        occ_traj, clr_traj, traj_detail = _candidate_trajectory_penalty(
            cam_pos_from_w=cam_now,
            cam_pos_to_w=candidate_cam_pos_w,
            obstacle_points_w=obstacle_pts,
            safe_clearance=0.08,
            sample_num=7,
        )
        bbox_metrics = _compute_projected_bbox_view_metrics(
            target_instance,
            scene_instances_local if scene_instances_local is not None else scene_context.get("scene_instances", []),
            T_wc_cand,
            camera,
            image_shape,
            T_wc_current=T_wc_center,
        )
        if preferred_dirs_xy is not None and len(preferred_dirs_xy) > 0:
            align_scores = []
            for pref in preferred_dirs_xy:
                pd = _normalize_dir_xy(pref)
                align_scores.append(float(np.clip(np.dot(pd, _normalize_dir_xy(dir_xy)), -1.0, 1.0)))
            if len(align_scores) > 0:
                preferred_dir_bonus = float(np.clip(0.5 + 0.5 * max(align_scores), 0.0, 1.0))

    occ_total = float(np.clip(0.18 * occ_sem + 0.46 * occ_los + 0.20 * occ_cam + 0.16 * occ_traj, 0.0, 1.0))
    clearance_total = 1.0 - occ_total

    score = (
        0.20 * surf +
        0.18 * unc_gain +
        0.14 * grasp_gain +
        0.10 * clr_sem +
        0.08 * clr_los +
        0.06 * clr_cam -
        0.14 * occ_sem -
        0.22 * occ_los -
        0.12 * occ_cam -
        0.10 * occ_traj +
        0.10 * bbox_metrics["bbox_visibility"] +
        0.10 * bbox_metrics["target_bbox_gain"] +
        0.10 * bbox_metrics["bbox_separation"] -
        0.16 * bbox_metrics["bbox_overlap_penalty"] +
        0.08 * preferred_dir_bonus
    )
    return {
        "score": float(score),
        "surf": float(surf),
        "unc_gain": float(unc_gain),
        "grasp_gain": float(grasp_gain),
        "clearance": float(clearance_total),
        "clearance_sem": float(clr_sem),
        "clearance_los": float(clr_los),
        "clearance_cam": float(clr_cam),
        "clearance_traj": float(clr_traj),
        "occ_penalty": float(occ_total),
        "occ_sem": float(occ_sem),
        "occ_los": float(occ_los),
        "occ_cam": float(occ_cam),
        "occ_traj": float(occ_traj),
        "los_count": int(los_detail.get("los_count", 0)),
        "los_ratio": float(los_detail.get("los_ratio", 0.0)),
        "los_nearest": float(los_detail.get("nearest", float("inf"))),
        "cam_clearance_nearest": float(cam_detail.get("nearest", float("inf"))),
        "traj_clearance_nearest": float(traj_detail.get("nearest", float("inf"))),
        "candidate_cam_pos_w": None if candidate_cam_pos_w is None else candidate_cam_pos_w.astype(np.float32),
        "obstacle_meta": obstacle_meta,
        "bbox_visibility": float(bbox_metrics["bbox_visibility"]),
        "bbox_area": float(bbox_metrics["target_bbox_area"]),
        "bbox_gain": float(bbox_metrics["target_bbox_gain"]),
        "bbox_overlap_penalty": float(bbox_metrics["bbox_overlap_penalty"]),
        "bbox_separation": float(bbox_metrics["bbox_separation"]),
        "preferred_dir_bonus": float(preferred_dir_bonus),
        "visibility": v,
    }

def predict_best_view_sequence_scene_aware(points_obj_w,
                                            normals_obj_w,
                                            curvature,
                                            uncertainty,
                                            grasp_heat,
                                            scene_context,
                                            T_wc_center,
                                            orbit_angle_rad,
                                            candidate_num=16,
                                            min_disparity_deg=25.0,
                                            max_disparity_deg=270.0,
                                            debug=True,
                                            target_instance=None,
                                            scene_instances_local=None,
                                            camera=None,
                                            image_shape=None,
                                            preferred_dirs_xy=None):
    U = _clamp01(uncertainty.astype(np.float32))
    G = _clamp01(grasp_heat.astype(np.float32))

    center_w = scene_context["target_center_w"]
    ctx_pts = scene_context["context_points_w"]
    ctx_wts = scene_context["context_weights"]

    candidate_angles = np.linspace(0.0, 2.0 * np.pi, int(candidate_num), endpoint=False)

    if debug:
        print(f"[ActiveNBV][scene-aware-seq] ctx_pts={ctx_pts.shape}, ctx_wts={ctx_wts.shape}")
        if ctx_pts.shape[0] == 0:
            print("[ActiveNBV][scene-aware-seq] WARNING: scene context is empty; occlusion term will not affect view selection.")

    single_records = []
    for ang in candidate_angles:
        dir_xy = _dir_from_angle_rad(ang)
        s = score_single_view_scene_aware(
            normals_obj_w,
            U,
            G,
            center_w,
            ctx_pts,
            ctx_wts,
            dir_xy,
            scene_context=scene_context,
            T_wc_center=T_wc_center,
            orbit_angle_rad=orbit_angle_rad,
            target_instance=target_instance,
            scene_instances_local=scene_instances_local,
            camera=camera,
            image_shape=image_shape,
            preferred_dirs_xy=preferred_dirs_xy,
        )
        def _dbg_cast(v):
            if isinstance(v, np.ndarray):
                return v
            if isinstance(v, dict):
                return {kk: _dbg_cast(vv) for kk, vv in v.items()}
            if isinstance(v, (list, tuple)):
                return type(v)(_dbg_cast(vv) for vv in v)
            if isinstance(v, (np.generic, float, int, bool)):
                return float(v) if isinstance(v, (np.floating, float, np.integer, int)) else bool(v)
            return v

        single_records.append({
            "name": f"view_{int(np.rad2deg(ang)) % 360:03d}",
            "angle_rad": float(ang),
            "dir_xy": dir_xy.copy(),
            "detail": {k: _dbg_cast(v) for k, v in s.items()},
            "score": float(s["score"]),
        })

    single_records_sorted = sorted(single_records, key=lambda x: x["score"], reverse=True)
    best1 = single_records_sorted[0]
    v1 = best1["detail"]["visibility"]

    second_candidates = []
    for rec in single_records:
        disp = _smallest_angle_diff_deg(rec["angle_rad"], best1["angle_rad"])
        if disp < float(min_disparity_deg) or disp > float(max_disparity_deg):
            continue
        v2 = rec["detail"]["visibility"]
        novelty = float(np.mean((1.0 - v1) * v2))
        unc_new = float(np.mean(U * (1.0 - v1) * v2))
        grasp_new = float(np.mean(G * U * (1.0 - v1) * v2))
        redundancy = float(np.mean(v1 * v2))
        second_score = (
            0.24 * novelty +
            0.22 * unc_new +
            0.18 * grasp_new +
            0.10 * rec["detail"]["clearance"] -
            0.18 * rec["detail"]["occ_penalty"] -
            0.08 * redundancy +
            0.12 * float(rec["detail"].get("bbox_separation", 1.0)) +
            0.08 * float(rec["detail"].get("bbox_gain", 0.5)) +
            0.06 * float(rec["detail"].get("preferred_dir_bonus", 0.0))
        )
        second_candidates.append({
            "name": rec["name"],
            "angle_rad": rec["angle_rad"],
            "dir_xy": rec["dir_xy"].copy(),
            "score": float(second_score),
            "detail": {
                "novelty": float(novelty),
                "unc_new": float(unc_new),
                "grasp_new": float(grasp_new),
                "redundancy": float(redundancy),
                "clearance": float(rec["detail"]["clearance"]),
                "occ_penalty": float(rec["detail"]["occ_penalty"]),
                "occ_sem": float(rec["detail"].get("occ_sem", 0.0)),
                "occ_los": float(rec["detail"].get("occ_los", 0.0)),
                "occ_cam": float(rec["detail"].get("occ_cam", 0.0)),
                "occ_traj": float(rec["detail"].get("occ_traj", 0.0)),
                "bbox_gain": float(rec["detail"].get("bbox_gain", 0.5)),
                "bbox_separation": float(rec["detail"].get("bbox_separation", 1.0)),
                "disparity_deg": float(disp),
            }
        })

    if len(second_candidates) == 0:
        # fallback: choose the farthest non-identical candidate
        second_candidates = [{
            "name": rec["name"],
            "angle_rad": rec["angle_rad"],
            "dir_xy": rec["dir_xy"].copy(),
            "score": -_smallest_angle_diff_deg(rec["angle_rad"], best1["angle_rad"]),
            "detail": {"disparity_deg": _smallest_angle_diff_deg(rec["angle_rad"], best1["angle_rad"])}
        } for rec in single_records if rec["name"] != best1["name"]]

    best2 = sorted(second_candidates, key=lambda x: x["score"], reverse=True)[0]

    if debug:
        print("[ActiveNBV][scene-aware-seq] top single views:")
        for rec in single_records_sorted[:4]:
            d = rec["detail"]
            print(
                f"  {rec['name']} score={rec['score']:.4f} surf={d['surf']:.4f} unc={d['unc_gain']:.4f} "
                f"grasp={d['grasp_gain']:.4f} clr={d['clearance']:.4f} occ={d['occ_penalty']:.4f} "
                f"bbox_gain={d.get('bbox_gain', 0.5):.4f} bbox_sep={d.get('bbox_separation', 1.0):.4f} "
                f"(sem={d.get('occ_sem', 0.0):.4f}, los={d.get('occ_los', 0.0):.4f}, cam={d.get('occ_cam', 0.0):.4f}, traj={d.get('occ_traj', 0.0):.4f})"
            )
        print("[ActiveNBV][scene-aware-seq] selected sequence:")
        print(f"  primary={best1['name']} angle={np.rad2deg(best1['angle_rad']):.1f}")
        print(f"  secondary={best2['name']} angle={np.rad2deg(best2['angle_rad']):.1f} detail={best2['detail']}")

    return {
        "best_pair_name": "scene_aware_sequence",
        "primary_view": best1,
        "secondary_view": best2,
        "selected_view_dirs_xy": [best1["dir_xy"].astype(np.float32), best2["dir_xy"].astype(np.float32)],
        "candidate_records": single_records,
        "secondary_candidates": second_candidates,
    }


def detect_front_occluders(scene_context,
                           target_center_w,
                           front_dir_w,
                           corridor_len=0.14,
                           corridor_radius=0.05,
                           min_points=200,
                           debug=True):
    front = np.asarray(front_dir_w, dtype=np.float32).reshape(3,)
    n = float(np.linalg.norm(front))
    if n < 1e-8:
        return {"has_front_occluder": False, "front_point_count": 0, "occlusion_ratio": 0.0, "nearest_dist": np.inf, "front_instances": []}
    front = front / n
    center = np.asarray(target_center_w, dtype=np.float32).reshape(3,)

    all_pts = np.asarray(scene_context.get("obstacle_points_w", scene_context.get("context_points_w", np.zeros((0, 3), dtype=np.float32))), dtype=np.float32).reshape(-1, 3)
    if all_pts.shape[0] == 0:
        return {"has_front_occluder": False, "front_point_count": 0, "occlusion_ratio": 0.0, "nearest_dist": np.inf, "front_instances": []}

    rel = all_pts - center[None, :]
    axial = rel @ front
    perp = np.linalg.norm(rel - axial[:, None] * front[None, :], axis=1)
    keep = (axial > 0.0) & (axial < float(corridor_len)) & (perp < float(corridor_radius))
    front_pts = all_pts[keep]
    nearest_dist = float(np.min(axial[keep])) if np.any(keep) else np.inf
    occlusion_ratio = float(np.count_nonzero(keep) / max(all_pts.shape[0], 1))

    front_instances = []
    target_instance = scene_context.get("target_instance", None)
    camera = scene_context.get("camera_info", None)
    image_shape = scene_context.get("image_shape", None)
    T_wc = scene_context.get("T_wc", None)
    target_xyxy = None
    if target_instance is not None and camera is not None and image_shape is not None and T_wc is not None:
        target_xyxy = _project_instance_bbox_xyxy(target_instance, T_wc, camera, image_shape=image_shape)
    for inst in scene_context.get("context_instance_clouds", []):
        pts = np.asarray(inst.get("points_w", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
        if pts.shape[0] == 0:
            continue
        rel_i = pts - center[None, :]
        axial_i = rel_i @ front
        perp_i = np.linalg.norm(rel_i - axial_i[:, None] * front[None, :], axis=1)
        keep_i = (axial_i > 0.0) & (axial_i < float(corridor_len)) & (perp_i < float(corridor_radius))
        count_i = int(np.count_nonzero(keep_i))
        if count_i < int(min_points):
            continue
        nearest_i = float(np.min(axial_i[keep_i])) if count_i > 0 else np.inf
        inst_xyxy = inst.get("xyxy", None)
        if inst_xyxy is None and camera is not None and image_shape is not None and T_wc is not None:
            inst_xyxy = _project_instance_bbox_xyxy(inst, T_wc, camera, image_shape=image_shape)
        projected_overlap = _bbox_overlap_ratio_xyxy(target_xyxy, inst_xyxy) if target_xyxy is not None else 0.0
        is_user_clicked = bool(inst.get("click_uv", None) is not None or str(inst.get("label", "")).lower().startswith("click_"))
        front_instances.append({
            "id": int(inst.get("id", -1)),
            "label": inst.get("label", "unknown"),
            "role": str(inst.get("role", "unknown")),
            "score": float(inst.get("score", 1.0)),
            "weight": float(inst.get("weight", 1.0)),
            "front_point_count": count_i,
            "nearest_dist": nearest_i,
            "front_ratio": float(count_i / max(pts.shape[0], 1)),
            "seed": inst.get("seed", None),
            "bbox_center": inst.get("bbox_center", None),
            "bbox_R": inst.get("bbox_R", None),
            "bbox_extent": inst.get("bbox_extent", None),
            "points_w": pts.astype(np.float32),
            "mask": inst.get("mask", None),
            "xyxy": inst_xyxy,
            "projected_overlap": float(projected_overlap),
            "is_user_clicked": bool(is_user_clicked),
            "center": inst.get("center", None),
        })

    front_instances = sorted(front_instances, key=lambda x: (x["nearest_dist"], -x["front_point_count"]))
    has_front_occluder = (front_pts.shape[0] >= int(min_points)) or (len(front_instances) > 0)

    if debug:
        print(f"[FrontOcc] total_front_points={front_pts.shape[0]} nearest_dist={nearest_dist:.4f} occlusion_ratio={occlusion_ratio:.4f}")
        if len(front_instances) > 0:
            print(f"[FrontOcc] front_instances={front_instances[:4]}")

    return {
        "has_front_occluder": bool(has_front_occluder),
        "front_point_count": int(front_pts.shape[0]),
        "occlusion_ratio": float(occlusion_ratio),
        "nearest_dist": float(nearest_dist),
        "front_instances": front_instances,
    }


def should_clear_occluder_first(front_occ_info,
                                severe_ratio_thresh=0.10,
                                near_dist_thresh=0.08,
                                min_front_points=1500,
                                min_projected_overlap=0.12,
                                min_clicked_overlap=0.12,
                                min_clicked_front_ratio=0.12,
                                debug=True):
    if not front_occ_info.get("has_front_occluder", False):
        return {"should_clear_first": False, "score": 0.0, "reason": "no_front_occluder"}

    ratio = float(front_occ_info.get("occlusion_ratio", 0.0))
    nearest = float(front_occ_info.get("nearest_dist", np.inf))
    front_pts = int(front_occ_info.get("front_point_count", 0))

    front_instances = front_occ_info.get("front_instances", [])
    only_geometry_fallback = (len(front_instances) > 0) and all(str(x.get("label", "")).lower() == "geometry_fallback" for x in front_instances)
    actionable_instances = []
    strong_actionable_instances = []
    blocking_instances = []
    for inst in front_instances:
        label = str(inst.get("label", "")).lower()
        mask = inst.get("mask", None)
        if label == "geometry_fallback":
            continue
        if (mask is not None) or (inst.get("bbox_center", None) is not None) or (inst.get("points_w", None) is not None):
            actionable_instances.append(inst)
            is_clicked = bool(inst.get("is_user_clicked", False))
            projected_overlap = float(inst.get("projected_overlap", 0.0))
            score_sem = float(inst.get("score", 0.0))
            front_ratio_i = float(inst.get("front_ratio", 0.0))
            if is_clicked and (projected_overlap >= min_clicked_overlap) and (front_ratio_i >= min_clicked_front_ratio):
                strong_actionable_instances.append(inst)
                blocking_instances.append(inst)
                continue
            if (projected_overlap >= min_projected_overlap) and (score_sem >= 0.45) and (front_ratio_i >= 0.08):
                strong_actionable_instances.append(inst)
                blocking_instances.append(inst)

    score = 0.0
    score += 0.45 * np.clip(ratio / max(severe_ratio_thresh, 1e-6), 0.0, 1.0)
    score += 0.35 * np.clip((near_dist_thresh - nearest) / max(near_dist_thresh, 1e-6), 0.0, 1.0)
    score += 0.20 * np.clip(front_pts / max(min_front_points, 1), 0.0, 1.0)
    max_proj_overlap = max([float(inst.get("projected_overlap", 0.0)) for inst in blocking_instances], default=0.0)
    max_front_ratio = max([float(inst.get("front_ratio", 0.0)) for inst in blocking_instances], default=0.0)

    if len(actionable_instances) == 0:
        should_clear = False
        reason = "no_actionable_front_instance"
    elif len(strong_actionable_instances) == 0:
        should_clear = False
        reason = "front_occluder_evidence_weak"
    elif len(blocking_instances) == 0:
        should_clear = False
        reason = "projected_overlap_too_small"
    elif only_geometry_fallback:
        should_clear = False
        reason = "geometry_only_front_occluder"
    else:
        should_clear = (
            (ratio >= severe_ratio_thresh and nearest <= near_dist_thresh and front_pts >= min_front_points and max_proj_overlap >= min_projected_overlap and max_front_ratio >= 0.12)
            or (max_proj_overlap >= 0.18 and max_front_ratio >= 0.14 and nearest <= near_dist_thresh)
        )
        reason = "front_occluder_severe" if should_clear else "front_occluder_mild"

    if debug:
        print(
            f"[FrontOcc] decision ratio={ratio:.4f} nearest={nearest:.4f} front_pts={front_pts} "
            f"actionable={len(actionable_instances)} strong={len(strong_actionable_instances)} "
            f"blocking={len(blocking_instances)} max_proj_overlap={max_proj_overlap:.4f} "
            f"max_front_ratio={max_front_ratio:.4f} score={score:.4f} should_clear={should_clear}"
        )

    return {
        "should_clear_first": bool(should_clear),
        "score": float(score),
        "reason": reason,
    }


def _estimate_preclear_direction_from_scene(scene_context):
    if scene_context is None:
        return None
    target_center = np.asarray(scene_context.get("target_center_w", np.zeros((3,), dtype=np.float32)), dtype=np.float32).reshape(3,)
    best_dir = None
    best_score = -np.inf
    for inst in scene_context.get("scene_instances", []):
        label = str(inst.get("label", "unknown")).lower()
        role = str(inst.get("role", "unknown")).lower()
        if label == "geometry_fallback":
            continue
        if role not in {"obstacle", "unknown"}:
            continue
        bbox_center = inst.get("bbox_center", None)
        if bbox_center is None:
            continue
        vec = np.asarray(bbox_center, dtype=np.float32).reshape(3,) - target_center
        vec[2] = 0.0
        nv = float(np.linalg.norm(vec))
        if nv < 1e-6:
            continue
        score = (
            1.2 * float(inst.get("projected_overlap", 0.0)) +
            0.8 * float(inst.get("is_user_clicked", False)) +
            0.6 * float(inst.get("front_ratio", 0.0)) +
            0.3 * float(inst.get("score", 0.0))
        )
        if score > best_score:
            best_score = score
            best_dir = (vec / nv).astype(np.float32)
    return best_dir


def attempt_clear_front_occluder(env,
                                 front_occ_info,
                                 center_bgr,
                                 center_depth,
                                 T_wc_center,
                                 fovy_rad,
                                 vertical_cam,
                                 target_center_w=None,
                                 front_dir_w=None,
                                 debug=True,
                                 cam_name: str = EE_CAM_NAME,
                                 debug_dir: str = None,
                                 iter_tag: str = "clear",
                                 orbit_angle_deg: float = 30.0):
    front_instances = list(front_occ_info.get("front_instances", []))
    if len(front_instances) == 0:
        return {"executed": False, "reason": "no_front_instance"}

    def _front_priority(inst):
        label = str(inst.get("label", "unknown")).lower()
        role = str(inst.get("role", "unknown")).lower()
        has_click = 1 if inst.get("is_user_clicked", False) and role == "obstacle" else 0
        non_geometry = 1 if label != "geometry_fallback" else 0
        has_bbox = 1 if inst.get("bbox_center", None) is not None else 0
        has_mask = 1 if inst.get("mask", None) is not None else 0
        proj_overlap = float(inst.get("projected_overlap", 0.0))
        score_sem = float(inst.get("score", 0.0))
        return (-has_click, -proj_overlap, -score_sem, -non_geometry, -has_bbox, -has_mask, float(inst.get("nearest_dist", np.inf)))

    actionable_fronts = []
    for inst in front_instances:
        label = str(inst.get("label", "unknown")).lower()
        if label == "geometry_fallback":
            continue
        if inst.get("bbox_center", None) is None and inst.get("points_w", None) is None and inst.get("mask", None) is None:
            continue
        is_clicked = bool(inst.get("is_user_clicked", False))
        projected_overlap = float(inst.get("projected_overlap", 0.0))
        score_sem = float(inst.get("score", 0.0))
        front_ratio_i = float(inst.get("front_ratio", 0.0))
        if is_clicked:
            if not ((projected_overlap >= 0.12) and (front_ratio_i >= 0.12)):
                continue
        else:
            if not ((projected_overlap >= 0.12) and (score_sem >= 0.45) and (front_ratio_i >= 0.09)):
                continue
        actionable_fronts.append(inst)
    actionable_fronts = sorted(actionable_fronts, key=_front_priority)
    chosen = actionable_fronts[0] if len(actionable_fronts) > 0 else None
    if chosen is None:
        return {"executed": False, "reason": "no_actionable_front_occluder"}

    occ_center_w = chosen.get("bbox_center", None)
    if occ_center_w is None:
        pts_w = np.asarray(chosen.get("points_w", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
        if pts_w.shape[0] == 0:
            return {"executed": False, "reason": "front_occluder_missing_geometry"}
        occ_center_w = np.median(pts_w, axis=0).astype(np.float32)
    occ_center_w = np.asarray(occ_center_w, dtype=np.float32).reshape(3,)

    if debug:
        print(
            f"[FrontOcc] removing front occluder label={chosen['label']} "
            f"nearest={float(chosen.get('nearest_dist', np.inf)):.4f} "
            f"pts={int(chosen.get('front_point_count', 0))} center_w={np.round(occ_center_w, 4)}"
        )

    goto_object_centered_observation_pose(
        env,
        object_center_w=occ_center_w,
        cam_name=cam_name,
        hover_height=0.20,
        duration=1.0,
        settle_steps=60,
        debug=debug,
    )
    imgs_occ = render_from_camera(env, cam_name, depth_mode='auto', debug=debug)
    rgb_occ = imgs_occ["img"]
    depth_occ = imgs_occ["depth"]
    T_wc_occ = get_T_wc_from_camera(env, cam_name)
    bgr_occ = cv2.cvtColor(rgb_occ, cv2.COLOR_RGB2BGR)
    h_occ, w_occ = bgr_occ.shape[:2]
    K_occ = _build_cam_intrinsics_from_fovy(w_occ, h_occ, fovy_rad)
    camera_occ = CameraInfo(w_occ, h_occ, K_occ[0, 0], K_occ[1, 1], K_occ[0, 2], K_occ[1, 2], 1.0)
    uv_occ, valid_occ = _project_world_points_to_image(occ_center_w[None, :], T_wc_occ, camera_occ)
    if not np.any(valid_occ):
        return {"executed": False, "reason": "occluder_center_not_visible"}
    click_uv = tuple(int(round(v)) for v in uv_occ[0])
    print(f"[FrontOcc] obstacle-centered click_uv={click_uv}")
    occ_inst = create_instance_from_click(bgr_occ, depth_occ, click_uv, camera_occ, T_wc_occ, role="target")

    if debug_dir is not None:
        save_debug_image(
            bgr_occ,
            _debug_iter_path(debug_dir, iter_tag, "occluder_center_rgb"),
            title=f"{iter_tag}: occluder_rgb",
        )
        save_yolo_detection_debug_overlay(
            bgr_occ,
            _debug_iter_path(debug_dir, iter_tag, "occluder_target_yolo_overlay"),
            target_class=str(chosen.get("label", "front_occluder")),
            conf_thresh=0.15,
            title=f"{iter_tag}: occluder_target_yolo",
        )

    occ_inst["label"] = str(chosen.get("label", "front_occluder"))
    occ_mask = occ_inst.get("mask", None)
    if occ_mask is None or int(np.count_nonzero(occ_mask)) == 0:
        return {"executed": False, "reason": "empty_occluder_mask"}
    if debug_dir is not None:
        cv2.imwrite(_debug_iter_path(debug_dir, iter_tag, "occluder_target_mask"), np.asarray(occ_mask, dtype=np.uint8))

    context_dets_occ = detect_context_instances_center_view(
        image_or_path=bgr_occ,
        target_mask=occ_mask,
        conf_thresh=0.15,
        context_classes={"apple", "banana", "box", "bowl", "cup", "mug", "bottle", "table", "orange"},
        output_vis_path=None if debug_dir is None else _debug_iter_path(debug_dir, iter_tag, "occluder_context_yolo_overlay"),
    )
    scene_context_occ = build_scene_context_from_center_view(
        bgr0=bgr_occ,
        depth0=depth_occ,
        target_mask=occ_mask,
        context_dets=context_dets_occ,
        T_wc0=T_wc_occ,
        fovy_rad=fovy_rad,
        debug=debug,
    )
    built_occ_instances, _ = build_scene_instances_from_view(occ_mask, context_dets_occ, depth_occ, T_wc_occ, fovy_rad)
    occ_instances = _merge_scene_instances(built_occ_instances, [occ_inst])
    scene_context_occ = inject_scene_instances_into_context(scene_context_occ, [occ_inst])
    scene_context_occ["scene_instances"] = list(occ_instances)
    scene_context_occ["target_instance"] = _select_target_instance(occ_instances)
    if debug_dir is not None:
        save_scene_instance_debug_overlay(
            bgr_occ,
            occ_instances,
            T_wc_occ,
            camera_occ,
            _debug_iter_path(debug_dir, iter_tag, "occluder_scene_overlay"),
            title=f"{iter_tag}: occluder",
            image_shape=bgr_occ.shape[:2],
        )

    _, cloud_occ_center = get_and_process_data(bgr_occ, depth_occ, occ_mask, fovy_rad=fovy_rad)
    q_occ = np.array(env.robot.get_joint(), dtype=float)
    occ_click_dirs, occ_occluders, _ = select_occlusion_aware_view_dirs(
        scene_context_occ["target_instance"],
        occ_instances,
        np.asarray(T_wc_occ.t, dtype=np.float32).reshape(3,),
        top_k=2,
        debug=debug,
        T_wc=T_wc_occ,
        camera=camera_occ,
        image_shape=bgr_occ.shape[:2],
    )
    fused_occ, occ_view_info = fuse_active_views_by_bbox(
        env,
        cam_name=cam_name,
        q_center=q_occ,
        T_wc_center=T_wc_occ,
        cloud_center_cam=cloud_occ_center,
        fovy_rad=fovy_rad,
        target_class=str(chosen.get("label", "front_occluder")),
        joint0_delta_rad=np.deg2rad(orbit_angle_deg),
        bbox_margin=0.03,
        max_dist_to_centroid=0.20,
        voxel_size=0.0010,
        icp_refine=False,
        nn_gate_dist=0.02,
        verify=True,
        save_debug_dir=(None if debug_dir is None else os.path.join(debug_dir, f"{iter_tag}_occluder_multiview")),
        debug=debug,
        top_mask=occ_mask,
        top_depth=depth_occ,
        scene_context=scene_context_occ,
        manual_view_dirs_xy=occ_click_dirs,
        fusion_mode="balanced",
    )
    if debug:
        print(f"[FrontOcc] obstacle multiview selected={occ_view_info.get('best_pair_name', 'unknown')} occluders={len(occ_occluders)}")

    occ_pts_w = _cam_to_world_points(T_wc_occ, np.asarray(fused_occ.points, dtype=np.float32))
    occ_target = update_instance_with_new_view(scene_context_occ["target_instance"], occ_pts_w)
    occ_cloud_grasp = _build_grasp_cloud_for_instance(occ_target, T_wc_occ, fallback_cloud=fused_occ)
    if occ_cloud_grasp is None:
        return {"executed": False, "reason": "empty_occluder_grasp_cloud"}
    vertical_occ = np.asarray(T_wc_occ.R, dtype=float).T @ np.array([0.0, 0.0, 1.0], dtype=float)
    try:
        gg_occ, gg_occ_src, _, _ = _choose_grasp_from_cloud_candidates(
            [
                ("occluder_grasp_cloud", occ_cloud_grasp),
                ("occluder_fused_cloud", fused_occ),
                ("occluder_center_cloud", cloud_occ_center),
            ],
            env=env,
            T_wc_cap=T_wc_occ,
            vertical_cam=vertical_occ,
            scene_context=scene_context_occ,
            target_center_w=scene_context_occ.get("target_center_w", occ_center_w),
            display_bgr=bgr_occ,
            display_camera=camera_occ,
            collision_cloud=_build_collision_cloud_for_grasp(scene_context_occ, T_wc_occ, target_cloud=occ_cloud_grasp),
            angle_deg=65.0,
            visual=True,
            debug_label="FrontOccGrasp",
            manual_select=True,
            manual_topk=8,
        )
        if debug:
            print(f"[FrontOcc] grasp source={gg_occ_src}")
    except RuntimeError as e:
        return {"executed": False, "reason": f"occluder_grasp_generation_failed: {e}"}
    try:
        ok = execute_grasp(env, gg_occ, T_wc_occ)
    except Exception as e:
        return {"executed": False, "reason": f"occluder_grasp_execution_failed: {type(e).__name__}"}
    if not ok:
        return {"executed": False, "reason": "occluder_grasp_execution_failed: ik_abort"}
    return {
        "executed": True,
        "reason": "front_occluder_removed",
        "label": str(chosen.get("label", "unknown")),
        "click_uv": click_uv,
    }

def move_joint_smooth(env, q_tgt: np.ndarray, duration: float = 1.0, settle_steps: int = 120):
    """Smooth joint motion using existing Quintic planner; steps env for visibility."""
    robot = env.robot
    q0 = np.array(robot.get_joint(), dtype=float)
    q1 = np.array(q_tgt, dtype=float).copy()
    action = np.zeros(7)

    parameter = JointParameter(q0, q1)
    velocity_parameter = QuinticVelocityParameter(duration)
    traj_param = TrajectoryParameter(parameter, velocity_parameter)
    planner = TrajectoryPlanner(traj_param)

    time_step_num = round(duration / 0.002) + 1
    times = np.linspace(0.0, duration, time_step_num)
    for ti in times:
        if ti == 0.0:
            continue
        q = planner.interpolate(ti)
        robot.move_joint(q)
        action[:6] = q
        env.step(action)

    action[:6] = q1
    for _ in range(int(settle_steps)):
        env.step(action)

    return np.array(robot.get_joint(), dtype=float)


def _move_gripper_smooth(env, action: np.ndarray, target: float, step_delta: float = 0.2, max_steps: int = 1000):
    """Move gripper command channel to target smoothly while preserving arm command."""
    action = np.asarray(action, dtype=float)
    target = float(np.clip(target, 0.0, 255.0))
    step_delta = abs(float(step_delta))
    if step_delta < 1e-6:
        action[-1] = target
        env._last_gripper_cmd = float(target)
        env.step(action)
        return action

    current = float(action[-1])
    for _ in range(int(max_steps)):
        err = target - current
        if abs(err) <= step_delta:
            current = target
        else:
            current += step_delta if err > 0.0 else -step_delta
        action[-1] = current
        env._last_gripper_cmd = float(current)
        env.step(action)
        if current == target:
            break
    return action


def fuse_three_views_by_bbox(env,
                            cam_name: str,
                            q_center: np.ndarray,
                            T_wc_center: sm.SE3,
                            cloud_center_cam: o3d.geometry.PointCloud,
                            fovy_rad: float,
                            target_class: str = None,
                            joint0_delta_rad: float = np.deg2rad(12.0),
                            base_yaw_idx: int = 0,
                            wrist_yaw_idx: int = 4,
                            enable_wrist_comp: bool = True,
                            bbox_margin: float = 0.02,
                            max_dist_to_centroid: float = 0.12,
                            voxel_size: float = 0.0010,
                            icp_refine: bool = False,
                            icp_voxel: float = 0.003,
                            icp_thr_list=(0.06, 0.04, 0.025, 0.015),
                            icp_max_iter: int = 40,
                            nn_gate_dist: float = 0.012,
                            verify: bool = True,
                            save_debug_dir: str = None,
                            debug: bool = True,
                            top_mask=None,
                            top_depth=None,
                            orbit_horizontal_dir_xy: np.ndarray = None,
                            custom_view_dirs_xy: list = None,
                            target_instance=None,
                            fusion_mode: str = "balanced"):
    """Fuse center view with two strict circular-orbit side views.

    Key change:
      - Side views are generated on a circle centered at the object center.
      - Side-view target extraction is instance-aware (projected bbox + 3D OBB),
        not just a loose global crop.
      - Overlap points are used for alignment / verification.
      - Novel points are used to extend the fused surface in balanced mode.
      - Conservative mode only appends overlap-consistent side points.
    """
    robot = env.robot
    fusion_mode = str(fusion_mode or "balanced").strip().lower()

    if save_debug_dir is not None:
        os.makedirs(save_debug_dir, exist_ok=True)

    # -------- Center cloud in camera/world --------
    pts0_c = np.asarray(cloud_center_cam.points, dtype=np.float32)
    col0_c = np.asarray(cloud_center_cam.colors, dtype=np.float32) if cloud_center_cam.has_colors() else None
    if pts0_c.shape[0] == 0:
        raise RuntimeError("[fuse_three_views_by_bbox] center cloud is empty.")

    pts0_w = _cam_to_world_points(T_wc_center, pts0_c)
    if target_instance is not None:
        center = np.asarray(target_instance.get("bbox_center", np.median(pts0_w, axis=0)), dtype=np.float32).reshape(3,)
        bbox_pts_w = _bbox_corners_world(target_instance)
        bmin = bbox_pts_w.min(axis=0) - float(bbox_margin)
        bmax = bbox_pts_w.max(axis=0) + float(bbox_margin)
    else:
        center = np.median(pts0_w, axis=0).astype(np.float32)
        bmin = pts0_w.min(axis=0) - float(bbox_margin)
        bmax = pts0_w.max(axis=0) + float(bbox_margin)

    # Optional downsample center
    if voxel_size is not None and voxel_size > 0:
        pcd0 = o3d.geometry.PointCloud()
        pcd0.points = o3d.utility.Vector3dVector(pts0_c.astype(np.float32))
        if col0_c is not None:
            pcd0.colors = o3d.utility.Vector3dVector(col0_c.astype(np.float32))
        pcd0 = pcd0.voxel_down_sample(voxel_size=float(voxel_size))
        pts0_c_ds = np.asarray(pcd0.points, dtype=np.float32)
        col0_c_ds = np.asarray(pcd0.colors, dtype=np.float32) if pcd0.has_colors() else None
    else:
        pts0_c_ds, col0_c_ds = pts0_c, col0_c

    cam_center_w = np.asarray(T_wc_center.t, dtype=np.float64).reshape(3,)
    orbit_radius = float(np.linalg.norm(cam_center_w - center.astype(np.float64)))

    if debug:
        print(f"[MV] center cloud: raw={pts0_c.shape[0]}, ds={pts0_c_ds.shape[0]}")
        print(f"[MV] world bbox min={np.round(bmin,3)} max={np.round(bmax,3)}")
        print(f"[MV] center(world)={np.round(center,3)}")
        print(f"[MV] circular orbit radius={orbit_radius:.4f}")
        print(f"[MV] bbox_margin={float(bbox_margin):.4f} max_dist={float(max_dist_to_centroid):.4f} nn_gate={float(nn_gate_dist):.4f}")
        print(f"[MV] fusion_mode={fusion_mode} icp_refine={bool(icp_refine)}")

    if fusion_mode in ("center_only", "no_side", "none"):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts0_c_ds.astype(np.float32))
        if col0_c_ds is not None:
            pcd.colors = o3d.utility.Vector3dVector(col0_c_ds.astype(np.float32))
        if save_debug_dir is not None:
            o3d.io.write_point_cloud(os.path.join(save_debug_dir, "fused_center_cam.ply"), pcd)
        if debug:
            print(f"[MV] center_only: skip side-view fusion, fused cloud points = {pts0_c_ds.shape[0]}")
        return pcd

    if orbit_horizontal_dir_xy is None:
        # fallback: use current camera ray horizontal projection
        v0 = cam_center_w - center.astype(np.float64)
        orbit_horizontal_dir_xy = np.array([v0[0], v0[1]], dtype=np.float64)
        n = np.linalg.norm(orbit_horizontal_dir_xy)
        if n < 1e-9:
            orbit_horizontal_dir_xy = np.array([1.0, 0.0], dtype=np.float64)
        else:
            orbit_horizontal_dir_xy = orbit_horizontal_dir_xy / n

    if debug:
        print(f"[MV] orbit_horizontal_dir_xy={np.round(np.asarray(orbit_horizontal_dir_xy),4)}")

    # -------- Helper to capture one side on strict circular orbit --------
    def _capture_side_circle(side_name: str,
                             side_sign: float = None,
                             view_dir_xy: np.ndarray = None):
        if view_dir_xy is None:
            dir_xy_local = np.asarray(orbit_horizontal_dir_xy, dtype=np.float64)
            pose_side_sign = float(side_sign)
        else:
            dir_xy_local = np.asarray(view_dir_xy, dtype=np.float64).reshape(2,)
            pose_side_sign = 1.0

        # 1) build target camera pose on circular orbit
        T_wc_side = _make_circle_orbit_pose(
            object_center_w=center.astype(np.float64),
            T_wc_center=T_wc_center,
            orbit_horizontal_dir_xy=dir_xy_local,
            side_sign=float(pose_side_sign),
            orbit_angle_rad=float(joint0_delta_rad),
            min_radius=0.10
        )

        moved_ok = True
        try:
            move_info = _move_camera_pose_closed_loop(
                env,
                cam_name=cam_name,
                T_wc_des=T_wc_side,
                duration=1.0,
                settle_steps=90,
                pos_tol=0.004,
                ang_tol_deg=2.0,
                max_iters=3,
                debug=debug,
            )
            T_wc_act = move_info["T_wc_actual"]
            # After the camera reaches the spherical-orbit position, do one more
            # orientation-only look-at correction using the measured camera position.
            T_wc_relook = _look_at_T_wc(np.asarray(T_wc_act.t, dtype=float).reshape(3,), center.astype(np.float64), x_ref_w=(1.0, 0.0, 0.0))
            pos_relook, ang_relook = _pose_error_metrics(T_wc_relook, T_wc_act)
            if ang_relook > 1.2:
                if debug:
                    print(f"[MV][{side_name}] relook correction ang_err={ang_relook:.2f}deg")
                move_info = _move_camera_pose_closed_loop(
                    env,
                    cam_name=cam_name,
                    T_wc_des=T_wc_relook,
                    duration=0.4,
                    settle_steps=80,
                    pos_tol=0.004,
                    ang_tol_deg=1.4,
                    max_iters=2,
                    debug=debug,
                )
        except Exception as e:
            moved_ok = False
            if debug:
                print(f"[MV][{side_name}] circle-orbit cartesian move failed, fallback to joint-space: {type(e).__name__}: {e}")

        if not moved_ok:
            fallback_sign = float(side_sign) if side_sign is not None else 1.0
            q_side = np.array(q_center, dtype=float).copy()
            q_side[base_yaw_idx] += fallback_sign * float(joint0_delta_rad)
            if enable_wrist_comp and wrist_yaw_idx is not None:
                q_side[wrist_yaw_idx] -= fallback_sign * float(joint0_delta_rad)
            move_joint_smooth(env, q_side, duration=1.0, settle_steps=90)

        imgs = render_from_camera(env, cam_name, depth_mode='auto', debug=debug)
        rgb = imgs['img']
        depth = imgs['depth']
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        T_wc = get_T_wc_from_camera(env, cam_name)
        cam_info_side = CameraInfo(
            bgr.shape[1],
            bgr.shape[0],
            _build_cam_intrinsics_from_fovy(bgr.shape[1], bgr.shape[0], fovy_rad)[0, 0],
            _build_cam_intrinsics_from_fovy(bgr.shape[1], bgr.shape[0], fovy_rad)[1, 1],
            _build_cam_intrinsics_from_fovy(bgr.shape[1], bgr.shape[0], fovy_rad)[0, 2],
            _build_cam_intrinsics_from_fovy(bgr.shape[1], bgr.shape[0], fovy_rad)[1, 2],
            1.0,
        )
        uv_center, valid_center = _project_world_points_to_image(center[None, :], T_wc, cam_info_side)
        if np.any(valid_center):
            img_center = np.array([0.5 * bgr.shape[1], 0.5 * bgr.shape[0]], dtype=np.float32)
            uv_now = uv_center[0]
            uv_offset = uv_now - img_center
            if debug:
                print(
                    f"[MV][{side_name}] target_uv={np.round(uv_now, 2)} "
                    f"img_center={np.round(img_center, 2)} uv_offset={np.round(uv_offset, 2)}"
                )

        side_extract = _extract_side_target_point_sets(
            color_bgr=bgr,
            depth_m=depth,
            T_wc=T_wc,
            fovy_rad=fovy_rad,
            target_instance=target_instance,
            target_class=target_class,
            bbox_margin=float(bbox_margin),
            max_dist_to_centroid=float(max_dist_to_centroid),
            debug_mask_path=None if save_debug_dir is None else os.path.join(save_debug_dir, f"{side_name}_target_candidate_mask.png"),
        )
        pts_w = side_extract["pts_w"]
        cols = side_extract["cols"]

        if debug:
            cam_pos = np.asarray(T_wc.t, dtype=float).reshape(3,)
            print(f"[MV][{side_name}] cam_pos={np.round(cam_pos,4)} dist_to_center={np.linalg.norm(cam_pos-center):.4f}")
            print(f"[MV][{side_name}] target_candidate_pts={pts_w.shape[0]}")

        pts_c_in_center = _world_to_cam_points(T_wc_center, pts_w)
        pts_c_in_center, cols = _voxel_downsample_xyzrgb(pts_c_in_center, cols, voxel_size=float(voxel_size))

        overlap_pts, overlap_keep = _nn_gate(pts_c_in_center, pts0_c_ds, thr=float(nn_gate_dist))
        overlap_cols = cols[overlap_keep] if cols is not None and cols.shape[0] == pts_c_in_center.shape[0] else None
        novel_pts = pts_c_in_center[~overlap_keep]
        novel_cols = cols[~overlap_keep] if cols is not None and cols.shape[0] == pts_c_in_center.shape[0] else None

        if debug:
            print(
                f"[MV][{side_name}] split target pts: "
                f"overlap={overlap_pts.shape[0]} novel={novel_pts.shape[0]}"
            )

        if save_debug_dir is not None and pts_c_in_center.shape[0] > 0:
            pcd_dbg = o3d.geometry.PointCloud()
            pcd_dbg.points = o3d.utility.Vector3dVector(pts_c_in_center.astype(np.float32))
            if cols is not None:
                pcd_dbg.colors = o3d.utility.Vector3dVector(cols.astype(np.float32))
            o3d.io.write_point_cloud(os.path.join(save_debug_dir, f"{side_name}_target_all_in_center_cam.ply"), pcd_dbg)
            if novel_pts.shape[0] > 0:
                pcd_novel = o3d.geometry.PointCloud()
                pcd_novel.points = o3d.utility.Vector3dVector(novel_pts.astype(np.float32))
                if novel_cols is not None:
                    pcd_novel.colors = o3d.utility.Vector3dVector(novel_cols.astype(np.float32))
                o3d.io.write_point_cloud(os.path.join(save_debug_dir, f"{side_name}_novel_in_center_cam.ply"), pcd_novel)

        return {
            "all_pts": pts_c_in_center,
            "all_cols": cols,
            "overlap_pts": overlap_pts,
            "overlap_cols": overlap_cols,
            "novel_pts": novel_pts,
            "novel_cols": novel_cols,
        }

    if custom_view_dirs_xy is not None and len(custom_view_dirs_xy) >= 2:
        sideL = _capture_side_circle("view1", side_sign=+1.0, view_dir_xy=custom_view_dirs_xy[0])
        sideR = _capture_side_circle("view2", side_sign=-1.0, view_dir_xy=custom_view_dirs_xy[1])
        left_name, right_name = "view1", "view2"
    else:
        sideL = _capture_side_circle("left", side_sign=+1.0)
        sideR = _capture_side_circle("right", side_sign=-1.0)
        left_name, right_name = "left", "right"

    # restore center pose
    move_joint_smooth(env, q_center, duration=1.0, settle_steps=100)

    # -------- Alignment on overlap; fusion with novel surfaces --------
    def _align_and_select(side_data, side_name: str):
        overlap_pts = np.asarray(side_data["overlap_pts"], dtype=np.float32).reshape(-1, 3)
        overlap_cols = None if side_data["overlap_cols"] is None else np.asarray(side_data["overlap_cols"], dtype=np.float32).reshape(-1, 3)
        novel_pts = np.asarray(side_data["novel_pts"], dtype=np.float32).reshape(-1, 3)
        novel_cols = None if side_data["novel_cols"] is None else np.asarray(side_data["novel_cols"], dtype=np.float32).reshape(-1, 3)

        if overlap_pts.shape[0] < 80:
            if debug:
                print(f"[MV][{side_name}] reject side-view from fusion: overlap subset too small ({overlap_pts.shape[0]})")
            return np.zeros((0, 3), dtype=np.float32), None

        T_align = np.eye(4, dtype=np.float64)
        st_before = _nn_stats(overlap_pts, pts0_c_ds)
        if verify and debug:
            print(f"[MV][{side_name}] overlap NN stats vs center: {st_before}")

        cov = np.cov(overlap_pts.astype(np.float64).T) if overlap_pts.shape[0] >= 6 else np.eye(3, dtype=np.float64)
        eigvals = np.sort(np.linalg.eigvalsh(cov))[::-1]
        shape_ratio_21 = float(eigvals[1] / max(eigvals[0], 1e-9))
        shape_ratio_31 = float(eigvals[2] / max(eigvals[0], 1e-9))
        overlap_already_good = (
            st_before["median"] <= 0.0065 and
            st_before["p95"] <= 0.0195 and
            st_before["inlier@1cm"] >= 0.60
        )
        overlap_degenerate = (shape_ratio_21 < 0.06) or (shape_ratio_31 < 0.008)

        if icp_refine:
            if overlap_already_good or overlap_degenerate:
                if debug:
                    why = []
                    if overlap_already_good:
                        why.append("already_good")
                    if overlap_degenerate:
                        why.append(f"degenerate_shape(r21={shape_ratio_21:.4f},r31={shape_ratio_31:.4f})")
                    print(f"[MV][{side_name}] skip ICP: {', '.join(why)}")
            else:
                T_icp, fit, rmse = _icp_multiscale(
                    overlap_pts,
                    pts0_c_ds,
                    voxel=float(icp_voxel),
                    thr_list=tuple(icp_thr_list),
                    max_iter=int(icp_max_iter),
                )
                R_icp = np.asarray(T_icp[:3, :3], dtype=np.float64)
                t_icp = np.asarray(T_icp[:3, 3], dtype=np.float64).reshape(3,)
                tr_icp = np.clip((np.trace(R_icp) - 1.0) * 0.5, -1.0, 1.0)
                icp_rot_deg = float(np.degrees(np.arccos(tr_icp)))
                icp_trans = float(np.linalg.norm(t_icp))
                overlap_icp = _apply_T(overlap_pts, T_icp)
                st_after_icp = _nn_stats(overlap_icp, pts0_c_ds)
                accept = (
                    fit >= 0.12 and
                    np.isfinite(st_after_icp["median"]) and
                    icp_trans <= 0.015 and
                    icp_rot_deg <= 8.0 and
                    (
                        st_after_icp["median"] <= st_before["median"] * 0.97 or
                        st_after_icp["p95"] <= st_before["p95"] * 0.97
                    )
                )
                if debug:
                    print(
                        f"[MV][{side_name}] overlap-only ICP fit={fit:.4f} rmse={rmse:.4f} "
                        f"dT={icp_trans:.4f}m dR={icp_rot_deg:.2f}deg "
                        f"before={st_before} after={st_after_icp} accept={accept}"
                    )
                if accept:
                    T_align = T_icp

        overlap_aligned = _apply_T(overlap_pts, T_align)
        st_after = _nn_stats(overlap_aligned, pts0_c_ds)
        if verify and debug:
            print(f"[MV][{side_name}] verified overlap stats: {st_after}")

        reject_reasons = []
        if verify:
            if (not np.isfinite(st_after["median"])) or st_after["median"] > 0.035:
                reject_reasons.append(f"median={st_after['median']:.4f}")
            if (not np.isfinite(st_after["p95"])) or st_after["p95"] > 0.065:
                reject_reasons.append(f"p95={st_after['p95']:.4f}")
            if st_after["inlier@1cm"] < 0.10:
                reject_reasons.append(f"inlier@1cm={st_after['inlier@1cm']:.3f}")

        if len(reject_reasons) > 0:
            if debug:
                print(f"[MV][{side_name}] reject side-view from fusion: {', '.join(reject_reasons)}")
            return np.zeros((0, 3), dtype=np.float32), None

        if fusion_mode in ("strict", "strict_overlap"):
            strict_thr = float(os.environ.get("MV_STRICT_OVERLAP_THR", "0.006"))
            _, keep_strict = _nn_gate(overlap_aligned, pts0_c_ds, thr=strict_thr)
            overlap_emit = overlap_aligned[keep_strict]
            overlap_emit_cols = (
                overlap_cols[keep_strict]
                if overlap_cols is not None and overlap_cols.shape[0] == keep_strict.shape[0]
                else overlap_cols
            )
            overlap_emit, overlap_emit_cols = _voxel_downsample_xyzrgb(
                overlap_emit,
                overlap_emit_cols,
                voxel_size=float(voxel_size),
            )
            if debug:
                print(
                    f"[MV][{side_name}] strict_overlap fusion: "
                    f"thr={strict_thr:.4f} append={overlap_emit.shape[0]} "
                    f"from_overlap={overlap_aligned.shape[0]} novel_pts_ignored={novel_pts.shape[0]}"
                )
            return overlap_emit, overlap_emit_cols

        if fusion_mode in ("conservative", "overlap_only"):
            overlap_emit = overlap_aligned
            overlap_emit_cols = overlap_cols
            overlap_emit, overlap_emit_cols = _voxel_downsample_xyzrgb(
                overlap_emit,
                overlap_emit_cols,
                voxel_size=float(voxel_size),
            )
            if debug:
                print(
                    f"[MV][{side_name}] conservative fusion: "
                    f"append overlap subset only overlap_pts={overlap_emit.shape[0]} "
                    f"novel_pts_ignored={novel_pts.shape[0]}"
                )
            return overlap_emit, overlap_emit_cols

        if novel_pts.shape[0] == 0:
            if debug:
                print(f"[MV][{side_name}] no novel surface points after overlap split; skip fusion append.")
            overlap_dense = overlap_aligned
            overlap_dense_cols = overlap_cols
            if overlap_dense.shape[0] > 0:
                dense_thr = float(min(0.010, max(0.006, 0.5 * float(nn_gate_dist))))
                _, keep_dense = _nn_gate(overlap_dense, pts0_c_ds, thr=dense_thr)
                overlap_dense = overlap_dense[keep_dense]
                overlap_dense_cols = (
                    overlap_dense_cols[keep_dense]
                    if overlap_dense_cols is not None and overlap_dense_cols.shape[0] == keep_dense.shape[0]
                    else overlap_dense_cols
                )
                overlap_dense, overlap_dense_cols = _voxel_downsample_xyzrgb(
                    overlap_dense,
                    overlap_dense_cols,
                    voxel_size=float(max(0.5 * float(voxel_size), 0.0008)),
                )
            if debug:
                print(
                    f"[MV][{side_name}] no novel surface points; "
                    f"append dense overlap subset only overlap_dense={overlap_dense.shape[0]}"
                )
            return overlap_dense, overlap_dense_cols

        novel_aligned = _apply_T(novel_pts, T_align)
        novel_aligned, novel_cols = _voxel_downsample_xyzrgb(novel_aligned, novel_cols, voxel_size=float(voxel_size))
        overlap_dense = overlap_aligned
        overlap_dense_cols = overlap_cols
        dense_thr = float(min(0.010, max(0.006, 0.5 * float(nn_gate_dist))))
        _, keep_dense = _nn_gate(overlap_dense, pts0_c_ds, thr=dense_thr)
        overlap_dense = overlap_dense[keep_dense]
        overlap_dense_cols = (
            overlap_dense_cols[keep_dense]
            if overlap_dense_cols is not None and overlap_dense_cols.shape[0] == keep_dense.shape[0]
            else overlap_dense_cols
        )
        overlap_dense, overlap_dense_cols = _voxel_downsample_xyzrgb(
            overlap_dense,
            overlap_dense_cols,
            voxel_size=float(max(0.5 * float(voxel_size), 0.0008)),
        )
        if overlap_dense.shape[0] > 0:
            fused_side_pts = np.concatenate([overlap_dense, novel_aligned], axis=0).astype(np.float32)
            fused_side_cols = None
            if overlap_dense_cols is not None and novel_cols is not None:
                fused_side_cols = np.concatenate([overlap_dense_cols, novel_cols], axis=0).astype(np.float32)
        else:
            fused_side_pts = novel_aligned
            fused_side_cols = novel_cols
        if debug:
            print(
                f"[MV][{side_name}] balanced fusion append: "
                f"novel_pts={novel_aligned.shape[0]} overlap_dense={overlap_dense.shape[0]} "
                f"overlap_pts={overlap_pts.shape[0]}"
            )
        return fused_side_pts, fused_side_cols

    ptsL_g, colL_g = _align_and_select(sideL, left_name)
    ptsR_g, colR_g = _align_and_select(sideR, right_name)

    # -------- Merge in center camera frame --------
    all_pts = [pts0_c_ds]
    all_cols = [col0_c_ds] if col0_c_ds is not None else []

    if ptsL_g.shape[0] > 0:
        all_pts.append(ptsL_g)
        if colL_g is not None:
            all_cols.append(colL_g)
    if ptsR_g.shape[0] > 0:
        all_pts.append(ptsR_g)
        if colR_g is not None:
            all_cols.append(colR_g)

    pts_fused = np.concatenate(all_pts, axis=0).astype(np.float32)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_fused)

    if len(all_cols) > 0:
        cols_fused = np.concatenate(all_cols, axis=0).astype(np.float32)
        if cols_fused.shape[0] == pts_fused.shape[0]:
            pcd.colors = o3d.utility.Vector3dVector(cols_fused)

    # Final light cleanup
    if voxel_size is not None and voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size=float(voxel_size))
    try:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    except Exception:
        pass

    if save_debug_dir is not None:
        o3d.io.write_point_cloud(os.path.join(save_debug_dir, "fused_center_cam.ply"), pcd)

    if debug:
        print(f"[MV] fused cloud points = {np.asarray(pcd.points).shape[0]}")

    return pcd


def fuse_active_views_by_bbox(env,
                              cam_name: str,
                              q_center: np.ndarray,
                              T_wc_center: sm.SE3,
                              cloud_center_cam: o3d.geometry.PointCloud,
                              fovy_rad: float,
                              target_class: str = None,
                              joint0_delta_rad: float = np.deg2rad(30.0),
                              bbox_margin: float = 0.03,
                              max_dist_to_centroid: float = 0.20,
                              voxel_size: float = 0.0006,
                              icp_refine: bool = False,
                              icp_voxel: float = 0.003,
                              icp_thr_list=(0.06, 0.04, 0.025, 0.015),
                              icp_max_iter: int = 60,
                              nn_gate_dist: float = 0.02,
                              verify: bool = True,
                              save_debug_dir: str = None,
                              debug: bool = True,
                              top_mask=None,
                              top_depth=None,
                              scene_context=None,
                              manual_view_dirs_xy=None,
                              fusion_mode: str = "balanced"):
    """Predict best paired side views from the *top* frame, then only execute that pair.

    Pair choices:
      - front_back  -> use major_xy
      - left_right  -> use minor_xy

    And the side poses are generated on a strict circle around the object center.
    """
    pts0_c = np.asarray(cloud_center_cam.points, dtype=np.float32)
    if pts0_c.size == 0:
        raise RuntimeError('[ActiveNBV] center masked cloud is empty.')

    pts0_w = _cam_to_world_points(T_wc_center, pts0_c)
    normals_w, curv = _estimate_normals_and_curvature(pts0_w, radius=0.02, max_nn=30)
    sparse = _local_density_score(pts0_w, k=20)

    edge_pts = np.zeros((len(pts0_w),), dtype=np.float32)
    dd_pts = np.zeros((len(pts0_w),), dtype=np.float32)

    if top_mask is not None and top_depth is not None:
        edge_img = _mask_edge_weight(top_mask)
        dd_img = _depth_discontinuity_weight(top_depth, top_mask)
        _, edge_vals = _sample_image_weight_for_points(edge_img, (top_mask > 0).astype(np.uint8), top_depth, fovy_rad)
        _, dd_vals = _sample_image_weight_for_points(dd_img, (top_mask > 0).astype(np.uint8), top_depth, fovy_rad)
        n = min(len(edge_vals), len(pts0_c), len(pts0_w))
        edge_pts[:n] = edge_vals[:n]
        dd_pts[:n] = dd_vals[:n]

    curv_n = curv.copy()
    if len(curv_n) > 0 and float(np.max(curv_n)) > 1e-8:
        curv_n = curv_n / float(np.max(curv_n))

    uncertainty = _clamp01(0.35 * edge_pts + 0.35 * dd_pts + 0.20 * sparse + 0.10 * curv_n)
    grasp_heat = build_grasp_sensitive_heatmap(pts0_w, normals_w, curv, edge_pts, sparse, coarse_grasps=None)

    if scene_context is None:
        pred = predict_best_view_pair_from_topview(
            pts0_w,
            normals_w,
            curv,
            uncertainty,
            grasp_heat,
            debug=debug
        )

        best_pair = pred['best_pair_name']
        if best_pair == 'front_back':
            orbit_horizontal_dir_xy = pred['major_dir_xy']
        else:
            orbit_horizontal_dir_xy = pred['minor_dir_xy']
    else:
        target_instance_local = scene_context.get("target_instance", None)
        scene_instances_local = scene_context.get("scene_instances", [])
        camera_local = scene_context.get("camera_info", None)
        image_shape_local = scene_context.get("image_shape", None)
        pred = predict_best_view_sequence_scene_aware(
            pts0_w,
            normals_w,
            curv,
            uncertainty,
            grasp_heat,
            scene_context=scene_context,
            T_wc_center=T_wc_center,
            orbit_angle_rad=joint0_delta_rad,
            candidate_num=16,
            min_disparity_deg=25.0,
            max_disparity_deg=270.0,
            debug=debug,
            target_instance=target_instance_local,
            scene_instances_local=scene_instances_local,
            camera=camera_local,
            image_shape=image_shape_local,
            preferred_dirs_xy=manual_view_dirs_xy,
        )
        best_pair = pred["best_pair_name"]
        orbit_horizontal_dir_xy = pred["primary_view"]["dir_xy"]

    fused = fuse_three_views_by_bbox(
        env,
        cam_name=cam_name,
        q_center=q_center,
        T_wc_center=T_wc_center,
        cloud_center_cam=cloud_center_cam,
        fovy_rad=fovy_rad,
        target_class=target_class,
        joint0_delta_rad=joint0_delta_rad,
        base_yaw_idx=0,
        wrist_yaw_idx=4,
        enable_wrist_comp=True,
        bbox_margin=bbox_margin,
        max_dist_to_centroid=max_dist_to_centroid,
        voxel_size=voxel_size,
        icp_refine=icp_refine,
        icp_voxel=icp_voxel,
        icp_thr_list=icp_thr_list,
        icp_max_iter=icp_max_iter,
        nn_gate_dist=nn_gate_dist,
        verify=verify,
        save_debug_dir=save_debug_dir,
        debug=debug,
        top_mask=top_mask,
        top_depth=top_depth,
        orbit_horizontal_dir_xy=orbit_horizontal_dir_xy,
        custom_view_dirs_xy=(
            manual_view_dirs_xy if manual_view_dirs_xy is not None and len(manual_view_dirs_xy) >= 2
            else (pred.get("selected_view_dirs_xy", None) if scene_context is not None else None)
        ),
        target_instance=(scene_context.get("target_instance", None) if scene_context is not None else None),
        fusion_mode=fusion_mode,
    )
    return fused, pred


def _select_target_instance(instances):
    targets = [inst for inst in instances if str(inst.get("role", "unknown")) == "target"]
    if len(targets) > 0:
        return targets[-1]
    for inst in instances:
        if str(inst.get("label", "")).lower() == "target":
            return inst
    return None


def _merge_scene_instances(base_instances, extra_instances):
    merged = [dict(inst) for inst in base_instances]
    extra_instances = [dict(inst) for inst in extra_instances]
    if any(str(inst.get("role", "unknown")) == "target" for inst in extra_instances):
        merged = [inst for inst in merged if str(inst.get("role", "unknown")) != "target"]
    seen_ids = {int(inst.get("id", -1)) for inst in merged}
    for inst in extra_instances:
        inst_id = int(inst.get("id", -1))
        if inst_id in seen_ids:
            merged = [dict(inst) if int(cur.get("id", -1)) == inst_id else cur for cur in merged]
        else:
            merged.append(dict(inst))
            seen_ids.add(inst_id)
    return merged


def _build_grasp_cloud_for_instance(instance, T_wc_center, fallback_cloud=None):
    pts = np.asarray(instance.get("points", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
    fused_extract = np.zeros((0, 3), dtype=np.float32)
    if pts.shape[0] > 0:
        pts_filtered = _extract_instance_points_adaptive(
            instance,
            pts,
            strict_params=dict(bbox_margin=0.024, max_seed_radius=0.20, cluster_eps=0.016, min_cluster_points=16),
            loose_params=dict(bbox_margin=0.050, max_seed_radius=0.30, cluster_eps=0.022, min_cluster_points=8),
            min_keep_ratio=0.15,
            min_keep_points=220,
            debug_label="GraspCloud",
        )
        if pts_filtered.shape[0] >= max(220, int(0.12 * pts.shape[0])):
            pts = pts_filtered
    if fallback_cloud is not None:
        pts_fb_c = np.asarray(fallback_cloud.points, dtype=np.float32).reshape(-1, 3)
        if pts_fb_c.shape[0] > 0:
            pts_fb_w = _cam_to_world_points(T_wc_center, pts_fb_c)
            fused_extract = _extract_instance_points_adaptive(
                instance,
                pts_fb_w,
                strict_params=dict(bbox_margin=0.026, max_seed_radius=0.22, cluster_eps=0.016, min_cluster_points=14),
                loose_params=dict(bbox_margin=0.045, max_seed_radius=0.28, cluster_eps=0.020, min_cluster_points=8),
                min_keep_ratio=0.06,
                min_keep_points=600,
                debug_label="GraspCloudFused",
            )
            if fused_extract.shape[0] > 0:
                if pts.shape[0] == 0:
                    pts = fused_extract
                else:
                    use_fused = (
                        pts.shape[0] < 1200 and fused_extract.shape[0] >= 800
                    ) or (
                        fused_extract.shape[0] > int(1.35 * pts.shape[0])
                    )
                    if use_fused:
                        pts_merge = np.concatenate([pts, fused_extract], axis=0)
                        pcd_merge = o3d.geometry.PointCloud()
                        pcd_merge.points = o3d.utility.Vector3dVector(pts_merge.astype(np.float64))
                        pcd_merge = pcd_merge.voxel_down_sample(voxel_size=0.0010)
                        pts = np.asarray(pcd_merge.points, dtype=np.float32)
                        print(
                            f"[GraspCloud] merge instance+fused "
                            f"instance_pts={pts_filtered.shape[0] if 'pts_filtered' in locals() else pts.shape[0]} "
                            f"fused_pts={fused_extract.shape[0]} merged={pts.shape[0]}"
                        )
    if pts.shape[0] >= 300:
        return build_o3d_cloud_from_world_points(pts, T_wc_center, voxel_size=0.0008)
    return fallback_cloud


def _build_collision_cloud_for_grasp(scene_context, T_wc_center, target_cloud=None):
    pts_world_parts = []
    if scene_context is not None:
        ctx_pts = np.asarray(
            scene_context.get("context_points_w", scene_context.get("obstacle_points_w", np.zeros((0, 3), dtype=np.float32))),
            dtype=np.float32,
        ).reshape(-1, 3)
        if ctx_pts.shape[0] > 0:
            pts_world_parts.append(ctx_pts)
    if target_cloud is not None:
        pts_t_c = np.asarray(target_cloud.points, dtype=np.float32).reshape(-1, 3)
        if pts_t_c.shape[0] > 0:
            pts_world_parts.append(_cam_to_world_points(T_wc_center, pts_t_c))
    if len(pts_world_parts) == 0:
        return target_cloud
    pts_world = np.concatenate(pts_world_parts, axis=0).astype(np.float32)
    return build_o3d_cloud_from_world_points(pts_world, T_wc_center, color_rgb=(0.7, 0.7, 0.7), voxel_size=0.0012)


def _clear_cuda_cache():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
    gc.collect()


def _grasp_num_point_schedule(cloud_point_count: int, base_num_point: int):
    base = int(max(900, base_num_point))
    if cloud_point_count >= 16000:
        first = min(base, 2600)
    elif cloud_point_count >= 12000:
        first = min(base, 3000)
    elif cloud_point_count >= 8000:
        first = min(base, 3600)
    else:
        first = min(base, 4200)
    schedule = []
    for n in (first, min(first, 2200), 1600, 1200, 900):
        n = int(max(900, n))
        if n not in schedule:
            schedule.append(n)
    return schedule


def _choose_grasp_from_cloud_candidates(cloud_candidates,
                                        env,
                                        T_wc_cap,
                                        vertical_cam,
                                        scene_context=None,
                                        target_center_w=None,
                                        display_bgr=None,
                                        display_camera=None,
                                        display_cloud=None,
                                        collision_cloud=None,
                                        angle_deg: float = 65.0,
                                        num_point: int = 3000,
                                        visual: bool = True,
                                        debug_label: str = "TargetGrasp",
                                        manual_select: bool = True,
                                        manual_topk: int = 8):
    """Try multiple point-cloud candidates for grasp generation from most specific to broadest."""
    last_err = None
    for name, cloud in cloud_candidates:
        if cloud is None:
            continue
        pts = np.asarray(cloud.points, dtype=np.float32)
        if pts.shape[0] == 0:
            continue
        print(f"[{debug_label}] try cloud='{name}' points={pts.shape[0]}")
        try:
            release_vision_model_caches()
        except Exception:
            pass
        sample_schedule = _grasp_num_point_schedule(pts.shape[0], int(num_point))
        for sample_num in sample_schedule:
            try:
                print(f"[{debug_label}] cloud='{name}' sample_num={sample_num}")
                _clear_cuda_cache()
                end_points, cloud_for_collision = make_end_points_from_o3d_cloud(cloud, num_point=int(sample_num))
                gg, candidate_rows = generate_grasps(
                    end_points,
                    cloud_for_collision,
                    env=env,
                    T_wc_cap=T_wc_cap,
                    collision_cloud=collision_cloud,
                    scene_context=scene_context,
                    target_center_w=target_center_w,
                    display_bgr=display_bgr,
                    display_camera=display_camera,
                    display_cloud=display_cloud if display_cloud is not None else cloud_for_collision,
                    visual=visual,
                    vertical_cam=vertical_cam,
                    angle_deg=float(angle_deg),
                    manual_select=manual_select,
                    manual_topk=int(manual_topk),
                )
                return gg, name, cloud_for_collision, candidate_rows
            except RuntimeError as e:
                last_err = e
                print(f"[{debug_label}] cloud='{name}' sample_num={sample_num} failed: {e}")
                if "out of memory" in str(e).lower():
                    _clear_cuda_cache()
                    continue
                break
    if last_err is not None:
        raise last_err
    raise RuntimeError(f"[{debug_label}] no valid point cloud candidate for grasp generation.")


def _sanitize_grasp_rotation(gg):
    R_go = np.asarray(gg.rotation_matrices[0], dtype=float)
    if R_go.shape == (9,):
        R_go = R_go.reshape(3, 3)
    if R_go.shape != (3, 3):
        raise ValueError(f"[Grasp] invalid grasp rotation shape: {R_go.shape}")
    if not np.isfinite(R_go).all():
        raise ValueError("[Grasp] grasp rotation contains NaN/Inf")
    U, _, Vt = np.linalg.svd(R_go)
    R_go = U @ Vt
    if np.linalg.det(R_go) < 0:
        U[:, -1] *= -1
        R_go = U @ Vt
    return R_go


def _grasp_to_command_poses(env, grasp, T_wc_cap=None, pregrasp_offset: float = 0.08):
    robot = env.robot
    _, to_cmd, _ = _build_frame_converters(env)

    if T_wc_cap is None:
        T_wc = get_T_wc_from_camera(env, EE_CAM_NAME)
    else:
        T_wc = T_wc_cap

    if hasattr(grasp, "rotation_matrix"):
        R_co = np.asarray(grasp.rotation_matrix, dtype=float).reshape(3, 3)
        t_co = np.asarray(grasp.translation, dtype=float).reshape(3,)
    else:
        R_co = np.asarray(grasp.rotation_matrices[0], dtype=float)
        if R_co.shape == (9,):
            R_co = R_co.reshape(3, 3)
        t_co = np.asarray(grasp.translations[0], dtype=float).reshape(3,)

    if not np.isfinite(R_co).all() or not np.isfinite(t_co).all():
        raise ValueError("[grasp-ik] grasp pose contains NaN/Inf")

    U, _, Vt = np.linalg.svd(R_co)
    R_co = U @ Vt
    if np.linalg.det(R_co) < 0:
        U[:, -1] *= -1
        R_co = U @ Vt

    T_co = sm.SE3.Rt(R_co, t_co)
    T_wo_world = T_wc * T_co
    T_wo = to_cmd(T_wo_world)
    T_pre = T_wo * sm.SE3(-float(pregrasp_offset), 0.0, 0.0)
    return T_wo, T_pre, T_wo_world


def _grasp_is_ik_reachable(env, grasp, T_wc_cap=None, pregrasp_offset: float = 0.08):
    robot = env.robot
    q_saved = np.array(robot.get_joint(), dtype=float)
    try:
        T_wo, T_pre, _ = _grasp_to_command_poses(env, grasp, T_wc_cap=T_wc_cap, pregrasp_offset=pregrasp_offset)
        robot.set_joint(q_saved)
        q_pre = np.asarray(robot.ikine(T_pre), dtype=float)
        if q_pre.size == 0 or not np.isfinite(q_pre).all():
            return False, {"reason": "pregrasp_ik_failed"}
        robot.set_joint(q_pre)
        q_grasp = np.asarray(robot.ikine(T_wo), dtype=float)
        if q_grasp.size == 0 or not np.isfinite(q_grasp).all():
            return False, {"reason": "grasp_ik_failed"}
        return True, {
            "reason": "ok",
            "q_pre": q_pre,
            "q_grasp": q_grasp,
            "max_joint_jump": float(np.max(np.abs(q_grasp - q_pre))),
        }
    except Exception as e:
        return False, {"reason": type(e).__name__}
    finally:
        robot.set_joint(q_saved)


def _front_dir_world_from_grasp(gg, T_wc):
    R_go = _sanitize_grasp_rotation(gg)
    front_dir_w = -np.asarray(np.asarray(T_wc.R, dtype=float) @ R_go[:, 2], dtype=float).reshape(3,)
    fdn = np.linalg.norm(front_dir_w)
    if fdn > 1e-9:
        front_dir_w = front_dir_w / fdn
    return front_dir_w.astype(np.float32)


def _front_dir_world_from_single_grasp(grasp, T_wc):
    if hasattr(grasp, "rotation_matrix"):
        R_go = np.asarray(grasp.rotation_matrix, dtype=float)
    else:
        R_go = np.asarray(grasp.rotation_matrices[0], dtype=float)
    if R_go.shape == (9,):
        R_go = R_go.reshape(3, 3)
    U, _, Vt = np.linalg.svd(R_go)
    R_go = U @ Vt
    if np.linalg.det(R_go) < 0:
        U[:, -1] *= -1
        R_go = U @ Vt
    front_dir_w = -np.asarray(np.asarray(T_wc.R, dtype=float) @ R_go[:, 2], dtype=float).reshape(3,)
    fdn = np.linalg.norm(front_dir_w)
    if fdn > 1e-9:
        front_dir_w = front_dir_w / fdn
    return front_dir_w.astype(np.float32)


def _collect_obstacle_dirs_for_target(scene_context, target_center_w):
    if scene_context is None or target_center_w is None:
        return []
    center = np.asarray(target_center_w, dtype=np.float32).reshape(3,)
    obstacle_dirs = []
    for inst in scene_context.get("scene_instances", []):
        role = str(inst.get("role", "unknown")).lower()
        label = str(inst.get("label", "unknown")).lower()
        if role not in {"obstacle", "unknown"}:
            continue
        if label == "geometry_fallback":
            continue
        bbox_center = inst.get("bbox_center", None)
        if bbox_center is None:
            continue
        v = np.asarray(bbox_center, dtype=np.float32).reshape(3,) - center
        v[2] = 0.0
        nv = float(np.linalg.norm(v))
        if nv < 1e-6:
            continue
        obstacle_dirs.append((v / nv).astype(np.float32))
    return obstacle_dirs


def _prompt_user_to_select_grasp(candidate_rows,
                                 debug_label: str,
                                 display_bgr=None,
                                 display_camera=None,
                                 T_wc_cap=None,
                                 display_cloud=None):
    if len(candidate_rows) == 0:
        raise RuntimeError(f"[{debug_label}] no candidate grasp to select.")
    window_name = f"{debug_label} Candidates"
    overlay_img = None
    overlay_hits = []
    overlay_ok = False
    if display_cloud is not None:
        _show_grasp_candidate_pointcloud(display_cloud, candidate_rows, window_name=f"{debug_label} PointCloud")
    if display_bgr is not None and display_camera is not None and T_wc_cap is not None:
        overlay_img, overlay_hits = _show_grasp_candidate_overlay(
            display_bgr,
            display_camera,
            T_wc_cap,
            candidate_rows,
            window_name=window_name,
        )
        overlay_ok = overlay_img is not None
    print(f"[{debug_label}] ranked grasp candidates:")
    for row in candidate_rows:
        print(
            f"  [{row['idx']}] priority={row['priority']:.4f} "
            f"vertical_up={row['vertical_align']:.4f} "
            f"center_dist={row['center_dist']:.4f} "
            f"obs_avoid={row['obstacle_score']:.4f} "
            f"ik_jump={row['ik_jump']:.4f} "
            f"score={row['raw_score']:.4f} "
            f"t={np.round(row['translation'], 4)}"
        )
    default_idx = int(candidate_rows[0]["idx"])

    if overlay_ok:
        clicked = {"idx": None}

        def _cb(event, x, y, flags, param):
            if event != cv2.EVENT_LBUTTONDOWN:
                return
            for hit in overlay_hits:
                x0, y0, x1, y1 = hit["bbox"]
                if x0 <= x <= x1 and y0 <= y <= y1:
                    clicked["idx"] = int(hit["idx"])
                    return

        try:
            cv2.setMouseCallback(window_name, _cb)
        except cv2.error:
            overlay_ok = False

        print(
            f"[{debug_label}] click a numbered label / grasp point, or press digit 0-{len(candidate_rows)-1}; "
            f"Enter/Esc uses default {default_idx}."
        )
        while True:
            try:
                key = cv2.waitKey(30)
            except cv2.error:
                overlay_ok = False
                break
            if clicked["idx"] is not None:
                try:
                    cv2.destroyWindow(window_name)
                except cv2.error:
                    pass
                return int(clicked["idx"])
            if key in (13, 10):
                try:
                    cv2.destroyWindow(window_name)
                except cv2.error:
                    pass
                return default_idx
            if key == 27:
                try:
                    cv2.destroyWindow(window_name)
                except cv2.error:
                    pass
                return default_idx
            if ord('0') <= key <= ord('9'):
                idx = int(key - ord('0'))
                if 0 <= idx < len(candidate_rows):
                    try:
                        cv2.destroyWindow(window_name)
                    except cv2.error:
                        pass
                    return idx
                print(f"[{debug_label}] index out of range: {idx}")

    if overlay_img is not None and not overlay_ok:
        fallback_path = os.path.join(ROOT_DIR, "dbg_grasp_select.png")
        cv2.imwrite(fallback_path, overlay_img)
        print(f"[{debug_label}] OpenCV window unavailable; saved overlay to {fallback_path}")

    while True:
        raw = input(f"[{debug_label}] select grasp index [0-{len(candidate_rows)-1}] (Enter={default_idx}): ").strip()
        if raw == "":
            try:
                cv2.destroyWindow(window_name)
            except cv2.error:
                pass
            return default_idx
        try:
            idx = int(raw)
        except ValueError:
            print(f"[{debug_label}] invalid input: {raw}")
            continue
        if 0 <= idx < len(candidate_rows):
            try:
                cv2.destroyWindow(window_name)
            except cv2.error:
                pass
            return idx
        print(f"[{debug_label}] index out of range: {idx}")


def _show_grasp_candidate_overlay(display_bgr,
                                  camera,
                                  T_wc_cap,
                                  candidate_rows,
                                  window_name: str = "Grasp Candidates"):
    if display_bgr is None or camera is None or T_wc_cap is None or len(candidate_rows) == 0:
        return None, []
    img = np.asarray(display_bgr, dtype=np.uint8).copy()
    h, w = img.shape[:2]
    hit_regions = []
    colors = [
        (0, 255, 255), (0, 220, 0), (255, 180, 0), (255, 80, 80),
        (180, 80, 255), (0, 160, 255), (255, 0, 200), (80, 255, 120),
    ]
    pts_world = []
    dirs_world = []
    for row in candidate_rows:
        grasp = row["grasp"]
        if hasattr(grasp, "rotation_matrix"):
            R_co = np.asarray(grasp.rotation_matrix, dtype=float)
            t_co = np.asarray(grasp.translation, dtype=float).reshape(3,)
        else:
            R_co = np.asarray(grasp.rotation_matrices[0], dtype=float)
            t_co = np.asarray(grasp.translations[0], dtype=float).reshape(3,)
        if R_co.shape == (9,):
            R_co = R_co.reshape(3, 3)
        U, _, Vt = np.linalg.svd(R_co)
        R_co = U @ Vt
        if np.linalg.det(R_co) < 0:
            U[:, -1] *= -1
            R_co = U @ Vt
        T_co = sm.SE3.Rt(R_co, t_co)
        T_wo_world = T_wc_cap * T_co
        pts_world.append(np.asarray(T_wo_world.t, dtype=np.float32).reshape(3,))
        dirs_world.append(_front_dir_world_from_single_grasp(grasp, T_wc_cap))
    pts_world = np.asarray(pts_world, dtype=np.float32).reshape(-1, 3)
    uv, valid = _project_world_points_to_image(pts_world, T_wc_cap, camera)
    arrow_world = pts_world + 0.05 * np.asarray(dirs_world, dtype=np.float32).reshape(-1, 3)
    uv2, valid2 = _project_world_points_to_image(arrow_world, T_wc_cap, camera)

    for i, row in enumerate(candidate_rows):
        if not bool(valid[i]):
            continue
        x = int(np.clip(round(float(uv[i, 0])), 0, w - 1))
        y = int(np.clip(round(float(uv[i, 1])), 0, h - 1))
        color = colors[i % len(colors)]
        cv2.circle(img, (x, y), 7, color, 2, lineType=cv2.LINE_AA)
        if bool(valid2[i]):
            x2 = int(np.clip(round(float(uv2[i, 0])), 0, w - 1))
            y2 = int(np.clip(round(float(uv2[i, 1])), 0, h - 1))
            cv2.arrowedLine(img, (x, y), (x2, y2), color, 2, tipLength=0.28, line_type=cv2.LINE_AA)
        text = str(row["idx"])
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        tx0 = int(np.clip(x + 10, 0, max(w - tw - 6, 0)))
        ty0 = int(np.clip(y - 10, th + 6, h - 2))
        box0 = (tx0 - 3, ty0 - th - 3)
        box1 = (tx0 + tw + 3, ty0 + baseline + 3)
        cv2.rectangle(img, box0, box1, (0, 0, 0), -1)
        cv2.putText(img, text, (tx0, ty0), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, lineType=cv2.LINE_AA)
        hit_regions.append({
            "idx": int(row["idx"]),
            "bbox": (
                int(max(min(box0[0], x - 10), 0)),
                int(max(min(box0[1], y - 10), 0)),
                int(min(max(box1[0], x + 10), w - 1)),
                int(min(max(box1[1], y + 10), h - 1)),
            ),
        })
    cv2.putText(img, "Press 0-9 to select, Enter/Esc for default", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, lineType=cv2.LINE_AA)
    cv2.putText(img, "Press 0-9 to select, Enter/Esc for default", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1, lineType=cv2.LINE_AA)
    cv2.putText(img, "Or click a label / grasp point", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, lineType=cv2.LINE_AA)
    cv2.putText(img, "Or click a label / grasp point", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1, lineType=cv2.LINE_AA)
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.imshow(window_name, img)
        cv2.waitKey(1)
    except cv2.error:
        return img, hit_regions
    return img, hit_regions


def _show_grasp_candidate_pointcloud(cloud, candidate_rows, window_name: str = "Grasp Candidates 3D"):
    if cloud is None or len(candidate_rows) == 0:
        return
    colors = [
        [1.0, 1.0, 0.0], [0.0, 0.86, 0.0], [1.0, 0.7, 0.0], [1.0, 0.3, 0.3],
        [0.7, 0.3, 1.0], [0.0, 0.65, 1.0], [1.0, 0.0, 0.8], [0.3, 1.0, 0.55],
    ]
    geoms = [cloud]
    for i, row in enumerate(candidate_rows):
        grasp = row["grasp"]
        color = colors[i % len(colors)]
        try:
            gripper = grasp.to_open3d_geometry()
            gripper.paint_uniform_color(color)
            geoms.append(gripper)
        except Exception:
            pass
        try:
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.006)
            sphere.translate(np.asarray(row["translation"], dtype=float).reshape(3,))
            sphere.paint_uniform_color(color)
            geoms.append(sphere)
        except Exception:
            pass
    print(f"[GraspSelect] point-cloud candidate colors: " + ", ".join([f"{row['idx']}->{i % len(colors)}" for i, row in enumerate(candidate_rows)]))
    try:
        o3d.visualization.draw_geometries(geoms, window_name=window_name)
    except Exception as e:
        print(f"[GraspSelect] point-cloud candidate visualization failed: {type(e).__name__}: {e}")


def _build_scene_state_from_center_view(env,
                                        target_class,
                                        fovy_cam,
                                        iter_tag,
                                        debug_dir,
                                        allow_click_init=True,
                                        context_classes=None):
    if context_classes is None:
        context_classes = {"apple", "banana", "box", "bowl", "cup", "mug", "bottle", "table", "dining table", "orange"}

    imgs0 = render_from_camera(env, EE_CAM_NAME, depth_mode='auto', debug=True)
    rgb0 = imgs0['img']
    depth0 = imgs0['depth']
    print("depth dtype:", depth0.dtype, "min/max:", float(np.min(depth0)), float(np.max(depth0)))
    T_wc0 = get_T_wc_from_camera(env, EE_CAM_NAME)
    bgr0 = cv2.cvtColor(rgb0, cv2.COLOR_RGB2BGR)
    if debug_dir is not None:
        save_debug_image(
            bgr0,
            _debug_iter_path(debug_dir, iter_tag, "center_rgb"),
            title=f"{iter_tag}: center_rgb",
        )
        if target_class:
            save_yolo_detection_debug_overlay(
                bgr0,
                _debug_iter_path(debug_dir, iter_tag, "target_yolo_overlay"),
                target_class=target_class,
                conf_thresh=0.15,
                title=f"{iter_tag}: target_yolo={target_class}",
            )
    mask0 = segment_image(
        bgr0,
        output_mask='mask_center.png',
        target_class=target_class,
        interactive=False,
        allow_manual_click=True
    )
    if debug_dir is not None and mask0 is not None:
        cv2.imwrite(_debug_iter_path(debug_dir, iter_tag, "target_mask"), np.asarray(mask0, dtype=np.uint8))
    _, cloud_center = get_and_process_data(bgr0, depth0, mask0, fovy_rad=fovy_cam)
    context_dets = detect_context_instances_center_view(
        image_or_path=bgr0,
        target_mask=mask0,
        conf_thresh=0.15,
        context_classes=context_classes,
        output_vis_path=None if debug_dir is None else _debug_iter_path(debug_dir, iter_tag, "context_yolo_overlay"),
    )
    print(f"[Context] num detections = {len(context_dets)}")
    for i, det in enumerate(context_dets[:8]):
        print(f"[Context] det[{i}] label={det['label']} score={det['score']:.3f} area={int(np.count_nonzero(det['mask']))}")

    scene_context = build_scene_context_from_center_view(
        bgr0=bgr0,
        depth0=depth0,
        target_mask=mask0,
        context_dets=context_dets,
        T_wc0=T_wc0,
        fovy_rad=fovy_cam,
        debug=True,
    )
    built_instances, camera0 = build_scene_instances_from_view(mask0, context_dets, depth0, T_wc0, fovy_cam)
    extra_instances = []
    if allow_click_init:
        if len(context_dets) == 0:
            print("[ClickInit] YOLO context detections empty. You can add instances by click.")
        extra_instances = maybe_collect_click_instances(bgr0, depth0, camera0, T_wc0)
    all_instances = _merge_scene_instances(built_instances, extra_instances)
    scene_context = inject_scene_instances_into_context(scene_context, extra_instances)

    save_scene_instance_debug_overlay(
        bgr0,
        [_select_target_instance(all_instances)] if _select_target_instance(all_instances) is not None else [],
        T_wc0,
        camera0,
        _debug_iter_path(debug_dir, iter_tag, "target_detect_overlay"),
        title=f"{iter_tag}: target",
        image_shape=bgr0.shape[:2],
    )
    save_scene_instance_debug_overlay(
        bgr0,
        all_instances,
        T_wc0,
        camera0,
        _debug_iter_path(debug_dir, iter_tag, "scene_instances_overlay"),
        title=f"{iter_tag}: scene",
        image_shape=bgr0.shape[:2],
    )
    target_instance = _select_target_instance(all_instances)
    if target_instance is not None:
        scene_context["target_instance"] = target_instance
    scene_context["scene_instances"] = list(all_instances)
    print(f"[SceneContext] context_points = {scene_context['context_points_w'].shape}")
    print(f"[SceneContext] num_instances = {len(all_instances)}")
    print(f"[SceneContext] instances = {scene_context['context_instances']}")
    return {
        "rgb": rgb0,
        "bgr": bgr0,
        "depth": depth0,
        "mask": mask0,
        "T_wc": T_wc0,
        "cloud_center": cloud_center,
        "scene_context": scene_context,
        "scene_instances": all_instances,
        "target_instance": target_instance,
        "camera": camera0,
    }


def _recenter_scene_state_to_target(env,
                                    scene_state,
                                    target_class,
                                    fovy_cam,
                                    iter_tag,
                                    debug_dir,
                                    hover_height):
    target_instance = scene_state.get("target_instance", None)
    if target_instance is None:
        return scene_state
    click_extras = [dict(inst) for inst in scene_state.get("scene_instances", []) if inst.get("click_uv", None) is not None]
    object_center_w = np.asarray(
        scene_state.get("scene_context", {}).get("target_center_w", target_instance["bbox_center"]),
        dtype=np.float32,
    ).reshape(3,)
    goto_object_centered_observation_pose(
        env,
        object_center_w=object_center_w,
        cam_name=EE_CAM_NAME,
        hover_height=hover_height,
        duration=0.8,
        settle_steps=60,
        debug=True,
    )
    recentered = _build_scene_state_from_center_view(
        env,
        target_class=target_class,
        fovy_cam=fovy_cam,
        iter_tag=iter_tag,
        debug_dir=debug_dir,
        allow_click_init=False,
    )
    if len(click_extras) > 0:
        recentered["scene_instances"] = _merge_scene_instances(recentered["scene_instances"], click_extras)
        recentered["scene_context"] = inject_scene_instances_into_context(recentered["scene_context"], click_extras)
        recentered["target_instance"] = _select_target_instance(recentered["scene_instances"])
        recentered["scene_context"]["scene_instances"] = list(recentered["scene_instances"])
    return recentered


def _run_target_multiview_cycle(env,
                                scene_state,
                                target_class,
                                fovy_cam,
                                orbit_angle_deg,
                                iter_tag,
                                multiview_debug_dir,
                                max_rounds: int = 2):
    target_instance = scene_state["target_instance"]
    scene_instances_local = list(scene_state["scene_instances"])
    scene_context_local = scene_state["scene_context"]
    T_wc0 = scene_state["T_wc"]
    cloud_center = scene_state["cloud_center"]
    mask0 = scene_state["mask"]
    depth0 = scene_state["depth"]
    q_center = np.array(env.robot.get_joint(), dtype=float)
    active_view_info = {"best_pair_name": "center_only"}
    fused_cloud = cloud_center

    if target_instance is None:
        raise RuntimeError("[TargetObs] target instance missing.")

    obs_info = assess_instance_observation(target_instance)
    print(
        f"[TargetObs] init visible_ratio={obs_info['visible_ratio']:.4f} "
        f"points={obs_info['num_points']} span={obs_info['bbox_span']:.4f} "
        f"well_observed={obs_info['well_observed']}"
    )
    round_limit = max(1, int(max_rounds))
    for nbv_round in range(round_limit):
        manual_dirs, occluders, _ = select_occlusion_aware_view_dirs(
            target_instance,
            scene_instances_local,
            np.asarray(T_wc0.t, dtype=np.float32).reshape(3,),
            top_k=2,
            debug=True,
            T_wc=T_wc0,
            camera=scene_context_local.get("camera_info", None),
            image_shape=scene_context_local.get("image_shape", None),
        )
        print(f"[NBVLoop] round={nbv_round + 1}/{round_limit} manual_click_nbv={manual_dirs is not None} occluders={len(occluders)}")
        fused_cloud, active_view_info = fuse_active_views_by_bbox(
            env,
            cam_name=EE_CAM_NAME,
            q_center=q_center,
            T_wc_center=T_wc0,
            cloud_center_cam=cloud_center,
            fovy_rad=fovy_cam,
            target_class=target_class,
            joint0_delta_rad=np.deg2rad(orbit_angle_deg),
            bbox_margin=0.03,
            max_dist_to_centroid=0.20,
            voxel_size=0.0012,
            icp_refine=(os.environ.get("MV_ICP_REFINE", "1").strip().lower() not in {"0", "false", "no"}),
            icp_voxel=0.003,
            icp_thr_list=(0.06, 0.04, 0.025, 0.015),
            icp_max_iter=60,
            nn_gate_dist=0.02,
            verify=True,
            save_debug_dir=os.path.join(multiview_debug_dir, f"{iter_tag}_r{nbv_round+1}"),
            debug=True,
            top_mask=mask0,
            top_depth=depth0,
            scene_context=scene_context_local,
            manual_view_dirs_xy=manual_dirs,
            fusion_mode=os.environ.get("MV_FUSION_MODE", "strict_overlap"),
        )
        fused_pts_w = _cam_to_world_points(T_wc0, np.asarray(fused_cloud.points, dtype=np.float32))
        target_instance = update_instance_with_new_view(target_instance, fused_pts_w)
        scene_instances_local = _replace_scene_instance(scene_instances_local, target_instance)
        click_extras = [dict(inst) for inst in scene_instances_local if inst.get("click_uv", None) is not None]
        scene_context_local = inject_scene_instances_into_context(scene_context_local, click_extras)
        scene_context_local["scene_instances"] = list(scene_instances_local)
        scene_context_local["target_instance"] = target_instance
        obs_info = assess_instance_observation(target_instance)
        print(
            f"[TargetObs] after round {nbv_round + 1}: visible_ratio={obs_info['visible_ratio']:.4f} "
            f"points={obs_info['num_points']} span={obs_info['bbox_span']:.4f} "
            f"well_observed={obs_info['well_observed']}"
        )
        if obs_info["well_observed"]:
            break

    grasp_cloud = _build_grasp_cloud_for_instance(target_instance, T_wc0, fallback_cloud=fused_cloud)
    if grasp_cloud is None:
        grasp_cloud = cloud_center
    collision_cloud = _build_collision_cloud_for_grasp(scene_context_local, T_wc0, target_cloud=grasp_cloud)
    scene_state["target_instance"] = target_instance
    scene_state["scene_instances"] = scene_instances_local
    scene_state["scene_context"] = scene_context_local
    scene_state["grasp_cloud"] = grasp_cloud
    scene_state["collision_cloud"] = collision_cloud
    scene_state["fused_cloud"] = fused_cloud
    scene_state["active_view_info"] = active_view_info
    return scene_state
# ================= 抓取推理网络 ====================
_GRASPNET_CACHE = None


def get_net():
    global _GRASPNET_CACHE
    if _GRASPNET_CACHE is not None:
        return _GRASPNET_CACHE
    # 初始化 GraspNet 网络结构
    net = GraspNet(
        input_feature_dim=0,  # 每个点输入的额外特征维度，这里为 0 表示只使用点云坐标信息（x, y, z），不附加颜色/法向等特征。
        num_view=300,  # 每个点云采样的候选视角数量，抓取点会从这些视角中选择最佳抓取方向。
        num_angle=12,  # 每个视角下候选抓取角度数量（绕视线旋转），例如将夹爪在不同角度放置。
        num_depth=4,  # 每个抓取点沿抓取方向的不同深度尝试数量，用于考虑抓取深浅。
        cylinder_radius=0.05,  # 用于局部点云分组的抓取圆柱半径，决定每个候选抓取点周围的邻域范围。
        hmin=-0.02,  # 抓取圆柱高度范围下界（负值表示可稍微延伸到点云下方），控制局部体素区域。
        hmax_list=[0.01, 0.02, 0.03, 0.04],  # 多个候选高度上界，对应不同抓取深度层，用于生成多尺度抓取候选。
        is_training=False  # 表示当前网络处于推理模式，而非训练模式，不会执行 dropout 等训练行为。
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，当前 GraspNet 推理必须在 GPU 上运行。")

    # 加载 checkpoint
    checkpoint_path = os.path.join(ROOT_DIR, 'logs/log_rs/checkpoint-rs.tar')
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    net.load_state_dict(checkpoint['model_state_dict'])

    # 切换到评估模式
    net.eval()
    _GRASPNET_CACHE = net
    return _GRASPNET_CACHE


def _prepare_graspnet_for_inference():
    net = get_net()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，当前 GraspNet 推理必须在 GPU 上运行。")
    net.to(torch.device("cuda:0"))
    net.eval()
    return net


def _offload_graspnet():
    global _GRASPNET_CACHE
    if _GRASPNET_CACHE is None:
        return
    try:
        _GRASPNET_CACHE.to(torch.device("cpu"))
    except Exception:
        pass
    _clear_cuda_cache()

def _axis_arrows_at(origin, R, scale=0.06):
    """Create RGB axis arrows at origin with rotation R (3x3)."""
    origin = np.asarray(origin, dtype=float).reshape(3)
    R = np.asarray(R, dtype=float).reshape(3,3)

    def one_arrow(color_rgb, axis_vec):
        mesh = o3d.geometry.TriangleMesh.create_arrow(
            cylinder_radius=0.0035,
            cone_radius=0.006,
            cylinder_height=scale * 0.75,
            cone_height=scale * 0.25
        )
        mesh.compute_vertex_normals()
        # Arrow default points +Z; rotate +Z -> axis_vec
        z = np.array([0.0, 0.0, 1.0])
        a = axis_vec / (np.linalg.norm(axis_vec) + 1e-9)
        v = np.cross(z, a)
        c = np.clip(np.dot(z, a), -1.0, 1.0)
        if np.linalg.norm(v) < 1e-9:
            R_align = np.eye(3) if c > 0 else np.diag([1, -1, -1])
        else:
            s = np.linalg.norm(v)
            vx = np.array([[0, -v[2], v[1]],
                           [v[2], 0, -v[0]],
                           [-v[1], v[0], 0]])
            R_align = np.eye(3) + vx + vx @ vx * ((1 - c) / (s**2))
        mesh.rotate(R_align, center=(0,0,0))
        mesh.translate(origin)
        mesh.paint_uniform_color(color_rgb)
        return mesh

    x = R[:,0]; y = R[:,1]; z = R[:,2]
    return [
        one_arrow([1,0,0], x),
        one_arrow([0,1,0], y),
        one_arrow([0,0,1], z),
    ]

def make_end_points_from_o3d_cloud(cloud_o3d: o3d.geometry.PointCloud, num_point: int = 3000):
    """Build GraspNet inputs from an Open3D cloud (in *camera frame*)."""
    pts = np.asarray(cloud_o3d.points, dtype=np.float32)
    cols = np.asarray(cloud_o3d.colors, dtype=np.float32)
    if pts.shape[0] == 0:
        raise RuntimeError("[make_end_points] empty cloud.")

    # Cap for collision check speed (still keep geometry by random downsample)
    vis_cap = 20000
    if pts.shape[0] > vis_cap:
        idx = np.random.choice(pts.shape[0], vis_cap, replace=False)
        cloud_vis = o3d.geometry.PointCloud()
        cloud_vis.points = o3d.utility.Vector3dVector(pts[idx])
        cloud_vis.colors = o3d.utility.Vector3dVector(cols[idx])
    else:
        cloud_vis = cloud_o3d

    # Sample fixed num_point for network
    if pts.shape[0] >= num_point:
        idxs = np.random.choice(pts.shape[0], num_point, replace=False)
    else:
        idxs1 = np.arange(pts.shape[0])
        idxs2 = np.random.choice(pts.shape[0], num_point - pts.shape[0], replace=True)
        idxs = np.concatenate([idxs1, idxs2], axis=0)

    pts_s = pts[idxs]
    cols_s = cols[idxs]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA不可用：GraspNet(pointnet2)算子不支持CPU。请确认 torch.cuda.is_available()==True。")
    device = torch.device("cuda:0")

    end_points = {
        "point_clouds": torch.from_numpy(pts_s[np.newaxis].astype(np.float32)).contiguous().to(device, non_blocking=True),
        "cloud_colors": torch.from_numpy(cols_s[np.newaxis].astype(np.float32)).contiguous().to(device, non_blocking=True),
    }
    return end_points, cloud_vis

def generate_grasps(end_points,
                    cloud,
                    env=None,
                    T_wc_cap=None,
                    collision_cloud=None,
                    scene_context=None,
                    target_center_w=None,
                    display_bgr=None,
                    display_camera=None,
                    display_cloud=None,
                    visual=False,
                    vertical_cam=None,
                    angle_deg=65.0,
                    approach_col=2,
                    approach_sign=1,
                    auto_pick_col=False,
                    debug_axes=False,
                    ik_precheck_topk: int = 40,
                    manual_select: bool = True,
                    manual_topk: int = 8):
    """
    主推理流程：
    0. 数据处理并生成输入
    1. 加载网络
    2. 前向推理（进行抓取预测解码）
    3. 碰撞检测
    4. NMS 去重 + 按置信度/得分排序（降序）
    5. 对抓取预测进行垂直角度筛选
    """

    # 1. 加载网络
    net = _prepare_graspnet_for_inference()

    # 2. 前向推理
    _clear_cuda_cache()
    try:
        with torch.no_grad():
            end_points = net(end_points)
            grasp_preds = pred_decode(end_points)
    finally:
        _offload_graspnet()

    gg_array = grasp_preds[0].detach().cpu().numpy()
    del grasp_preds
    gg = GraspGroup(gg_array)
    gg_before_collision = GraspGroup(gg_array.copy())
    del end_points
    _clear_cuda_cache()

    # 3. 碰撞检测
    if len(gg) > 0:
        cloud_collision = collision_cloud if collision_cloud is not None else cloud
        cloud_np = np.asarray(cloud_collision.points, dtype=np.float32)
        mfcdetector = ModelFreeCollisionDetector(cloud_np, voxel_size=0.01)
        collision_mask = mfcdetector.detect(gg, approach_dist=0.05, collision_thresh=0.01)
        gg_strict = gg[~collision_mask]
        if len(gg_strict) > 0:
            gg = gg_strict
        else:
            print("[Warning] Strict collision filtering removed all grasps; retry with relaxed collision settings.")
            collision_mask_relaxed = mfcdetector.detect(gg_before_collision, approach_dist=0.03, collision_thresh=0.02)
            gg_relaxed = gg_before_collision[~collision_mask_relaxed]
            if len(gg_relaxed) > 0:
                gg = gg_relaxed
            else:
                print("[Warning] Relaxed collision filtering still removed all grasps; fallback to pre-collision grasps.")
                gg = gg_before_collision

    # 4. NMS + 排序
    if len(gg) == 0:
        raise RuntimeError("[generate_grasps] no grasp candidates available even before collision fallback.")
    gg = gg.nms()
    gg.sort_by_score()

    # 5. 抓取角度筛选，并在保留候选中优先中心位置 + 更接近世界 +Z 的姿态
    if vertical_cam is None:
        vertical = np.array([0.0, 0.0, 1.0], dtype=float)
    else:
        vertical = np.asarray(vertical_cam, dtype=float).reshape(3,)
        vertical = vertical / (np.linalg.norm(vertical) + 1e-9)

    cos_th = np.cos(np.deg2rad(float(angle_deg)))
    filtered = []

    if auto_pick_col:
        # 自动选择与世界 +Z 正方向最接近的一列作为“approach axis”
        col_scores = []
        for col in (0, 1, 2):
            vals = []
            for g in gg:
                Rg = np.asarray(g.rotation_matrix, dtype=float).reshape(3, 3)
                a = Rg[:, col] * float(approach_sign)
                a = a / (np.linalg.norm(a) + 1e-9)
                vals.append(float(np.clip(np.dot(a, vertical), 0.0, 1.0)))
            col_scores.append(np.mean(vals) if len(vals) > 0 else -1)
        approach_col = int(np.argmax(col_scores))
        print(f"[generate_grasps] auto picked approach_col={approach_col}, scores={np.round(col_scores, 4)}")

    obstacle_dirs_w = _collect_obstacle_dirs_for_target(scene_context, target_center_w)
    ik_info_map = {}

    def _vertical_align_of_grasp(g):
        Rg = np.asarray(g.rotation_matrix, dtype=float).reshape(3, 3)
        approach = Rg[:, int(approach_col)] * float(approach_sign)
        approach = approach / (np.linalg.norm(approach) + 1e-9)
        vertical_align = float(np.clip(np.dot(approach, vertical), -1.0, 1.0))
        return vertical_align

    def _build_grasp_meta(g, center_xyz, center_gate_dist):
        vertical_align = _vertical_align_of_grasp(g)
        vertical_score = float(np.clip(vertical_align, 0.0, 1.0))
        center_dist = float(np.linalg.norm(np.asarray(g.translation, dtype=np.float32) - center_xyz.astype(np.float32)))
        center_score = float(np.clip(1.0 - center_dist / max(center_gate_dist, 1e-6), 0.0, 1.0))
        raw_score = float(g.score)
        obstacle_align = 0.0
        if len(obstacle_dirs_w) > 0 and T_wc_cap is not None:
            front_dir_w = _front_dir_world_from_single_grasp(g, T_wc_cap)
            front_xy = np.asarray(front_dir_w, dtype=np.float32).reshape(3,)
            front_xy[2] = 0.0
            n_front = float(np.linalg.norm(front_xy))
            if n_front > 1e-6:
                front_xy = front_xy / n_front
                obstacle_align = max(
                    float(np.clip(np.dot(front_xy[:2], np.asarray(obs_dir, dtype=np.float32).reshape(3,)[:2]), 0.0, 1.0))
                    for obs_dir in obstacle_dirs_w
                )
        obstacle_score = float(np.clip(1.0 - obstacle_align, 0.0, 1.0))
        ik_info = ik_info_map.get(id(g), None)
        ik_jump = float(ik_info.get("max_joint_jump", np.inf)) if ik_info is not None else np.inf
        ik_score = float(np.clip(1.0 - ik_jump / 1.8, 0.0, 1.0)) if np.isfinite(ik_jump) else 0.0
        priority = (
            0.28 * vertical_score +
            0.30 * center_score +
            0.27 * obstacle_score +
            0.10 * ik_score +
            0.05 * raw_score
        )
        return {
            "vertical_align": float(vertical_align),
            "vertical_score": float(vertical_score),
            "center_dist": center_dist,
            "center_score": center_score,
            "obstacle_align": float(obstacle_align),
            "obstacle_score": float(obstacle_score),
            "ik_jump": float(ik_jump),
            "ik_score": float(ik_score),
            "raw_score": raw_score,
            "priority": float(priority),
        }

    def _filter_by_vertical(threshold_cos):
        keep = []
        for g in gg:
            if _vertical_align_of_grasp(g) >= threshold_cos:
                keep.append(g)
        return keep

    vertical_pass = _filter_by_vertical(cos_th)
    filtered = list(vertical_pass)

    if len(filtered) == 0:
        relaxed_angle_deg = min(float(angle_deg) + 15.0, 85.0)
        relaxed_cos_th = np.cos(np.deg2rad(relaxed_angle_deg))
        filtered = _filter_by_vertical(relaxed_cos_th)
        if len(filtered) > 0:
            print(
                f"[Warning] No grasp passes strict vertical-angle filter ({float(angle_deg):.1f}deg); "
                f"use relaxed filter ({relaxed_angle_deg:.1f}deg)."
            )
        else:
            print("[Warning] No grasp passes strict/relaxed vertical-angle filter; fallback to vertically ranked grasps.")
            filtered = list(gg[:min(len(gg), 20)])

    # 可选：再按“离中心不要太远”筛一下
    pts_cloud = np.asarray(cloud.points, dtype=np.float32)
    if pts_cloud.shape[0] > 0:
        center = np.median(pts_cloud, axis=0)
        max_center_dist = 0.12
        filtered2 = [g for g in filtered if np.linalg.norm(np.asarray(g.translation) - center) < max_center_dist]
        if len(filtered2) > 0:
            filtered = filtered2
        else:
            print("[Warning] All candidate grasps are far from cloud center; keep original candidates.")
    else:
        center = np.zeros((3,), dtype=np.float32)
        max_center_dist = 0.12

    candidate_meta = {id(g): _build_grasp_meta(g, center, max_center_dist) for g in filtered}

    # 对过滤后的抓取优先按：更接近世界 +Z、更靠近点云中心、网络分数更高
    filtered.sort(
        key=lambda g: (
            -candidate_meta[id(g)]["priority"],
            -candidate_meta[id(g)]["vertical_align"],
            candidate_meta[id(g)]["center_dist"],
            -candidate_meta[id(g)]["raw_score"],
        )
    )

    if env is not None and T_wc_cap is not None and len(filtered) > 0:
        reachable = []
        checked = min(len(filtered), max(int(ik_precheck_topk), 1))
        last_reasons = []
        for g in filtered[:checked]:
            ok, info = _grasp_is_ik_reachable(env, g, T_wc_cap=T_wc_cap, pregrasp_offset=0.08)
            if ok:
                reachable.append(g)
                ik_info_map[id(g)] = info
            else:
                last_reasons.append(str(info.get("reason", "ik_failed")))
        if len(reachable) == 0 and checked < len(filtered):
            for g in filtered[checked:]:
                ok, info = _grasp_is_ik_reachable(env, g, T_wc_cap=T_wc_cap, pregrasp_offset=0.08)
                if ok:
                    reachable.append(g)
                    ik_info_map[id(g)] = info
                else:
                    last_reasons.append(str(info.get("reason", "ik_failed")))
        if len(reachable) > 0:
            print(f"[GraspIK] kept {len(reachable)}/{len(filtered)} IK-reachable grasps (checked={min(len(filtered), max(int(ik_precheck_topk), 1))} first).")
            filtered = reachable
            candidate_meta = {id(g): _build_grasp_meta(g, center, max_center_dist) for g in filtered}
        else:
            preview = ",".join(last_reasons[:3]) if len(last_reasons) > 0 else "unknown"
            print(f"[Warning] IK precheck rejected all grasp candidates; keep original ranking. sample_reasons={preview}")

    # 取前若干抓取供查看/手选
    top_grasps = filtered[:max(int(manual_topk), 1)]

    # 可视化过滤后的抓取，手动转换为 Open3D 物体
    grippers = [g.to_open3d_geometry() for g in top_grasps]
    # print(f"\nVisualizing top {len(top_grasps)} grasps after vertical filtering...")
    # o3d.visualization.draw_geometries([cloud, *grippers])
    # for gripper in grippers:
    #     o3d.visualization.draw_geometries([cloud, gripper])

    candidate_rows = []
    for idx, g in enumerate(top_grasps):
        meta = candidate_meta.get(id(g), _build_grasp_meta(g, center, max_center_dist))
        candidate_rows.append({
            "idx": int(idx),
            "grasp": g,
            "translation": np.asarray(g.translation, dtype=np.float32).reshape(3,),
            **meta,
        })

    chosen_idx = 0
    if manual_select and len(candidate_rows) > 1:
        chosen_idx = _prompt_user_to_select_grasp(
            candidate_rows,
            "GraspSelect",
            display_bgr=display_bgr,
            display_camera=display_camera,
            T_wc_cap=T_wc_cap,
            display_cloud=display_cloud if display_cloud is not None else cloud,
        )

    best_grasp = candidate_rows[int(chosen_idx)]["grasp"]
    best_meta = candidate_meta.get(id(best_grasp), None)
    if best_meta is not None:
        print(
            "[GraspRank] selected best grasp "
            f"priority={best_meta['priority']:.4f} "
            f"vertical_up={best_meta['vertical_align']:.4f} "
            f"center_dist={best_meta['center_dist']:.4f} "
            f"obs_avoid={best_meta['obstacle_score']:.4f} "
            f"ik_jump={best_meta['ik_jump']:.4f} "
            f"score={best_meta['raw_score']:.4f}"
        )
    if debug_axes:
        try:
            g = best_grasp
            Rg = np.asarray(g.rotation_matrix, dtype=float).reshape(3,3)
            tg = np.asarray(g.translation, dtype=float).reshape(3)
            # print angles of each axis to vertical
            for col in (0,1,2):
                a = Rg[:, col]
                a = a / (np.linalg.norm(a) + 1e-9)
                ang = np.degrees(np.arccos(np.clip(np.dot(a, vertical), -1.0, 1.0)))
                print(f"[dbg_axes] col={col} angle_to_vertical={ang:.1f} deg vec={np.round(a,3)}")
                arrows = _axis_arrows_at(tg, Rg, scale=0.06)
            o3d.visualization.draw_geometries([cloud, g.to_open3d_geometry(), *arrows])
        except Exception as e:
            print(f"[dbg_axes] failed: {type(e).__name__}: {e}")

    # 创建一个新的 GraspGroup 并添加最佳抓取
    new_gg = GraspGroup()            # 初始化空的 GraspGroup
    new_gg.add(best_grasp)           # 添加最佳抓取
    if visual:
        grippers = new_gg.to_open3d_geometry_list()
        o3d.visualization.draw_geometries([cloud, *grippers])
    return new_gg, candidate_rows
# ================= 仿真执行抓取动作 ====================
def execute_grasp(env, gg, T_wc_cap=None):
    """
    执行抓取动作：将 GraspNet 输出（相机系）转换到世界系，并驱动机械臂执行。

    参数:
      env: 机器人环境对象
      gg : GraspGroup（GraspNet 输出）
      T_wc_cap: 可选，拍照时刻的相机位姿（camera->world），用于末端相机避免“拍照后相机动了”的误差
    """
    robot = env.robot
    cartesian_is_world, to_cmd, _ = _build_frame_converters(env)
    print(f"[FrameDetect] robot.get_cartesian seems in: {'world' if cartesian_is_world else 'base'}")

    # 可选：TCP 偏置（用于最后的系统性左右偏差标定）。右乘表示在“抓取坐标系”下施加。
    TCP_BIAS_IN_GRASP = sm.SE3()  # 例如：sm.SE3.Ty(-0.02)
    PREGRASP_OFFSET = 0.08

    # ---- 0) 计算世界系抓取位姿 T_wo ----
    if gg is None or (hasattr(gg, "__len__") and len(gg) == 0):
        raise RuntimeError("[execute_grasp] gg 为空：没有可执行的抓取候选。")

    # 末端相机：必须用真实相机外参（不要手写/写死）
    if T_wc_cap is None:
        T_wc = get_T_wc_from_camera(env, EE_CAM_NAME)
    else:
        T_wc = T_wc_cap

    # GraspNet 输出在 CV 相机系：直接用旋转矩阵 + 平移（不要 TwoVectors）
    R_co = np.asarray(gg.rotation_matrices[0], dtype=float)
    # graspnetAPI may return flattened (9,) - reshape to (3,3)
    if R_co.shape == (9,):
        R_co = R_co.reshape(3, 3)
    if R_co.shape != (3, 3):
        raise ValueError(f"[execute_grasp] R_co shape invalid: {R_co.shape}")
    t_co = np.asarray(gg.translations[0], dtype=float).reshape(3,)
    # Make sure R is a proper rotation (optional but helps stability)
    if not np.isfinite(R_co).all():
        raise ValueError("[execute_grasp] R_co contains NaN/Inf")
    # Orthonormalize lightly if numerical drift
    U, _, Vt = np.linalg.svd(R_co)
    R_co = U @ Vt
    if np.linalg.det(R_co) < 0:
        U[:, -1] *= -1
        R_co = U @ Vt
    T_co = sm.SE3.Rt(R_co, t_co)

    T_wo_world = T_wc * T_co

    # 转到 robot 控制期望的坐标系，并施加可选 TCP 偏置
    T_wo = to_cmd(T_wo_world) * TCP_BIAS_IN_GRASP
    T_pre = T_wo * sm.SE3(-PREGRASP_OFFSET, 0.0, 0.0)

    print("gg.translations[0] =", gg.translations[0], "norm=", np.linalg.norm(gg.translations[0]))

    action = np.zeros(7)
    print("T_wo_world.t =", np.array(T_wo_world.t).round(3))
    print("T_wo_cmd.t   =", np.array(T_wo.t).round(3))
    print("T_pre_cmd.t  =", np.array(T_pre.t).round(3))

    # 1. 从当前中心观测位直接移动到预抓取，再推进到抓取位
    try:
        _move_cartesian_smooth(env, T_pre, duration=1.0, settle_steps=60)
        _move_cartesian_smooth(env, T_wo, duration=0.8, settle_steps=40)
        action[:6] = robot.get_joint()
        action = _move_gripper_smooth(env, action, target=255.0, step_delta=0.2, max_steps=1000)

        # 4.提起物体
        T3 = T_wo
        T4 = sm.SE3.Trans(0.0, 0.0, 0.3) * T3
        _move_cartesian_smooth(env, T4, duration=0.9, settle_steps=60)

        # 5.水平移动物体
        T5 = sm.SE3.Trans(1.4, 0.3, T4.t[2]) * sm.SE3(sm.SO3(T4.R))
        _move_cartesian_smooth(env, T5, duration=1.0, settle_steps=60)

        # 6.放置物体
        T6 = sm.SE3.Trans(0.0, 0.0, -0.1) * T5
        _move_cartesian_smooth(env, T6, duration=0.8, settle_steps=40)
        action[:6] = robot.get_joint()
        action = _move_gripper_smooth(env, action, target=0.0, step_delta=0.2, max_steps=1000)

        # 7.抬起夹爪
        T7 = sm.SE3.Trans(0.0, 0.0, 0.1) * T6
        _move_cartesian_smooth(env, T7, duration=0.7, settle_steps=40)
    except AssertionError:
        print("[ExecuteGrasp] Cartesian IK failed during grasp execution. Abort this grasp and return to observation pose.")
        try:
            action[:6] = robot.get_joint()
            action = _move_gripper_smooth(env, action, target=0.0, step_delta=0.2, max_steps=400)
        except Exception:
            env._last_gripper_cmd = 0.0
        goto_observation_pose(env, duration=1.0)
        return False

    # 8.回到全局观察位，而不是回到本轮目标的局部观察位
    goto_observation_pose(env, duration=1.0)
    return True
if __name__ == '__main__':

    env = UR5GraspEnv()
    env.reset()
    env._last_gripper_cmd = 0.0
    robot = env.robot
    model, data = _get_mj_model_data(env)

    # ===== object-centered multiview config =====
    N_GRASPS = 4
    OBJ_CENTER_HOVER_HEIGHT = 0.22   # 相机“正上方”观察高度（MuJoCo world 是 Z-up）
    ORBIT_ANGLE_DEG = 30.0           # 默认保守一点，优先保证侧视与中心视角的重叠
    MAX_OCCLUSION_NBV_ROUNDS = 1
    target_class = None
    grasp_count = 0
    debug_overlay_dir = os.path.join(ROOT_DIR, "dbg_instance_vis")
    multiview_debug_dir = os.path.join(ROOT_DIR, "dbg_multiview")

    while grasp_count < N_GRASPS:
        iter_tag = f"g{grasp_count:02d}"

        for i in range(500):
            env.step()

        # ------------------------------------------------------------------
        # Stage A: 在全局观察位做 YOLO26-seg，先记下目标中心坐标
        # ------------------------------------------------------------------
        goto_observation_pose(env)
        target_class = _prompt_target_class(target_class)
        force_target_click = (str(target_class).strip().lower() == "__manual_click__") if target_class is not None else False
        target_class_for_seg = None if force_target_click else target_class

        model, _ = _get_mj_model_data(env)
        fovy_cam = get_cam_fovy_rad(model, EE_CAM_NAME)

        imgs_det = render_from_camera(env, EE_CAM_NAME, depth_mode='auto', debug=True)
        rgb_det = imgs_det['img']
        depth_det = imgs_det['depth']
        T_wc_det = get_T_wc_from_camera(env, EE_CAM_NAME)
        bgr_det = cv2.cvtColor(rgb_det, cv2.COLOR_RGB2BGR)
        mask_det = segment_image(
            bgr_det,
            output_mask='mask_det.png',
            target_class=target_class_for_seg,
            interactive=False,
            allow_manual_click=True,
            force_manual_click=force_target_click,
        )
        selected_target = get_last_selected_instance()
        if target_class_for_seg is None and selected_target is not None:
            target_class = str(selected_target.get("label", "")).strip() or None
            if target_class is not None:
                print(f"[TargetSelect] selected target label='{target_class}' score={float(selected_target.get('score', 0.0)):.3f}")
        else:
            target_class = target_class_for_seg

        obj_info = estimate_object_center_from_mask(
            bgr=bgr_det,
            depth_m=depth_det,
            mask=mask_det,
            T_wc=T_wc_det,
            fovy_rad=fovy_cam,
        )
        object_center_w = obj_info['center_w']
        print(f"[ObjCenter] uv={np.round(obj_info['center_uv'], 2)} center_w={np.round(object_center_w, 4)}")

        # ------------------------------------------------------------------
        # Stage B: 先移动到“目标正上方”的中心观察位，再执行主动视角选择 + 圆轨迹采样
        # ------------------------------------------------------------------
        goto_object_centered_observation_pose(
            env,
            object_center_w=object_center_w,
            cam_name=EE_CAM_NAME,
            hover_height=OBJ_CENTER_HOVER_HEIGHT,
            duration=1.2,
            settle_steps=80,
            debug=True,
        )

        # Closed-loop center refinement
        refine_info = refine_object_centered_observation_pose(
            env,
            cam_name=EE_CAM_NAME,
            hover_height=OBJ_CENTER_HOVER_HEIGHT,
            duration=0.8,
            settle_steps=60,
            xy_tol=0.008,
            z_tol=0.008,
            debug=True,
            target_class=target_class,
        )
        if refine_info.get('moved', False):
            print(f"[ObjCenter][refine] applied correction using center_w={np.round(refine_info['object_center_w'], 4)}")

        reset_scene_instances()
        scene_state = _build_scene_state_from_center_view(
            env,
            target_class=target_class,
            fovy_cam=fovy_cam,
            iter_tag=iter_tag,
            debug_dir=debug_overlay_dir,
            allow_click_init=True,
        )
        scene_state = _run_target_multiview_cycle(
            env,
            scene_state,
            target_class=target_class,
            fovy_cam=fovy_cam,
            orbit_angle_deg=ORBIT_ANGLE_DEG,
            iter_tag=iter_tag,
            multiview_debug_dir=multiview_debug_dir,
            max_rounds=MAX_OCCLUSION_NBV_ROUNDS,
        )
        active_view_info = scene_state["active_view_info"]
        print(f"[ActiveNBV] selected={active_view_info.get('best_pair_name', 'unknown')}")
        if "candidate_records" in active_view_info:
            topk = sorted(active_view_info["candidate_records"], key=lambda x: x["score"], reverse=True)[:4]
            for rec in topk:
                print(f"  {rec['name']} score={rec['score']:.4f} detail={rec['detail']}")

        T_wc0 = scene_state["T_wc"]
        vertical_c0 = np.asarray(T_wc0.R, dtype=float).T @ np.array([0.0, 0.0, 1.0], dtype=float)
        preclear_dir_w = _estimate_preclear_direction_from_scene(scene_state["scene_context"])
        front_occ = {"has_front_occluder": False, "front_point_count": 0, "occlusion_ratio": 0.0, "nearest_dist": np.inf, "front_instances": []}
        clear_decision = {"should_clear_first": False, "reason": "no_preclear_direction", "score": 0.0}
        if preclear_dir_w is not None:
            front_occ = detect_front_occluders(
                scene_context=scene_state["scene_context"],
                target_center_w=scene_state["scene_context"]["target_center_w"],
                front_dir_w=preclear_dir_w,
                corridor_len=0.14,
                corridor_radius=0.05,
                min_points=200,
                debug=True,
            )
            clear_decision = should_clear_occluder_first(front_occ, debug=True)
        if clear_decision["should_clear_first"]:
            print("[FrontOcc] CLEAR-FIRST recommended: front occluder is likely blocking the target approach.")
            clear_result = attempt_clear_front_occluder(
                env,
                front_occ_info=front_occ,
                center_bgr=scene_state["bgr"],
                center_depth=scene_state["depth"],
                T_wc_center=T_wc0,
                fovy_rad=fovy_cam,
                vertical_cam=vertical_c0,
                target_center_w=scene_state["scene_context"]["target_center_w"],
                front_dir_w=preclear_dir_w,
                debug=True,
                cam_name=EE_CAM_NAME,
                debug_dir=debug_overlay_dir,
                iter_tag=f"{iter_tag}_clear",
                orbit_angle_deg=ORBIT_ANGLE_DEG,
            )
            print(f"[FrontOcc] clear_result={clear_result}")
            if clear_result.get("executed", False):
                goto_object_centered_observation_pose(
                    env,
                    object_center_w=np.asarray(scene_state["scene_context"]["target_center_w"], dtype=np.float32),
                    cam_name=EE_CAM_NAME,
                    hover_height=OBJ_CENTER_HOVER_HEIGHT,
                    duration=1.0,
                    settle_steps=60,
                    debug=True,
                )
                retry_state = _build_scene_state_from_center_view(
                    env,
                    target_class=target_class,
                    fovy_cam=fovy_cam,
                    iter_tag=f"{iter_tag}_retry",
                    debug_dir=debug_overlay_dir,
                    allow_click_init=False,
                )
                retry_state = _run_target_multiview_cycle(
                    env,
                    retry_state,
                    target_class=target_class,
                    fovy_cam=fovy_cam,
                    orbit_angle_deg=ORBIT_ANGLE_DEG,
                    iter_tag=f"{iter_tag}_retry",
                    multiview_debug_dir=multiview_debug_dir,
                    max_rounds=MAX_OCCLUSION_NBV_ROUNDS,
                )
                print(f"[FrontOcc] target retry multiview selected={retry_state['active_view_info'].get('best_pair_name', 'unknown')}")
                retry_preclear_dir_w = _estimate_preclear_direction_from_scene(retry_state["scene_context"])
                retry_front_occ = {"has_front_occluder": False, "front_point_count": 0, "occlusion_ratio": 0.0, "nearest_dist": np.inf, "front_instances": []}
                retry_clear_decision = {"should_clear_first": False}
                if retry_preclear_dir_w is not None:
                    retry_front_occ = detect_front_occluders(
                        scene_context=retry_state["scene_context"],
                        target_center_w=retry_state["scene_context"]["target_center_w"],
                        front_dir_w=retry_preclear_dir_w,
                        corridor_len=0.14,
                        corridor_radius=0.05,
                        min_points=200,
                        debug=True,
                    )
                    retry_clear_decision = should_clear_occluder_first(retry_front_occ, debug=True)
                if retry_clear_decision.get("should_clear_first", False):
                    print("[FrontOcc] retry still requires clear-first; restart from global observation.")
                    target_class = None
                    continue
                retry_grasp_cloud = retry_state["grasp_cloud"]
                gg_retry, gg_retry_src, _, _ = _choose_grasp_from_cloud_candidates(
                    [
                        ("retry_grasp_cloud", retry_grasp_cloud),
                        ("retry_fused_cloud", retry_state.get("fused_cloud", None)),
                        ("retry_center_cloud", retry_state.get("cloud_center", None)),
                    ],
                    env=env,
                    T_wc_cap=retry_state["T_wc"],
                    vertical_cam=np.asarray(retry_state["T_wc"].R, dtype=float).T @ np.array([0.0, 0.0, 1.0], dtype=float),
                    scene_context=retry_state["scene_context"],
                    target_center_w=retry_state["scene_context"]["target_center_w"],
                    display_bgr=retry_state["bgr"],
                    display_camera=retry_state["camera"],
                    collision_cloud=retry_state.get("collision_cloud", retry_grasp_cloud),
                    angle_deg=65.0,
                    visual=True,
                    debug_label="TargetRetryGrasp",
                    manual_select=True,
                    manual_topk=8,
                )
                print(f"[TargetGrasp] retry grasp source={gg_retry_src}")
                ok_retry = execute_grasp(env, gg_retry, retry_state["T_wc"])
                if ok_retry:
                    grasp_count += 1
                    target_class = None
                    continue
                print("[TargetGrasp] retry grasp execution aborted by IK; restart from global observation.")
                target_class = None
                continue
            print("[FrontOcc] clear-first attempt did not finish; discard previous target fusion and restart observation.")
            goto_observation_pose(env, duration=1.0)
            continue

        grasp_cloud = scene_state["grasp_cloud"]
        if grasp_cloud is None:
            raise RuntimeError("[TargetGrasp] no grasp cloud prepared.")
        print(f"[TargetGrasp] using filtered target cloud points={np.asarray(grasp_cloud.points).shape[0]}")
        gg, gg_src, _, _ = _choose_grasp_from_cloud_candidates(
            [
                ("target_grasp_cloud", grasp_cloud),
                ("target_fused_cloud", scene_state.get("fused_cloud", None)),
                ("target_center_cloud", scene_state.get("cloud_center", None)),
            ],
            env=env,
            T_wc_cap=T_wc0,
            vertical_cam=vertical_c0,
            scene_context=scene_state["scene_context"],
            target_center_w=scene_state["scene_context"]["target_center_w"],
            display_bgr=scene_state["bgr"],
            display_camera=scene_state["camera"],
            collision_cloud=scene_state.get("collision_cloud", grasp_cloud),
            angle_deg=65.0,
            visual=True,
            debug_label="TargetGrasp",
            manual_select=True,
            manual_topk=8,
        )
        print(f"[TargetGrasp] selected grasp source={gg_src}")

        # 7) Execute grasp: gg is in the center-camera frame, so use T_wc0
        ok_target = execute_grasp(env, gg, T_wc0)
        if ok_target:
            grasp_count += 1
        else:
            print("[TargetGrasp] grasp execution aborted by IK; restart from global observation.")
        target_class = None

    env.close()
