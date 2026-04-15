import os
import sys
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

from cv_process import segment_image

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
    """Move EE to a high observation pose (top-down-ish) for YOLO+SAM.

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
                                          hover_height: float = 0.22,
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
    robot = env.robot
    object_center_w = np.asarray(object_center_w, dtype=float).reshape(3,)

    _, to_cmd, to_world = _build_frame_converters(env)

    T_wc_now = get_T_wc_from_camera(env, cam_name)
    T_we_now_world = to_world(robot.get_cartesian())
    T_ec = T_we_now_world.inv() * T_wc_now

    cam_pos_w = object_center_w.copy()
    cam_pos_w[2] = float(object_center_w[2] + hover_height)
    if np.linalg.norm(cam_pos_w - object_center_w) < 1e-6:
        cam_pos_w[2] += 0.15

    T_wc_des = _look_at_T_wc(cam_pos_w, object_center_w, x_ref_w=(1.0, 0.0, 0.0))
    T_we_des_world = T_wc_des * T_ec.inv()
    T_we_cmd = to_cmd(T_we_des_world)

    if debug:
        print(f"[ObjCenter] object_center_w={np.round(object_center_w, 4)}")
        print(f"[ObjCenter] desired_cam_pos_w={np.round(cam_pos_w, 4)} hover_height={hover_height:.3f}")

    _move_cartesian_smooth(env, T_we_cmd, duration=duration, settle_steps=settle_steps)
    return T_wc_des


def refine_object_centered_observation_pose(env,
                                            cam_name: str = EE_CAM_NAME,
                                            hover_height: float = 0.22,
                                            duration: float = 0.8,
                                            settle_steps: int = 60,
                                            xy_tol: float = 0.01,
                                            z_tol: float = 0.01,
                                            debug: bool = True):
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
    mask = segment_image(bgr)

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

def _build_cam_intrinsics_from_fovy(width: int, height: int, fovy_rad: float) -> np.ndarray:
    fy = height / (2.0 * np.tan(float(fovy_rad) / 2.0))
    fx = fy * (width / float(height))
    cx = width / 2.0
    cy = height / 2.0
    return np.array([[fx, 0.0, cx],
                     [0.0, fy, cy],
                     [0.0, 0.0, 1.0]], dtype=np.float32)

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

def fuse_three_views_by_bbox(env,
                            cam_name: str,
                            q_center: np.ndarray,
                            T_wc_center: sm.SE3,
                            cloud_center_cam: o3d.geometry.PointCloud,
                            fovy_rad: float,
                            joint0_delta_rad: float = np.deg2rad(12.0),
                            orbit_plane: str = "xy",  # 'xy'(yaw around z), 'yz'(orbit around x), 'xz'(orbit around y)
                            orbit_project_axis: bool = False,  # if True, project initial radius vector onto the target plane to make the plane pass through centroid

                            base_yaw_idx: int = 0,
                            wrist_yaw_idx: int = 4,
                            enable_wrist_comp: bool = True,
                            bbox_margin: float = 0.02,
                            max_dist_to_centroid: float = 0.12,
                            voxel_size: float = 0.0015,
                            # --- alignment / verification ---
                            icp_refine: bool = True,
                            icp_voxel: float = 0.003,
                            icp_thr_list=(0.06, 0.04, 0.025, 0.015),
                            icp_max_iter: int = 40,
                            nn_gate_dist: float = 0.012,
                            verify: bool = True,
                            save_debug_dir: str = None,
                            debug: bool = True):

    """Fuse point clouds from center/left/right views into the *center camera* frame.
    - center cloud is assumed already masked (SAM2 output).
    - left/right clouds are built from full depth, then filtered by a world-space bbox
      derived from center masked cloud (no need to re-run segmentation).
    Returns:
        fused_pcd_cam0 (Open3D PointCloud, in center camera frame)
    """
    pts0_c = np.asarray(cloud_center_cam.points, dtype=np.float32)
    cols0 = np.asarray(cloud_center_cam.colors, dtype=np.float32)

    if pts0_c.size == 0:
        raise RuntimeError("[multiview] center masked cloud is empty.")

    # World bbox from center view (masked)
    pts0_w = _cam_to_world_points(T_wc_center, pts0_c)
    centroid_w = np.median(pts0_w, axis=0)

    bbox_min = pts0_w.min(axis=0) - float(bbox_margin)
    bbox_max = pts0_w.max(axis=0) + float(bbox_margin)

    if debug:
        print(f"[multiview] centroid_w={np.round(centroid_w, 4)} "
              f"bbox_min={np.round(bbox_min, 4)} bbox_max={np.round(bbox_max, 4)}")

    
    # --- Diagnostics helpers (enable by verify=True) ---
    if save_debug_dir is not None:
        os.makedirs(save_debug_dir, exist_ok=True)

    side_dbg = {}  # will store side capture debug info for 'L' and 'R'

    def _pose_dot(T_wc: sm.SE3, centroid_w_: np.ndarray):
        """Return (dot, t) where dot measures how well camera forward points to centroid."""
        R = np.asarray(T_wc.R, dtype=float)
        t = np.asarray(T_wc.t, dtype=float).reshape(3)
        fwd_w = R[:, 2]  # CV convention: +Z forward
        to_obj = np.asarray(centroid_w_, dtype=float).reshape(3) - t
        to_obj = to_obj / (np.linalg.norm(to_obj) + 1e-9)
        return float(np.dot(fwd_w, to_obj)), t

    def _mean_nn_offset(src_pts: np.ndarray, tgt_pts: np.ndarray, keep_ratio: float = 0.2, min_keep: int = 200):
        """Estimate average offset (tgt - src) over closest correspondences (heuristic)."""
        src = np.asarray(src_pts, dtype=np.float32).reshape(-1, 3)
        tgt = np.asarray(tgt_pts, dtype=np.float32).reshape(-1, 3)
        if src.size == 0 or tgt.size == 0:
            return None
        tree = cKDTree(tgt)
        d, idx = tree.query(src, k=1, workers=-1)
        d = np.asarray(d, dtype=np.float32)
        idx = np.asarray(idx, dtype=np.int64)
        k = max(int(len(src) * float(keep_ratio)), int(min_keep))
        k = min(k, len(src))
        sel = np.argsort(d)[:k]
        offs = tgt[idx[sel]] - src[sel]
        return {
            "k": int(k),
            "median": float(np.median(d[sel])),
            "p95": float(np.percentile(d[sel], 95)),
            "mean_off": offs.mean(axis=0).astype(np.float32),
        }

# Capture left/right by orbiting the CAMERA around the object centroid (equal radius)

    robot = env.robot
    model, data = _get_mj_model_data(env)
    T_wb = robot.base

    # --- detect whether robot.get_cartesian()/move_cartesian are in world or base frame ---
    try:
        T_now = robot.get_cartesian()
        best_a = find_best_mujoco_frame_match(model, data, T_now, topk=1)[0]
        best_b = find_best_mujoco_frame_match(model, data, T_wb * T_now, topk=1)[0]
        cartesian_is_world = (best_a[2] <= best_b[2])
    except Exception:
        cartesian_is_world = True

    def _to_cmd(T_world: sm.SE3) -> sm.SE3:
        return T_world if cartesian_is_world else (T_wb.inv() * T_world)

    def _to_world(T_cart: sm.SE3) -> sm.SE3:
        return T_cart if cartesian_is_world else (T_wb * T_cart)

    # Camera orbit radius from center view
    cam0_pos = np.array(T_wc_center.t, dtype=float).reshape(3,)
    r_vec0 = cam0_pos - centroid_w
    radius = float(np.linalg.norm(r_vec0))
    if radius < 1e-6:
        raise RuntimeError("[multiview] invalid orbit radius (center camera coincides with centroid).")

    up_w = np.array([0.0, 0.0, 1.0], dtype=float)

    def _look_at_R_w_cv_lockroll(cam_pos_w, target_w, x_ref_w, x_prev_w=None):
    # z: forward
        z = (target_w - cam_pos_w).astype(float)
        z /= (np.linalg.norm(z) + 1e-9)

        # x: project reference x onto plane orthogonal to z  (locks roll)
        x = x_ref_w.astype(float) - z * float(np.dot(x_ref_w, z))
        nx = float(np.linalg.norm(x))
        if nx < 1e-6:
            # fallback: use world up to build x (avoid degenerate)
            u = up_w
            if abs(float(np.dot(z, u))) > 0.98:
                u = np.array([0.0, 1.0, 0.0], dtype=float)
            x = np.cross(z, u)
            x /= (np.linalg.norm(x) + 1e-9)
        else:
            x /= nx

        # continuity: avoid 180° flips
        if x_prev_w is not None and float(np.dot(x, x_prev_w)) < 0.0:
            x = -x

        y = np.cross(z, x)

        R = np.stack([x, y, z], axis=1)
        # Orthonormalize
        U, _, Vt = np.linalg.svd(R)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = U @ Vt
        return R, x
    # --- orbit in a specified plane around the object (centroid_w) ---
    # orbit_plane:
    #   - 'xy': horizontal orbit, rotate around world +Z (yaw)
    #   - 'yz': vertical orbit in YZ plane, rotate around world +X
    #   - 'xz': vertical orbit in XZ plane, rotate around world +Y
    plane = str(orbit_plane).lower().strip()
    if plane not in ("xy", "yz", "xz"):
        raise ValueError(f"[multiview] orbit_plane must be one of {{'xy','yz','xz'}}, got: {orbit_plane}")

    # optionally project initial radius vector onto the target plane so that the orbit plane passes through centroid
    r_vec_base = r_vec0.copy()
    if orbit_project_axis:
        if plane == "xy":
            r_vec_base[2] = 0.0
        elif plane == "yz":
            r_vec_base[0] = 0.0
        elif plane == "xz":
            r_vec_base[1] = 0.0
        n = float(np.linalg.norm(r_vec_base))
        if n < 1e-8:
            # degenerate after projection; fall back to original
            r_vec_base = r_vec0.copy()
        else:
            # keep the original radius (scale) while changing direction
            r_vec_base = r_vec_base / n * float(np.linalg.norm(r_vec0))

    
    # 在 fuse_three_views_by_bbox() 里先定义一次
    x_ref_w = T_wc_center.R[:, 0].copy()
    

    def _orbit_T_wc(yaw_rad: float, x_prev_w: np.ndarray):
        ang = float(yaw_rad)
        if plane == "xy":
            R = sm.SO3.Rz(ang).R
        elif plane == "yz":
            R = sm.SO3.Rx(ang).R
        else:  # 'xz'
            R = sm.SO3.Ry(ang).R

        r_vec = R @ r_vec_base
        cam_pos = centroid_w + r_vec

        R_w_cv, x_prev_w = _look_at_R_w_cv_lockroll(cam_pos, centroid_w, x_ref_w, x_prev_w)
        return sm.SE3.Rt(R_w_cv, cam_pos), x_prev_w


    # EE->Camera transform (constant if camera rigidly mounted)
    T_we_center_world = _to_world(robot.get_cartesian())
    T_ec = T_we_center_world.inv() * T_wc_center

    def _move_cartesian(T_target_cmd: sm.SE3, duration: float = 0.8, settle_steps: int = 80):
        """Smoothly move robot in Cartesian space to a target pose (in robot.move_cartesian frame)."""
        action = np.zeros(7)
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


    def _return_to_center_pose(duration: float = 0.8, settle_steps: int = 120):
        """Return to the *actual* center camera pose, not merely to q_center."""
        T_we_center_world_local = T_wc_center * T_ec.inv()
        T_we_center_cmd_local = _to_cmd(T_we_center_world_local)
        try:
            _move_cartesian(T_we_center_cmd_local, duration=duration, settle_steps=settle_steps)
        except Exception as e:
            if debug:
                print(f"[multiview] Cartesian back-to-center failed, fallback to q_center: {type(e).__name__}: {e}")
            move_joint_smooth(env, q_center, duration=max(duration, 0.8), settle_steps=max(settle_steps, 120))

    # Capture left/right by orbiting camera with small segments (keeps IK stable)
    def _capture_side(sign: float):
        # ensure starting from center
        try:
            _return_to_center_pose(duration=0.6, settle_steps=60)
        except Exception as e:
            if debug:
                print(f"[multiview] move to center failed before orbit: {type(e).__name__}: {e}")

        yaw_tgt  = float(sign) * float(joint0_delta_rad)
        yaw_step = np.deg2rad(5.0)
        nseg = max(2, int(np.ceil(abs(yaw_tgt) / yaw_step)) + 1)
        yaws = np.linspace(0.0, yaw_tgt, nseg)

        x_prev = x_ref_w.copy()  # roll-lock state (per side)

        # --- Orbit motion ---
        for yaw in yaws[1:]:
            try:
                # plan camera pose on orbit + lock roll
                T_wc_des, x_prev = _orbit_T_wc(yaw, x_prev)

                # convert to EE pose
                T_we_des_world = T_wc_des * T_ec.inv()
                T_we_cmd = _to_cmd(T_we_des_world)

                _move_cartesian(T_we_cmd, duration=0.55, settle_steps=40)

            except Exception as e:
                if debug:
                    print(f"[multiview] orbit move failed at yaw={float(yaw):.3f}rad: {type(e).__name__}: {e}")

                # Fallback: keep original joint yaw strategy for this side (always reachable)
                try:
                    q = np.array(q_center, dtype=float).copy()
                    q[int(base_yaw_idx)] += float(sign) * float(joint0_delta_rad)
                    if enable_wrist_comp and wrist_yaw_idx is not None:
                        wi = int(wrist_yaw_idx)
                        if 0 <= wi < len(q) and wi != int(base_yaw_idx):
                            q[wi] -= float(sign) * float(joint0_delta_rad)
                    move_joint_smooth(env, q, duration=1.0, settle_steps=120)
                except Exception as e2:
                    if debug:
                        print(f"[multiview] fallback joint move failed: {type(e2).__name__}: {e2}")
                break  # proceed to capture at current pose

        # --- Capture once at the final pose (NO per-segment image saving) ---
        try:
            imgs = render_from_camera(env, cam_name, depth_mode='auto', debug=False)
            rgb = imgs['img']
            depth = imgs['depth']
            T_wc = get_T_wc_from_camera(env, cam_name)

            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            pts_c, cols = cloud_from_rgbd_no_mask(bgr, depth, fovy_rad=fovy_rad, max_depth=2.0)
        except Exception as e:
            if debug:
                print(f"[multiview] capture failed on side({sign:+.0f}): {type(e).__name__}: {e}")
            # try to go back to center, then return empty arrays (never raise)
            try:
                _return_to_center_pose(duration=0.8, settle_steps=120)
            except Exception:
                pass
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

        # Filter in world bbox
        pts_w = _cam_to_world_points(T_wc, pts_c)
        in_bbox = np.all((pts_w >= bbox_min[None, :]) & (pts_w <= bbox_max[None, :]), axis=1)
        if max_dist_to_centroid is not None and max_dist_to_centroid > 0:
            in_bbox &= (np.linalg.norm(pts_w - centroid_w[None, :], axis=1) <= float(max_dist_to_centroid))

        pts_w_f = pts_w[in_bbox]
        cols_f = cols[in_bbox]

        # Save side debug (world frame) for diagnostics
        key = "L" if sign > 0 else "R"
        side_dbg[key] = {
            "T_wc": T_wc,
            "pts_w_f": pts_w_f.astype(np.float32),
            "cols_f": cols_f.astype(np.float32),
            "sign": float(sign),
        }
        if save_debug_dir is not None:
            try:
                p_w = o3d.geometry.PointCloud()
                p_w.points = o3d.utility.Vector3dVector(pts_w_f.astype(np.float64))
                p_w.colors = o3d.utility.Vector3dVector(cols_f.astype(np.float64))
                o3d.io.write_point_cloud(os.path.join(save_debug_dir, f"pc_side{key}_world_filt.ply"), p_w)
            except Exception as e:
                if debug:
                    print(f"[verify] write side world PLY failed ({key}): {type(e).__name__}: {e}")

        if debug:
            print(f"[multiview] side({sign:+.0f}) raw={len(pts_c)} filtered={len(pts_w_f)} orbit_radius={radius:.3f}m orbit_plane={plane}")

        # back to center (keep reference frame stable)
        try:
            _return_to_center_pose(duration=0.8, settle_steps=120)
        except Exception as e:
            if debug:
                print(f"[multiview] back-to-center failed after capture: {type(e).__name__}: {e}")

        if len(pts_w_f) == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

        # Back to center camera frame (for ICP)
        pts_c0 = _world_to_cam_points(T_wc_center, pts_w_f)
        return pts_c0.astype(np.float32), cols_f.astype(np.float32)

    try:
        ptsL_c0, colsL = _capture_side(+1.0)
    except Exception as e:
        if debug:
            print(f"[multiview] left capture failed (unexpected): {type(e).__name__}: {e}")
        ptsL_c0 = np.zeros((0, 3), dtype=np.float32)
        colsL = np.zeros((0, 3), dtype=np.float32)

    try:
        ptsR_c0, colsR = _capture_side(-1.0)
    except Exception as e:
        if debug:
            print(f"[multiview] right capture failed (unexpected): {type(e).__name__}: {e}")
        ptsR_c0 = np.zeros((0, 3), dtype=np.float32)
        colsR = np.zeros((0, 3), dtype=np.float32)

    # --- Verify + optional ICP alignment (in center camera frame) ---

    # Extra diagnostics to distinguish: (a) transform math bug, (b) center pose bug, (c) low overlap.
    if verify:
        try:
            # 1) Pose sanity: does each camera look at the centroid?
            dot0, t0 = _pose_dot(T_wc_center, centroid_w)
            print(f"[verify][pose] C dot={dot0:.4f} t_w={np.round(t0,4)}")
            for k in ("L", "R"):
                if k in side_dbg:
                    d, tt = _pose_dot(side_dbg[k]["T_wc"], centroid_w)
                    print(f"[verify][pose] {k} dot={d:.4f} t_w={np.round(tt,4)}")
                else:
                    print(f"[verify][pose] {k} missing (capture failed?)")

            # 2) Round-trip math check: cam0 -> world -> cam0 should be identity (up to fp error)
            pts0_w_dbg = _cam_to_world_points(T_wc_center, pts0_c)
            pts0_back = _world_to_cam_points(T_wc_center, pts0_w_dbg)
            rt = np.linalg.norm(pts0_back - pts0_c, axis=1)
            print(f"[verify][xform] cam0->world->cam0 mean={float(rt.mean()):.6f} max={float(rt.max()):.6f} (m)")

            # 3) Save center world PLY for visual inspection (world frame)
            if save_debug_dir is not None:
                p = o3d.geometry.PointCloud()
                p.points = o3d.utility.Vector3dVector(pts0_w_dbg.astype(np.float64))
                p.colors = o3d.utility.Vector3dVector(cols0.astype(np.float64))
                o3d.io.write_point_cloud(os.path.join(save_debug_dir, "pc_center_world.ply"), p)
        except Exception as e:
            if debug:
                print(f"[verify] diagnostics failed: {type(e).__name__}: {e}")
    ptsL_use, colsL_use = ptsL_c0, colsL
    ptsR_use, colsR_use = ptsR_c0, colsR


    if verify:
        try:
            offL = _mean_nn_offset(ptsL_use, pts0_c, keep_ratio=0.2, min_keep=200) if len(ptsL_use) > 0 else None
            offR = _mean_nn_offset(ptsR_use, pts0_c, keep_ratio=0.2, min_keep=200) if len(ptsR_use) > 0 else None
            if offL is not None:
                print(f"[verify][overlap] L k={offL['k']} med={offL['median']:.4f} p95={offL['p95']:.4f} mean_off={np.round(offL['mean_off'],4)} (cam0)")
            if offR is not None:
                print(f"[verify][overlap] R k={offR['k']} med={offR['median']:.4f} p95={offR['p95']:.4f} mean_off={np.round(offR['mean_off'],4)} (cam0)")
        except Exception as e:
            if debug:
                print(f"[verify] overlap offset failed: {type(e).__name__}: {e}")
    if verify:
        if len(pts0_c) > 0:
            stL = _nn_stats(ptsL_use, pts0_c) if len(ptsL_use) > 0 else None
            stR = _nn_stats(ptsR_use, pts0_c) if len(ptsR_use) > 0 else None
            if stL is not None:
                print(f"[verify] pre-ICP L->C NN dist (m): median={stL['median']:.4f} p95={stL['p95']:.4f} max={stL['max']:.4f} inlier@1cm={stL['inlier@1cm']:.3f}")
            if stR is not None:
                print(f"[verify] pre-ICP R->C NN dist (m): median={stR['median']:.4f} p95={stR['p95']:.4f} max={stR['max']:.4f} inlier@1cm={stR['inlier@1cm']:.3f}")

    # Save debug PLYs before alignment
    if save_debug_dir:
        os.makedirs(save_debug_dir, exist_ok=True)
        try:
            o3d.io.write_point_cloud(os.path.join(save_debug_dir, "pc_center_cam0.ply"), cloud_center_cam)
            if len(ptsL_use) > 0:
                p = o3d.geometry.PointCloud()
                p.points = o3d.utility.Vector3dVector(ptsL_use)
                p.colors = o3d.utility.Vector3dVector(colsL_use)
                o3d.io.write_point_cloud(os.path.join(save_debug_dir, "pc_sideL_cam0_pre.ply"), p)
            if len(ptsR_use) > 0:
                p = o3d.geometry.PointCloud()
                p.points = o3d.utility.Vector3dVector(ptsR_use)
                p.colors = o3d.utility.Vector3dVector(colsR_use)
                o3d.io.write_point_cloud(os.path.join(save_debug_dir, "pc_sideR_cam0_pre.ply"), p)
        except Exception as e:
            if debug:
                print(f"[verify] write pre PLY failed: {type(e).__name__}: {e}")

    # ICP: align side clouds to the center masked cloud
    if icp_refine and len(pts0_c) > 30:
        if len(ptsL_use) > 30:
            T_L, fitL, rmseL = _icp_multiscale(ptsL_use, pts0_c, voxel=icp_voxel, thr_list=icp_thr_list, max_iter=icp_max_iter)
            print(f"[multiview][ICP] L: fitness={fitL:.3f} rmse={rmseL:.5f} thr_list={list(icp_thr_list)}")
            # Only trust ICP if it found correspondences
            if fitL > 0.01:
                ptsL_use = _apply_T(ptsL_use, T_L)
        if len(ptsR_use) > 30:
            T_R, fitR, rmseR = _icp_multiscale(ptsR_use, pts0_c, voxel=icp_voxel, thr_list=icp_thr_list, max_iter=icp_max_iter)
            print(f"[multiview][ICP] R: fitness={fitR:.3f} rmse={rmseR:.5f} thr_list={list(icp_thr_list)}")
            if fitR > 0.01:
                ptsR_use = _apply_T(ptsR_use, T_R)

    # NN gating AFTER ICP: drop background / mismatched surface points (reduces ghosting a lot)
    if nn_gate_dist is not None and nn_gate_dist > 0 and len(pts0_c) > 30:
        if len(ptsL_use) > 0:
            ptsL_g, keepL = _nn_gate(ptsL_use, pts0_c, thr=float(nn_gate_dist))
            colsL_use = colsL_use[keepL] if colsL_use is not None and len(colsL_use) == len(keepL) else colsL_use
            ptsL_use = ptsL_g
        if len(ptsR_use) > 0:
            ptsR_g, keepR = _nn_gate(ptsR_use, pts0_c, thr=float(nn_gate_dist))
            colsR_use = colsR_use[keepR] if colsR_use is not None and len(colsR_use) == len(keepR) else colsR_use
            ptsR_use = ptsR_g

    if verify:
        if len(ptsL_use) > 0:
            stL2 = _nn_stats(ptsL_use, pts0_c)
            print(f"[verify] post-ICP+gate L->C NN dist (m): median={stL2['median']:.4f} p95={stL2['p95']:.4f} max={stL2['max']:.4f} inlier@1cm={stL2['inlier@1cm']:.3f}")
        if len(ptsR_use) > 0:
            stR2 = _nn_stats(ptsR_use, pts0_c)
            print(f"[verify] post-ICP+gate R->C NN dist (m): median={stR2['median']:.4f} p95={stR2['p95']:.4f} max={stR2['max']:.4f} inlier@1cm={stR2['inlier@1cm']:.3f}")

    # Save debug PLYs after alignment/gating
    if save_debug_dir:
        try:
            if len(ptsL_use) > 0:
                p = o3d.geometry.PointCloud()
                p.points = o3d.utility.Vector3dVector(ptsL_use)
                p.colors = o3d.utility.Vector3dVector(colsL_use)
                o3d.io.write_point_cloud(os.path.join(save_debug_dir, "pc_sideL_cam0_post.ply"), p)
            if len(ptsR_use) > 0:
                p = o3d.geometry.PointCloud()
                p.points = o3d.utility.Vector3dVector(ptsR_use)
                p.colors = o3d.utility.Vector3dVector(colsR_use)
                o3d.io.write_point_cloud(os.path.join(save_debug_dir, "pc_sideR_cam0_post.ply"), p)
        except Exception as e:
            if debug:
                print(f"[verify] write post PLY failed: {type(e).__name__}: {e}")

    # Return to center pose
    move_joint_smooth(env, q_center, duration=1.0, settle_steps=120)

    # Merge (center + left + right) in center camera frame
    pts_all = [pts0_c]
    cols_all = [cols0]
    if len(ptsL_use) > 0:
        pts_all.append(ptsL_use)
        cols_all.append(colsL_use)
    if len(ptsR_use) > 0:
        pts_all.append(ptsR_use)
        cols_all.append(colsR_use)

    pts = np.concatenate(pts_all, axis=0).astype(np.float32)
    cols = np.concatenate(cols_all, axis=0).astype(np.float32)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols)

    # Downsample + outlier removal for stability
    if voxel_size is not None and voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size=float(voxel_size))

    if len(pcd.points) >= 2000:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=10, std_ratio=2.5)

    if debug:
        print(f"[multiview] fused points: {len(pcd.points)} (after voxel/outlier)")

    return pcd

def make_end_points_from_o3d_cloud(cloud_o3d: o3d.geometry.PointCloud, num_point: int = 3000):
    """Build GraspNet inputs from an Open3D cloud (in *camera frame*)."""
    pts = np.asarray(cloud_o3d.points, dtype=np.float32)
    cols = np.asarray(cloud_o3d.colors, dtype=np.float32)
    if pts.shape[0] == 0:
        raise RuntimeError("[make_end_points] empty cloud.")

    # Cap for collision check speed (still keep geometry by random downsample)
    if pts.shape[0] > 30000:
        idx = np.random.choice(pts.shape[0], 30000, replace=False)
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

def generate_grasps(end_points, cloud, visual=False, vertical_cam=None, angle_deg=30.0, approach_col=2, approach_sign=1, auto_pick_col=False, debug_axes=False):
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
    net = GraspNet(input_feature_dim=0, 
                   num_view=300, 
                   num_angle=12, 
                   num_depth=4,
                   cylinder_radius=0.05, 
                   hmin=-0.02, 
                   hmax_list=[0.01, 0.02, 0.03, 0.04], 
                   is_training=False)
    net.to(torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'))
    checkpoint = torch.load('./logs/log_rs/checkpoint-rs.tar') # checkpoint_path
    net.load_state_dict(checkpoint['model_state_dict'])
    net.eval()

    # 2. 前向推理
    with torch.no_grad():
        end_points = net(end_points)
        grasp_preds = pred_decode(end_points)
    gg = GraspGroup(grasp_preds[0].detach().cpu().numpy()) 

    # 3. 碰撞检测
    COLLISION_THRESH = 0.01
    if COLLISION_THRESH > 0:
        voxel_size = 0.01
        collision_thresh = 0.01
        mfcdetector = ModelFreeCollisionDetector(np.asarray(cloud.points), voxel_size=voxel_size)
        collision_mask = mfcdetector.detect(gg, approach_dist=0.05, collision_thresh=collision_thresh)
        gg = gg[~collision_mask]

    # 4. NMS 去重 + 按置信度/得分排序（降序）
    gg.nms().sort_by_score()

        # 5. 返回抓取得分最高的抓取（对抓取预测的接近方向进行垂直角度限制）
    # NOTE:
    #   - gg / cloud 都在“相机坐标系”里；因此 vertical 也必须是相机系向量。
    #   - vertical_cam 若未提供，则默认用相机系 +Z（兜底）。
    #   - grasp.rotation_matrix 的各列在不同实现里可能有差异，这里自动选择“最像接近方向”的那一列（阈值内数量最多）。

    all_grasps = list(gg)
    def _axis_arrows_at(p, R, scale=0.06):
        """Return 3 Open3D arrows for grasp frame axes (col0/col1/col2)."""
        arrows = []
        for col, name in zip([0,1,2], ['x','y','z']):
            a = np.asarray(R[:, col], dtype=float).reshape(3)
            a = a / (np.linalg.norm(a) + 1e-9)
            # build arrow along +Z, then rotate to a
            arrow = o3d.geometry.TriangleMesh.create_arrow(cylinder_radius=0.002, cone_radius=0.004,
                                                         cylinder_height=scale*0.75, cone_height=scale*0.25)
            # default arrow points +Z in Open3D; rotate so +Z -> a
            z = np.array([0.0, 0.0, 1.0], dtype=float)
            v = np.cross(z, a)
            c = float(np.dot(z, a))
            if np.linalg.norm(v) < 1e-9 and c > 0:
                R_align = np.eye(3)
            elif np.linalg.norm(v) < 1e-9 and c < 0:
                # 180 deg
                R_align = np.array([[1,0,0],[0,-1,0],[0,0,-1]], dtype=float)
            else:
                vx = np.array([[0, -v[2], v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]], dtype=float)
                s = np.linalg.norm(v)
                R_align = np.eye(3) + vx + vx @ vx * ((1 - c) / (s**2 + 1e-9))
            arrow.rotate(R_align, center=(0,0,0))
            arrow.translate(np.asarray(p, dtype=float).reshape(3))
            arrows.append(arrow)
        return arrows

    if vertical_cam is None:
        vertical = np.array([0.0, 0.0, 1.0], dtype=float)
    else:
        vertical = np.asarray(vertical_cam, dtype=float).reshape(3)
        n = np.linalg.norm(vertical)
        vertical = vertical / n if n > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=float)

    angle_threshold = np.deg2rad(float(angle_deg))

    # ---- Vertical filtering: choose which axis is "approach" ----
    # grasp.rotation_matrix columns (0/1/2) meaning can differ across implementations.
    # If you see "vertical filtered" but gripper still looks horizontal,
    # set auto_pick_col=False and try approach_col=0/1/2 (and/or approach_sign=-1).

    if auto_pick_col:
        best_col = 0
        best_filtered = []
        best_count = -1
        for col in (0, 1, 2):
            filtered_tmp = []
            for grasp in all_grasps:
                approach_dir = grasp.rotation_matrix[:, col]
                cos_angle = float(np.dot(approach_dir, vertical))
                cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
                angle = float(np.arccos(cos_angle))
                if angle < angle_threshold:
                    filtered_tmp.append(grasp)
            if len(filtered_tmp) > best_count:
                best_count = len(filtered_tmp)
                best_col = col
                best_filtered = filtered_tmp
        filtered = best_filtered
    else:
        best_col = int(approach_col)
        sgn = float(approach_sign)
        filtered = []
        for grasp in all_grasps:
            approach_dir = sgn * grasp.rotation_matrix[:, best_col]
            cos_angle = float(np.dot(approach_dir, vertical))
            cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
            angle = float(np.arccos(cos_angle))
            if angle < angle_threshold:
                filtered.append(grasp)

    if len(filtered) == 0:
        print('[Warning] No grasp predictions within ±{:.0f}° of vertical (cam frame). Using all predictions. (vertical={}, picked_col={})'
              .format(angle_deg, np.round(vertical, 3), best_col))
        filtered = all_grasps
    else:
        print('Filtered {} grasps within ±{:.0f}° of vertical out of {} total predictions. (vertical={}, picked_col={})'
              .format(len(filtered), angle_deg, len(all_grasps), np.round(vertical, 3), best_col))

    # 额外过滤：剔除远离点云主体的 grasp（常见原因：深度离群点 / mask 边缘飞点）

    pc = np.asarray(cloud.points, dtype=np.float32)
    if pc.size > 0 and len(filtered) > 0:
        center = np.median(pc, axis=0)
        max_center_dist = 0.20  # 20cm，可按你的场景缩小到 0.15
        filtered2 = [g for g in filtered if np.linalg.norm(np.asarray(g.translation) - center) < max_center_dist]
        if len(filtered2) > 0:
            filtered = filtered2
        else:
            print("[Warning] All candidate grasps are far from cloud center; keep original candidates.")
# 对过滤后的抓取根据 score 排序（降序）
    filtered.sort(key=lambda g: g.score, reverse=True)

    # 取前20个抓取（如果少于20个，则全部使用）
    top_grasps = filtered[:20]
    # top_grasps = filtered[:1]

    # 可视化过滤后的抓取，手动转换为 Open3D 物体
    grippers = [g.to_open3d_geometry() for g in top_grasps]
    # print(f"\nVisualizing top {len(top_grasps)} grasps after vertical filtering...")
    # o3d.visualization.draw_geometries([cloud, *grippers])
    # for gripper in grippers:
    #     o3d.visualization.draw_geometries([cloud, gripper])
    
    # 选择得分最高的抓取（filtered 列表已按得分降序排序）
    best_grasp = top_grasps[0]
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

    best_translation = best_grasp.translation
    best_rotation = best_grasp.rotation_matrix
    best_width = best_grasp.width

    # 创建一个新的 GraspGroup 并添加最佳抓取
    new_gg = GraspGroup()            # 初始化空的 GraspGroup
    new_gg.add(best_grasp)           # 添加最佳抓取
    if visual:
        grippers = new_gg.to_open3d_geometry_list()
        o3d.visualization.draw_geometries([cloud, *grippers])
    return new_gg
    # return best_translation, best_rotation, best_width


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
    T_wb = robot.base
    # 自动判断 robot.get_cartesian()/move_cartesian 使用的坐标系：
    # - 有的实现直接用“世界系(world)”
    # - 有的实现用“机器人基座系(base)”
    # 这里用一个简单的匹配：看 (T_now) 还是 (T_wb*T_now) 更像“世界系位姿”。
    model, data = _get_mj_model_data(env)
    try:
        T_now = robot.get_cartesian()
        best_a = find_best_mujoco_frame_match(model, data, T_now, topk=1)[0]
        best_b = find_best_mujoco_frame_match(model, data, T_wb * T_now, topk=1)[0]
        cartesian_is_world = (best_a[2] <= best_b[2])
        frame_note = "world" if cartesian_is_world else "base"
        print(f"[FrameDetect] robot.get_cartesian seems in: {frame_note} (err_world={best_a[2]:.4f}m, err_base2world={best_b[2]:.4f}m)")
    except Exception as e:
        cartesian_is_world = True
        print(f"[FrameDetect] fallback assume world (reason: {e})")

    def to_robot_frame(T_world: sm.SE3) -> sm.SE3:
        """Convert a world pose into the coordinate frame expected by robot.move_cartesian()."""
        return T_world if cartesian_is_world else (T_wb.inv() * T_world)

    # 可选：TCP 偏置（用于最后的系统性左右偏差标定）。右乘表示在“抓取坐标系”下施加。
    TCP_BIAS_IN_GRASP = sm.SE3()  # 例如：sm.SE3.Ty(-0.02)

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
    T_wo = to_robot_frame(T_wo_world) * TCP_BIAS_IN_GRASP

    print("gg.translations[0] =", gg.translations[0], "norm=", np.linalg.norm(gg.translations[0]))

    action = np.zeros(7)

    print("T_wb.t =", np.array(T_wb.t).round(3))
    print("T_wo_world.t =", np.array(T_wo_world.t).round(3))
    print("T_wo_cmd.t   =", np.array(T_wo.t).round(3))
    # print("T_bo.t =", np.array(T_bo.t).round(3))



    # 1.机器人运动到预抓取位姿
    # 目标：将机器人从当前位置移动到预抓取姿态（q1）
    time1 = 1
    q0 = robot.get_joint()
    q1 = np.array([0.0, 0.0, np.pi / 2, 0.0, -np.pi / 2, 0.0])
    parameter0 = JointParameter(q0, q1)
    velocity_parameter0 = QuinticVelocityParameter(time1)
    trajectory_parameter0 = TrajectoryParameter(parameter0, velocity_parameter0)
    planner1 = TrajectoryPlanner(trajectory_parameter0)
    # 执行planner_array = [planner1]
    time_array = [0.0, time1]
    planner_array = [planner1]
    total_time = np.sum(time_array)
    time_step_num = round(total_time / 0.002) + 1
    times = np.linspace(0.0, total_time, time_step_num)
    time_cumsum = np.cumsum(time_array)
    for timei in times:
        for j in range(len(time_cumsum)):
            if timei == 0.0:
                break
            if timei <= time_cumsum[j]:
                planner_interpolate = planner_array[j - 1].interpolate(timei - time_cumsum[j - 1])
                if isinstance(planner_interpolate, np.ndarray):
                    joint = planner_interpolate
                    robot.move_joint(joint)
                else:
                    robot.move_cartesian(planner_interpolate)
                    joint = robot.get_joint()
                action[:6] = joint
                env.step(action)
                break

    # 2.接近抓取位姿
    # 目标：从预抓取位姿直线移动到抓取点附近（T2）
    # 关键点：T2 是 T_wo 沿负 x 方向偏移 0.1m，确保安全接近物体。
    time2 = 1
    robot.set_joint(q1)
    T1 = robot.get_cartesian()
    T2 = T_wo * sm.SE3(-0.1, 0.0, 0.0)
    position_parameter1 = LinePositionParameter(T1.t, T2.t) #  位置规划（直线路径）
    attitude_parameter1 = OneAttitudeParameter(sm.SO3(T1.R), sm.SO3(T2.R)) # 姿态规划（插值旋转）
    cartesian_parameter1 = CartesianParameter(position_parameter1, attitude_parameter1) # 组合笛卡尔参数
    velocity_parameter1 = QuinticVelocityParameter(time2) # 速度曲线（五次多项式插值）
    trajectory_parameter1 = TrajectoryParameter(cartesian_parameter1, velocity_parameter1) # 将笛卡尔空间路径和速度曲线结合，生成完整的轨迹参数
    planner2 = TrajectoryPlanner(trajectory_parameter1) # 轨迹规划器，将笛卡尔空间路径和速度曲线结合，生成完整的轨迹参数
    # 执行planner_array = [planner2]
    time_array = [0.0, time2]
    planner_array = [planner2]
    total_time = np.sum(time_array)
    time_step_num = round(total_time / 0.002) + 1
    times = np.linspace(0.0, total_time, time_step_num)
    time_cumsum = np.cumsum(time_array)
    for timei in times:
        for j in range(len(time_cumsum)):
            if timei == 0.0:
                break
            if timei <= time_cumsum[j]:
                planner_interpolate = planner_array[j - 1].interpolate(timei - time_cumsum[j - 1])
                if isinstance(planner_interpolate, np.ndarray):
                    joint = planner_interpolate
                    robot.move_joint(joint)
                else:
                    robot.move_cartesian(planner_interpolate)
                    joint = robot.get_joint()
                action[:6] = joint
                env.step(action)
                break

    # 3.执行抓取
    # 目标：从 T2 移动到 T3（精确抓取位姿）。通过逐步增加 action[-1]（夹爪控制信号）闭合夹爪，抓取物体。
    time3 = 1
    T3 = T_wo
    position_parameter2 = LinePositionParameter(T2.t, T3.t)
    attitude_parameter2 = OneAttitudeParameter(sm.SO3(T2.R), sm.SO3(T3.R))
    cartesian_parameter2 = CartesianParameter(position_parameter2, attitude_parameter2)
    velocity_parameter2 = QuinticVelocityParameter(time3)
    trajectory_parameter2 = TrajectoryParameter(cartesian_parameter2, velocity_parameter2)
    planner3 = TrajectoryPlanner(trajectory_parameter2)
    # 执行planner_array = [planner3]
    time_array = [0.0, time3]
    planner_array = [planner3]
    total_time = np.sum(time_array)
    time_step_num = round(total_time / 0.002) + 1
    times = np.linspace(0.0, total_time, time_step_num) 
    time_cumsum = np.cumsum(time_array)
    for timei in times:
        for j in range(len(time_cumsum)): 
            if timei == 0.0:
                break
            if timei <= time_cumsum[j]:
                planner_interpolate = planner_array[j - 1].interpolate(timei - time_cumsum[j - 1])
                if isinstance(planner_interpolate, np.ndarray):
                    joint = planner_interpolate
                    robot.move_joint(joint)
                else:
                    robot.move_cartesian(planner_interpolate)
                    joint = robot.get_joint()
                action[:6] = joint
                env.step(action)
                break
    for i in range(1000):
        action[-1] += 0.2
        action[-1] = np.min([action[-1], 255])
        env.step(action)

    # 4.提起物体
    # 目标：抓取后垂直提升物体（避免碰撞桌面）。
    time4 = 1
    T4 = sm.SE3.Trans(0.0, 0.0, 0.3) * T3 # 通过在T3的基础上向上偏移0.3单位得到的，用于控制机器人上升一定的高度
    position_parameter3 = LinePositionParameter(T3.t, T4.t)
    attitude_parameter3 = OneAttitudeParameter(sm.SO3(T3.R), sm.SO3(T4.R))
    cartesian_parameter3 = CartesianParameter(position_parameter3, attitude_parameter3)
    velocity_parameter3 = QuinticVelocityParameter(time4)
    trajectory_parameter3 = TrajectoryParameter(cartesian_parameter3, velocity_parameter3)
    planner4 = TrajectoryPlanner(trajectory_parameter3)

    # 5.水平移动物体
    # 目标：将物体水平移动到目标放置位置，保持高度不变。
    time5 = 1
    T5 = sm.SE3.Trans(1.4, 0.3, T4.t[2]) * sm.SE3(sm.SO3(T4.R)) #  通过在T4的基础上进行平移得到，这里的1.4, 0.3是场景中的固定点坐标，而不是偏移量
    position_parameter4 = LinePositionParameter(T4.t, T5.t)
    attitude_parameter4 = OneAttitudeParameter(sm.SO3(T4.R), sm.SO3(T5.R))
    cartesian_parameter4 = CartesianParameter(position_parameter4, attitude_parameter4)
    velocity_parameter4 = QuinticVelocityParameter(time5)
    trajectory_parameter4 = TrajectoryParameter(cartesian_parameter4, velocity_parameter4)
    planner5 = TrajectoryPlanner(trajectory_parameter4)

    # 6.放置物体
    # 目标：垂直下降物体到接触面（T7）。逐步减小 action[-1]（夹爪信号）以释放物体。
    time6 = 1
    T6 = sm.SE3.Trans(0.0, 0.0, -0.1) * T5 # 通过在T5的基础上向下偏移0.1单位得到的，用于控制机器人下降一定的高度
    position_parameter6 = LinePositionParameter(T5.t, T6.t)
    attitude_parameter6 = OneAttitudeParameter(sm.SO3(T5.R), sm.SO3(T6.R))
    cartesian_parameter6 = CartesianParameter(position_parameter6, attitude_parameter6)
    velocity_parameter6 = QuinticVelocityParameter(time6)
    trajectory_parameter6 = TrajectoryParameter(cartesian_parameter6, velocity_parameter6)
    planner6 = TrajectoryPlanner(trajectory_parameter6)

    # 执行planner_array = [planner4, planner5, planner6]
    time_array = [0.0, time4, time5, time6]
    planner_array = [planner4, planner5, planner6]
    total_time = np.sum(time_array)
    time_step_num = round(total_time / 0.002) + 1
    times = np.linspace(0.0, total_time, time_step_num)
    time_cumsum = np.cumsum(time_array)
    for timei in times:
        for j in range(len(time_cumsum)):
            if timei == 0.0:
                break
            if timei <= time_cumsum[j]:
                planner_interpolate = planner_array[j - 1].interpolate(timei - time_cumsum[j - 1])
                if isinstance(planner_interpolate, np.ndarray):
                    joint = planner_interpolate
                    robot.move_joint(joint)
                else:
                    robot.move_cartesian(planner_interpolate)
                    joint = robot.get_joint()
                action[:6] = joint
                env.step(action)
                break
    for i in range(1000):
        action[-1] -= 0.2
        action[-1] = np.max([action[-1], 0])
        env.step(action)

    # 7.抬起夹爪
    # 目标：放置后抬起夹爪，避免碰撞物体。
    time7 = 1
    T7 = sm.SE3.Trans(0.0, 0.0, 0.1) * T6
    position_parameter7 = LinePositionParameter(T6.t, T7.t)
    attitude_parameter7 = OneAttitudeParameter(sm.SO3(T6.R), sm.SO3(T7.R))
    cartesian_parameter7 = CartesianParameter(position_parameter7, attitude_parameter7)
    velocity_parameter7 = QuinticVelocityParameter(time7)
    trajectory_parameter7 = TrajectoryParameter(cartesian_parameter7, velocity_parameter7)
    planner7 = TrajectoryPlanner(trajectory_parameter7)
    # 执行planner_array = [planner7]
    time_array = [0.0, time7]
    planner_array = [planner7]
    total_time = np.sum(time_array)
    time_step_num = round(total_time / 0.002) + 1
    times = np.linspace(0.0, total_time, time_step_num)
    time_cumsum = np.cumsum(time_array)
    for timei in times:
        for j in range(len(time_cumsum)):
            if timei == 0.0:
                break
            if timei <= time_cumsum[j]:
                planner_interpolate = planner_array[j - 1].interpolate(timei - time_cumsum[j - 1])
                if isinstance(planner_interpolate, np.ndarray):
                    joint = planner_interpolate
                    robot.move_joint(joint)
                else:
                    robot.move_cartesian(planner_interpolate)
                    joint = robot.get_joint()
                action[:6] = joint
                env.step(action)
                break

    # 8.回到初始位置
    # 目标：机器人返回初始姿态（q0），完成整个任务。
    time8 = 1
    q8 = robot.get_joint()
    q9 = q0
    parameter8 = JointParameter(q8, q9)
    velocity_parameter8 = QuinticVelocityParameter(time8)
    trajectory_parameter8 = TrajectoryParameter(parameter8, velocity_parameter8)
    planner8 = TrajectoryPlanner(trajectory_parameter8)
    # 执行planner_array = [planner8]
    time_array = [0.0, time8]
    planner_array = [planner8]
    total_time = np.sum(time_array)
    time_step_num = round(total_time / 0.002) + 1
    times = np.linspace(0.0, total_time, time_step_num)
    time_cumsum = np.cumsum(time_array)
    for timei in times:
        for j in range(len(time_cumsum)):
            if timei == 0.0:
                break
            if timei <= time_cumsum[j]:
                planner_interpolate = planner_array[j - 1].interpolate(timei - time_cumsum[j - 1])
                if isinstance(planner_interpolate, np.ndarray):
                    joint = planner_interpolate
                    robot.move_joint(joint)
                else:
                    robot.move_cartesian(planner_interpolate)
                    joint = robot.get_joint()
                action[:6] = joint
                env.step(action)
                break


if __name__ == '__main__':
    
    env = UR5GraspEnv()
    env.reset()
    robot = env.robot
    model, data = _get_mj_model_data(env)

    # ===== object-centered multiview config =====
    N_GRASPS = 4
    OBJ_CENTER_HOVER_HEIGHT = 0.22   # 相机“正上方”观察高度（MuJoCo world 是 Z-up）
    ORBIT_ANGLE_DEG = 40.0           # 左/右观察角度

    for _ in range(N_GRASPS):

        for i in range(500):
            env.step()

        # ------------------------------------------------------------------
        # Stage A: 在全局观察位做 YOLO+SAM，先记下目标中心坐标
        # ------------------------------------------------------------------
        goto_observation_pose(env)

        model, _ = _get_mj_model_data(env)
        fovy_cam = get_cam_fovy_rad(model, EE_CAM_NAME)

        imgs_det = render_from_camera(env, EE_CAM_NAME, depth_mode='auto', debug=True)
        rgb_det = imgs_det['img']
        depth_det = imgs_det['depth']
        T_wc_det = get_T_wc_from_camera(env, EE_CAM_NAME)
        bgr_det = cv2.cvtColor(rgb_det, cv2.COLOR_RGB2BGR)
        mask_det = segment_image(bgr_det)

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
        # Stage B: 先移动到“目标正上方”的中心观察位，再执行中心/左/右三视角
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

        # Closed-loop center refinement: re-segment once at the coarse top pose and
        # perform a small Cartesian correction before freezing the final center pose.
        refine_info = refine_object_centered_observation_pose(
            env,
            cam_name=EE_CAM_NAME,
            hover_height=OBJ_CENTER_HOVER_HEIGHT,
            duration=0.8,
            settle_steps=60,
            xy_tol=0.008,
            z_tol=0.008,
            debug=True,
        )
        if refine_info.get('moved', False):
            print(f"[ObjCenter][refine] applied correction using center_w={np.round(refine_info['object_center_w'], 4)}")

        q_center = np.array(robot.get_joint(), dtype=float)

        # 1) 重新在“目标正上方”采 center RGB-D（这个中心视角才用于三视角融合）
        imgs0 = render_from_camera(env, EE_CAM_NAME, depth_mode='auto', debug=True)
        rgb0 = imgs0['img']
        depth0 = imgs0['depth']
        print("depth dtype:", depth0.dtype, "min/max:", float(np.min(depth0)), float(np.max(depth0)))
        T_wc0 = get_T_wc_from_camera(env, EE_CAM_NAME)

        R_wc0 = np.asarray(T_wc0.R, dtype=float)
        vertical_c0 = R_wc0.T @ np.array([0.0, 0.0, 1.0], dtype=float)
        bgr0 = cv2.cvtColor(rgb0, cv2.COLOR_RGB2BGR)

        # 2) 在新的 center 视角再做一次 segmentation，作为左右融合的 bbox 基准
        mask0 = segment_image(bgr0)

        # 3) Center masked reconstruction (camera frame)
        _, cloud_center = get_and_process_data(bgr0, depth0, mask0, fovy_rad=fovy_cam)

        # 4) Fuse left/right views into the center camera frame
        fused_cloud = fuse_three_views_by_bbox(
            env,
            cam_name=EE_CAM_NAME,
            q_center=q_center,
            T_wc_center=T_wc0,
            cloud_center_cam=cloud_center,
            fovy_rad=fovy_cam,
            joint0_delta_rad=np.deg2rad(ORBIT_ANGLE_DEG),
            orbit_plane="yz",
            orbit_project_axis=False,
            base_yaw_idx=0,
            wrist_yaw_idx=4,
            enable_wrist_comp=True,
            bbox_margin=0.03,
            max_dist_to_centroid=0.20,
            voxel_size=0.0015,
            icp_refine=False,
            icp_voxel=0.003,
            icp_thr_list=(0.06, 0.04, 0.025, 0.015),
            icp_max_iter=60,
            nn_gate_dist=0.02,
            verify=True,
            save_debug_dir=os.path.join(ROOT_DIR, "dbg_multiview"),
            debug=True
        )

        # 5) Build GraspNet inputs from fused cloud, then infer grasps
        end_points_fused, cloud_for_collision = make_end_points_from_o3d_cloud(fused_cloud, num_point=3000)
        gg = generate_grasps(end_points_fused, cloud_for_collision, visual=True, vertical_cam=vertical_c0, angle_deg=40.0)

        # 6) Execute grasp: gg is in the center-camera frame, so use T_wc0
        execute_grasp(env, gg, T_wc0)

    env.close()
