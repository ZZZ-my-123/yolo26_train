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

from cv_process_updated import segment_image, detect_context_instances_center_view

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
    mask = segment_image(
        bgr,
        output_mask='mask_refine.png',
        target_class=target_class,
        interactive=False,
        allow_manual_click=True
    )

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


def build_scene_context_from_center_view(bgr0, depth0, target_mask, context_dets, T_wc0, fovy_rad,
                                         local_radius=0.35,
                                         debug=False,
                                         use_geometric_fallback=True):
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
            "points_w": pts_w.astype(np.float32),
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
                    "points_w": geo_pts.astype(np.float32),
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
        "context_points_w": ctx_pts,
        "context_weights": ctx_wts,
        "context_labels": ctx_lbls,
        "context_instances": inst_infos,
        "context_instance_clouds": instance_clouds,
        "obstacle_points_w": obstacle_pts,
        "obstacle_weights": obstacle_wts,
        "target_z_lo": float(target_z_lo),
        "target_z_hi": float(target_z_hi),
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
                                  orbit_angle_rad=np.deg2rad(40.0)):
    d3 = np.array([float(dir_xy[0]), float(dir_xy[1]), 0.0], dtype=np.float32)
    dn = float(np.linalg.norm(d3))
    if dn > 1e-8:
        d3 = d3 / dn
    v = _predict_visibility_from_viewdir(normals_obj_w, d3)
    surf = float(np.mean(v))
    unc_gain = float(np.mean(uncertainty * v))
    grasp_gain = float(np.mean(grasp_heat * uncertainty * v))

    occ_sem, clr_sem = direction_context_penalty(center_w, ctx_pts, ctx_wts, dir_xy)

    occ_los, clr_los = 0.0, 1.0
    occ_cam, clr_cam = 0.0, 1.0
    occ_traj, clr_traj = 0.0, 1.0
    front_occ, front_clear = 0.0, 1.0
    front_occ_info = {"front_point_count": 0, "occlusion_ratio": 0.0, "nearest_dist": float("inf")}
    los_detail = {"los_count": 0, "los_ratio": 0.0, "nearest": float("inf"), "weighted_count": 0.0}
    cam_detail = {"nearest": float("inf")}
    traj_detail = {"nearest": float("inf")}
    candidate_cam_pos_w = None
    obstacle_meta = None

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

        front_dir_w = candidate_cam_pos_w - np.asarray(center_w, dtype=np.float32).reshape(3,)
        fdn = float(np.linalg.norm(front_dir_w))
        if fdn > 1e-8:
            front_dir_w = front_dir_w / fdn
            front_occ_info = detect_front_occluders(
                scene_context=scene_context,
                target_center_w=center_w,
                front_dir_w=front_dir_w,
                corridor_len=0.16,
                corridor_radius=0.055,
                min_points=80,
                debug=False,
            )
            ratio = float(front_occ_info.get("occlusion_ratio", 0.0))
            nearest = float(front_occ_info.get("nearest_dist", float("inf")))
            front_pts = float(front_occ_info.get("front_point_count", 0))
            near_risk = 0.0
            if np.isfinite(nearest):
                near_risk = float(np.clip((0.10 - nearest) / 0.10, 0.0, 1.0))
            front_occ = float(np.clip(
                0.45 * np.clip(ratio / 0.03, 0.0, 1.0) +
                0.35 * near_risk +
                0.20 * np.clip(front_pts / 400.0, 0.0, 1.0),
                0.0,
                1.0,
            ))
            front_clear = 1.0 - front_occ

    occ_total = float(np.clip(0.16 * occ_sem + 0.40 * occ_los + 0.18 * occ_cam + 0.12 * occ_traj + 0.14 * front_occ, 0.0, 1.0))
    clearance_total = 1.0 - occ_total

    score = (
        0.22 * surf +
        0.20 * unc_gain +
        0.15 * grasp_gain +
        0.08 * clr_sem +
        0.08 * clr_los +
        0.05 * clr_cam +
        0.09 * front_clear -
        0.16 * occ_sem -
        0.26 * occ_los -
        0.14 * occ_cam -
        0.10 * occ_traj -
        0.14 * front_occ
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
        "front_clear": float(front_clear),
        "front_occ": float(front_occ),
        "front_point_count": int(front_occ_info.get("front_point_count", 0)),
        "front_ratio": float(front_occ_info.get("occlusion_ratio", 0.0)),
        "front_nearest": float(front_occ_info.get("nearest_dist", float("inf"))),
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
                                            max_disparity_deg=110.0,
                                            debug=True):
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
            0.28 * novelty +
            0.24 * unc_new +
            0.20 * grasp_new +
            0.10 * rec["detail"]["clearance"] -
            0.22 * rec["detail"]["occ_penalty"] -
            0.10 * redundancy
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


def replan_secondary_view_scene_aware(normals_obj_w,
                                      uncertainty,
                                      grasp_heat,
                                      scene_context,
                                      T_wc_center,
                                      orbit_angle_rad,
                                      primary_view,
                                      seen_mask=None,
                                      candidate_num=16,
                                      min_disparity_deg=25.0,
                                      max_disparity_deg=135.0,
                                      debug=True):
    U = _clamp01(np.asarray(uncertainty, dtype=np.float32).reshape(-1,))
    G = _clamp01(np.asarray(grasp_heat, dtype=np.float32).reshape(-1,))
    seen = None
    if seen_mask is not None:
        seen = np.asarray(seen_mask, dtype=np.float32).reshape(-1,)
        n = min(len(seen), len(U), len(G))
        seen = seen[:n]
        U = U[:n] * (1.0 - 0.85 * seen)
        G = G[:n] * (1.0 - 0.60 * seen)

    center_w = scene_context["target_center_w"]
    ctx_pts = scene_context["context_points_w"]
    ctx_wts = scene_context["context_weights"]

    candidate_angles = np.linspace(0.0, 2.0 * np.pi, int(candidate_num), endpoint=False)
    ang1 = float(primary_view["angle_rad"])
    v1 = primary_view.get("detail", {}).get("visibility", None)
    if v1 is None:
        v1 = _predict_visibility_from_viewdir(normals_obj_w, np.array([np.cos(ang1), np.sin(ang1), 0.0], dtype=np.float32))

    second_candidates = []
    for ang in candidate_angles:
        disp = _smallest_angle_diff_deg(float(ang), ang1)
        if disp < float(min_disparity_deg) or disp > float(max_disparity_deg):
            continue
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
        )
        v2 = s["visibility"]
        redundancy = float(np.mean(v1 * v2))
        residual_unc = float(np.mean(U * v2))
        residual_grasp = float(np.mean(G * U * v2))
        second_score = (
            0.22 * s["surf"] +
            0.28 * residual_unc +
            0.20 * residual_grasp +
            0.10 * s.get("front_clear", s["clearance"]) +
            0.08 * s["clearance"] -
            0.24 * s["occ_penalty"] -
            0.08 * redundancy
        )
        second_candidates.append({
            "name": f"view_{int(np.rad2deg(ang)) % 360:03d}",
            "angle_rad": float(ang),
            "dir_xy": dir_xy.copy(),
            "score": float(second_score),
            "detail": {
                "surf": float(s["surf"]),
                "unc_gain": float(residual_unc),
                "grasp_gain": float(residual_grasp),
                "clearance": float(s["clearance"]),
                "front_clear": float(s.get("front_clear", 1.0)),
                "front_occ": float(s.get("front_occ", 0.0)),
                "occ_penalty": float(s["occ_penalty"]),
                "redundancy": float(redundancy),
                "disparity_deg": float(disp),
                "visibility": v2,
            }
        })

    if len(second_candidates) == 0:
        second_candidates = [{
            "name": f"view_{int(np.rad2deg(ang)) % 360:03d}",
            "angle_rad": float(ang),
            "dir_xy": _dir_from_angle_rad(ang),
            "score": -_smallest_angle_diff_deg(float(ang), ang1),
            "detail": {"disparity_deg": _smallest_angle_diff_deg(float(ang), ang1)},
        } for ang in candidate_angles if _smallest_angle_diff_deg(float(ang), ang1) > 1e-3]

    best2 = sorted(second_candidates, key=lambda x: x["score"], reverse=True)[0]
    if debug:
        print("[ActiveNBV][replan-secondary] top candidates after primary capture:")
        for rec in sorted(second_candidates, key=lambda x: x["score"], reverse=True)[:4]:
            d = rec["detail"]
            print(
                f"  {rec['name']} score={rec['score']:.4f} unc={d.get('unc_gain', 0.0):.4f} grasp={d.get('grasp_gain', 0.0):.4f} "
                f"front_clr={d.get('front_clear', 1.0):.4f} occ={d.get('occ_penalty', 0.0):.4f} red={d.get('redundancy', 0.0):.4f}"
            )
    return best2, second_candidates, U, G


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
        front_instances.append({
            "label": inst.get("label", "unknown"),
            "score": float(inst.get("score", 1.0)),
            "weight": float(inst.get("weight", 1.0)),
            "front_point_count": count_i,
            "nearest_dist": nearest_i,
            "front_ratio": float(count_i / max(pts.shape[0], 1)),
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
                                severe_ratio_thresh=0.03,
                                near_dist_thresh=0.08,
                                min_front_points=600,
                                debug=True):
    if not front_occ_info.get("has_front_occluder", False):
        return {"should_clear_first": False, "score": 0.0, "reason": "no_front_occluder"}

    ratio = float(front_occ_info.get("occlusion_ratio", 0.0))
    nearest = float(front_occ_info.get("nearest_dist", np.inf))
    front_pts = int(front_occ_info.get("front_point_count", 0))

    front_instances = front_occ_info.get("front_instances", [])
    only_geometry_fallback = (len(front_instances) > 0) and all(str(x.get("label", "")).lower() == "geometry_fallback" for x in front_instances)

    score = 0.0
    score += 0.45 * np.clip(ratio / max(severe_ratio_thresh, 1e-6), 0.0, 1.0)
    score += 0.35 * np.clip((near_dist_thresh - nearest) / max(near_dist_thresh, 1e-6), 0.0, 1.0)
    score += 0.20 * np.clip(front_pts / max(min_front_points, 1), 0.0, 1.0)

    if only_geometry_fallback:
        should_clear = (ratio >= severe_ratio_thresh) and (nearest <= near_dist_thresh) and (front_pts >= int(0.5 * min_front_points))
    else:
        should_clear = (ratio >= severe_ratio_thresh and nearest <= near_dist_thresh) or (front_pts >= min_front_points)

    if debug:
        print(f"[FrontOcc] decision ratio={ratio:.4f} nearest={nearest:.4f} front_pts={front_pts} score={score:.4f} should_clear={should_clear}")

    return {
        "should_clear_first": bool(should_clear),
        "score": float(score),
        "reason": "front_occluder_severe" if should_clear else "front_occluder_mild",
    }


def _merge_points_with_weights(points_a, weights_a, points_b, weights_b, voxel_size=0.005):
    pts_a = np.asarray(points_a, dtype=np.float32).reshape(-1, 3)
    w_a = np.asarray(weights_a, dtype=np.float32).reshape(-1,)
    pts_b = np.asarray(points_b, dtype=np.float32).reshape(-1, 3)
    w_b = np.asarray(weights_b, dtype=np.float32).reshape(-1,)
    if pts_a.shape[0] == 0:
        pts = pts_b
        wts = w_b
    elif pts_b.shape[0] == 0:
        pts = pts_a
        wts = w_a
    else:
        pts = np.concatenate([pts_a, pts_b], axis=0).astype(np.float32)
        wts = np.concatenate([w_a, w_b], axis=0).astype(np.float32)
    if pts.shape[0] == 0:
        return pts.astype(np.float32), wts.astype(np.float32)
    if voxel_size is None or voxel_size <= 0:
        return pts.astype(np.float32), wts.astype(np.float32)
    keys = np.floor(pts / float(voxel_size)).astype(np.int32)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    out_pts = np.zeros((uniq.shape[0], 3), dtype=np.float64)
    out_wts = np.zeros((uniq.shape[0],), dtype=np.float64)
    cnt = np.zeros((uniq.shape[0],), dtype=np.float64)
    np.add.at(out_pts, inv, pts.astype(np.float64))
    np.add.at(out_wts, inv, wts.astype(np.float64))
    np.add.at(cnt, inv, 1.0)
    out_pts = out_pts / np.maximum(cnt[:, None], 1.0)
    out_wts = out_wts / np.maximum(cnt, 1.0)
    return out_pts.astype(np.float32), out_wts.astype(np.float32)


def _estimate_seen_mask_from_side_capture(target_points_w, side_points_w, match_radius=0.012):
    tgt = np.asarray(target_points_w, dtype=np.float32).reshape(-1, 3)
    side = np.asarray(side_points_w, dtype=np.float32).reshape(-1, 3)
    if tgt.shape[0] == 0 or side.shape[0] == 0:
        return np.zeros((tgt.shape[0],), dtype=bool)
    tree = cKDTree(side)
    d, _ = tree.query(tgt, k=1, workers=-1)
    return np.asarray(d, dtype=np.float32) <= float(match_radius)


def update_scene_context_from_side_capture(scene_context,
                                           side_capture,
                                           target_bmin_w,
                                           target_bmax_w,
                                           local_radius=0.40,
                                           target_exclusion_margin=0.015,
                                           update_weight=0.90,
                                           voxel_size=0.005,
                                           debug=False):
    new_scene = dict(scene_context)
    target_center_w = np.asarray(scene_context.get("target_center_w", np.zeros(3, dtype=np.float32)), dtype=np.float32).reshape(3,)
    pts_full = np.asarray(side_capture.get("pts_w_full", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
    if pts_full.shape[0] == 0:
        return new_scene

    dist = np.linalg.norm(pts_full - target_center_w[None, :], axis=1)
    keep_local = dist <= float(local_radius)
    bmin = np.asarray(target_bmin_w, dtype=np.float32).reshape(3,) - float(target_exclusion_margin)
    bmax = np.asarray(target_bmax_w, dtype=np.float32).reshape(3,) + float(target_exclusion_margin)
    in_target_box = np.all((pts_full >= bmin[None, :]) & (pts_full <= bmax[None, :]), axis=1)
    target_z_lo = float(scene_context.get("target_z_lo", target_center_w[2] - 0.03))
    keep_height = pts_full[:, 2] >= (target_z_lo - 0.005)
    keep = keep_local & (~in_target_box) & keep_height
    new_pts = pts_full[keep].astype(np.float32)
    if new_pts.shape[0] == 0:
        return new_scene

    new_wts = np.full((new_pts.shape[0],), float(update_weight), dtype=np.float32)
    ctx_pts_old = np.asarray(scene_context.get("context_points_w", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
    ctx_wts_old = np.asarray(scene_context.get("context_weights", np.zeros((0,), dtype=np.float32)), dtype=np.float32).reshape(-1,)
    obs_pts_old = np.asarray(scene_context.get("obstacle_points_w", ctx_pts_old), dtype=np.float32).reshape(-1, 3)
    obs_wts_old = np.asarray(scene_context.get("obstacle_weights", ctx_wts_old), dtype=np.float32).reshape(-1,)

    ctx_pts_new, ctx_wts_new = _merge_points_with_weights(ctx_pts_old, ctx_wts_old, new_pts, new_wts, voxel_size=voxel_size)
    obs_pts_new, obs_wts_new = _merge_points_with_weights(obs_pts_old, obs_wts_old, new_pts, new_wts, voxel_size=voxel_size)

    new_scene["context_points_w"] = ctx_pts_new
    new_scene["context_weights"] = ctx_wts_new
    new_scene["obstacle_points_w"] = obs_pts_new
    new_scene["obstacle_weights"] = obs_wts_new
    new_scene["context_labels"] = list(scene_context.get("context_labels", [])) + (["geometry_reobserve"] * int(new_pts.shape[0]))
    insts = list(scene_context.get("context_instances", []))
    insts.append({
        "label": "geometry_reobserve",
        "score": 1.0,
        "num_points": int(new_pts.shape[0]),
        "weight": float(update_weight),
    })
    new_scene["context_instances"] = insts
    clouds = list(scene_context.get("context_instance_clouds", []))
    clouds.append({
        "label": "geometry_reobserve",
        "score": 1.0,
        "weight": float(update_weight),
        "points_w": new_pts.astype(np.float32),
    })
    new_scene["context_instance_clouds"] = clouds

    if debug:
        print(f"[SceneContext][update] added side points={new_pts.shape[0]} merged_ctx={ctx_pts_new.shape[0]} merged_obs={obs_pts_new.shape[0]}")
    return new_scene


def _capture_side_circle_data(env,
                              cam_name: str,
                              q_center: np.ndarray,
                              T_wc_center: sm.SE3,
                              fovy_rad: float,
                              center_w: np.ndarray,
                              bbox_min_w: np.ndarray,
                              bbox_max_w: np.ndarray,
                              orbit_horizontal_dir_xy: np.ndarray,
                              joint0_delta_rad: float,
                              side_name: str,
                              side_sign: float = None,
                              view_dir_xy: np.ndarray = None,
                              base_yaw_idx: int = 0,
                              wrist_yaw_idx: int = 4,
                              enable_wrist_comp: bool = True,
                              max_dist_to_centroid: float = 0.12,
                              voxel_size: float = 0.0015,
                              save_debug_dir: str = None,
                              debug: bool = True):
    robot = env.robot
    if view_dir_xy is None:
        dir_xy_local = np.asarray(orbit_horizontal_dir_xy, dtype=np.float64)
        pose_side_sign = float(side_sign)
    else:
        dir_xy_local = np.asarray(view_dir_xy, dtype=np.float64).reshape(2,)
        pose_side_sign = 1.0

    T_wc_side = _make_circle_orbit_pose(
        object_center_w=np.asarray(center_w, dtype=np.float64).reshape(3,),
        T_wc_center=T_wc_center,
        orbit_horizontal_dir_xy=dir_xy_local,
        side_sign=float(pose_side_sign),
        orbit_angle_rad=float(joint0_delta_rad),
        min_radius=0.10,
    )

    _, to_cmd, to_world = _build_frame_converters(env)
    T_wc_now = get_T_wc_from_camera(env, cam_name)
    T_we_now_world = to_world(robot.get_cartesian())
    T_ec = T_we_now_world.inv() * T_wc_now
    T_we_side_world = T_wc_side * T_ec.inv()
    T_we_side_cmd = to_cmd(T_we_side_world)

    moved_ok = True
    try:
        _move_cartesian_smooth(env, T_we_side_cmd, duration=1.0, settle_steps=100)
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
        move_joint_smooth(env, q_side, duration=1.0, settle_steps=100)

    imgs = render_from_camera(env, cam_name, depth_mode='auto', debug=debug)
    rgb = imgs['img']
    depth = imgs['depth']
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    T_wc = get_T_wc_from_camera(env, cam_name)

    pts_c_full, cols_full = cloud_from_rgbd_no_mask(bgr, depth, fovy_rad=fovy_rad, max_depth=2.0)
    pts_w_full = _cam_to_world_points(T_wc, pts_c_full)

    bbox_min_w = np.asarray(bbox_min_w, dtype=np.float32).reshape(3,)
    bbox_max_w = np.asarray(bbox_max_w, dtype=np.float32).reshape(3,)
    center_w = np.asarray(center_w, dtype=np.float32).reshape(3,)
    keep_box = np.all((pts_w_full >= bbox_min_w[None, :]) & (pts_w_full <= bbox_max_w[None, :]), axis=1)
    keep_ctr = np.linalg.norm(pts_w_full - center_w[None, :], axis=1) <= float(max_dist_to_centroid)
    keep = keep_box & keep_ctr

    pts_w_keep = pts_w_full[keep]
    cols_keep = cols_full[keep]

    if debug:
        cam_pos = np.asarray(T_wc.t, dtype=float).reshape(3,)
        print(f"[MV][{side_name}] cam_pos={np.round(cam_pos,4)} dist_to_center={np.linalg.norm(cam_pos-center_w):.4f}")
        print(f"[MV][{side_name}] full={pts_c_full.shape[0]} keep_box={int(np.sum(keep_box))} keep_ctr={int(np.sum(keep_ctr))} keep={pts_w_keep.shape[0]}")

    pts_c_in_center = _world_to_cam_points(T_wc_center, pts_w_keep)

    if voxel_size is not None and voxel_size > 0 and pts_c_in_center.shape[0] > 0:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_c_in_center.astype(np.float32))
        pcd.colors = o3d.utility.Vector3dVector(cols_keep.astype(np.float32))
        pcd = pcd.voxel_down_sample(voxel_size=float(voxel_size))
        pts_c_in_center = np.asarray(pcd.points, dtype=np.float32)
        cols_keep = np.asarray(pcd.colors, dtype=np.float32) if pcd.has_colors() else None

    if save_debug_dir is not None and pts_c_in_center.shape[0] > 0:
        os.makedirs(save_debug_dir, exist_ok=True)
        pcd_dbg = o3d.geometry.PointCloud()
        pcd_dbg.points = o3d.utility.Vector3dVector(pts_c_in_center.astype(np.float32))
        if cols_keep is not None:
            pcd_dbg.colors = o3d.utility.Vector3dVector(cols_keep.astype(np.float32))
        o3d.io.write_point_cloud(os.path.join(save_debug_dir, f"{side_name}_in_center_cam.ply"), pcd_dbg)

    return {
        "side_name": side_name,
        "T_wc": T_wc,
        "bgr": bgr,
        "depth": depth,
        "pts_w_full": pts_w_full.astype(np.float32),
        "pts_w_keep": pts_w_keep.astype(np.float32),
        "pts_c_in_center": pts_c_in_center.astype(np.float32),
        "cols_keep": None if cols_keep is None else cols_keep.astype(np.float32),
        "view_dir_xy": dir_xy_local.astype(np.float32),
    }


def _merge_center_and_side_clouds(cloud_center_cam,
                                  side_captures,
                                  voxel_size: float = 0.0015,
                                  icp_refine: bool = False,
                                  icp_voxel: float = 0.003,
                                  icp_thr_list=(0.06, 0.04, 0.025, 0.015),
                                  icp_max_iter: int = 40,
                                  nn_gate_dist: float = 0.012,
                                  verify: bool = True,
                                  save_debug_dir: str = None,
                                  debug: bool = True):
    pts0_c = np.asarray(cloud_center_cam.points, dtype=np.float32)
    col0_c = np.asarray(cloud_center_cam.colors, dtype=np.float32) if cloud_center_cam.has_colors() else None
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

    all_pts = [pts0_c_ds]
    all_cols = [col0_c_ds] if col0_c_ds is not None else []

    for idx, side in enumerate(side_captures):
        side_name = str(side.get("side_name", f"side{idx+1}"))
        src_pts = np.asarray(side.get("pts_c_in_center", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
        src_cols = side.get("cols_keep", None)
        if src_pts.shape[0] == 0:
            continue
        if icp_refine:
            T_icp, fit, rmse = _icp_multiscale(
                src_pts, pts0_c_ds,
                voxel=float(icp_voxel),
                thr_list=tuple(icp_thr_list),
                max_iter=int(icp_max_iter),
            )
            src_pts = _apply_T(src_pts, T_icp)
            if debug:
                print(f"[MV][{side_name}] ICP fit={fit:.4f} rmse={rmse:.4f}")
        if verify:
            st = _nn_stats(src_pts, pts0_c_ds)
            if debug:
                print(f"[MV][{side_name}] NN stats vs center: {st}")
        gated, keep = _nn_gate(src_pts, pts0_c_ds, thr=float(nn_gate_dist))
        if debug:
            print(f"[MV][{side_name}] NN gate keep={gated.shape[0]}/{src_pts.shape[0]} @ {nn_gate_dist:.3f}m")
        if gated.shape[0] == 0:
            continue
        all_pts.append(gated.astype(np.float32))
        if src_cols is not None:
            src_cols = np.asarray(src_cols, dtype=np.float32)
            if src_cols.shape[0] == src_pts.shape[0]:
                all_cols.append(src_cols[keep].astype(np.float32))

    pts_fused = np.concatenate(all_pts, axis=0).astype(np.float32)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_fused)
    if len(all_cols) > 0:
        cols_fused = np.concatenate(all_cols, axis=0).astype(np.float32)
        if cols_fused.shape[0] == pts_fused.shape[0]:
            pcd.colors = o3d.utility.Vector3dVector(cols_fused)
    if voxel_size is not None and voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size=float(voxel_size))
    try:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    except Exception:
        pass
    if save_debug_dir is not None:
        os.makedirs(save_debug_dir, exist_ok=True)
        o3d.io.write_point_cloud(os.path.join(save_debug_dir, "fused_center_cam.ply"), pcd)
    if debug:
        print(f"[MV] fused cloud points = {np.asarray(pcd.points).shape[0]}")
    return pcd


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
                            orbit_plane: str = "xy",
                            orbit_project_axis: bool = False,
                            base_yaw_idx: int = 0,
                            wrist_yaw_idx: int = 4,
                            enable_wrist_comp: bool = True,
                            bbox_margin: float = 0.02,
                            max_dist_to_centroid: float = 0.12,
                            voxel_size: float = 0.0015,
                            icp_refine: bool = True,
                            icp_voxel: float = 0.003,
                            icp_thr_list=(0.06, 0.04, 0.025, 0.015),
                            icp_max_iter: int = 40,
                            nn_gate_dist: float = 0.012,
                            verify: bool = True,
                            save_debug_dir: str = None,
                            debug: bool = True,
                            top_mask=None,
                            top_depth=None,
                            top_rgb_bgr=None,
                            active_pair_override: str = None,
                            orbit_horizontal_dir_xy: np.ndarray = None,
                            custom_view_dirs_xy: list = None):
    """Fuse center view with two strict circular-orbit side views using world-bbox filtering.

    Key change:
      Side views are no longer generated mainly by joint-angle perturbation.
      Instead, we generate target camera poses on a circle centered at the object center,
      with radius equal to the current center-view camera distance to the object.
    """
    robot = env.robot

    if save_debug_dir is not None:
        os.makedirs(save_debug_dir, exist_ok=True)

    # -------- Center cloud in camera/world --------
    pts0_c = np.asarray(cloud_center_cam.points, dtype=np.float32)
    col0_c = np.asarray(cloud_center_cam.colors, dtype=np.float32) if cloud_center_cam.has_colors() else None
    if pts0_c.shape[0] == 0:
        raise RuntimeError("[fuse_three_views_by_bbox] center cloud is empty.")

    pts0_w = _cam_to_world_points(T_wc_center, pts0_c)
    center = np.median(pts0_w, axis=0).astype(np.float32)

    # World-space bbox from center cloud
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

    if active_pair_override is not None and debug:
        print(f"[MV] active_pair_override={active_pair_override}")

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

        # 2) convert desired camera pose -> desired EE pose
        _, to_cmd, to_world = _build_frame_converters(env)
        T_wc_now = get_T_wc_from_camera(env, cam_name)
        T_we_now_world = to_world(robot.get_cartesian())
        T_ec = T_we_now_world.inv() * T_wc_now
        T_we_side_world = T_wc_side * T_ec.inv()
        T_we_side_cmd = to_cmd(T_we_side_world)

        moved_ok = True
        try:
            _move_cartesian_smooth(env, T_we_side_cmd, duration=1.0, settle_steps=100)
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
            move_joint_smooth(env, q_side, duration=1.0, settle_steps=100)

        imgs = render_from_camera(env, cam_name, depth_mode='auto', debug=debug)
        rgb = imgs['img']
        depth = imgs['depth']
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        T_wc = get_T_wc_from_camera(env, cam_name)

        pts_c_full, cols_full = cloud_from_rgbd_no_mask(bgr, depth, fovy_rad=fovy_rad, max_depth=2.0)
        pts_w_full = _cam_to_world_points(T_wc, pts_c_full)

        keep_box = np.all((pts_w_full >= bmin[None, :]) & (pts_w_full <= bmax[None, :]), axis=1)
        keep_ctr = np.linalg.norm(pts_w_full - center[None, :], axis=1) <= float(max_dist_to_centroid)
        keep = keep_box & keep_ctr

        pts_w = pts_w_full[keep]
        cols = cols_full[keep]

        if debug:
            cam_pos = np.asarray(T_wc.t, dtype=float).reshape(3,)
            print(f"[MV][{side_name}] cam_pos={np.round(cam_pos,4)} dist_to_center={np.linalg.norm(cam_pos-center):.4f}")
            print(f"[MV][{side_name}] full={pts_c_full.shape[0]} keep_box={int(np.sum(keep_box))} keep_ctr={int(np.sum(keep_ctr))} keep={pts_w.shape[0]}")

        pts_c_in_center = _world_to_cam_points(T_wc_center, pts_w)

        if voxel_size is not None and voxel_size > 0 and pts_c_in_center.shape[0] > 0:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts_c_in_center.astype(np.float32))
            pcd.colors = o3d.utility.Vector3dVector(cols.astype(np.float32))
            pcd = pcd.voxel_down_sample(voxel_size=float(voxel_size))
            pts_c_in_center = np.asarray(pcd.points, dtype=np.float32)
            cols = np.asarray(pcd.colors, dtype=np.float32) if pcd.has_colors() else None

        if save_debug_dir is not None and pts_c_in_center.shape[0] > 0:
            pcd_dbg = o3d.geometry.PointCloud()
            pcd_dbg.points = o3d.utility.Vector3dVector(pts_c_in_center.astype(np.float32))
            if cols is not None:
                pcd_dbg.colors = o3d.utility.Vector3dVector(cols.astype(np.float32))
            o3d.io.write_point_cloud(os.path.join(save_debug_dir, f"{side_name}_in_center_cam.ply"), pcd_dbg)

        return pts_c_in_center, cols

    if custom_view_dirs_xy is not None and len(custom_view_dirs_xy) >= 2:
        ptsL_c, colL_c = _capture_side_circle("view1", side_sign=+1.0, view_dir_xy=custom_view_dirs_xy[0])
        ptsR_c, colR_c = _capture_side_circle("view2", side_sign=-1.0, view_dir_xy=custom_view_dirs_xy[1])
        left_name, right_name = "view1", "view2"
    else:
        ptsL_c, colL_c = _capture_side_circle("left", side_sign=+1.0)
        ptsR_c, colR_c = _capture_side_circle("right", side_sign=-1.0)
        left_name, right_name = "left", "right"

    # restore center pose
    move_joint_smooth(env, q_center, duration=1.0, settle_steps=100)

    # -------- Optional ICP refine side -> center --------
    def _refine(src_pts, side_name: str):
        if src_pts.shape[0] == 0:
            return src_pts
        if not icp_refine:
            return src_pts
        T_icp, fit, rmse = _icp_multiscale(
            src_pts, pts0_c_ds,
            voxel=float(icp_voxel),
            thr_list=tuple(icp_thr_list),
            max_iter=int(icp_max_iter),
        )
        src_icp = _apply_T(src_pts, T_icp)
        if debug:
            print(f"[MV][{side_name}] ICP fit={fit:.4f} rmse={rmse:.4f}")
        return src_icp

    ptsL_ref = _refine(ptsL_c, left_name)
    ptsR_ref = _refine(ptsR_c, right_name)

    # -------- Verify + NN gate --------
    def _verify_and_gate(src_pts, side_name: str):
        if src_pts.shape[0] == 0:
            return src_pts
        if verify:
            st = _nn_stats(src_pts, pts0_c_ds)
            if debug:
                print(f"[MV][{side_name}] NN stats vs center: {st}")
        gated, keep = _nn_gate(src_pts, pts0_c_ds, thr=float(nn_gate_dist))
        if debug:
            print(f"[MV][{side_name}] NN gate keep={gated.shape[0]}/{src_pts.shape[0]} @ {nn_gate_dist:.3f}m")
        return gated

    ptsL_g = _verify_and_gate(ptsL_ref, left_name)
    ptsR_g = _verify_and_gate(ptsR_ref, right_name)

    # -------- Merge in center camera frame --------
    all_pts = [pts0_c_ds]
    all_cols = [col0_c_ds] if col0_c_ds is not None else []

    if ptsL_g.shape[0] > 0:
        all_pts.append(ptsL_g)
        if colL_c is not None:
            all_cols.append(colL_c[:ptsL_g.shape[0]])
    if ptsR_g.shape[0] > 0:
        all_pts.append(ptsR_g)
        if colR_c is not None:
            all_cols.append(colR_c[:ptsR_g.shape[0]])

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
                              joint0_delta_rad: float = np.deg2rad(40.0),
                              bbox_margin: float = 0.03,
                              max_dist_to_centroid: float = 0.20,
                              voxel_size: float = 0.0015,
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
                              top_rgb_bgr=None,
                              scene_context=None):
    """Active NBV with optional two-stage replanning.

    When scene_context is available, the first side view is executed first, then the
    scene context and target residual uncertainty are updated from the *actual* side
    observation before selecting the second side view.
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

    bmin = pts0_w.min(axis=0) - float(bbox_margin)
    bmax = pts0_w.max(axis=0) + float(bbox_margin)
    center_w = np.median(pts0_w, axis=0).astype(np.float32)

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

        fused = fuse_three_views_by_bbox(
            env,
            cam_name=cam_name,
            q_center=q_center,
            T_wc_center=T_wc_center,
            cloud_center_cam=cloud_center_cam,
            fovy_rad=fovy_rad,
            joint0_delta_rad=joint0_delta_rad,
            orbit_plane='xy',
            orbit_project_axis=False,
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
            top_rgb_bgr=top_rgb_bgr,
            active_pair_override=best_pair,
            orbit_horizontal_dir_xy=orbit_horizontal_dir_xy,
            custom_view_dirs_xy=None,
        )
        return fused, pred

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
        max_disparity_deg=110.0,
        debug=debug
    )

    primary_view = pred["primary_view"]
    side1 = _capture_side_circle_data(
        env,
        cam_name=cam_name,
        q_center=q_center,
        T_wc_center=T_wc_center,
        fovy_rad=fovy_rad,
        center_w=center_w,
        bbox_min_w=bmin,
        bbox_max_w=bmax,
        orbit_horizontal_dir_xy=primary_view["dir_xy"],
        joint0_delta_rad=joint0_delta_rad,
        side_name="view1",
        side_sign=+1.0,
        view_dir_xy=primary_view["dir_xy"],
        base_yaw_idx=0,
        wrist_yaw_idx=4,
        enable_wrist_comp=True,
        max_dist_to_centroid=max_dist_to_centroid,
        voxel_size=voxel_size,
        save_debug_dir=save_debug_dir,
        debug=debug,
    )

    updated_scene_context = update_scene_context_from_side_capture(
        scene_context,
        side1,
        target_bmin_w=bmin,
        target_bmax_w=bmax,
        local_radius=max(float(max_dist_to_centroid) + 0.18, 0.35),
        target_exclusion_margin=max(0.015, float(voxel_size) * 8.0),
        update_weight=0.90,
        voxel_size=max(0.004, float(voxel_size) * 3.0),
        debug=debug,
    )

    seen_mask = _estimate_seen_mask_from_side_capture(
        pts0_w,
        side1.get("pts_w_keep", np.zeros((0, 3), dtype=np.float32)),
        match_radius=max(0.012, float(voxel_size) * 8.0),
    )
    seen_ratio = float(np.mean(seen_mask.astype(np.float32))) if seen_mask.size > 0 else 0.0
    if debug:
        print(f"[ActiveNBV] primary side observed target ratio={seen_ratio:.4f}")

    best2, replanned_candidates, U_residual, G_residual = replan_secondary_view_scene_aware(
        normals_w,
        uncertainty,
        grasp_heat,
        scene_context=updated_scene_context,
        T_wc_center=T_wc_center,
        orbit_angle_rad=joint0_delta_rad,
        primary_view=primary_view,
        seen_mask=seen_mask,
        candidate_num=16,
        min_disparity_deg=25.0,
        max_disparity_deg=135.0,
        debug=debug,
    )

    side2 = _capture_side_circle_data(
        env,
        cam_name=cam_name,
        q_center=q_center,
        T_wc_center=T_wc_center,
        fovy_rad=fovy_rad,
        center_w=center_w,
        bbox_min_w=bmin,
        bbox_max_w=bmax,
        orbit_horizontal_dir_xy=best2["dir_xy"],
        joint0_delta_rad=joint0_delta_rad,
        side_name="view2",
        side_sign=-1.0,
        view_dir_xy=best2["dir_xy"],
        base_yaw_idx=0,
        wrist_yaw_idx=4,
        enable_wrist_comp=True,
        max_dist_to_centroid=max_dist_to_centroid,
        voxel_size=voxel_size,
        save_debug_dir=save_debug_dir,
        debug=debug,
    )

    move_joint_smooth(env, q_center, duration=1.0, settle_steps=100)

    fused = _merge_center_and_side_clouds(
        cloud_center_cam,
        [side1, side2],
        voxel_size=voxel_size,
        icp_refine=icp_refine,
        icp_voxel=icp_voxel,
        icp_thr_list=icp_thr_list,
        icp_max_iter=icp_max_iter,
        nn_gate_dist=nn_gate_dist,
        verify=verify,
        save_debug_dir=save_debug_dir,
        debug=debug,
    )

    pred["best_pair_name"] = "scene_aware_sequence_replanned"
    pred["secondary_view_initial"] = pred.get("secondary_view")
    pred["secondary_view"] = best2
    pred["selected_view_dirs_xy"] = [primary_view["dir_xy"].astype(np.float32), best2["dir_xy"].astype(np.float32)]
    pred["secondary_candidates_replanned"] = replanned_candidates
    pred["seen_ratio_after_primary"] = float(seen_ratio)
    pred["updated_scene_context"] = updated_scene_context
    pred["residual_uncertainty_mean"] = float(np.mean(U_residual)) if U_residual.size > 0 else 0.0
    pred["residual_grasp_heat_mean"] = float(np.mean(G_residual)) if G_residual.size > 0 else 0.0
    return fused, pred
# ================= 抓取推理网络 ====================
def get_net():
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

    # 选择设备
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        raise RuntimeError("CUDA 不可用，当前 GraspNet 推理必须在 GPU 上运行。")

    # 将网络移动到设备
    net.to(device)

    # 加载 checkpoint
    checkpoint_path = os.path.join(ROOT_DIR, 'logs/log_rs/checkpoint-rs.tar')
    checkpoint = torch.load(checkpoint_path)
    net.load_state_dict(checkpoint['model_state_dict'])
    start_epoch = checkpoint['epoch']

    # 切换到评估模式
    net.eval()
    return net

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
    net = GraspNet(
        input_feature_dim=0,
        num_view=300,
        num_angle=12,
        num_depth=4,
        cylinder_radius=0.05,
        hmin=-0.02,
        hmax_list=[0.01, 0.02, 0.03, 0.04],
        is_training=False
    )
    device = torch.device("cuda:0")
    net.to(device)
    checkpoint_path = os.path.join(ROOT_DIR, 'logs/log_rs/checkpoint-rs.tar')
    checkpoint = torch.load(checkpoint_path)
    net.load_state_dict(checkpoint['model_state_dict'])
    net.eval()

    # 2. 前向推理
    with torch.no_grad():
        end_points = net(end_points)
        grasp_preds = pred_decode(end_points)

    gg_array = grasp_preds[0].detach().cpu().numpy()
    gg = GraspGroup(gg_array)

    # 3. 碰撞检测
    if len(gg) > 0:
        cloud_np = np.asarray(cloud.points, dtype=np.float32)
        mfcdetector = ModelFreeCollisionDetector(cloud_np, voxel_size=0.01)
        collision_mask = mfcdetector.detect(
            gg,
            approach_dist=0.05,
            collision_thresh=0.01
        )
        gg = gg[~collision_mask]

    # 4. NMS + 排序
    if len(gg) == 0:
        raise RuntimeError("[generate_grasps] no grasp after collision filtering.")
    gg = gg.nms()
    gg.sort_by_score()

    # 5. 垂直角度筛选
    if vertical_cam is None:
        vertical = np.array([0.0, 0.0, 1.0], dtype=float)
    else:
        vertical = np.asarray(vertical_cam, dtype=float).reshape(3,)
        vertical = vertical / (np.linalg.norm(vertical) + 1e-9)

    cos_th = np.cos(np.deg2rad(float(angle_deg)))
    filtered = []

    if auto_pick_col:
        # 自动选择与 vertical 最接近的一列作为“approach axis”
        col_scores = []
        for col in (0, 1, 2):
            vals = []
            for g in gg:
                Rg = np.asarray(g.rotation_matrix, dtype=float).reshape(3, 3)
                a = Rg[:, col] * float(approach_sign)
                a = a / (np.linalg.norm(a) + 1e-9)
                vals.append(abs(float(np.dot(a, vertical))))
            col_scores.append(np.mean(vals) if len(vals) > 0 else -1)
        approach_col = int(np.argmax(col_scores))
        print(f"[generate_grasps] auto picked approach_col={approach_col}, scores={np.round(col_scores, 4)}")

    for g in gg:
        Rg = np.asarray(g.rotation_matrix, dtype=float).reshape(3, 3)
        approach = Rg[:, int(approach_col)] * float(approach_sign)
        approach = approach / (np.linalg.norm(approach) + 1e-9)
        c = abs(float(np.dot(approach, vertical)))
        if c >= cos_th:
            filtered.append(g)

    if len(filtered) == 0:
        print("[Warning] No grasp passes vertical-angle filter; fallback to top-scored grasps before angle filtering.")
        filtered = [gg[i] for i in range(min(len(gg), 20))]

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

    # 1.机器人运动到预抓取位姿
    time1 = 1
    q0 = robot.get_joint()
    q1 = np.array([0.0, 0.0, np.pi / 2, 0.0, -np.pi / 2, 0.0])
    parameter0 = JointParameter(q0, q1)
    velocity_parameter0 = QuinticVelocityParameter(time1)
    trajectory_parameter0 = TrajectoryParameter(parameter0, velocity_parameter0)
    planner1 = TrajectoryPlanner(trajectory_parameter0)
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
    time2 = 1
    robot.set_joint(q1)
    T1 = robot.get_cartesian()
    T2 = T_wo * sm.SE3(-0.1, 0.0, 0.0)
    position_parameter1 = LinePositionParameter(T1.t, T2.t)
    attitude_parameter1 = OneAttitudeParameter(sm.SO3(T1.R), sm.SO3(T2.R))
    cartesian_parameter1 = CartesianParameter(position_parameter1, attitude_parameter1)
    velocity_parameter1 = QuinticVelocityParameter(time2)
    trajectory_parameter1 = TrajectoryParameter(cartesian_parameter1, velocity_parameter1)
    planner2 = TrajectoryPlanner(trajectory_parameter1)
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
    time3 = 1
    T3 = T_wo
    position_parameter2 = LinePositionParameter(T2.t, T3.t)
    attitude_parameter2 = OneAttitudeParameter(sm.SO3(T2.R), sm.SO3(T3.R))
    cartesian_parameter2 = CartesianParameter(position_parameter2, attitude_parameter2)
    velocity_parameter2 = QuinticVelocityParameter(time3)
    trajectory_parameter2 = TrajectoryParameter(cartesian_parameter2, velocity_parameter2)
    planner3 = TrajectoryPlanner(trajectory_parameter2)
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
    time4 = 1
    T4 = sm.SE3.Trans(0.0, 0.0, 0.3) * T3
    position_parameter3 = LinePositionParameter(T3.t, T4.t)
    attitude_parameter3 = OneAttitudeParameter(sm.SO3(T3.R), sm.SO3(T4.R))
    cartesian_parameter3 = CartesianParameter(position_parameter3, attitude_parameter3)
    velocity_parameter3 = QuinticVelocityParameter(time4)
    trajectory_parameter3 = TrajectoryParameter(cartesian_parameter3, velocity_parameter3)
    planner4 = TrajectoryPlanner(trajectory_parameter3)

    # 5.水平移动物体
    time5 = 1
    T5 = sm.SE3.Trans(1.4, 0.3, T4.t[2]) * sm.SE3(sm.SO3(T4.R))
    position_parameter4 = LinePositionParameter(T4.t, T5.t)
    attitude_parameter4 = OneAttitudeParameter(sm.SO3(T4.R), sm.SO3(T5.R))
    cartesian_parameter4 = CartesianParameter(position_parameter4, attitude_parameter4)
    velocity_parameter4 = QuinticVelocityParameter(time5)
    trajectory_parameter4 = TrajectoryParameter(cartesian_parameter4, velocity_parameter4)
    planner5 = TrajectoryPlanner(trajectory_parameter4)

    # 6.放置物体
    time6 = 1
    T6 = sm.SE3.Trans(0.0, 0.0, -0.1) * T5
    position_parameter6 = LinePositionParameter(T5.t, T6.t)
    attitude_parameter6 = OneAttitudeParameter(sm.SO3(T5.R), sm.SO3(T6.R))
    cartesian_parameter6 = CartesianParameter(position_parameter6, attitude_parameter6)
    velocity_parameter6 = QuinticVelocityParameter(time6)
    trajectory_parameter6 = TrajectoryParameter(cartesian_parameter6, velocity_parameter6)
    planner6 = TrajectoryPlanner(trajectory_parameter6)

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
    time7 = 1
    T7 = sm.SE3.Trans(0.0, 0.0, 0.1) * T6
    position_parameter7 = LinePositionParameter(T6.t, T7.t)
    attitude_parameter7 = OneAttitudeParameter(sm.SO3(T6.R), sm.SO3(T7.R))
    cartesian_parameter7 = CartesianParameter(position_parameter7, attitude_parameter7)
    velocity_parameter7 = QuinticVelocityParameter(time7)
    trajectory_parameter7 = TrajectoryParameter(cartesian_parameter7, velocity_parameter7)
    planner7 = TrajectoryPlanner(trajectory_parameter7)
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
    time8 = 1
    q8 = robot.get_joint()
    q9 = q0
    parameter8 = JointParameter(q8, q9)
    velocity_parameter8 = QuinticVelocityParameter(time8)
    trajectory_parameter8 = TrajectoryParameter(parameter8, velocity_parameter8)
    planner8 = TrajectoryPlanner(trajectory_parameter8)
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
    N_GRASPS = 8
    OBJ_CENTER_HOVER_HEIGHT = 0.3   # 相机“正上方”观察高度（MuJoCo world 是 Z-up）
    ORBIT_ANGLE_DEG = 40.0           # 侧视角角度

    target_class = None

    for _ in range(N_GRASPS):

        for i in range(500):
            env.step()

        # ------------------------------------------------------------------
        # Stage A: 在全局观察位做 YOLO+SAM，先记下目标中心坐标
        # ------------------------------------------------------------------
        goto_observation_pose(env)

        if target_class is None:
            target_class = input("\n===============\nEnter class name: ").strip()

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
            target_class=target_class,
            interactive=False,
            allow_manual_click=True
        )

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

        q_center = np.array(robot.get_joint(), dtype=float)

        # 1) 重新在“目标正上方”采 center RGB-D
        imgs0 = render_from_camera(env, EE_CAM_NAME, depth_mode='auto', debug=True)
        rgb0 = imgs0['img']
        depth0 = imgs0['depth']
        print("depth dtype:", depth0.dtype, "min/max:", float(np.min(depth0)), float(np.max(depth0)))
        T_wc0 = get_T_wc_from_camera(env, EE_CAM_NAME)

        R_wc0 = np.asarray(T_wc0.R, dtype=float)
        vertical_c0 = R_wc0.T @ np.array([0.0, 0.0, 1.0], dtype=float)
        bgr0 = cv2.cvtColor(rgb0, cv2.COLOR_RGB2BGR)

        # 2) 在 center 视角再做一次 segmentation，作为主动视角选择基准
        mask0 = segment_image(
            bgr0,
            output_mask='mask_center.png',
            target_class=target_class,
            interactive=False,
            allow_manual_click=True
        )

        # 3) Center masked reconstruction (camera frame)
        _, cloud_center = get_and_process_data(bgr0, depth0, mask0, fovy_rad=fovy_cam)

        # 3.5) 周边实例识别 + scene context 构建
        context_dets = detect_context_instances_center_view(
            image_or_path=bgr0,
            target_mask=mask0,
            conf_thresh=0.15,
            context_classes={"apple", "banana", "box", "bowl", "cup", "mug", "bottle", "table", "orange"}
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
        print(f"[SceneContext] context_points = {scene_context['context_points_w'].shape}")
        print(f"[SceneContext] num_instances = {len(scene_context['context_instances'])}")
        print(f"[SceneContext] instances = {scene_context['context_instances']}")

        # 4) 主动视角选择 + 严格圆轨迹三视角融合
        fused_cloud, active_view_info = fuse_active_views_by_bbox(
            env,
            cam_name=EE_CAM_NAME,
            q_center=q_center,
            T_wc_center=T_wc0,
            cloud_center_cam=cloud_center,
            fovy_rad=fovy_cam,
            joint0_delta_rad=np.deg2rad(ORBIT_ANGLE_DEG),
            bbox_margin=0.03,
            max_dist_to_centroid=0.20,
            voxel_size=0.0008,
            icp_refine=False,
            icp_voxel=0.003,
            icp_thr_list=(0.06, 0.04, 0.025, 0.015),
            icp_max_iter=60,
            nn_gate_dist=0.02,
            verify=True,
            save_debug_dir=os.path.join(ROOT_DIR, "dbg_multiview"),
            debug=True,
            top_mask=mask0,
            top_depth=depth0,
            top_rgb_bgr=bgr0,
            scene_context=scene_context
        )
        if "pair_scores" in active_view_info:
            print(f"[ActiveNBV] selected={active_view_info['best_pair_name']} scores={active_view_info['pair_scores']}")
        else:
            print(f"[ActiveNBV] selected={active_view_info['best_pair_name']}")
            if "candidate_records" in active_view_info:
                topk = sorted(active_view_info["candidate_records"], key=lambda x: x["score"], reverse=True)[:4]
                for rec in topk:
                    print(f"  {rec['name']} score={rec['score']:.4f} detail={rec['detail']}")

        # 5) Build GraspNet inputs from fused cloud, then infer grasps
        end_points_fused, cloud_for_collision = make_end_points_from_o3d_cloud(fused_cloud, num_point=3000)
        gg = generate_grasps(
            end_points_fused,
            cloud_for_collision,
            visual=True,
            vertical_cam=vertical_c0,
            angle_deg=40.0
        )

        # 6) Detect front-side occluders along the current best-grasp approach direction
        # GraspNet may return a flattened (9,) rotation; sanitize it exactly like execute_grasp().
        R_go = np.asarray(gg.rotation_matrices[0], dtype=float)
        if R_go.shape == (9,):
            R_go = R_go.reshape(3, 3)
        if R_go.shape != (3, 3):
            raise ValueError(f"[FrontOcc] invalid grasp rotation shape: {R_go.shape}")
        if not np.isfinite(R_go).all():
            raise ValueError("[FrontOcc] grasp rotation contains NaN/Inf")
        U, _, Vt = np.linalg.svd(R_go)
        R_go = U @ Vt
        if np.linalg.det(R_go) < 0:
            U[:, -1] *= -1
            R_go = U @ Vt
        # World-frame grasp approach direction: negative local z-axis of the grasp pose.
        front_dir_w = -np.asarray(np.asarray(T_wc0.R, dtype=float) @ R_go[:, 2], dtype=float).reshape(3,)
        fdn = np.linalg.norm(front_dir_w)
        if fdn > 1e-9:
            front_dir_w = front_dir_w / fdn
        front_occ = detect_front_occluders(
            scene_context=scene_context,
            target_center_w=scene_context["target_center_w"],
            front_dir_w=front_dir_w,
            corridor_len=0.14,
            corridor_radius=0.05,
            min_points=200,
            debug=True,
        )
        clear_decision = should_clear_occluder_first(front_occ, debug=True)
        if clear_decision["should_clear_first"]:
            print("[FrontOcc] CLEAR-FIRST recommended: front occluder is likely blocking the target approach.")
            print("[FrontOcc] Current script only issues a decision and does not yet execute automatic occluder removal.")
            continue

        # 7) Execute grasp: gg is in the center-camera frame, so use T_wc0
        execute_grasp(env, gg, T_wc0)

    env.close()
