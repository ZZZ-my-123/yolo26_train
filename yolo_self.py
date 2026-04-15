import os
import sys
import numpy as np
import open3d as o3d
import scipy.io as scio
import torch
from PIL import Image
import spatialmath as sm


import inspect
import cv2
import mujoco

from graspnetAPI import GraspGroup

# =================== Visualization toggles ===================
SHOW_GRASP_VIS = True   # Set False to disable Open3D visualization after GraspNet inference
GRASP_VIS_TOPK = 30     # Number of top grasps to visualize
GRASP_FRAME_SIZE = 0.06 # Coordinate frame size for each grasp pose

# =================== Fusion / geometry toggles ===================
# MuJoCo depth: depending on version/config, depth may be Z-depth (along camera +Z) or range (along viewing ray).
# If you see multi-view "ghosting/double images", try setting this True.
DEPTH_IS_RANGE = True

# Optional ICP refinement: aligns side-view clouds to center-view cloud in the *center camera frame*.
# This is robust to small pose / projection / depth-model errors and typically removes ghosting.
USE_ICP_REFINE = True
ICP_VOXEL = 0.003          # meters
ICP_MAX_CORR = 0.02        # meters (max correspondence distance)
ICP_ITERS = 40

# =================== Object-centered multiview capture ===================
OBJECT_CENTERED_SIDES = True   # Orbit camera around object centroid (keeps object centered)
ORBIT_DELTA_DEG = 30.0         # Left/right azimuth change around object (degrees)
ORBIT_RADIUS_MIN = 0.25        # Minimum horizontal radius around object (meters)
ORBIT_KEEP_HEIGHT = True       # Keep camera height same as center view
ORBIT_USE_CARTESIAN_IK = True  # Try to move arm to object-centered camera pose (may fall back)
CENTERING_MAX_TRIES = 0        # >0 enables projection-based wrist centering refinement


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

def _depthbuf_to_meters(model, depth_buf: np.ndarray) -> np.ndarray:
    """Convert OpenGL depth buffer (0..1) to metric depth (meters).

    When mujoco.Renderer.render(depth=True) is not available (older mujoco python),
    we read the OpenGL depth buffer via mjr_readPixels, then convert it to meters.
    """
    extent = float(model.stat.extent)
    znear = float(model.vis.map.znear) * extent
    zfar  = float(model.vis.map.zfar) * extent
    znear = max(znear, 1e-6)
    zfar  = max(zfar, znear + 1e-6)

    z_ndc = 2.0 * depth_buf - 1.0
    depth_m = (2.0 * znear * zfar) / (zfar + znear - z_ndc * (zfar - znear))
    return depth_m.astype(np.float32)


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



def _look_at_R_wc(eye_w: np.ndarray, target_w: np.ndarray, up_w: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=float)) -> np.ndarray:
    """Build a world-from-camera rotation matrix (R_wc) whose +Z axis points at target.
    Camera coordinates follow OpenCV convention: X right, Y down, Z forward.
    """
    eye = np.asarray(eye_w, dtype=float).reshape(3)
    target = np.asarray(target_w, dtype=float).reshape(3)
    up = np.asarray(up_w, dtype=float).reshape(3)

    z = target - eye
    nz = np.linalg.norm(z)
    if nz < 1e-9:
        # Degenerate; keep forward as world +X
        z = np.array([1.0, 0.0, 0.0], dtype=float)
    else:
        z = z / nz

    # x = up × z  (so that x is roughly horizontal)
    x = np.cross(up, z)
    nx = np.linalg.norm(x)
    if nx < 1e-9:
        # up is parallel to z; pick an arbitrary orthogonal up
        up2 = np.array([0.0, 1.0, 0.0], dtype=float)
        x = np.cross(up2, z)
        nx = np.linalg.norm(x)
    x = x / max(nx, 1e-9)

    # y completes right-handed frame: y = z × x
    y = np.cross(z, x)
    ny = np.linalg.norm(y)
    y = y / max(ny, 1e-9)

    # Ensure y points roughly "down" relative to world up (optional, but stabilizes roll)
    if np.dot(y, up) > 0:
        x = -x
        y = -y

    R_wc = np.stack([x, y, z], axis=1)  # columns are camera axes in world
    return R_wc

def _orbit_camera_pose_about_object(T_wc_center: sm.SE3, centroid_w: np.ndarray, azimuth_delta_rad: float,
                                   radius_min: float = 0.25, keep_height: bool = True, sign: float = +1.0) -> sm.SE3:
    """Generate an object-centered camera pose by orbiting the camera position around the object (world Z axis),
    and setting camera orientation to look at the object centroid."""
    p0 = np.array(T_wc_center.t, dtype=float).reshape(3)
    c = np.asarray(centroid_w, dtype=float).reshape(3)
    r0 = p0 - c
    r_xy = float(np.linalg.norm(r0[:2]))
    theta0 = float(np.arctan2(r0[1], r0[0]))
    theta = theta0 + float(sign) * float(azimuth_delta_rad)

    # Enforce a minimum horizontal radius for stronger parallax
    r_xy_target = max(r_xy, float(radius_min))
    if keep_height:
        z = p0[2]
    else:
        z = c[2] + r0[2]

    p = np.array([c[0] + r_xy_target * np.cos(theta),
                  c[1] + r_xy_target * np.sin(theta),
                  z], dtype=float)

    R_wc = _look_at_R_wc(p, c, up_w=np.array([0.0, 0.0, 1.0], dtype=float))
    T_wc = sm.SE3.Rt(R_wc, p)
    return T_wc

def _move_cartesian_smooth(env, T_target: sm.SE3, duration: float = 1.0) -> bool:
    """Attempt a smooth Cartesian motion to T_target using the same planner as goto_observation_pose.
    Returns True if succeeded, False if IK failed."""
    robot = env.robot
    action = np.zeros(7)
    try:
        T_start = robot.get_cartesian()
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
            robot.move_cartesian(cart)  # may assert if IK fails
            joint = robot.get_joint()
            action[:6] = joint
            env.step(action)
        return True
    except AssertionError:
        return False
def backproject_depth_cv(depth_m: np.ndarray, K: np.ndarray, *, depth_is_range: bool = False, organized: bool = True) -> np.ndarray:
    """Backproject a depth image to a point cloud in **CV camera coordinates**.

    Args:
        depth_m: (H,W) depth in meters.
        K: 3x3 intrinsics.
        depth_is_range: If True, depth values are Euclidean range along the viewing ray (||P||).
                        If False, depth is z-depth along camera +Z.
        organized: If True returns (H,W,3), else (N,3) with invalid points removed.

    Notes:
        Many simulators output RANGE depth; pinhole backprojection assumes Z-depth.
        Using the wrong model is a classic cause of multi-view ghosting.
    """
    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    h, w = depth.shape
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    u = np.arange(w, dtype=np.float32)
    v = np.arange(h, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    x = (uu - cx) / fx
    y = (vv - cy) / fy

    z = depth
    if depth_is_range:
        inv_norm = 1.0 / np.sqrt(x * x + y * y + 1.0)
        z = z * inv_norm

    X = x * z
    Y = y * z
    Z = z
    cloud = np.stack([X, Y, Z], axis=-1)

    if organized:
        return cloud

    valid = np.isfinite(depth) & (depth > 0)
    return cloud[valid].reshape(-1, 3)

def _depthbuf_to_meters(model, depth01: np.ndarray) -> np.ndarray:
    """OpenGL depth buffer (0..1, 非线性) -> metric depth (meters)."""
    depth01 = np.asarray(depth01, dtype=np.float32)
    znear = float(model.stat.extent) * float(model.vis.map.znear)
    zfar  = float(model.stat.extent) * float(model.vis.map.zfar)

    # OpenGL: z_ndc = 2*d - 1
    z_ndc = 2.0 * depth01 - 1.0
    # z_eye = 2*znear*zfar / (zfar+znear - z_ndc*(zfar-znear))
    denom = (zfar + znear) - z_ndc * (zfar - znear)
    denom = np.maximum(denom, 1e-12)
    z = (2.0 * znear * zfar) / denom
    return z.astype(np.float32)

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
    cloud = backproject_depth_cv(depth, intrinsic, depth_is_range=DEPTH_IS_RANGE, organized=True)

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

def _verify_T_wc(T_wc: sm.SE3, label: str = "camera"):
    """验证相机位姿的合理性"""
    R = np.asarray(T_wc.R, dtype=float)
    t = np.asarray(T_wc.t, dtype=float)
    
    # 检查旋转矩阵正交性
    det = np.linalg.det(R)
    ortho_error = np.linalg.norm(R @ R.T - np.eye(3))
    
    print(f"[VerifyPose] {label}:")
    print(f"  t = {np.round(t, 4)}")
    print(f"  det(R) = {det:.6f} (should be ±1)")
    print(f"  ortho_error = {ortho_error:.6e} (should be ~0)")
    
    if abs(abs(det) - 1.0) > 0.01 or ortho_error > 1e-3:
        print(f"  ⚠️  WARNING: Rotation matrix is not orthonormal!")
    return det, ortho_error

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

    cloud = backproject_depth_cv(depth, K, depth_is_range=DEPTH_IS_RANGE, organized=True)  # (H,W,3)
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
                            joint0_delta_rad: float = np.deg2rad(18.0),
                            object_centered: bool = True,
                            orbit_delta_rad: float = np.deg2rad(30.0),
                            orbit_radius_min: 0.25,
                            orbit_keep_height: bool = True,
                            orbit_use_cartesian_ik: bool = True,

                            base_yaw_idx: int = 0,
                            wrist_yaw_idx: int = 4,
                            enable_wrist_comp: bool = True,
                            bbox_margin: float = 0.03,
                            max_dist_to_centroid: float = 0.20,
                            voxel_size: float = 0.002,
                            debug: bool = True):
    """Fuse point clouds from center/left/right views into the *center camera* frame.
    - center cloud is assumed already masked (SAM2 output).
    - left/right clouds are built from full depth, then filtered by a world-space bbox
      derived from center masked cloud (no need to re-run segmentation).
    Returns:
        fused_pcd_cam0 (Open3D PointCloud, in center camera frame)
    """
    # ===== 验证中心相机位姿 =====
    if debug:
        _verify_T_wc(T_wc_center, "T_wc_center (center camera)")
    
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
        print(f"[multiview] centroid_w={np.round(centroid_w, 4)} ")
        print(f"[multiview] bbox_w min={np.round(bbox_min, 4)} max={np.round(bbox_max, 4)}")
        print(f"[multiview] center cloud (camera frame): pts_min={np.round(pts0_c.min(axis=0), 4)} "
              f"pts_max={np.round(pts0_c.max(axis=0), 4)}")

    # Capture left/right (by yawing base and compensating wrist yaw if enabled)
    def _capture_side(sign: float):
        robot = env.robot

        # --- Option A: object-centered orbit (tries to keep the object centered in view) ---
        used_cartesian = False
        if object_centered:
            try:
                # Compute rigid transform from EE -> camera at the *center* pose (assumed constant)
                T_we0 = robot.get_cartesian()
                T_ec = T_we0.inv() * T_wc_center

                # Desired camera pose: orbit around object centroid and look-at the object
                T_wc_des = _orbit_camera_pose_about_object(
                    T_wc_center,
                    centroid_w,
                    azimuth_delta_rad=orbit_delta_rad,
                    radius_min=orbit_radius_min,
                    keep_height=orbit_keep_height,
                    sign=float(sign)
                )

                # Convert to desired EE pose (world->EE)
                T_we_des = T_wc_des * T_ec.inv()

                if orbit_use_cartesian_ik:
                    used_cartesian = _move_cartesian_smooth(env, T_we_des, duration=1.0)

                if debug:
                    print(f"[multiview] side({sign:+.0f}) object-centered orbit: IK={'OK' if used_cartesian else 'FAIL'}")
            except Exception as e:
                used_cartesian = False
                if debug:
                    print(f"[multiview] side({sign:+.0f}) orbit exception -> fallback joint: {type(e).__name__}: {e}")

        # --- Option B: joint-space yaw (fallback / or if object_centered=False) ---
        if not used_cartesian:
            q = np.array(q_center, dtype=float).copy()
            # Base yaw for left/right viewpoints
            q[int(base_yaw_idx)] += float(sign) * float(joint0_delta_rad)
            # Optional wrist yaw compensation to keep camera/EE heading roughly fixed
            if enable_wrist_comp and wrist_yaw_idx is not None:
                wi = int(wrist_yaw_idx)
                if 0 <= wi < len(q) and wi != int(base_yaw_idx):
                    q[wi] -= float(sign) * float(joint0_delta_rad)

            if debug:
                q_cmd0 = q[int(base_yaw_idx)] if 0 <= int(base_yaw_idx) < len(q) else None
                q_cmdw = q[int(wrist_yaw_idx)] if (enable_wrist_comp and wrist_yaw_idx is not None and 0 <= int(wrist_yaw_idx) < len(q)) else None
                print(f"[multiview] side({sign:+.0f}) cmd q_base={None if q_cmd0 is None else round(float(q_cmd0),4)} "
                      f"q_wrist={None if q_cmdw is None else round(float(q_cmdw),4)}")

            q_after = move_joint_smooth(env, q, duration=1.0, settle_steps=120)
            if debug:
                q_a0 = q_after[int(base_yaw_idx)] if 0 <= int(base_yaw_idx) < len(q_after) else None
                q_aw = q_after[int(wrist_yaw_idx)] if (enable_wrist_comp and wrist_yaw_idx is not None and 0 <= int(wrist_yaw_idx) < len(q_after)) else None
                print(f"[multiview] side({sign:+.0f}) actual q_base={None if q_a0 is None else round(float(q_a0),4)} "
                      f"q_wrist={None if q_aw is None else round(float(q_aw),4)}")
        
        imgs = render_from_camera(env, cam_name, depth_mode='auto', debug=False)
        rgb = imgs['img']
        depth = imgs['depth']
        T_wc_side = get_T_wc_from_camera(env, cam_name)
        
        # ===== 验证侧面相机位姿 =====
        if debug:
            _verify_T_wc(T_wc_side, f"T_wc_side (side view, sign={sign:+.0f})")

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        pts_c_side, cols = cloud_from_rgbd_no_mask(bgr, depth, fovy_rad=fovy_rad, max_depth=2.0)

        # 第1步：侧面相机坐标系 -> 世界坐标系
        pts_w_side = _cam_to_world_points(T_wc_side, pts_c_side)
        
        # 第2步：在世界坐标系中过滤
        in_bbox = np.all((pts_w_side >= bbox_min[None, :]) & (pts_w_side <= bbox_max[None, :]), axis=1)
        if max_dist_to_centroid is not None and max_dist_to_centroid > 0:
            dist_to_centroid = np.linalg.norm(pts_w_side - centroid_w[None, :], axis=1)
            in_bbox &= (dist_to_centroid <= float(max_dist_to_centroid))

        pts_w_side_filtered = pts_w_side[in_bbox]
        cols_filtered = cols[in_bbox]

        if debug:
            print(f"[multiview] side({sign:+.0f}) raw={len(pts_c_side)} filtered={len(pts_w_side_filtered)}")
            if len(pts_w_side_filtered) > 0:
                print(f"[multiview] side({sign:+.0f}) world coords: min={np.round(pts_w_side_filtered.min(axis=0), 4)} "
                      f"max={np.round(pts_w_side_filtered.max(axis=0), 4)}")

        if len(pts_w_side_filtered) == 0:
            if debug:
                print(f"[multiview] side({sign:+.0f}) NO POINTS after filtering!")
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

        # 第3步：世界坐标系 -> 中心相机坐标系
        # ⚠️ 关键：必须用中心相机的 T_wc_center，不是侧面的 T_wc_side
        pts_c0_side = _world_to_cam_points(T_wc_center, pts_w_side_filtered)
        
        if debug:
            print(f"[multiview] side({sign:+.0f}) center camera frame: min={np.round(pts_c0_side.min(axis=0), 4)} "
                  f"max={np.round(pts_c0_side.max(axis=0), 4)}")

        return pts_c0_side.astype(np.float32), cols_filtered.astype(np.float32)

    ptsL_c0, colsL = _capture_side(+1.0)
    ptsR_c0, colsR = _capture_side(-1.0)

    # Return to center pose
    move_joint_smooth(env, q_center, duration=1.0, settle_steps=120)

    def _icp_refine_to_center(pts_side, cols_side, pts_ref, cols_ref, label="side"):
        """用 ICP 将侧面点云对齐到中心点云"""
        if pts_side is None or len(pts_side) < 80 or pts_ref is None or len(pts_ref) < 80:
            return pts_side, cols_side
        src = o3d.geometry.PointCloud()
        src.points = o3d.utility.Vector3dVector(np.asarray(pts_side, dtype=np.float32))
        src.colors = o3d.utility.Vector3dVector(np.asarray(cols_side, dtype=np.float32))
        ref = o3d.geometry.PointCloud()
        ref.points = o3d.utility.Vector3dVector(np.asarray(pts_ref, dtype=np.float32))
        ref.colors = o3d.utility.Vector3dVector(np.asarray(cols_ref, dtype=np.float32))

        # Downsample for stable ICP
        src_d = src.voxel_down_sample(float(ICP_VOXEL))
        ref_d = ref.voxel_down_sample(float(ICP_VOXEL))
        if len(src_d.points) < 40 or len(ref_d.points) < 40:
            return pts_side, cols_side

        src_d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=float(ICP_VOXEL) * 4.0, max_nn=30))
        ref_d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=float(ICP_VOXEL) * 4.0, max_nn=30))

        result = o3d.pipelines.registration.registration_icp(
            src_d, ref_d, float(ICP_MAX_CORR), np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=int(ICP_ITERS))
        )

        if debug:
            print(f"[multiview][ICP] {label}: fitness={result.fitness:.3f} rmse={result.inlier_rmse:.4f}")

        src.transform(result.transformation)
        return (np.asarray(src.points, dtype=np.float32), np.asarray(src.colors, dtype=np.float32))

    if USE_ICP_REFINE:
        ptsL_c0, colsL = _icp_refine_to_center(ptsL_c0, colsL, pts0_c, cols0, label="side(+1)")
        ptsR_c0, colsR = _icp_refine_to_center(ptsR_c0, colsR, pts0_c, cols0, label="side(-1)")

    # Merge (center + left + right) in center camera frame
    pts_all = [pts0_c]
    cols_all = [cols0]
    if len(ptsL_c0) > 0:
        pts_all.append(ptsL_c0)
        cols_all.append(colsL)
    if len(ptsR_c0) > 0:
        pts_all.append(ptsR_c0)
        cols_all.append(colsR)

    pts = np.concatenate(pts_all, axis=0).astype(np.float32)
    cols = np.concatenate(cols_all, axis=0).astype(np.float32)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols)

    # Downsample + outlier removal for stability
    if voxel_size is not None and voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size=float(voxel_size))

    if len(pcd.points) >= 80:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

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

def generate_grasps(end_points, cloud, visual=False, vertical_cam=None, angle_deg=30.0):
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

    if vertical_cam is None:
        vertical = np.array([0.0, 0.0, 1.0], dtype=float)
    else:
        vertical = np.asarray(vertical_cam, dtype=float).reshape(3)
        n = np.linalg.norm(vertical)
        vertical = vertical / n if n > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=float)

    angle_threshold = np.deg2rad(float(angle_deg))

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
    best_translation = best_grasp.translation
    best_rotation = best_grasp.rotation_matrix
    best_width = best_grasp.width

    # 创建一个新的 GraspGroup 并添加最佳抓取
    new_gg = GraspGroup()            # 初始化空的 GraspGroup
    new_gg.add(best_grasp)           # 添加最佳抓取
    if visual:
        grippers = new_gg.to_open3d_geometry_list()

# =================== Visualization helpers ===================
def _safe_getattr(obj, name, default=None):
    try:
        return getattr(obj, name)
    except Exception:
        return default

def visualize_fused_cloud_and_grasps(
    fused_cloud: o3d.geometry.PointCloud,
    gg: GraspGroup,
    topk: int = 30,
    frame_size: float = 0.06,
    show_bbox: bool = True,
):
    """Visualize fused point cloud and top-k grasp poses in the *camera frame*.

    - fused_cloud: Open3D PointCloud in the same frame as GraspNet inputs (here: center camera frame).
    - gg: GraspGroup returned by generate_grasps(), expected in the same frame as fused_cloud.
    """
    if fused_cloud is None or len(np.asarray(fused_cloud.points)) == 0:
        print("[vis] fused_cloud is empty, skip visualization.")
        return
    if gg is None or len(gg) == 0:
        print("[vis] gg is empty, skip visualization.")
        # Still show cloud if desired
        try:
            geoms = [fused_cloud]
            if show_bbox:
                bbox = fused_cloud.get_axis_aligned_bounding_box()
                bbox.color = (0, 1, 0)
                geoms.append(bbox)
            o3d.visualization.draw_geometries(geoms, window_name="Fused cloud (no grasps)")
        except Exception as e:
            print("[vis] Open3D draw failed:", repr(e))
        return

    k = int(min(topk, len(gg)))
    gg_k = gg[:k]

    geoms = [fused_cloud]

    if show_bbox:
        try:
            bbox = fused_cloud.get_axis_aligned_bounding_box()
            bbox.color = (0, 1, 0)
            geoms.append(bbox)
        except Exception:
            pass

    # Preferred: use graspnetAPI's built-in Open3D geometry if available
    to_o3d = _safe_getattr(gg_k, "to_open3d_geometry_list", None)
    if callable(to_o3d):
        try:
            geoms.extend(to_o3d())
            o3d.visualization.draw_geometries(geoms, window_name=f"Fused cloud + top {k} grasps")
            return
        except Exception as e:
            print("[vis] gg.to_open3d_geometry_list() failed, fallback to frames:", repr(e))

    # Fallback: draw coordinate frames at each grasp pose
    R_list = _safe_getattr(gg_k, "rotation_matrices", None)
    t_list = _safe_getattr(gg_k, "translations", None)
    if R_list is None or t_list is None:
        print("[vis] GraspGroup has no rotation_matrices/translations, cannot visualize grasps.")
        o3d.visualization.draw_geometries(geoms, window_name="Fused cloud (grasp pose unavailable)")
        return

    R_list = np.asarray(R_list)
    t_list = np.asarray(t_list)

    for i in range(k):
        R = np.asarray(R_list[i], dtype=float).reshape(3, 3)
        t = np.asarray(t_list[i], dtype=float).reshape(3,)
        fr = o3d.geometry.TriangleMesh.create_coordinate_frame(size=float(frame_size))
        fr.rotate(R, center=(0.0, 0.0, 0.0))
        fr.translate(t)
        geoms.append(fr)

    try:
        o3d.visualization.draw_geometries(geoms, window_name=f"Fused cloud + top {k} grasp frames")
    except Exception as e:
        print("[vis] Open3D draw failed:", repr(e))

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
    # 抓取姿态测试
    robot = env.robot
    model, data = _get_mj_model_data(env)

    n = 4 # 循环次数，连续抓取物体
    for _ in range(n): 

        for i in range(500): # 1000
            env.step()
        
        goto_observation_pose(env)

        # =================== Multi-view reconstruction (center + left + right) ===================
        # Center view (with SAM2 mask) -> build bbox in world -> capture left/right without re-seg -> fuse in center camera frame.
        q_center = np.array(robot.get_joint(), dtype=float)

        # 1) Center RGB-D
        imgs0 = render_from_camera(env, EE_CAM_NAME, depth_mode='auto', debug=True)
        rgb0 = imgs0['img']          # MuJoCo render: RGB uint8
        depth0 = imgs0['depth']      # meters
        print("depth dtype:", depth0.dtype, "min/max:", float(np.min(depth0)), float(np.max(depth0)))
        T_wc0 = get_T_wc_from_camera(env, EE_CAM_NAME)


        # World +Z (up) expressed in *center camera* frame (MuJoCo world is Z-up)
        R_wc0 = np.asarray(T_wc0.R, dtype=float)
        vertical_c0 = R_wc0.T @ np.array([0.0, 0.0, 1.0], dtype=float)
        # OpenCV expects BGR
        bgr0 = cv2.cvtColor(rgb0, cv2.COLOR_RGB2BGR)

        # 2) Instance segmentation (only once, on center view)
        mask0 = segment_image(rgb0)

        # 3) Center masked reconstruction (camera frame)
        model, _ = _get_mj_model_data(env)
        fovy_cam = get_cam_fovy_rad(model, EE_CAM_NAME)
        _, cloud_center = get_and_process_data(bgr0, depth0, mask0, fovy_rad=fovy_cam)

        # 4) Fuse left/right views into the center camera frame (no re-segmentation)
        fused_cloud = fuse_three_views_by_bbox(
            env,
            cam_name=EE_CAM_NAME,
            q_center=q_center,
            T_wc_center=T_wc0,
            cloud_center_cam=cloud_center,
            fovy_rad=fovy_cam,
            joint0_delta_rad=np.deg2rad(18.0),   # <-- rotate base joint for side viewpoints
            base_yaw_idx=0,
            wrist_yaw_idx=4,
            enable_wrist_comp=True,
            bbox_margin=0.03,
            max_dist_to_centroid=0.20,
            voxel_size=0.002,
            debug=True
        )

        # 5) Build GraspNet inputs from fused cloud, then infer grasps
        end_points_fused, cloud_for_collision = make_end_points_from_o3d_cloud(fused_cloud, num_point=3000)
        gg = generate_grasps(end_points_fused, cloud_for_collision, visual=False, vertical_cam=vertical_c0, angle_deg=60.0)  # visual=True/False

        # 5.5) Visualize fused cloud + predicted grasps (close the Open3D window to continue)
        if SHOW_GRASP_VIS:
            visualize_fused_cloud_and_grasps(fused_cloud, gg, topk=GRASP_VIS_TOPK, frame_size=GRASP_FRAME_SIZE, show_bbox=True)


        # 6) Execute grasp: gg is in *center camera frame*, so use T_wc0
        execute_grasp(env, gg, T_wc0)

    env.close()