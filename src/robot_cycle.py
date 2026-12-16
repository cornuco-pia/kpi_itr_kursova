import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

from data_preparation import frames_dir, make_transforms
from model_training import device

rellis = frames_dir.parent
palette = np.zeros((256, 3), dtype=np.uint8)
palette[:6] = [(0, 0, 255), (128, 128, 128), (0, 200, 0), (255, 200, 0), (0, 255, 255), (255, 0, 0)]

fx, fy, cx, cy = 1406.8, 1404.2, 484.6, 312.0
height = 1.15
horizon = cy - fy * np.tan(np.radians(2.3))
foot = np.array([-0.03, 0.01, -1.28])

cell = 0.2
near, far, side = 5.0, 15.0, 4.0
rows, cols = int((far - near) / cell), int(2 * side / cell)
x = far - cell * (np.arange(rows) + 0.5)
y = side - cell * (np.arange(cols) + 0.5)
x, y = np.meshgrid(x, y, indexing="ij")
u = np.round(cx - fx * y / x).astype(int)
v = np.round(horizon + fy * height / x).astype(int)
inside = (u >= 0) & (u < 960) & (v >= 0) & (v < 600)

cost_table = np.full(256, np.inf)
cost_table[[1, 2, 3]] = [1, 3, 10]
occupancy_table = np.full(256, 100, dtype=np.int8)
occupancy_table[[1, 2, 3]] = [10, 30, 70]
occupancy_table[255] = -1
clearance = 2
visible = distance_transform_edt(inside) > clearance
blind = int(near / cell)
tolerance = 1.0
away = 1e-4

_, eval_transform = make_transforms()


def camera(sequence, start=0):
    for path in sorted((frames_dir / sequence).glob("*.jpg"))[start:]:
        yield int(path.name[5:11]), np.array(Image.open(path))


def read_poses(sequence):
    return np.loadtxt(rellis / "Rellis_3D_lidar_poses_20210614" / "Rellis-3D" / sequence / "poses.txt").reshape(-1, 3, 4)


def read_camera_from_lidar(sequence):
    data = yaml.safe_load((rellis / "Rellis_3D_cam2lidar_20210224" / "Rellis_3D" / sequence / "transforms.yaml").read_text())
    q, t = data["os1_cloud_node-pylon_camera_node"]["q"], data["os1_cloud_node-pylon_camera_node"]["t"]
    return Rotation.from_quat([q["x"], q["y"], q["z"], q["w"]]).as_matrix(), np.array([t["x"], t["y"], t["z"]])


def trajectory(poses, R, t, length=20):
    ground = poses[:, :, :3] @ foot + poses[:, :, 3]
    along = np.cumsum(np.linalg.norm(np.diff(ground, axis=0, prepend=ground[:1]), axis=1))
    local = (ground[along < length] - poses[0, :, 3]) @ poses[0, :, :3]
    camera = (local - t) @ R
    camera = camera[camera[:, 2] > 1]
    return cx + fx * camera[:, 0] / camera[:, 2], cy + fy * camera[:, 1] / camera[:, 2]


def to_ground(u, v):
    x = fy * height / (v - horizon)
    return x, (cx - u) * x / fx


def to_cell(x, y):
    return int((far - x) // cell), int((side - y) // cell)


def to_metres(r, c):
    return far - (r + 0.5) * cell, side - (c + 0.5) * cell


def goal_from_poses(poses, R, t):
    goal = None
    for x, y in zip(*to_ground(*trajectory(poses, R, t))):
        r, c = to_cell(x, y)
        if near < x < far and abs(y) < side and visible[r, c]:
            goal = (r, c)
    return goal


def preprocess(frame):
    return eval_transform(image=frame)["image"].unsqueeze(0).to(device)


def infer(model, x):
    with torch.no_grad(), torch.autocast(device, dtype=torch.float16):
        return model(x)


def to_mask(logits, shape):
    logits = F.interpolate(logits.float(), size=shape, mode="bilinear")
    return logits.argmax(1)[0].byte().cpu().numpy()


def to_bev(mask):
    bev = np.full((rows, cols), 255, dtype=np.uint8)
    bev[inside] = mask[v[inside], u[inside]]
    return bev


def to_cost(bev):
    return cost_table[bev]


def with_clearance(cost):
    return np.where(distance_transform_edt(np.isfinite(cost)) > clearance, cost, np.inf)


def extend(cost):
    return np.vstack([cost, np.full((blind, cols), cost_table[2])])


def plan(cost, goal):
    if goal is None:
        return None
    cost = with_clearance(extend(cost))
    cost = cost + away / distance_transform_edt(np.isfinite(cost)).clip(1)
    graph = nx.Graph()
    for r, c in np.argwhere(np.isfinite(cost)).tolist():
        for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            r2, c2 = r + dr, c + dc
            if r2 < len(cost) and 0 <= c2 < cols and np.isfinite(cost[r2, c2]):
                graph.add_edge((r, c), (r2, c2), weight=cell * np.hypot(dr, dc) * (cost[r, c] + cost[r2, c2]) / 2)
        if cell * np.hypot(r - goal[0], c - goal[1]) <= tolerance:
            graph.add_edge((r, c), "goal", weight=0)
    distance = lambda a, b: 0 if a == "goal" else max(cell * np.hypot(a[0] - goal[0], a[1] - goal[1]) - tolerance, 0)
    try:
        return nx.astar_path(graph, (len(cost) - 1, cols // 2), "goal", heuristic=distance, weight="weight")[:-1]
    except (nx.NodeNotFound, nx.NetworkXNoPath):
        return None


def to_occupancy(bev, cost):
    occupancy = occupancy_table[bev]
    occupancy[np.isfinite(cost) & np.isinf(with_clearance(cost))] = 99
    return occupancy
