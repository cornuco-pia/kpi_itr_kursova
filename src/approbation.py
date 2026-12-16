import numpy as np
import torch
from PIL import Image

from data_preparation import frames_dir, groups_dir, splits_dir
from model_training import build_model, checkpoints_dir
from robot_cycle import (cell, extend, goal_from_poses, infer, plan, preprocess, read_camera_from_lidar, read_poses, rows, to_bev,
                         to_cost, to_mask, with_clearance)

scenarios = {
    "1. трав'яне поле": ("00001", 0, 99),
    "2. ґрунтова дорога з калюжами": ("00000", 100, 199),
    "3. колія між кущами": ("00002", 2559, 2658),
}
final_runs = {
    "U-Net-R18": ["unet_r18_2026-12-14_03-30", "unet_r18_2026-12-14_06-01"],
    "SegFormer-B0": ["segformer_b0_2026-12-14_04-04", "segformer_b0_2026-12-14_07-10"],
    "SegFormer-B2": ["segformer_b2_2026-12-14_00-37", "segformer_b2_2026-12-14_05-29"],
}
weights = {4: 0.6, 5: 0.3, 0: 0.1}


def scenario_frames(sequence, first, last):
    poses, (R, t) = read_poses(sequence), read_camera_from_lidar(sequence)
    frames = []
    for name in sorted((splits_dir / "test.txt").read_text().split()):
        i = int(name.split("/")[1][5:11])
        if name.startswith(sequence) and first <= i <= last:
            gt_bev = to_bev(np.array(Image.open(groups_dir / name)))
            goal = goal_from_poses(poses[i:], R, t)
            frames.append((name, gt_bev, goal, plan(to_cost(gt_bev), goal)))
    return frames


def model_costs(run, names):
    model = build_model(run.rsplit("_", 2)[0])
    model.load_state_dict(torch.load(checkpoints_dir / f"{run}.pt"))
    model.eval()
    costs = []
    for name in names:
        frame = np.array(Image.open((frames_dir / name).with_suffix(".jpg")))
        costs.append(to_cost(to_bev(to_mask(infer(model, preprocess(frame)), frame.shape[:2]))))
    return costs


def path_cost(path, cost):
    return sum(cell * np.hypot(r2 - r1, c2 - c1) * (cost[r1, c1] + cost[r2, c2]) / 2 for (r1, c1), (r2, c2) in zip(path, path[1:]))


def judge(route, best, gt_bev):
    if route is None:
        return {"outcome": "правильна зупинка" if best is None else "хибна зупинка"}
    worst = max({int(gt_bev[r, c]) for r, c in route if r < rows} & weights.keys(), key=weights.get, default=None)
    if worst is not None or best is None:
        return {"outcome": "небезпечний", "worst": worst}
    gt_cost = extend(to_cost(gt_bev))
    safe = with_clearance(gt_cost)
    close = any(np.isinf(safe[r, c]) for r, c in route)
    overpay = None if close else path_cost(route, gt_cost) / path_cost(best, gt_cost) - 1
    return {"outcome": "успішний", "close": close, "overpay": overpay}
