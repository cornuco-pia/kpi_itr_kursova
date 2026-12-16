import argparse
import time

import numpy as np
import rclpy
import torch
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image
from tf2_ros import StaticTransformBroadcaster

from model_training import build_model
from robot_cycle import (camera, cell, cols, goal_from_poses, infer, near, palette, plan, preprocess, read_camera_from_lidar, read_poses,
                         rows, side, to_bev, to_cell, to_cost, to_mask, to_metres, to_occupancy)


def to_image(rgb, stamp, frame_id):
    msg = Image(height=rgb.shape[0], width=rgb.shape[1], encoding="rgb8", step=rgb.shape[1] * 3, data=rgb.tobytes())
    msg.header.stamp, msg.header.frame_id = stamp, frame_id
    return msg


def to_pose(r, c, header):
    msg = PoseStamped(header=header)
    msg.pose.position.x, msg.pose.position.y = to_metres(r, c)
    msg.pose.orientation.w = 1.0
    return msg


def to_costmap(occupancy, header):
    msg = OccupancyGrid(header=header)
    msg.info.resolution = cell
    msg.info.width, msg.info.height = rows, cols
    msg.info.origin.position.x, msg.info.origin.position.y = near, -side
    msg.info.origin.orientation.w = 1.0
    msg.data = occupancy[::-1, ::-1].T.flatten().tolist()
    return msg


def to_path(path, header):
    return Path(header=header, poses=[to_pose(r, c, header) for r, c in path or []])


class Camera(Node):
    def __init__(self, sequence, start):
        super().__init__("camera")
        self.sequence, self.start = sequence, start
        self.frames = camera(sequence, start)
        self.poses = read_poses(sequence)
        self.R, self.t = read_camera_from_lidar(sequence)
        self.image_publisher = self.create_publisher(Image, "/camera/image_raw", 10)
        self.goal_publisher = self.create_publisher(PoseStamped, "/goal_pose", 10)
        self.broadcaster = StaticTransformBroadcaster(self)
        transform = TransformStamped()
        transform.header.frame_id, transform.child_frame_id = "map", "base_link"
        transform.transform.rotation.w = 1.0
        self.broadcaster.sendTransform(transform)
        self.create_timer(0.1, self.publish)

    def publish(self):
        item = next(self.frames, None)
        if item is None:
            self.frames = camera(self.sequence, self.start)
            item = next(self.frames)
        i, frame = item
        stamp = self.get_clock().now().to_msg()
        self.image_publisher.publish(to_image(frame, stamp, "camera"))
        goal = goal_from_poses(self.poses[i:], self.R, self.t)
        if goal is not None:
            pose = to_pose(*goal, PoseStamped().header)
            pose.header.stamp, pose.header.frame_id = stamp, "base_link"
            self.goal_publisher.publish(pose)


class Traversability(Node):
    def __init__(self, checkpoint, model):
        super().__init__("traversability")
        self.model = build_model(model)
        self.model.load_state_dict(torch.load(checkpoint))
        self.model.eval()
        self.goal = None
        self.goal_stamp = None
        self.overlay_publisher = self.create_publisher(Image, "/traversability/overlay", 10)
        self.costmap_publisher = self.create_publisher(OccupancyGrid, "/traversability/costmap", 10)
        self.path_publisher = self.create_publisher(Path, "/traversability/path", 10)
        self.create_subscription(PoseStamped, "/goal_pose", self.on_goal, 10)
        self.create_subscription(Image, "/camera/image_raw", self.on_image, 10)

    def on_goal(self, msg):
        self.goal = to_cell(msg.pose.position.x, msg.pose.position.y)
        self.goal_stamp = msg.header.stamp

    def on_image(self, msg):
        began = time.perf_counter()
        frame = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        mask = to_mask(infer(self.model, preprocess(frame)), frame.shape[:2])
        bev = to_bev(mask)
        cost = to_cost(bev)
        path = plan(cost, self.goal if self.goal_stamp == msg.header.stamp else None)
        header = PoseStamped().header
        header.stamp, header.frame_id = msg.header.stamp, "base_link"
        self.overlay_publisher.publish(to_image(frame // 2 + palette[mask] // 2, msg.header.stamp, "camera"))
        self.costmap_publisher.publish(to_costmap(to_occupancy(bev, cost), header))
        self.path_publisher.publish(to_path(path, header))
        self.get_logger().info(f"{1000 * (time.perf_counter() - began):.0f} мс, маршрут {'є' if path else 'немає'}")


def main(checkpoint, model, sequence, start):
    rclpy.init()
    executor = SingleThreadedExecutor()
    executor.add_node(Camera(sequence, start))
    executor.add_node(Traversability(checkpoint, model))
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--model", default="segformer_b0")
    parser.add_argument("--sequence", default="00002")
    parser.add_argument("--start", type=int, default=2159)
    args = parser.parse_args()
    main(args.checkpoint, args.model, args.sequence, args.start)
