#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped
import numpy as np
import os

class NpyPointPublisher(Node):
    def __init__(self):
        super().__init__('npy_point_publisher')

        npy_path = "./outputs/target_object_position.npy"

        if not os.path.exists(npy_path):
            self.get_logger().error(f"NPY file not found: {npy_path}")
            exit(1)

        # Load npy file
        points = np.load(npy_path)

        # Normalize to shape (3,)
        if points.ndim == 1 and points.shape[0] == 3:
            self.point = points
        elif points.ndim == 2 and points.shape[1] == 3:
            self.point = points[0]         # use first
        else:
            self.get_logger().error(f"Invalid NPY shape: {points.shape}")
            exit(1)

        self.get_logger().info(f"Loaded point: {self.point}")

        # Publisher
        self.publisher = self.create_publisher(PointStamped, '/target_point', 10)

        # Timer interval: publish once per second
        self.timer = self.create_timer(1.0, self.publish_point)

    def publish_point(self):
        msg = PointStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"

        msg.point.x = float(self.point[0])
        msg.point.y = float(self.point[1])
        msg.point.z = float(self.point[2])

        self.publisher.publish(msg)
        self.get_logger().info(f"Published point: {msg.point}")


def main(args=None):
    rclpy.init(args=args)
    node = NpyPointPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
