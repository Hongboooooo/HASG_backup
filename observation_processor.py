import os

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo, PointCloud2
from nav_msgs.msg import OccupancyGrid
import numpy as np
import cv2
from cv_bridge import CvBridge
import time

import sensor_msgs_py.point_cloud2 as pc2
from message_filters import ApproximateTimeSynchronizer, Subscriber

import tf2_ros
from geometry_msgs.msg import TransformStamped, Point, PointStamped, PoseStamped
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from tf2_ros import TransformException
from std_msgs.msg import Header
from sensor_msgs.msg import PointCloud2, PointField

import argparse
from types import SimpleNamespace
import yaml
import torch
import sys
import traceback

from concurrent.futures import ThreadPoolExecutor
from visualization_msgs.msg import Marker, MarkerArray
from grounded_sam2_tracking_baseline import IncrementalObjectTracker
import colorsys
from scipy.spatial.transform import Rotation
from scipy.ndimage import binary_erosion
from sklearn.cluster import DBSCAN
from skimage.morphology import binary_dilation, disk
import open3d as o3d
from scipy.spatial import KDTree
from dynamic_scene_graph import DynamicSceneGraph

from pathlib import Path
from boxmot import BoostTrack
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn_v2,
    FasterRCNN_ResNet50_FPN_V2_Weights as Weights
)

from boxmot import StrongSort
import colorsys, hashlib

import cv2 as cv


class ObservationSubscriber(Node):
    def __init__(self):
        super().__init__('observation_processor')

        print("start initializing ObservationSubscriber")
        
        # 创建消息过滤器订阅者
        rgb_sub = Subscriber(self, Image, '/sim_image')
        depth_sub = Subscriber(self, Image, '/sim_depth')

        # TF2相关初始化
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # 创建近似时间同步器 (队列大小10，时间差0.01秒)
        self.ts = ApproximateTimeSynchronizer(
            [rgb_sub, depth_sub],
            queue_size=10,
            slop=0.01)  # 允许的时间差(秒)
        self.ts.registerCallback(self.sync_callback)
        
        # 单独订阅相机信息
        self.subscribe_info = self.create_subscription(CameraInfo, '/camera_info', self.camera_info_callback, 10) # 10 means save latest 10 data in the queue
        
        # 订阅障碍图
        # self.subscribe_map = self.create_subscription(OccupancyGrid, '/map', self.map_callback, 10)

        # self.subscribe_nav_map = self.create_subscription(OccupancyGrid, '/global_costmap/costmap', self.nav_map_callback, 10)

        # 创建点云发布者
        self.publish_cloud = self.create_publisher(PointCloud2, '/point_cloud', 10)

        self.publish_inst_cloud = self.create_publisher(PointCloud2, '/instance_point_cloud', 10)

        self.publish_cloud_gt = self.create_publisher(PointCloud2, '/point_cloud_gt', 10)

        # 创建标签发布
        self.publish_node_labels = self.create_publisher(MarkerArray, '/scene_graph_node_labels', 10)

        self.publish_edge_labels = self.create_publisher(MarkerArray, '/scene_graph_edge_labels', 10)

        self.publish_edge_arrows = self.create_publisher(MarkerArray, '/scene_graph_edge_arrows', 10)
        
        self.publish_bbox = self.create_publisher(MarkerArray, '/bounding_box', 10)

        self.publish_goal_visiualize = self.create_publisher(PointStamped, "/point_goal", 10)

        # publish long-term goal position
        self.publish_goal_nav2 = self.create_publisher(PoseStamped, '/goal_pose', 10)

        # publich success
        self.publish_success = self.create_publisher(Marker, '/success_word', 10)

        
        
        self.bridge = CvBridge()
        self.last_time = time.time()
        self.camera_info_received = False
    # set scene graph

        self.step = 0
        self.observation_step = 0
        self.initialize = True

        self.updata_interval = 50
        self.long_term_goal = [1,1]
        self.goal = [0,0]
        self.found_object = False
        self.object_goal = [0,0]
        self.object_goal_center = [0,0,0]
        self.object_goal_extent = [0,0,0]

        self.mask_erosion_depth = 1
        self.pc_altitude_threshold = 0.01

        self.goal_distance = 0
        self.success = False
        self.available_range = 1.5
        self.observation_update_interval = 0.1
        self.world_frame = "map"
        self.camera_frame = "cam"

        self.rgb_height = 360
        self.rgb_weight = 640
        
        # Parameter settings
        self.output_dir = "./outputs/isaacsim/"
        self.detection_prompt = "person. chair. table. refrigerator. display screen."
        self.dynamic_scene_graph = DynamicSceneGraph()

        os.makedirs(self.output_dir, exist_ok=True)

        self.processor = ThreadPoolExecutor(max_workers=1)

        print("done initialize ObservationSubscriber")

    def publish_nav_goal(self, nav_goal):
        msg = PointStamped()
        msg.header.frame_id = self.world_frame
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.point.x = float(nav_goal[0])
        msg.point.y = float(nav_goal[1])
        msg.point.z = 0.1
        self.publish_goal_visiualize.publish(msg)
    
        goal_msg = PoseStamped()
        goal_msg.header.frame_id = self.world_frame
        goal_msg.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.position.x = float(nav_goal[0])
        goal_msg.pose.position.y = float(nav_goal[1])
        goal_msg.pose.position.z = 0.0
        goal_msg.pose.orientation.x = 0.0
        goal_msg.pose.orientation.y = 0.0
        goal_msg.pose.orientation.z = 0.0
        goal_msg.pose.orientation.w = 1.0
        self.publish_goal_nav2.publish(goal_msg)

    def publish_success_word(self, position):
        marker_n = Marker()
        marker_n.header = Header(frame_id=self.world_frame, stamp=self.get_clock().now().to_msg())
        marker_n.ns = "success_label"
        marker_n.id = 0
        marker_n.type = Marker.TEXT_VIEW_FACING
        marker_n.action = Marker.ADD
        marker_n.pose.position.x = float(position[0])
        marker_n.pose.position.y = float(position[1])
        marker_n.pose.position.z = float(position[2]) + 1.6
        marker_n.scale.z = 0.3  # 文本大小
        marker_n.color.a = 1.0
        marker_n.color.r = float(240/255)
        marker_n.color.g = float(69/255)
        marker_n.color.b = float(115/255)
        marker_n.text = "Found_Object!"
        self.publish_success.publish(marker_n)

    def get_color_from_id(self, obj_id, saturation=0.9, value=0.9, max_hue=360):
        """
        根据整数ID生成唯一的RGB颜色（基于HSV空间）
        
        参数:
            obj_id: 整数ID（如物体类别ID或实例ID）
            saturation: 饱和度（0-1，默认0.9）
            value: 亮度（0-1，默认0.9）
            max_hue: 色相最大值（默认360，支持全色彩范围）
        
        返回:
            (R, G, B): 0-255范围的整数元组
        """
        # 通过质数哈希确保色相分布均匀
        hue = (obj_id * 31) % max_hue  # 31是质数，避免周期性重复
        r, g, b = colorsys.hsv_to_rgb(hue / max_hue, saturation, value)
        return np.array([r, g, b])
    
    def get_color_from_string(self, text, saturation=0.9, value=0.9, max_hue=360):
        """
        根据字符串生成唯一的RGB颜色（基于HSV空间）
        
        参数:
            text: 输入字符串
            saturation: 饱和度（0-1，默认0.9）
            value: 亮度（0-1，默认0.9）
            max_hue: 色相最大值（默认360，支持全色彩范围）
        
        返回:
            (R, G, B): 0-255范围的整数元组
        """
        # 将字符串转换为哈希值，确保均匀分布
        import hashlib
        
        # 使用MD5哈希生成均匀分布的整数
        hash_obj = hashlib.md5(text.encode('utf-8'))
        hash_int = int(hash_obj.hexdigest(), 16)  # 将哈希转换为大整数
        
        # 使用哈希值生成色相（取模确保在max_hue范围内）
        hue = hash_int % max_hue
        
        # 转换为RGB
        r, g, b = colorsys.hsv_to_rgb(hue / max_hue, saturation, value)
        return int(r * 255), int(g * 255), int(b * 255)
        
    def sync_callback(self, rgb_msg, depth_msg):
        """同步处理RGB和深度图像的回调函数"""
        current_time = time.time()
        self.observation_step = 0

        # if current_time - self.last_time >= self.observation_update_interval and self.camera_info_received:
            
        # 获取图像时间戳
        depth_time = depth_msg.header.stamp
        # 处理RGB图像
        cv_rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='rgb8')
        # 处理深度图像
        depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        # print("depth:", type(depth), depth.shape, depth.dtype)
        local_step = self.observation_step % self.updata_interval
        try: 
            # self.get_logger().info(
            #     f"depth_time={depth_time.sec}.{depth_time.nanosec}, "
            #     f"buffer_latest={self.tf_buffer.get_latest_common_time(self.world_frame, self.camera_frame)}"
            # )

            # 获取从world到camera的变换
            transform = self.tf_buffer.lookup_transform(
                self.world_frame,  # 目标坐标系
                self.camera_frame,  # 源坐标系
                depth_time,  # 使用图像时间戳
                timeout=rclpy.duration.Duration(seconds=0.01))
            translation = transform.transform.translation
            rotation = transform.transform.rotation
            observations_translation = [translation.x, translation.y, translation.z]
            observations_rotation = [rotation.x, rotation.y, rotation.z, rotation.w]

            # transform_foot = self.tf_buffer.lookup_transform(
            #     self.world_frame,  # 目标坐标系
            #     'base_link',  # 源坐标系
            #     depth_time,  # 使用图像时间戳
            #     timeout=rclpy.duration.Duration(seconds=0.01))
            # translation_foot = transform_foot.transform.translation
            # rotation_foot = transform_foot.transform.rotation
            # observations_translation_foot = [translation_foot.x, translation_foot.y, translation_foot.z]
            # observations_rotation_foot = [rotation_foot.x, rotation_foot.y, rotation_foot.z, rotation_foot.w]

            # Gather observations
            observations_isaacsim = {}
            observations_isaacsim['rgb'] = cv_rgb.astype(np.uint8)
            observations_isaacsim['depth'] = depth
            observations_isaacsim['transl'] = observations_translation
            observations_isaacsim['quat'] = observations_rotation
            # observations_isaacsim['transl_foot'] = observations_translation_foot
            # observations_isaacsim['quat_foot'] = observations_rotation_foot
            observations_isaacsim['fx'] = self.fx
            observations_isaacsim['fy'] = self.fy
            observations_isaacsim['cx'] = self.cx
            observations_isaacsim['cy'] = self.cy
            # observations_isaacsim['rgb_header'] = rgb_msg.header 

            # self.rgb_height, self.rgb_weight = cv_rgb.shape[0], cv_rgb.shape[1]

            self.processor.submit(self._async_processor, observations_isaacsim)

            # print("submit speed:", current_time - self.last_time)

        except Exception as e:
            self.get_logger().error(f'Error in sync processing: {str(e)}')            

        self.observation_step += 1
        self.last_time = current_time
            

    def camera_info_callback(self, msg):
        if not self.camera_info_received:
            self.fx = msg.k[0]
            self.fy = msg.k[4]
            self.cx = msg.k[2]
            self.cy = msg.k[5]
            print(f"self.fx: {self.fx} self.fy: {self.fy} self.cx: {self.cx} self.cy: {self.cy}")
            self.camera_info_received = True
            self.get_logger().info('Camera info received.')
    
    def combine_point_clouds(self, clouds):
        """合并多个点云为一个"""
        merged_points = np.concatenate([c[0] for c in clouds])
        merged_colors = np.concatenate([c[1] for c in clouds])
        return self.create_colored_point_cloud_from_arrays(merged_points, merged_colors, self.world_frame)
    
    def create_colored_point_cloud_from_arrays(self, points, colors, frame_id):
        """从numpy数组创建带颜色的PointCloud2消息(使用RGB打包)"""
        msg = PointCloud2()
        msg.header = Header(frame_id=frame_id, stamp=self.get_clock().now().to_msg())
        
        # 设置字段 (XYZ + 打包的RGB)
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1)  # 注意这里是FLOAT32
        ]
        
        msg.is_bigendian = False
        msg.point_step = 16  # 4(x) + 4(y) + 4(z) + 4(rgb)
        msg.row_step = msg.point_step * len(points)
        msg.is_dense = True
        
        # 创建结构化数组
        dtype = np.dtype([
            ('x', np.float32),
            ('y', np.float32),
            ('z', np.float32),
            ('rgb', np.float32)
        ])
        
        data = np.zeros(len(points), dtype=dtype)
        data['x'] = points[:, 0]
        data['y'] = points[:, 1]
        data['z'] = points[:, 2]
        
        # 将RGB颜色打包到float32中
        # 格式：0x00RRGGBB (小端序)
        packed_colors = ((colors[:, 0].astype(np.uint32) << 16) |  # R移到高位
                         (colors[:, 1].astype(np.uint32) << 8) |     # G移到中位
                         (colors[:, 2].astype(np.uint32)))
        
        # 将打包的颜色解释为float32
        data['rgb'] = packed_colors.view(np.float32)
        
        msg.data = data.tobytes()
        msg.height = 1
        msg.width = len(points)
        
        return msg
    
    def construct_bbox(self, id, position, extention, on_sight, targeted):
        # 假设输入：
        cx, cy, cz = position[0], position[1], position[2]     # 中心点
        dx, dy, dz = extention[0], extention[1], extention[2]     # 尺寸

        # 计算 8 个角点
        hx, hy, hz = dx / 2, dy / 2, dz / 2
        corners = [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ]

        # 定义连线的角点对 (共12条线，24个点)
        lines = [
            (0, 1), (1, 2), (2, 3), (3, 0),  # bottom
            (4, 5), (5, 6), (6, 7), (7, 4),  # top
            (0, 4), (1, 5), (2, 6), (3, 7)   # vertical edges
        ]

        marker = Marker()
        marker.header.frame_id = self.world_frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "bbox"
        marker.id = id
        marker.type = Marker.LINE_LIST
        marker.action = Marker.ADD
        marker.scale.x = 0.01  # 线条粗细

        # 设置颜色
        if on_sight == 1:
            marker.color.r = 0.0
            marker.color.g = 0.0
            marker.color.b = 1.0
            marker.color.a = 1.0
        else:
            marker.color.r = 0.0
            marker.color.g = 1.0
            marker.color.b = 0.0
            marker.color.a = 1.0
        if targeted:
            marker.color.r = 1.0
            marker.color.g = 0.0
            marker.color.b = 0.0
            marker.color.a = 1.0

        # 添加所有点
        for i1, i2 in lines:
            pt1 = Point(x=corners[i1][0], y=corners[i1][1], z=corners[i1][2])
            pt2 = Point(x=corners[i2][0], y=corners[i2][1], z=corners[i2][2])
            marker.points.append(pt1)
            marker.points.append(pt2)

        return marker
    
    def combine_bbox(self, bbox_list):
        bbox_array = MarkerArray()
        for idx in range(len(bbox_list)):
            bbox_array.markers.append(self.construct_bbox(idx, bbox_list[idx][0], bbox_list[idx][1], bbox_list[idx][2], bbox_list[idx][3]))
        return bbox_array
    
    def make_label_node(self, obj_id, box_center, box_extent, id, color=(1.0,1.0,1.0,1.0)):
        label_n = Marker()
        label_n.header = Header(frame_id=self.world_frame, stamp=self.get_clock().now().to_msg())
        label_n.ns = "node_labels"
        label_n.id = obj_id
        label_n.type = Marker.TEXT_VIEW_FACING
        label_n.action = Marker.ADD
        label_n.pose.position.x = float(box_center[0])
        label_n.pose.position.y = float(box_center[1])
        label_n.pose.position.z = float(box_center[2]) + float(box_extent[2]) * 0.5  + 0.2
        label_n.scale.z = 0.2  # 文本大小
        label_n.color.r = color[0]
        label_n.color.g = color[1]
        label_n.color.b = color[2]
        label_n.color.a = color[3]
        label_n.text = f"{id}".strip().replace(' ', '_')
        return label_n
    
    def make_label_edge(self, e_id, edge_start_end, edge_touch_end, edge_relation):
        label_e = Marker()
        label_e.header = Header(frame_id=self.world_frame, stamp=self.get_clock().now().to_msg())
        label_e.ns = "edge_labels"
        label_e.id = e_id
        label_e.type = Marker.TEXT_VIEW_FACING
        label_e.action = Marker.ADD
        label_e.pose.position.x = (float(edge_start_end[0]) + float(edge_touch_end[0])) / 2
        label_e.pose.position.y = (float(edge_start_end[1]) + float(edge_touch_end[1])) / 2
        label_e.pose.position.z = (float(edge_start_end[2]) + float(edge_touch_end[2])) / 2
        label_e.scale.z = 0.1  # 文本大小
        label_e.color.a = 1.0
        label_e.color.r = 1.0
        label_e.color.g = 0.5
        label_e.color.b = 0.5
        label_e.text = edge_relation.strip().replace(' ', '_')
        return label_e
    
    def make_arrow_edge(self, idx, start_end, touch_end):
        arrow_e = Marker()
        arrow_e.header = Header(frame_id=self.world_frame, stamp=self.get_clock().now().to_msg())
        arrow_e.ns = "edge_arrows"
        arrow_e.id = idx
        arrow_e.type = Marker.ARROW
        arrow_e.action = Marker.ADD
        # 设置起点和终点
        start_point = Point(x=float(start_end[0]), y=float(start_end[1]), z=float(start_end[2]))
        end_point = Point(x=float(touch_end[0]), y=float(touch_end[1]), z=float(touch_end[2]))
        arrow_e.points = [start_point, end_point]
        # 设置外观
        arrow_e.scale.x = 0.05  # 杆直径
        arrow_e.scale.y = 0.1   # 箭头头直径
        arrow_e.color.a = 0.2    # 透明度
        arrow_e.color.r = 1.0    # 红色
        arrow_e.color.g = 0.75
        arrow_e.color.b = 0.75
        return arrow_e
    
    def clean_marker(self):
        clear_msg = MarkerArray()
        marker = Marker()
        marker.action = Marker.DELETEALL
        clear_msg.markers.append(marker)
        return clear_msg

    def visualize_dynamic_scene_graph(self, observation_count, play_cycle, target_object):
        bbox_list = []
        inst_pcld_list = []
        node_labels_array = MarkerArray()
        edge_arrows_array = MarkerArray()
        edge_labels_array = MarkerArray()

        cycle_count = observation_count % play_cycle

        persons_amount = len(self.dynamic_scene_graph.persons)
        objects_amount = len(self.dynamic_scene_graph.objects)

        # print("cycle_count:", cycle_count)

        for pi, person in enumerate(self.dynamic_scene_graph.persons):

            last_observation_idx = person["image_idx"][-1]
            if last_observation_idx == observation_count:
                person_bbox_center = person["aabbox"][last_observation_idx][:3]
                person_bbox_extent = person["aabbox"][last_observation_idx][3:]
                person_point_cloud = person["point_cloud"][last_observation_idx]

                bbox_list.append((np.asarray(person_bbox_center), np.asarray(person_bbox_extent), 0, False))

                pid = person["id"]

                inst_colors = np.tile(self.get_color_from_string(f"person_{pid}"), (person_point_cloud.shape[0], 1)) * 255
                inst_pcld_list.append((person_point_cloud, inst_colors))
                
                person_color = (1.0,1.0,1.0,1.0)
                if "speed" in person:
                    pspeed = person["speed"]
                    if pspeed > 0.1:
                        person_color = (1.0,145/255,50/255,1.0)
                
                label_n = self.make_label_node(pi, person_bbox_center, person_bbox_extent, f"person_{pid}", color=person_color)
                node_labels_array.markers.append(label_n)

        for oi, obj in enumerate(self.dynamic_scene_graph.objects):

            obj_bbox_center = obj["aabbox"][:3]
            obj_bbox_extent = obj["aabbox"][3:]
            obj_point_cloud = obj["point_cloud"][max(obj["point_cloud"].keys())]
            
            if obj["id"] == target_object:
                print(f"<<--<< Target Object Position >>-->> {obj_bbox_center} | extent >>-->> {obj_bbox_extent}")
                print("persons_amount:", persons_amount)
                bbox_list.append((np.asarray(obj_bbox_center), np.asarray(obj_bbox_extent), 0, True))

            else:
                bbox_list.append((np.asarray(obj_bbox_center), np.asarray(obj_bbox_extent), 0, False))

            inst_colors = np.tile(self.get_color_from_string(obj["id"]), (obj_point_cloud.shape[0], 1)) * 255
            inst_pcld_list.append((obj_point_cloud, inst_colors))

            object_color = (1.0, 1.0, 1.0, 1.0)
            if observation_count in obj["touch_speed"]:
                ospeed = obj["touch_speed"][observation_count]
                if ospeed.any() != 0:
                    object_color = (1.0,145/255,50/255,1.0)
            
            label_n = self.make_label_node(oi+persons_amount, obj_bbox_center, obj_bbox_extent, obj["id"], color=object_color)
            node_labels_array.markers.append(label_n)

        for ei, edge in enumerate(self.dynamic_scene_graph.edges):

            edge_start_end = edge["start_end"]
            edge_touch_end = edge["touch_end"]
            edge_relation = edge["relation"]

            label_e = self.make_label_edge(ei+persons_amount+objects_amount, edge_start_end, edge_touch_end, edge_relation)
            arrow_e = self.make_arrow_edge(ei, edge_start_end, edge_touch_end)
            
            edge_labels_array.markers.append(label_e)
            edge_arrows_array.markers.append(arrow_e)


        # self.tracker.save_current_state(output_dir=self.output_dir, raw_image=rgb)

        if inst_pcld_list:
            merged_inst_cloud = self.combine_point_clouds(inst_pcld_list)
            self.publish_inst_cloud.publish(merged_inst_cloud)

        if bbox_list:
            merged_bbox = self.combine_bbox(bbox_list)
            self.publish_bbox.publish(merged_bbox)

        if len(node_labels_array.markers) > 0:
            self.publish_node_labels.publish(node_labels_array)
        else:
            self.publish_node_labels.publish(self.clean_marker())

        if len(edge_labels_array.markers) > 0:
            self.publish_edge_labels.publish(edge_labels_array)
        else:
            # 发送空数组来清除之前的markers
            self.publish_edge_labels.publish(self.clean_marker())

        if len(edge_arrows_array.markers) > 0:
            self.publish_edge_arrows.publish(edge_arrows_array)
        else:
            self.publish_edge_arrows.publish(self.clean_marker())



    def _async_processor(self, observations):

        try:

            observation_count, play_cycle = self.dynamic_scene_graph.build_dynamic_scene_graph(observations)

            self.visualize_dynamic_scene_graph(observation_count, play_cycle, "jar_1")

            self.step += 1

        except Exception as e:
            self.get_logger().error(f"Error initializing mapping: {str(e)}")
            self.get_logger().error(traceback.format_exc())
            return

def main(args=None):

    rclpy.init(args=args)
    print("start initialize subscriber")
    observation_subscriber = ObservationSubscriber()
    print("done initialize subscriber")
    rclpy.spin(observation_subscriber)
    observation_subscriber.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()