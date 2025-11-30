import os

import torch
import torch.nn.functional as F

import numpy as np

import time

import cv2
import traceback

from grounded_sam2_tracking_chain_link import IncrementalObjectTracker

from scipy.spatial.transform import Rotation
# from scipy.ndimage import binary_erosion
# from sklearn.cluster import DBSCAN
# from skimage.morphology import binary_dilation, disk
import open3d as o3d
from scipy.spatial import KDTree

# from io import BytesIO
from openai import OpenAI
# import base64

from PIL import Image

import shutil

import pickle

import json
from datetime import datetime
from typing import Dict, List, Tuple

from multi_process_query import VLMModule
from cuml.cluster import DBSCAN as cuDBSCAN
import cupy as cp

class DynamicSceneGraph():
    def __init__(self):
        # super().__init__('observation_processor')
    # set scene graph

        self.observation_step = 0
        self.initialize = True

        self.updata_interval = 20
        self.long_term_goal = [1,1]
        self.goal = [0,0]
        self.found_object = False
        self.object_goal = [0,0]
        self.object_goal_center = [0,0,0]
        self.object_goal_extent = [0,0,0]

        self.mask_erosion_depth = 1
        self.pc_altitude_threshold = 0.01

        self.time_step_size = 0.3
        self.goal_distance = 0
        self.success = False
        self.available_range = 1.5
        self.observation_update_interval = 0.1
        self.world_frame = "map"
        self.camera_frame = "RobotRGBCamera"

        self.rgb_height = 360
        self.rgb_weight = 640
        
        # Parameter settings
        # self.detection_prompt = "person. table. chair. refrigerator. bucket. bin. device. computer. lamp. controller. bag."
        # self.detection_prompt = "person. chair. cup. guitar."
        self.detection_prompt = "person. chair. bottle."
        # self.detection_prompt = "person. chair."
        # self.detection_prompt = "person. cleaning agent."
        # self.detection_prompt = "person."
        self.get_query = "none"

        self.D_sum_time_accu = 0
        self.E_sum_time_accu = 0
        self.G_time_accu = 0
        self.detection_time_accu = 0
        self.total_time_accu = 0

        # 生成随机大质数，减少哈希冲突
        self.P1 = cp.int64(73856093)
        self.P2 = cp.int64(19349663)
        self.P3 = cp.int64(83492791)

        self.objects = []
        self.persons = []
        self.edges = []
        self.interactions = {}
        self.per_count = 0
        self.obj_count = 0
        self.persons_idx_diction = {}
        self.objects_idx_diction = {}
        self.observed_persons = {}
        self.object_tracking_dict = {}
        self.tracking_remove_dict = {}
        self.contact_count_record_matrix = np.zeros((1,1))
        self.contact_count_record_dict = {}
        self.static_active_threshold = 6
        self.static_query_count = 3
        self.static_interaction_extract_threshold = 9
        self.contact_count_ceiling = self.static_active_threshold + self.static_query_count + self.static_interaction_extract_threshold

        self.save_flag = 0
        self.max_total_time = 0

        print("start initializing Grounded SAM2")

        # Initialize the object tracker
        self.tracker = IncrementalObjectTracker(
            grounding_model_id="IDEA-Research/grounding-dino-tiny",
            sam2_model_cfg="configs/sam2.1/sam2.1_hiera_l.yaml",
            sam2_ckpt_path="./checkpoints/sam2.1_hiera_large.pt",
            device="cuda",
            prompt_text="hand.",
            detection_interval=15,
            max_wait_steps=10,
        )
        self.tracker.set_prompt(self.detection_prompt)

        self.llm_name = "gpt-4.1-2025-04-14"
        self.vlm_name = "gpt-4.1-2025-04-14"
        self.api_key = ""
        self.base_url = "https://api.openai.com/v1/"
        self.LLM_client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        self.VLM_client = OpenAI(api_key=self.api_key, base_url=self.base_url)

        # self.processor = ThreadPoolExecutor(max_workers=1)

        # self.img_save_path = f"./outputs/observation/"
        # if os.path.exists(self.img_save_path):
        #     shutil.rmtree(self.img_save_path)
        # os.makedirs(self.img_save_path, exist_ok=True)

        self.scene = "MPMMO-B"
        self.objects_save_path = f"./outputs/{self.scene}/objects/"
        self.persons_save_path = f"./outputs/{self.scene}/persons/"
        self.observations_save_path = f"./outputs/{self.scene}/observations/"
        self.interactions_save_path = f"./outputs/{self.scene}/interactions/"
        os.makedirs(self.objects_save_path, exist_ok=True)
        os.makedirs(self.persons_save_path, exist_ok=True)
        os.makedirs(self.interactions_save_path, exist_ok=True)
        os.makedirs(f"{self.observations_save_path}/mask", exist_ok=True)
        os.makedirs(f"{self.observations_save_path}/rgb", exist_ok=True)
        os.makedirs(f"{self.observations_save_path}/contact", exist_ok=True)

        current_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.interaction_folder_name_with_time = f"interactions_{current_timestamp}"

        self.vlm = VLMModule(num_workers=10)

        print("done initialize Grounded SAM2")
        

    
    def depth_to_pc(self, depth):
        # depth point cloud ground truth
        # 生成点云
        valid = np.isfinite(depth) & (depth > 0)
        v, u = np.nonzero(valid)
        z = depth[v, u]
        x = (u - self.cx) * z / self.fx
        y = (v - self.cy) * z / self.fy
        
        points = np.stack((x, y, z), axis=-1).astype(np.float32)

        return points

    def depth_to_pc_world(self, depth, processed_bool_mask, observations_translation, observations_rotation):
        """
        将深度图转换为世界坐标系下的点云
        
        参数:
            depth: 深度图（H x W，单位与平移向量一致）
            observations_translation: 相机在世界坐标系下的平移 [tx, ty, tz]
            observations_rotation: 相机旋转的四元数 [qx, qy, qz, qw]
        
        返回:
            points_world: 世界坐标系下的点云 (N x 3)
        """

        segmanted_depth = depth.copy()
        segmanted_depth[processed_bool_mask != True] = -100
        # 1. 生成相机坐标系下的点云（原代码）
        valid = np.isfinite(segmanted_depth) & (segmanted_depth > 0)
        v, u = np.nonzero(valid)
        z = segmanted_depth[v, u]
        x = (u - self.cx) * z / self.fx
        y = (v - self.cy) * z / self.fy
        points_camera = np.stack((x, y, z), axis=-1).astype(np.float32)  # (N x 3)

        # 2. 准备变换矩阵
        # 平移向量
        t = np.array(observations_translation).reshape(3, 1)  # (3, 1)
        
        # 四元数转旋转矩阵
        rotation = Rotation.from_quat(observations_rotation)
        R = rotation.as_matrix()  # (3, 3)

        # 3. 相机坐标 → 世界坐标
        # P_world = R @ P_camera + t
        points_world = (R @ points_camera.T + t).T  # (N x 3)

        return points_world
    
    def depth_to_pc_world_torch(self, depth, processed_bool_mask, observations_translation, observations_rotation):
        # 将输入数据转移到GPU（如果可用）
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 1. 处理深度图
        segmanted_depth = torch.from_numpy(depth.copy()).to(device)
        bool_mask_torch = torch.from_numpy(processed_bool_mask).to(device)
        segmanted_depth[~bool_mask_torch] = -100  # 使用布尔索引替代numpy操作
        
        # 2. 生成相机坐标系下的点云
        valid = torch.isfinite(segmanted_depth) & (segmanted_depth > 0)
        v, u = torch.nonzero(valid, as_tuple=True)
        z = segmanted_depth[v, u]
        
        # 预计算相机参数（转换为tensor）
        fx = torch.tensor(self.fx, device=device)
        fy = torch.tensor(self.fy, device=device)
        cx = torch.tensor(self.cx, device=device)
        cy = torch.tensor(self.cy, device=device)
        
        x = (u.float() - cx) * z / fx
        y = (v.float() - cy) * z / fy
        points_camera = torch.stack((x, y, z), dim=-1)  # (N x 3)

        # 3. 准备变换矩阵
        t = torch.tensor(observations_translation, device=device).reshape(3, 1)
        
        # 四元数转旋转矩阵（使用PyTorch实现）
        rotation = torch.tensor(Rotation.from_quat(observations_rotation).as_matrix(), 
                            device=device, dtype=torch.float32)
        
        # 4. 相机坐标 → 世界坐标（批量矩阵乘法）
        points_world = (rotation @ points_camera.T + t).T  # (N x 3)

        return points_world.cpu().numpy()  # 返回CPU上的numpy数组
    
    def process_pointcloud(self, points, caption, min_cluster_size):
        points = points
        points = points[points[:,2]>=self.pc_altitude_threshold]
        if caption == "person":
            # points = self.keep_largest_cluster_dbscan(point_cloud=points, eps=0.05)
            points = self.remove_small_clusters_fast(point_cloud=points, eps=0.05, min_cluster_size=200)
        else:
            points = self.remove_small_clusters_fast(point_cloud=points, eps=0.05, min_cluster_size=min_cluster_size)
            
        
        return points
    
    def keep_largest_cluster_dbscan(self, point_cloud, eps=0.05, min_samples=10):
        """
        高效保留点云中最大的聚类（基于 Open3D 的 DBSCAN）
        
        参数:
            points (np.ndarray): 输入点云，形状 (n, 3)
            eps (float): DBSCAN 的邻域半径
            min_samples (int): 核心点所需的最小邻域点数
        
        返回:
            np.ndarray: 最大聚类的点云，形状 (m, 3)
        """
        # 转为 Open3D 点云
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(point_cloud)
        
        # 执行 DBSCAN 聚类（Open3D 的 C++ 实现）
        labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_samples, print_progress=False))
        
        # 统计聚类大小（排除噪声点 -1）
        valid_labels = labels[labels != -1]
        if len(valid_labels) == 0:
            return point_cloud  # 如果没有聚类，返回原始点云
        
        # 找到最大聚类
        unique_labels, counts = np.unique(valid_labels, return_counts=True)
        largest_label = unique_labels[np.argmax(counts)]
        
        return point_cloud[labels == largest_label]


    def keep_largest_cluster_dbscan_fast(points, eps=0.05, min_samples=10):
        # cuML DBSCAN（运行在 Orin GPU 上）
        clusterer = cuDBSCAN(eps=eps, min_samples=min_samples)
        labels = clusterer.fit_predict(points)

        # 排除噪声点
        valid = labels[labels != -1]
        if len(valid) == 0:
            return points

        # 找最大聚类
        unique, counts = np.unique(valid, return_counts=True)
        largest = unique[np.argmax(counts)]

        return points[labels == largest]


    def remove_small_clusters(self, point_cloud, eps=0.1, min_points=10, min_cluster_size=50):
        """
        删除点云中小于 min_cluster_size 的聚类（基于 DBSCAN）。
        
        参数:
            point_cloud (np.ndarray): 输入点云，形状 (n, 3)。
            eps (float): DBSCAN 的邻域半径。
            min_points (int): 形成聚类的最小点数。
            min_cluster_size (int): 保留的最小聚类尺寸。
        
        返回:
            np.ndarray: 过滤后的点云，形状 (m, 3), m <= n。
        """
        # 将 NumPy 数组转为 Open3D 点云
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(point_cloud)
        
        # 执行 DBSCAN 聚类
        labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
        
        # 统计聚类大小并过滤
        cluster_ids, cluster_sizes = np.unique(labels, return_counts=True)
        valid_clusters = cluster_ids[(cluster_sizes >= min_cluster_size) & (cluster_ids != -1)]  # 排除噪声点 (-1)
        filter_mask = np.isin(labels, valid_clusters)
        
        return point_cloud[filter_mask]
    
    def remove_small_clusters_fast(self, point_cloud, eps=0.05, min_points=10, min_cluster_size=50):
        """
        删除点云中小聚类，基于 cuML GPU DBSCAN（兼容 Jetson）
        """

        # -------- 1. cuML DBSCAN (GPU) --------
        db = cuDBSCAN(eps=eps, min_samples=min_points)

        labels = db.fit_predict(point_cloud)

        # -------- 2. 排除噪声 --------
        cluster_ids, cluster_sizes = np.unique(labels, return_counts=True)

        valid_clusters = cluster_ids[
            (cluster_sizes >= min_cluster_size) &
            (cluster_ids != -1)
        ]

        # -------- 3. 过滤 --------
        filter_mask = np.isin(labels, valid_clusters)
        return point_cloud[filter_mask]
    
    def remove_small_clusters_dynamic_adjust(self, point_cloud, eps=0.1, min_points=10, threshold_ratio=0.1, method='median'):
        """
        高效剔除小聚类，输入输出均为NumPy数组 (n,3)
        
        参数:
            point_cloud (np.ndarray): 输入点云，形状 (n, 3)
            eps (float): DBSCAN邻域半径（单位：米）
            min_points (int): 形成聚类的最小点数
            threshold_ratio (float): 剔除比例（相对于中位数/均值）
            method (str): 阈值计算方式 ('median' 或 'mean')
        
        返回:
            np.ndarray: 过滤后的点云，形状 (m, 3), m <= n
        """
        # 转换为Open3D点云（无需拷贝数据）
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(point_cloud)
        
        # DBSCAN聚类
        labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
        
        # 统计有效聚类（跳过噪声点label=-1）
        valid_labels = labels[labels >= 0]
        if len(valid_labels) == 0:
            return point_cloud  # 无有效聚类时返回原数组
        
        unique_labels, counts = np.unique(valid_labels, return_counts=True)
        
        # 动态计算阈值
        if method == 'median':
            threshold = np.median(counts) * threshold_ratio
        else:  # mean
            threshold = np.mean(counts) * threshold_ratio
        
        # 保留大于阈值的聚类
        valid_clusters = unique_labels[counts > threshold]
        filter_mask = np.isin(labels, valid_clusters)
        
        return point_cloud[filter_mask]
    
    
    def compute_aabb(self, points):
        """
        计算点云的 AABB 中心和长宽高
        :param points: 点云数组，形状 (n, 3)
        :return: (center, width, height, depth)
        """
        min_vals = np.min(points, axis=0)  # 最小值 [x_min, y_min, z_min]
        max_vals = np.max(points, axis=0)  # 最大值 [x_max, y_max, z_max]
        
        center = (min_vals + max_vals) / 2  # 中心 [x_center, y_center, z_center]
        width, height, depth = max_vals - min_vals  # 长宽高
        
        return (center[0], center[1], center[2], width, height, depth)
    
    # def process_mask(self, bool_mask, instance_name, human_mask):
    #     for ei in range(self.mask_erosion_depth):
    #         bool_mask = binary_erosion(bool_mask)
    #     if instance_name != "person":
    #         bool_mask[human_mask==1] = False

    #     return bool_mask
    

    def process_mask(self, bool_mask, instance_name, human_mask):

        mask_tensor = bool_mask.float()
        
        kernel_size = 2 * self.mask_erosion_depth + 1  # 例如depth=1 -> 3x3
        
        # 使用最大池化实现腐蚀操作（腐蚀=最小池化，所以先取反）
        inverted_mask = 1.0 - mask_tensor
        eroded_inverted = F.max_pool2d(
            inverted_mask.unsqueeze(0).unsqueeze(0),  # 添加batch和channel维度
            kernel_size=kernel_size,
            stride=1,
            padding=self.mask_erosion_depth  # 保持输出尺寸不变
        ).squeeze()
        
        # 取反回来得到腐蚀后的mask
        eroded_mask = (1.0 - eroded_inverted) > 0.5
        
        # 处理非人物对象的掩码
        if instance_name != "person":
            human_mask_tensor = human_mask
            eroded_mask[human_mask_tensor == 1] = False
        
        return eroded_mask.cpu().numpy().copy()  # 使用copy()确保独立性

    # def obtain_person_mask(self, frame_masks):
    #     human_mask = np.zeros((self.rgb_height, self.rgb_weight))

    #     for obj_id, obj_info in frame_masks.labels.items():
    #         if obj_info.class_name.strip().lower() == "person":
    #             bool_mask = obj_info.mask.clone().detach().cpu().numpy()
    #             dilated_mask = binary_dilation(bool_mask, footprint=disk(3))
    #             human_mask[dilated_mask] = 1

    #     return human_mask

    def obtain_person_mask(self, frame_masks):
        human_mask = torch.zeros((self.rgb_height, self.rgb_weight), 
                            device='cuda')  # 直接在GPU上创建
        
        for obj_id, obj_info in frame_masks.labels.items():
            if obj_info.class_name.strip().lower() == "person":
                bool_mask = obj_info.mask.clone()  # 已经是CUDA tensor
                dilated_mask = torch.nn.functional.max_pool2d(
                    bool_mask.float().unsqueeze(0).unsqueeze(0), 
                    kernel_size=7,  # 近似disk(3)
                    stride=1, 
                    padding=3
                ).squeeze()
                human_mask[dilated_mask > 0] = 1
        
        return human_mask  # 最后转回CPU numpy数组

    def merge_point_clouds(self, new_points, known_points, dist_threshold=0.05):
        """
        检查两个点云是否匹配（基于距离阈值），若匹配则融合
        new_points: (n1, 3), known_points: (n2, 3)
        返回: 融合后的点云 (n1 + n2, 3) 或 None（不匹配）
        """
        if len(new_points) == 0 or len(known_points) == 0:
            return None
        
        # 检查点云距离（最近邻均值）
        tree = KDTree(known_points)
        dists, _ = tree.query(new_points, k=1)
        mean_dist = np.mean(dists)
        
        if mean_dist < dist_threshold:
            return np.vstack([known_points, new_points])  # 融合
        else:
            return None
        
    def add_new_object(self, detection):
        def_object = {
            "image_idx": [detection[0]],
            "detect_idx": {detection[0]:[detection[1]]},
            "caption": detection[2],
            "id": f"{detection[2]}_{self.obj_count}",
            "point_cloud": {detection[0]:detection[3]},
            "aabbox": detection[4],
            "track_id": detection[5],
            "touch_person": {},
            "touch_speed": {},
        }
        self.objects.append(def_object)
        self.obj_count += 1

    def add_new_person(self, detection):
        print("VVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVVV Add New Person as Node:", detection[5])
        def_person = {
            "image_idx": [detection[0]],
            "detect_idx": {detection[0]:[detection[1]]},
            "caption": detection[2],
            "id": f"{detection[5]}",
            "point_cloud": {detection[0]:detection[3]},
            "aabbox": {detection[0]:detection[4]},
        }
        self.persons.append(def_person)
        self.observed_persons[detection[5]] = self.per_count
        self.per_count += 1
    
    def voxel_downsample(self, points, voxel_size=0.01):
        """
        使用体素网格下采样点云（自动检测 CUDA / CPU）
        :param points: 输入点云 (N,3)，numpy数组
        :param voxel_size: 体素大小 (米)
        :return: 下采样后的点云 (M,3), M <= N
        """
        # 自动检测是否有 CUDA
        if o3d.core.cuda.is_available():
            device = o3d.core.Device("CUDA:0")
        else:
            device = o3d.core.Device("CPU:0")

        # 转换为 Open3D Tensor 并放到对应设备
        points_tensor = o3d.core.Tensor(points, dtype=o3d.core.Dtype.Float32, device=device)

        # 使用 t.geometry.PointCloud (支持 GPU)
        pcd = o3d.t.geometry.PointCloud(points_tensor)

        # 体素下采样
        down_pcd = pcd.voxel_down_sample(voxel_size)

        # 转回 numpy (放回CPU)
        return down_pcd.point["positions"].cpu().numpy()

    def voxel_downsample_cuml_optimized(self, points, voxel_size=0.01):
        """
        优化的 cuML 体素下采样版本
        """
        
        points_gpu = cp.asarray(points, dtype=cp.float32)
        
        # 预计算体素哈希
        voxel_coords = cp.floor(points_gpu / voxel_size).astype(cp.int32)
        
        # 使用质数哈希减少冲突
        primes = cp.array([73856093, 19349663, 83492791], dtype=cp.int64)
        voxel_hash = cp.sum(voxel_coords * primes, axis=1)
        
        # 使用 cupy 的 unique 函数
        _, indices = cp.unique(voxel_hash, return_index=True)
        
        result = points_gpu[indices]
        
        return cp.asnumpy(result)

    def _try_merge_pointcloud(
            self, 
            new_points, 
            known_points, 
            dist_threshold=0.02, 
            min_overlap_ratio=0.3,
            keep_size = 1000,
        ):
        if len(new_points) == 0 or len(known_points) == 0:
            return None
        
        # 构建KDTree
        tree = KDTree(known_points)
        dists, _ = tree.query(new_points, k=1)
        
        # 计算重叠比例
        overlap_ratio = (dists < dist_threshold).mean()
        # print("overlap_ratio:", overlap_ratio)

        if overlap_ratio >= min_overlap_ratio:
            merged_points = np.vstack([known_points, new_points])
            sampled_points = self.voxel_downsample_cuml_optimized(merged_points, 0.02)
            return sampled_points

        else:
            return None
            

    @staticmethod
    def _batch_compute_iou_fast(new_boxes, known_boxes):
        """
        更高效的批量IOU计算
        """
        # 转换为min-max形式
        new_mins = new_boxes[:, :3] - new_boxes[:, 3:] * 0.5
        new_maxs = new_boxes[:, :3] + new_boxes[:, 3:] * 0.5
        known_mins = known_boxes[:, :3] - known_boxes[:, 3:] * 0.5
        known_maxs = known_boxes[:, :3] + known_boxes[:, 3:] * 0.5
        
        # 广播计算交集
        inter_mins = np.maximum(new_mins[:, None], known_mins[None, :])
        inter_maxs = np.minimum(new_maxs[:, None], known_maxs[None, :])
        inter_whd = np.maximum(inter_maxs - inter_mins, 0.0)
        inter_vol = np.prod(inter_whd, axis=2)
        
        # 计算体积
        new_vol = np.prod(new_maxs - new_mins, axis=1)
        known_vol = np.prod(known_maxs - known_mins, axis=1)
        
        # IOU矩阵
        return inter_vol / (new_vol[:, None] + known_vol[None, :] - inter_vol + 1e-6)
    
    def batch_compute_iou_adjust(self, new_boxes, known_boxes, new_boxes_extend=0.5, known_boxes_extend=0.5):
        """
        更高效的批量IOU计算
        """
        # 转换为min-max形式
        new_mins = new_boxes[:, :3] - new_boxes[:, 3:] * new_boxes_extend
        new_maxs = new_boxes[:, :3] + new_boxes[:, 3:] * new_boxes_extend
        known_mins = known_boxes[:, :3] - known_boxes[:, 3:] * known_boxes_extend
        known_maxs = known_boxes[:, :3] + known_boxes[:, 3:] * known_boxes_extend
        
        # 广播计算交集
        inter_mins = np.maximum(new_mins[:, None], known_mins[None, :])
        inter_maxs = np.minimum(new_maxs[:, None], known_maxs[None, :])
        inter_whd = np.maximum(inter_maxs - inter_mins, 0.0)
        inter_vol = np.prod(inter_whd, axis=2)
        
        # 计算体积
        new_vol = np.prod(new_maxs - new_mins, axis=1)
        known_vol = np.prod(known_maxs - known_mins, axis=1)
        
        # IOU矩阵
        return inter_vol / (new_vol[:, None] + known_vol[None, :] - inter_vol + 1e-6)
    
    def batch_compute_iou_person(self, person_boxes, object_boxes, person_boxes_extend=[0,0,0], object_boxes_extend=[0,0,0], person_boxes_scale=0.5, object_boxes_scale=0.5):
        """
        更高效的批量IOU计算
        """
        # 转换为min-max形式
        new_mins = person_boxes[:, :3] - person_boxes[:, 3:] * person_boxes_scale - person_boxes_extend
        new_maxs = person_boxes[:, :3] + person_boxes[:, 3:] * person_boxes_scale + person_boxes_extend
        known_mins = object_boxes[:, :3] - object_boxes[:, 3:] * object_boxes_scale - object_boxes_extend
        known_maxs = object_boxes[:, :3] + object_boxes[:, 3:] * object_boxes_scale + object_boxes_extend
        
        # 广播计算交集
        inter_mins = np.maximum(new_mins[:, None], known_mins[None, :])
        inter_maxs = np.minimum(new_maxs[:, None], known_maxs[None, :])
        inter_whd = np.maximum(inter_maxs - inter_mins, 0.0)
        inter_vol = np.prod(inter_whd, axis=2)
        
        # 计算体积
        new_vol = np.prod(new_maxs - new_mins, axis=1)
        known_vol = np.prod(known_maxs - known_mins, axis=1)
        
        # IOU矩阵
        return inter_vol / (new_vol[:, None] + known_vol[None, :] - inter_vol + 1e-6)

    def _process_person_detections(self, detections):
        if not self.persons:
            # 初始化第一个person
            for pi, det in enumerate(detections):
                self.add_new_person(det)
            return
        
        # 批量添加剩余person检测
        else:
            for det in detections:
                if det[5] in self.observed_persons:
                    p_idx = self.observed_persons[det[5]]
                    person = self.persons[p_idx]
                    person["image_idx"].append(det[0])
                    person["detect_idx"][det[0]] = [det[1]]
                    person["point_cloud"][det[0]] = det[3]
                    person["aabbox"][det[0]] = det[4]
                else:
                    self.add_new_person(det)


    def _process_object_detections(self, detections):
        if not self.objects:
            # 没有已知物体，全部作为新物体添加
            for det in detections:
                self.add_new_object(det)
            return
        
        # 批量计算IOU矩阵
        new_boxes = np.array([det[4] for det in detections])  # aabbox
        known_boxes = np.array([obj["aabbox"] for obj in self.objects])
        
        # 使用更高效的IOU计算
        iou_matrix = self._batch_compute_iou_fast(new_boxes, known_boxes)
        
        # 处理每个新检测
        for i, det in enumerate(detections):
            max_iou_idx = np.argmax(iou_matrix[i])
            if iou_matrix[i, max_iou_idx] > 0.0:
                latest_cloud_idx = max(self.objects[max_iou_idx]["point_cloud"].keys())
                # 尝试合并点云
                merged = self._try_merge_pointcloud(
                    det[3],  # point_cloud
                    self.objects[max_iou_idx]["point_cloud"][latest_cloud_idx]
                )
                if merged is not None:
                    # 更新已知物体
                    self.objects[max_iou_idx]["image_idx"].append(det[0])
                    self.objects[max_iou_idx]["detect_idx"][det[0]] = [det[1]]
                    self.objects[max_iou_idx]["point_cloud"][latest_cloud_idx] = merged
                    self.objects[max_iou_idx]["aabbox"] = self.compute_aabb(merged)
                else:
                    self.add_new_object(det)
            else:
                self.add_new_object(det)

    def _process_object_detections_to_track(self, detections):

        if not self.objects:
            # 没有已知物体，全部作为新物体添加
            for det in detections:
                print(f"A object_tracking_dict {det[5]} fill {self.obj_count}")
                self.object_tracking_dict[det[5]] = self.obj_count # TODO if two object are merged during refine, then this method may has issue
                self.add_new_object(det)
            return
        
        # 批量计算IOU矩阵
        new_boxes = np.array([det[4] for det in detections])  # aabbox
        known_boxes = np.array([obj["aabbox"] for obj in self.objects])
        
        # 使用更高效的IOU计算
        iou_matrix = self._batch_compute_iou_fast(new_boxes, known_boxes)
        
        # 处理每个新检测
        for i, det in enumerate(detections):
            if det[5] not in self.object_tracking_dict: # if this detection is not being tracked
                max_iou_idx = np.argmax(iou_matrix[i])
                if iou_matrix[i, max_iou_idx] > 0.0:

                    latest_cloud_idx = max(self.objects[max_iou_idx]["point_cloud"].keys())

                    # 尝试合并点云
                    merged = self._try_merge_pointcloud(
                        det[3],  # point_cloud
                        self.objects[max_iou_idx]["point_cloud"][latest_cloud_idx]
                    )
                    if merged is not None: # successfully associated with an existing object
                        if max_iou_idx in self.object_tracking_dict.values(): # Don't want multiple trackings associate with one object
                            self.tracking_remove_dict[det[5]] = 1
                        else:
                            
                            track_id = self.objects[max_iou_idx]["track_id"]
                            print(f"MMMMMM A object_tracking_dict {det[5]} fill {track_id}")

                            self.object_tracking_dict[det[5]] = max_iou_idx
                            self.objects[max_iou_idx]["image_idx"].append(det[0])
                            self.objects[max_iou_idx]["detect_idx"][det[0]] = [det[1]]
                            self.objects[max_iou_idx]["point_cloud"][latest_cloud_idx] = merged
                            self.objects[max_iou_idx]["aabbox"] = self.compute_aabb(merged)
                            self.objects[max_iou_idx]["track_id"] = det[5]
                    else: # doesn't find existing object to associate

                        track_id = self.objects[max_iou_idx]["track_id"]
                        print(f"MMMMMM B object_tracking_dict {det[5]} fill {track_id}")

                        self.object_tracking_dict[det[5]] = self.obj_count
                        self.add_new_object(det)
                else: # doesn't find existing object to associate

                    track_id = self.objects[max_iou_idx]["track_id"]
                    print(f"MMMMMM C object_tracking_dict {det[5]} fill {track_id}")

                    self.object_tracking_dict[det[5]] = self.obj_count
                    self.add_new_object(det)
            else: # if this detection is being tracked
                obj_idx = self.object_tracking_dict[det[5]]
                latest_cloud_idx = max(self.objects[obj_idx]["point_cloud"].keys())
                merged = self._try_merge_pointcloud(
                        det[3],  # point_cloud
                        self.objects[obj_idx]["point_cloud"][latest_cloud_idx]
                    )
                if merged is not None: # the object is static
                    self.objects[obj_idx]["image_idx"].append(det[0])
                    self.objects[obj_idx]["detect_idx"][det[0]] = [det[1]]
                    self.objects[obj_idx]["point_cloud"][latest_cloud_idx] = merged
                    self.objects[obj_idx]["aabbox"] = self.compute_aabb(merged)
                else: # the object is being moved
                    self.objects[obj_idx]["touch_speed"][det[0]] = self.cloud_mean_speed(det[3], self.objects[obj_idx]["point_cloud"][latest_cloud_idx], self.time_step_size)
                    self.objects[obj_idx]["image_idx"].append(det[0])
                    self.objects[obj_idx]["detect_idx"][det[0]] = [det[1]]
                    self.objects[obj_idx]["point_cloud"][det[0]] = det[3]
                    self.objects[obj_idx]["aabbox"] = self.compute_aabb(det[3])
                    

    def _process_object_detections_tracking(self, detections):
        
        # 处理每个新检测
        for i, det in enumerate(detections):
            if det[5] in self.object_tracking_dict:
                obj_idx = self.object_tracking_dict[det[5]]
                latest_cloud_idx = max(self.objects[obj_idx]["point_cloud"].keys())
                merged = self._try_merge_pointcloud(
                    det[3],  # point_cloud
                    self.objects[obj_idx]["point_cloud"][latest_cloud_idx]
                )
                if merged is not None:
                    self.objects[obj_idx]["image_idx"].append(det[0])
                    self.objects[obj_idx]["detect_idx"][det[0]] = [det[1]]
                    self.objects[obj_idx]["point_cloud"][latest_cloud_idx] = merged
                    self.objects[obj_idx]["aabbox"] = self.compute_aabb(merged)
                    
                else:
                    self.objects[obj_idx]["touch_speed"][det[0]] = self.cloud_mean_speed(det[3], self.objects[obj_idx]["point_cloud"][latest_cloud_idx], self.time_step_size)
                    self.objects[obj_idx]["image_idx"].append(det[0])
                    self.objects[obj_idx]["detect_idx"][det[0]] = [det[1]]
                    self.objects[obj_idx]["point_cloud"][det[0]] = det[3]
                    self.objects[obj_idx]["aabbox"] = self.compute_aabb(det[3])
                    # print(f"no merge no merge no merge no merge {det[5]}:")
            


    def add_detections_batch(self, detections, tracking_mode):
        """
        批量处理多个检测对象
        detections: List[Tuple(img_idx, detect_idx, instance_name, point_cloud, aabbox)]
        """

        # for d in detections:
        #     print("detections' class name:", d[2])

        # 预处理：分离人和物体
        person_dets = [d for d in detections if d[2] == "person"]
        object_dets = [d for d in detections if d[2] != "person"]

        # 处理人
        if person_dets:
            self._process_person_detections(person_dets)
        
        # 处理物体
        if object_dets:
            if tracking_mode == 0:
                self.object_tracking_dict = {}
                self._process_object_detections(object_dets)
            elif tracking_mode == 1:
                self._process_object_detections_to_track(object_dets)
            elif tracking_mode == 2:
                self._process_object_detections_tracking(object_dets)


    def merge_sorted_unique(self, A, B):
        i, j = 0, 0
        result = []
        
        while i < len(A) and j < len(B):
            if A[i] < B[j]:
                if not result or result[-1] != A[i]:
                    result.append(A[i])
                i += 1
            elif A[i] > B[j]:
                if not result or result[-1] != B[j]:
                    result.append(B[j])
                j += 1
            else:
                # A[i] == B[j]
                if not result or result[-1] != A[i]:
                    result.append(A[i])
                i += 1
                j += 1
        
        # 添加剩下的元素
        while i < len(A):
            if result[-1] != A[i]:
                result.append(A[i])
            i += 1
            
        while j < len(B):
            if result[-1] != B[j]:
                result.append(B[j])
            j += 1
        
        return result

    def merge_dict_inplace(self, A, B):
        """
        原地合并两个字典，相同键的值合并为列表。
        直接修改字典 A，不返回新字典。
        
        Args:
            A (dict): 被合并的目标字典，会被修改。
            B (dict): 要合并的源字典。
        """
        for key, values in B.items():
            if key in A:
                A[key].extend(values)  # O(k), k=len(values)
            else:
                A[key] = values.copy()  # 避免直接引用（防止后续B修改影响A）


    def refine_objects(self):
        if not self.objects:
            return
        else:
            boxes = np.array([obj["aabbox"] for obj in self.objects])
            boxes_again = np.array([obj["aabbox"] for obj in self.objects])
            iou_matrix = self._batch_compute_iou_fast(boxes, boxes_again)
            object_to_remove_idx = []
            for i in range(iou_matrix.shape[0]-1):
                max_sim_arg = np.argmax(iou_matrix[i][(i+1):]) + 1 + i

                if iou_matrix[i][max_sim_arg] > 0:
                    merged = self._try_merge_pointcloud(
                        self.objects[i]["point_cloud"],  # point_cloud
                        self.objects[max_sim_arg]["point_cloud"]
                    )
                    if merged is not None:
                        # 更新已知物体
                        self.objects[i]["img_idx"] = self.merge_sorted_unique(self.objects[i]["image_idx"], self.objects[max_sim_arg]["image_idx"])
                        self.merge_dict_inplace(self.objects[i]["detect_idx"], self.objects[max_sim_arg]["detect_idx"])
                        self.objects[i]["point_cloud"] = merged
                        self.objects[i]["aabbox"] = self.compute_aabb(merged)
                        object_to_remove_idx.append(max_sim_arg)
            print("object to clean:", object_to_remove_idx)
            self.objects = [item for i, item in enumerate(self.objects) if i not in object_to_remove_idx]

            for oi in self.objects:
                oi["point_cloud"] = self.remove_small_clusters_dynamic_adjust(oi["point_cloud"], eps=0.1, min_points=10, threshold_ratio=0.6, method='mean')
                    

    def get_llm_response(self, prompt):
        # print(">>>>>>>>>LLM_sent_message>>>>>>>>>\n", prompt)
        # print(">>>>>>>>>LLM_sent_message>>>>>>>>>")
        chat_completion = self.LLM_client.chat.completions.create(
            messages=[
                {
                    'role': 'user',
                    'content': prompt,
                }
            ],
            model=self.llm_name,
        )
        # print("<<<<<<<<<LLM_reponse<<<<<<<<<\n", chat_completion.choices[0].message.content)
        # print("<<<<<<<<<LLM_reponse<<<<<<<<<")
        return chat_completion.choices[0].message.content
    
    # def get_vlm_response(self, prompt, image):
    #     buffered = BytesIO()
    #     image.save(buffered, format='PNG')
    #     image_bytes = base64.b64encode(buffered.getvalue())
    #     image_str = str(image_bytes, 'utf-8')

    #     # print(">>>>>>>>>VLM_sent_message>>>>>>>>>\n", prompt)
    #     # print(">>>>>>>>>VLM_sent_message>>>>>>>>>")
        
    #     chat_completion = self.VLM_client.chat.completions.create(
    #         messages=[
    #             {
    #                 'role': 'user',
    #                 'content': [
    #                     {"type": "text", "text": prompt},
    #                     {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image_str}}
    #                 ]
    #             }
    #         ],
    #         model=self.vlm_name,
    #     )
    #     # print("<<<<<<<<<VLM_reponse<<<<<<<<<\n", chat_completion.choices[0].message.content)
    #     # print("<<<<<<<<<VLM_reponse<<<<<<<<<")
    #     return chat_completion.choices[0].message.content
    
    def cloud_mean_speed(self, current_cloud, previous_cloud, time):
        current_pc_center = np.mean(current_cloud, axis=0)
        previous_pc_center = np.mean(previous_cloud, axis=0)
        return (current_pc_center - previous_pc_center) / time 
    
    def save_dict_to_file(self, dictionary, filename):
        """将字典追加到文件的最后一行"""
        with open(filename, 'a') as f:
            json.dump(dictionary, f)
            f.write('\n')  # 添加换行符

    def save_dict_with_time(self, dictionary, base_filename="data"):
        """将字典保存到以时间命名的文件夹中的JSON文件"""
        
        folder_name = f"{self.interactions_save_path}/{self.interaction_folder_name_with_time}"
        # 创建文件夹路径
        os.makedirs(folder_name, exist_ok=True)
        
        # 设置文件路径
        filename = os.path.join(folder_name, f"{base_filename}.txt")
        
        # 保存字典到文件
        with open(filename, 'a') as f:
            json.dump(dictionary, f)
            f.write('\n')
        
        return filename

    def load_dicts_from_file(self, filename):
        """从文件中读取所有字典"""
        dicts = {}
        with open(filename, 'r') as f:
            for line in f:
                interaction = json.loads(line)
                observe_idx = round(float(interaction["time_stamp"]) / self.time_step_size) # TODO add time stamp adjustment
                if observe_idx in dicts:
                    dicts[observe_idx].append(interaction)
                else:
                    dicts[observe_idx] = [interaction]
        return dicts
    
    def define_spatial_edge(self, person_bbox, object_bbox):
        bbox_min_1 = person_bbox[:3] - person_bbox[3:] * 0.5
        bbox_max_1 = person_bbox[:3] + person_bbox[3:] * 0.5
        bbox_min_2 = object_bbox[:3] - object_bbox[3:] * 0.5
        bbox_max_2 = object_bbox[:3] + object_bbox[3:] * 0.5

        intersect_min = np.maximum(bbox_min_1, bbox_min_2)
        intersect_max = np.minimum(bbox_max_1, bbox_max_2)
        intersect_dims = np.maximum(intersect_max - intersect_min, 0.0)
        intersect_volume = np.prod(intersect_dims)

        volume_1 = np.prod(person_bbox[3:])
        volume_2 = np.prod(object_bbox[3:])

        iou = intersect_volume / (volume_1 + volume_2 - intersect_volume)

        z_projection_ioo = (intersect_dims[0]*intersect_dims[1]) / (person_bbox[3] * person_bbox[4])
        
        relation = 'near'
        
        if intersect_volume < 1e-6:
            if (bbox_max_2[2] + 1e-6) <= bbox_min_1[2]:
                relation = 'above'
            else:
                if z_projection_ioo > 0.5:
                    if (bbox_max_2[2] - 1e-6) < bbox_min_1[2] and bbox_min_1[2] < (bbox_max_2[2] + 1e-6):
                        relation = 'on'
                    elif bbox_max_1[2] < (bbox_min_2[2] + 1e-6):
                        relation = "under"
                else:
                    if bbox_max_1[2] < (bbox_min_2[2] + 1e-6):
                        relation = "below"

        elif intersect_volume > volume_1 * 0.8 and iou < 0.5:
            relation = "in"

        return relation

    def check_spatial_condition(self, rgb, mask_image, observation_idx):

        person_boxes = []
        person_tid_to_mat_idx = {}
        for per in self.persons:
            if observation_idx in per["image_idx"]:
                person_tid_to_mat_idx[per["id"]] = len(person_boxes)
                person_boxes.append(per["aabbox"][observation_idx])
        person_boxes = np.asarray(person_boxes)
        if len(person_boxes) <= 0:
            return

        object_boxes = []
        object_idx_to_tid = {}
        for obji, obj in enumerate(self.objects):
            object_idx_to_tid[obji] = obj["track_id"]
            object_boxes.append(obj["aabbox"])
        object_boxes = np.asarray(object_boxes)
        if len(object_boxes) <= 0:
            return
        
        persons_speed = np.zeros((len(self.persons),3))
        objects_speed = np.zeros((len(self.objects),3))

        for obj_idx, obj in enumerate(self.objects):
            if observation_idx in obj["touch_speed"]:
                objects_speed[obj_idx] = obj["touch_speed"][observation_idx]


        # print(f"person_boxes: {person_boxes} | object_boxes: {object_boxes}")

        contact_matrix = self.batch_compute_iou_person(person_boxes, object_boxes, person_boxes_extend=[0.1,0.1,0.1])

        spatial_matrix = self.batch_compute_iou_person(person_boxes, object_boxes, person_boxes_extend=[1,1,1], object_boxes_scale=1)

        communicate_matrix = self.batch_compute_iou_person(person_boxes, person_boxes, person_boxes_extend=[0.5,0.5,0.5], object_boxes_extend=[0.5,0.5,0.5])
        np.fill_diagonal(communicate_matrix, 0)
        # print("contact_matrix:", contact_matrix)

        self.edges = []

        contact_object_list = {}

        near_object_list = {}
        far_object_list = {}

        communicate_list = {}

        prepare_to_remove_tracking = {}
        contact_count_matrix = np.zeros((len(self.persons), len(self.objects)))

        print("person_tid_to_idx:", person_tid_to_mat_idx)
        for per_idx, person in enumerate(self.persons):
            per_tid = person["id"]
            
            if per_tid in person_tid_to_mat_idx:

                per_mat_idx = person_tid_to_mat_idx[per_tid]

                contact_object_list[per_tid] = [idx for idx, ti in enumerate(contact_matrix[per_mat_idx]) if ti > 0]
                
                near_object_list[per_tid] = [idx for idx, ni in enumerate(spatial_matrix[per_mat_idx]) if ni > 0]
                far_object_list[per_tid] = [idx for idx, ti in enumerate(spatial_matrix[per_mat_idx]) if ti <= 0]
                
                communicate_list[per_tid] = [idx for idx, ci in enumerate(communicate_matrix[per_mat_idx]) if ci > 0]

                # print("contact_object_list:", contact_object_list)

                # compute person's speed
                if (observation_idx-1) in person["point_cloud"]:
                    current_point_cloud = person["point_cloud"][observation_idx]
                    previous_point_cloud = person["point_cloud"][observation_idx-1]
                    persons_speed[per_idx] = self.cloud_mean_speed(current_point_cloud, previous_point_cloud, self.time_step_size) # TODO add time stamp for accurate speed calculation

                scalar_speed = np.linalg.norm(persons_speed[per_idx])
                self.persons[per_idx]["speed"] = scalar_speed

                # speed mask for interaction edges between persons and static objects 
                for contact_idx in contact_object_list[per_tid]:
                    relative_speed = persons_speed[per_idx] - objects_speed[contact_idx]
                    scalar_relative_speed = np.linalg.norm(relative_speed)
                    
                    if scalar_relative_speed <= 0.1: 
                        contact_count_matrix[per_idx, contact_idx] = 1

                # record person touched objects
                for contact_idx in contact_object_list[per_tid]:
                    if self.observation_step in self.objects[contact_idx]["point_cloud"].keys():
                        if self.observation_step not in self.objects[contact_idx]["touch_person"]:
                            self.objects[contact_idx]["touch_person"][self.observation_step] = [per_idx]
                        else:
                            self.objects[contact_idx]["touch_person"][self.observation_step].append(per_idx)

                # distance vote to remove tracking objects far away from persons
                for ut_idx in far_object_list[per_tid]:
                    obj_tid = object_idx_to_tid[ut_idx]
                    
                    if obj_tid not in prepare_to_remove_tracking:
                        prepare_to_remove_tracking[obj_tid] = 1
                    else:
                        prepare_to_remove_tracking[obj_tid] += 1
        
        # update touch record matrix
        tcmi = np.zeros_like(contact_count_matrix)
        row_count = self.contact_count_record_matrix.shape[0]
        col_count = self.contact_count_record_matrix.shape[1]
        tcmi[0:row_count, 0:col_count] = self.contact_count_record_matrix
        tcmi[contact_count_matrix==0] = 0
        self.contact_count_record_matrix = tcmi + contact_count_matrix
        self.contact_count_record_matrix[self.contact_count_record_matrix > self.contact_count_ceiling] = self.contact_count_ceiling

        self.contact_count_record_dict[observation_idx] = self.contact_count_record_matrix.copy()


        # remove tracking objects far away from all persons
        print(f"Vote_to_remove_tracking  when {len(person_boxes)} people detected:", prepare_to_remove_tracking)
        for rk, rv in prepare_to_remove_tracking.items():
            if rv >= len(person_boxes) and rk in self.object_tracking_dict:
                self.tracking_remove_dict[rk] = 1
                del self.object_tracking_dict[rk]


                        # last_observation_idx = self.persons[person_id]["image_idx"][observation_idx]

                        # person_mask = (mask_image[...,None] == self.persons[person_id]["detect_idx"][last_observation_idx]).any(axis=-1)

                        # if last_observation_idx in self.objects[t_idx]["detect_idx"]:
                        #     object_mask = (mask_image[...,None] == self.objects[t_idx]["detect_idx"][last_observation_idx]).any(axis=-1)
                        #     interaction_mask = person_mask | object_mask
                        # else:
                        #     interaction_mask = person_mask
                        # masked_image = np.where(interaction_mask[:,:,None], rgb, 255)
                        
                        
                        # concatenated_image = np.concatenate([masked_image, rgb], axis=0)
                        # concatenated_image = concatenated_image[:,:,[2,1,0]]

                        # response = "no"
                        # feed_image = Image.fromarray(concatenated_image)
                        # response = self.get_vlm_response(
                        #     image=feed_image,
                        #     prompt=f"Here is a concatenated photo. The top half of the concatenated photo shows the segmentation of one object and one person who maybe have an interaction relation with this object. The lower half of the concatenated photo shows the original image from which the segmentation comes. According to the concatenated photo, determine the interaction between the object and the human. If the interaction can be clearly defined, then only reply brief words, such as \"watching\", \"lie on\", \"read\" etc. If no clear interaction, only reply \"no\""
                        # )

                        # obj_id = self.objects[t_idx]["id"]
                        # Image.fromarray(concatenated_image).save(f"{self.img_save_path}/{last_observation_idx}_{person_id}_{obj_id}_{response}.png")

                        # new_edge = {
                        #     "start_end":self.persons[person_id]["aabbox"][last_observation_idx][:3],
                        #     "touch_end":self.objects[t_idx]["aabbox"][:3],
                        #     "relation":response,
                        # }
                        # self.edges.append(new_edge)

                        # sub_obj_distance = np.linalg.norm(person_boxes[person_id][:3] - object_boxes[t_idx][:3])
                        # time_stamp = f"{(observation_idx * 0.1):.2f}" # TODO add time stamp
                        # record_interaction = {
                        #     "time_stamp": time_stamp, 
                        #     "subject": self.persons[person_id]["id"],
                        #     "interaction": response,
                        #     "object": self.objects[t_idx]["id"],
                        #     "distance_between_subject_and_object": f"{sub_obj_distance:.3f}",
                        #     "interact_type": "ipo" 
                        # }
                        # if observation_idx in self.interactions:
                        #     self.interactions[observation_idx].append(record_interaction)
                        # else:
                        #     self.interactions[observation_idx] = [record_interaction]
                        # self.save_dict_with_time(record_interaction, self.persons[person_id]["id"])

                

            # # interaction edges between person and person 
            #     for c_idx in communicate_list[person_id]:
            #         relative_speed = persons_speed[person_id] - persons_speed[c_idx]
            #         scalar_relative_speed = np.linalg.norm(relative_speed)
            #         if scalar_relative_speed <= 0.1:
            #             last_observation_idx = self.persons[person_id]["image_idx"][observation_idx]
            #             subject_person_mask = (mask_image[...,None] == self.persons[person_id]["detect_idx"][last_observation_idx]).any(axis=-1)
            #             if last_observation_idx in self.persons[c_idx]["detect_idx"]:
            #                 object_person_mask = (mask_image[...,None] == self.persons[c_idx]["detect_idx"][last_observation_idx]).any(axis=-1)
            #                 interaction_mask = subject_person_mask | object_person_mask
            #             else:
            #                 interaction_mask = subject_person_mask
            #             masked_image = np.where(interaction_mask[:,:,None], rgb, 255)

            #             concatenated_image = np.concatenate([masked_image, rgb], axis=0)
            #             concatenated_image = concatenated_image[:,:,[2,1,0]]

            #             response = "no"
            #             feed_image = Image.fromarray(concatenated_image)
            #             response = self.get_vlm_response(
            #                 image=feed_image,
            #                 prompt=f"Here is a concatenated photo. The top half of the concatenated photo shows the segmentation of two person who maybe have an interaction relation with each other. The lower half of the concatenated photo shows the original image from which the segmentation comes. According to the concatenated photo, determine the interaction type between these two persons. If the interaction can be clearly defined, then only reply brief words, such as \"talk to\" etc. If no clear interaction, only reply \"no\""
            #             )
                        
            #             subject_p_id = self.persons[person_id]["id"]
            #             object_p_id = self.persons[c_idx]["id"]
            #             Image.fromarray(concatenated_image).save(f"{self.img_save_path}/{last_observation_idx}_{subject_p_id}_{object_p_id}_{response}.png")

            #             new_edge = {
            #                 "start_end":np.asarray(self.persons[person_id]["aabbox"][last_observation_idx][:3]) + [0,0,0.3],
            #                 "touch_end":np.asarray(self.persons[c_idx]["aabbox"][last_observation_idx][:3]) + [0,0,0.3],
            #                 "relation":response,
            #             }
            #             self.edges.append(new_edge)

            #             p_p_distance = np.linalg.norm(person_boxes[person_id][:3] - person_boxes[c_idx][:3])
            #             time_stamp = f"{(observation_idx * 0.1):.2f}" # TODO add time stamp
            #             record_interaction = {
            #                 "time_stamp": time_stamp, 
            #                 "subject": self.persons[person_id]["id"],
            #                 "interaction": response,
            #                 "object": self.persons[c_idx]["id"],
            #                 "distance_between_subject_and_object": f"{p_p_distance:.3f}",
            #                 "interact_type": "ipp"
            #             }
            #             if observation_idx in self.interactions:
            #                 self.interactions[observation_idx].append(record_interaction)
            #             else:
            #                 self.interactions[observation_idx] = [record_interaction]

                
            

            # # spatial edges between persons and objects
            #     for n_idx in near_object_list[person_id]:

            #     # # compare experiment 1:
            #     # # LLM spatial edge:
            #     #     p_bbox_c = person_boxes[person_id][:3]
            #     #     p_bbox_e = person_boxes[person_id][3:]
            #     #     o_bbox_c = object_boxes[n_idx][:3]
            #     #     o_bbox_e = object_boxes[n_idx][3:]
            #     #     feed_prompt = f"person's axis-aligned bounding box center: \"{p_bbox_c}\". person's axis-aligned bounding box extent: \"{p_bbox_e}\". object's axis-aligned bounding box center: \"{o_bbox_c}\". object's axis-aligned bounding box extent: \"{o_bbox_e}\". According to the given informations, what is the spatial relation between the person and the object? Only reply brief words, such as near, on, below."
            #     #     response = self.get_llm_response(
            #     #         prompt=feed_prompt
            #     #     )
                
            #     # bbox-based spatial edge:
            #         response = self.define_spatial_edge(person_boxes[person_id], object_boxes[n_idx])

            #         new_edge = {
            #             "start_end":person_boxes[person_id][:3],
            #             "touch_end":object_boxes[n_idx][:3],
            #             "relation":response,
            #         }
            #         self.edges.append(new_edge)

            #         sub_obj_distance = np.linalg.norm(person_boxes[person_id][:3] - object_boxes[n_idx][:3])
            #         time_stamp = f"{(observation_idx * 0.1):.2f}" # TODO add time stamp
            #         record_interaction = {
            #             "time_stamp": time_stamp, 
            #             "subject": self.persons[person_id]["id"],
            #             "interaction": response,
            #             "object": self.objects[n_idx]["id"],
            #             "distance_between_subject_and_object": f"{sub_obj_distance:.3f}",
            #             "interact_type": "spo" 
            #         }

            #         if observation_idx in self.interactions:
            #             self.interactions[observation_idx].append(record_interaction)
            #         else:
            #             self.interactions[observation_idx] = [record_interaction]

    
    
    def load_spatial_condition(self, interactions_path):
        interaction_files = os.listdir(interactions_path)
        interaction_count = 0
        print("interaction_files:", interaction_files)
        for interaction_file in interaction_files:
            interactions_dict = self.load_dicts_from_file(f"{interactions_path}/{interaction_file}")
            # print("interactions_dict:", interactions_dict.keys())
            for k, v in interactions_dict.items():
                if k in self.interactions:
                    self.interactions[k].extend(v)
                else:
                    self.interactions[k] = v
                interaction_count += len(v)
        
        return interaction_count


    def save_spatial_condition(self):
        current_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.interaction_folder_name_with_time = f"interactions_{current_timestamp}"
        dict_by_pid = {}
        for k, v in self.interactions.items():
            for i_iter in v:
                if i_iter["subject"] in dict_by_pid:
                    dict_by_pid[i_iter["subject"]].append(i_iter)
                else:
                    dict_by_pid[i_iter["subject"]] = [i_iter]

        for pid, iters in dict_by_pid.items():
            for i_iter in iters:
                self.save_dict_with_time(i_iter, pid)
        print("Saved interactions:", current_timestamp)


    def read_loaded_spatial_condition(self, observation_idx):
        self.edges = []
        if observation_idx in self.interactions:
            for i_iter in self.interactions[observation_idx]:
                
                if i_iter["interact_type"] == "ipp":
                    subject_person_idx = self.persons_idx_diction[i_iter["subject"]]
                    object_person_idx = self.persons_idx_diction[i_iter["object"]]
                    last_observation_idx = self.persons[subject_person_idx]["image_idx"][observation_idx]
                    ipp_edge = {
                        "start_end":np.asarray(self.persons[subject_person_idx]["aabbox"][last_observation_idx][:3]) + [0,0,0.3],
                        "touch_end":np.asarray(self.persons[object_person_idx]["aabbox"][last_observation_idx][:3]) + [0,0,0.3],
                        "relation":i_iter["interaction"],
                    }
                    self.edges.append(ipp_edge)

                else:
                    person_idx = self.persons_idx_diction[i_iter["subject"]]
                    object_idx = self.objects_idx_diction[i_iter["object"]]            
                    last_observation_idx = self.persons[person_idx]["image_idx"][observation_idx]
                    ipo_edge = {
                        "start_end":self.persons[person_idx]["aabbox"][last_observation_idx][:3],
                        "touch_end":self.objects[object_idx]["aabbox"][:3],
                        "relation":i_iter["interaction"],
                    }
                    self.edges.append(ipo_edge)

                
    def interaction_record(self, rgb, segmentation_mask, observation_step):
        for pi in range(self.contact_count_record_matrix.shape[0]):
            for oi in range(self.contact_count_record_matrix.shape[1]):
                if self.contact_count_record_matrix[pi][oi] >= self.static_active_threshold:
                    last_observation_idx = self.persons[pi]["image_idx"][-1]
                    if last_observation_idx in self.objects[oi]["detect_idx"]:

                        per_id = self.persons[pi]["id"]
                        obj_id = self.objects[oi]["id"]

                        if self.contact_count_record_matrix[pi][oi] < (self.static_active_threshold + self.static_query_count):
                            person_mask = (segmentation_mask[...,None] == self.persons[pi]["detect_idx"][last_observation_idx]).any(axis=-1)
                            object_mask = (segmentation_mask[...,None] == self.objects[oi]["detect_idx"][last_observation_idx]).any(axis=-1)
                            interaction_mask = person_mask | object_mask
                            masked_image = np.where(interaction_mask[:,:,None], rgb, 255)

                            concatenated_image = np.concatenate([masked_image, rgb], axis=0)
                            concatenated_image = concatenated_image[:,:,[0,1,2]]

                            response = "no"
                            # feed_image = Image.fromarray(concatenated_image)
                            # response = self.get_vlm_response(
                            #     image=feed_image,
                            #     prompt=f"Here is a concatenated photo. The top half of the concatenated photo shows the segmentation of one object and one person who maybe have an interaction relation with this object. The lower half of the concatenated photo shows the original image from which the segmentation comes. According to the concatenated photo, determine the interaction between the object and the human. If the interaction can be clearly defined, then only reply brief words, such as \"watching\", \"lie on\", \"read\" etc. If no clear interaction, only reply \"no\""
                            # )

                            Image.fromarray(concatenated_image).save(f"{self.observations_save_path}/contact/{last_observation_idx}_{per_id}_{obj_id}_no.png")

                            # new_edge = {
                            #     "start_end":self.persons[pi]["aabbox"][last_observation_idx][:3],
                            #     "touch_end":self.objects[oi]["aabbox"][:3],
                            #     "relation":response,
                            # }
                            # self.edges.append(new_edge)

                            # time_stamp = f"{(observation_step * self.time_step_size):.2f}"
                            # record_interaction = {
                            #     "time_stamp": time_stamp, 
                            #     "subject": per_id,
                            #     "interaction": response,
                            #     "object": obj_id,
                            #     "interact_type": "ipo" 
                            # }
                            # if observation_step in self.interactions:
                            #     self.interactions[observation_step].append(record_interaction)
                            # else:
                            #     self.interactions[observation_step] = [record_interaction]
                            # self.save_dict_with_time(record_interaction, self.persons[per_id]["id"])


    def refine_interactions(self):
        query_by_pid = {}
        for k, v in self.interactions.items():
            for i_iter in v:
                if i_iter["subject"] in query_by_pid:
                    query_by_pid[i_iter["subject"]].append(i_iter)
                else:
                    query_by_pid[i_iter["subject"]] = [i_iter]

        for pid, iters in query_by_pid.items():
            print("<><><> pid <><><> ", iters)
            prompt = f"\"{iters}\". This is a rough interaction record of subject \"{pid}\" with the objects in the scene. Could you refine this interaction record to make it temporal coherent and logically correct by only correct the interaction in each record and reply the your corrections in this format: \"time_stamp: ... ,original_interaction: ... , corrected_interaction: ...\". Please only reply in the json format and don't answer any other words, as this reply will be used for modification"

    def process_touches(self, min_duration=3, merge_gap=3):
        """
        scene_touch: dict
            {object_id: {frame: [person_ids]}}
        min_duration: int
            最小持续帧数
        merge_gap: int
            两段接触之间允许的最大间隔帧数
        """

        per_id_list = [pi["id"] for pi in self.persons]
        obj_id_list = [oi["id"] for oi in self.objects]

        scene_touches = {}
        for obji, obj in enumerate(self.objects):
            scene_touches[obj["id"]] = obj["touch_person"]

        results = []

        for object_id, touches in scene_touches.items():
            # 对每个物体的接触日志处理
            for person_id in set(p for plist in touches.values() for p in plist):
                # 筛选出该人和物体的所有接触帧
                person_frames = sorted([f for f, plist in touches.items() if person_id in plist])

                if not person_frames:
                    continue

                # 合并连续帧为片段
                segments = []
                start = prev = person_frames[0]

                for f in person_frames[1:]:
                    if f - prev <= merge_gap + 1:  # 允许小间隔合并
                        prev = f
                    else:
                        if prev - start + 1 >= min_duration:
                            segments.append((start, prev))
                        start = prev = f

                # 处理最后一段
                if prev - start + 1 >= min_duration:
                    segments.append((start, prev))

                # 保存结果
                for s, e in segments:
                    person_identity = per_id_list[person_id]
                    results.append({
                        "subject": f"person_{person_identity}",
                        "action": "move",
                        "object": f"{object_id}",
                        "start_time": s*self.time_step_size,
                        "end_time": e*self.time_step_size
                    })

        return results
    
    def load_pngs_to_dict(self, directory):
        png_dict = {}
        for filename in os.listdir(directory):
            if filename.lower().endswith('.png'):
                filepath = os.path.join(directory, filename)
                try:
                    # 读取图片
                    img = Image.open(filepath)
                    # 使用文件名（不含扩展名）作为key
                    key = os.path.splitext(filename)[0]
                    png_dict[key] = img
                except Exception as e:
                    print(f"无法读取文件 {filename}: {e}")
        return png_dict
    
    def extract_static_contacts(self, frame_matrices: Dict[int, np.ndarray],
                                target: int = 3,
                                merge_gap: int = 6) -> List[dict]:
        """
        从按帧记录的矩阵中提取“达到 target 的交互片段”，
        并把间隔 <= merge_gap 的片段合并。
        frame_matrices: {frame_index: np.ndarray}, 矩阵会随时间扩展（新增行/列）
        返回: [{subject, action, object, start_time, end_time}, ...]
        """

        per_id_list = [pi["id"] for pi in self.persons]
        obj_id_list = [oi["id"] for oi in self.objects]

        frames = sorted(frame_matrices.keys())

        # 记录每个 (person,object) 第一次出现在矩阵中的帧（用于限制计算的 start）
        max_rows = max(mat.shape[0] for mat in frame_matrices.values())
        max_cols = max(mat.shape[1] for mat in frame_matrices.values())
        first_exists = {}
        for i in range(max_rows):
            for j in range(max_cols):
                for f in frames:
                    mat = frame_matrices[f]
                    if i < mat.shape[0] and j < mat.shape[1]:
                        first_exists[(i, j)] = f
                        break

        # 收集每个 (i,j) 在哪些帧上满足 val >= target
        frames_ge = {}  # (i,j) -> [frame...]
        for f in frames:
            mat = frame_matrices[f]
            r, c = mat.shape
            for i in range(r):
                for j in range(c):
                    if mat[i, j] >= target:
                        frames_ge.setdefault((i, j), []).append(f)

        results_segments = {}  # (i,j) -> [(start,end), ...] (合并后)
        for key, flist in frames_ge.items():
            flist = sorted(flist)
            # 找到在 flist 中的连续 runs（差为1的段）
            runs = []
            s = prev = flist[0]
            for f in flist[1:]:
                if f == prev + 1:
                    prev = f
                else:
                    runs.append((s, prev))
                    s = prev = f
            runs.append((s, prev))

            # 把每个 run 转换成基于 target 的 segment (start = run_first - (target-1))
            segments: List[Tuple[int,int]] = []
            exists_frame = first_exists.get(key, frames[0])
            for run_s, run_e in runs:
                seg_start = run_s - (target - 1)
                if seg_start < exists_frame:
                    seg_start = exists_frame
                seg_end = run_e
                segments.append((seg_start, seg_end))

            # 合并相互间隔小于等于 merge_gap 的 segment
            merged: List[Tuple[int,int]] = []
            for seg in sorted(segments, key=lambda x: x[0]):
                if not merged:
                    merged.append(seg)
                else:
                    prev_s, prev_e = merged[-1]
                    if seg[0] <= prev_e + merge_gap:
                        merged[-1] = (prev_s, max(prev_e, seg[1]))
                    else:
                        merged.append(seg)

            results_segments[key] = merged

        # image_dict = self.load_pngs_to_dict(f"{self.observations_save_path}/touch")

        # per_id_to_idx = {}
        # interaction_record = {}

        # image_path = "./outputs/hospital_tri_reid/observations/touch"
        # image_dict = self.load_pngs_to_dict(image_path)
        # for img_n, img in image_dict.items():
        #     frame = int(img_n.split("_")[0])
        #     person_id = img_n.split("_")[1]
        #     object_id = "_".join(str(x) for x in img_n.split("_")[2:-1])
        #     per_idx = per_id_list.index(person_id)
        #     obj_idx = obj_id_list.index(object_id)
        #     seg_key = (per_idx, obj_idx)
        #     if seg_key in results_segments:
        #         for start, end in results_segments[seg_key]:
        #             if start <= frame <= end:
        #                 self.vlm.submit_single(img, loop_id, i)
        #                 interaction_record[(per_idx, obj_idx, start, end)] = "sit on"

        # 构造最终记录
        records = []
        for (i, j), segs in results_segments.items():
            for s, e in segs:
                person_id = per_id_list[i]
                records.append({
                    "subject": f"person_{person_id}",
                    "action": "contact",
                    "object": obj_id_list[j],
                    "start_time": int(s) * self.time_step_size,
                    "end_time": int(e) * self.time_step_size,
                })

        return records

    def on_line_process(self, observations):
        start_time = time.time()

        rgb = observations['rgb']
        depth = observations['depth']
        self.cx = observations['cx']
        self.cy = observations['cy']
        self.fx = observations['fx']
        self.fy = observations['fy']

        self.rgb_height = rgb.shape[0]
        self.rgb_weight = rgb.shape[1]

        interval_step = self.observation_step % self.updata_interval

        if self.observation_step == 165:
            # self.tracker.detection_interval = 20
            self.tracker.prompt_text = "chair. cup. guitar. person."


        # detection and segmentation

        detect_start_time = time.time()

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            detected_amount, tracking = self.tracker.add_image_person_aware(rgb, self.tracking_remove_dict, self.observation_step)

        self.tracking_remove_dict = {}

        detect_done_time = time.time()
        detection_time = detect_done_time - detect_start_time

        if detected_amount == 0:
            print(f"[Warning] Skipped frame {self.observation_step} due to empty result.")
            return

        frame_masks = self.tracker.last_mask_dict

        human_mask = self.obtain_person_mask(frame_masks)

        D_sum_time = 0
        E_sum_time = 0
        F_sum_time = 0

        detections = []
        detect_idx = 0
        segmentation_mask = np.full((frame_masks.mask_height, frame_masks.mask_width), -1)


        for obj_id, obj_info in frame_masks.labels.items():
            
            instance_name = obj_info.class_name.strip().lower()
            
            processed_bool_mask = self.process_mask(obj_info.mask, instance_name, human_mask)

            points = self.depth_to_pc_world(depth, processed_bool_mask, observations['transl'], observations['quat'])

            # print(f"object id {obj_id} step C:")

            sampled_points = points

            if points.shape[0] <= 0:
                continue

            D_start_time = time.time()
            sampled_points = self.voxel_downsample_cuml_optimized(points, 0.02)
            D_end_time = time.time()
            D_time = D_end_time - D_start_time
            D_sum_time += D_time
            # print("D time:", D_time)
            # print(f"object id {obj_id} step D:")

            # print(f"points {obj_id}:", points.shape, points.dtype)
            # print(f"sampled points {obj_id}:", sampled_points.shape, sampled_points.dtype)

            if sampled_points.shape[0] <= 0:
                continue

            E_start_time = time.time()
            processed_points = self.process_pointcloud(sampled_points, instance_name, 50) # 50 for isaacsim | 10 for D435i
            E_end_time = time.time()
            E_time = E_end_time - E_start_time
            E_sum_time += E_time
            # print(f"object id {obj_id} step E:")
            
            if processed_points.shape[0] <= 0:
                continue

            F_start_time = time.time()
            aabbox = self.compute_aabb(processed_points)
            detections.append((self.observation_step, detect_idx, instance_name, processed_points, aabbox, obj_id))

            segmentation_mask[processed_bool_mask] = detect_idx

            detect_idx += 1

            F_end_time = time.time()
            F_time = F_end_time - F_start_time
            F_sum_time += F_time
            # print("F time:", F_time)
            # print(f"object id {obj_id} step F:")

        print(">>>->>>->>> D sum time:", D_sum_time)
        print(">>>->>>->>> E sum time:", E_sum_time)
        print(">>>->>>->>> F sum time:", F_sum_time)

        # print(">>>->>>->>> detections:")
        # for i, det in enumerate(detections):
        #     print(f">>>->>>->>>->>>->>> detection: class_name: {det[2]} | tracking_id: {det[5]}")

        # print(">>>->>>->>> self.object_tracking_dict:", self.object_tracking_dict)

        G_start_time = time.time()
        self.add_detections_batch(detections, tracking)
        G_end_time = time.time()
        G_time = G_end_time - G_start_time
        # print(">>>->>>->>> G time:", G_time)

        # print("<><><><><><> amount amount amount of self.objects:", len(self.objects))
        # for oi in self.objects:
        #     obj_id = oi["id"]
        #     trk_id = oi["track_id"]
        #     obj_cloud_record = oi["point_cloud"].keys()
        #     touch_person = oi["touch_person"]
        #     print(f"    Object: name: {obj_id} | track_id: {trk_id} \n        | cloud_record: {obj_cloud_record} \n        | touch_person: {touch_person}")
        # print("<><><><><><> object_idx_to_track_id:", self.object_tracking_dict)

        # print("self.observed_persons:", self.observed_persons)

        # if (interval_step+1) == self.updata_interval:
        #     self.refine_objects()


        self.check_spatial_condition(rgb, segmentation_mask, self.observation_step)

        # print("Static Static Touch Touch")
        # for pi in range(self.contact_count_record_matrix.shape[0]):
        #     for oi in range(self.contact_count_record_matrix.shape[1]):
        #         if self.contact_count_record_matrix[pi][oi] > 0:
        #             per_id = self.persons[pi]["id"]
        #             obj_id = self.objects[oi]["id"]
        #             print(f"    >>>>>> person {per_id} touch {obj_id} | {self.contact_count_record_matrix[pi][oi]} times")

        # print("rrrrrrrrr self.tracking_remove_dict:", self.tracking_remove_dict)


        # self.interaction_record(rgb, segmentation_mask, self.observation_step)


        if self.get_query == "none":
            np.save(f"{self.observations_save_path}/mask/{self.observation_step}.npy", segmentation_mask)
            np.save(f"{self.observations_save_path}/rgb/{self.observation_step}.npy", rgb)

        if self.get_query != "none":

            # record interactions and nodes' information
            for oi in self.objects:
                object_id = oi["id"]
                with open(f"{self.objects_save_path}/{object_id}.pkl", "wb") as f:
                        pickle.dump(oi, f)
                print(f"Saved object {object_id}")

            for pi in self.persons:
                person_id = pi["id"]
                with open(f"{self.persons_save_path}/{person_id}.pkl", "wb") as f:
                        pickle.dump(pi, f)
                print(f"Saved person {person_id}")

            with open(f"{self.interactions_save_path}/contact_records.pkl", "wb") as f:
                        pickle.dump(self.contact_count_record_dict, f)
            print(f"Saved contact record")

            # extract semantic information
            touch_record = self.process_touches()

            contact_record = self.extract_static_contacts(self.contact_count_record_dict, self.contact_count_ceiling)

            all_persons = [pi["id"] for pi in self.persons]
            all_objects = [oi["id"] for oi in self.objects]
            
            record = {}
            record["Known persons"] = all_persons
            record["Known objects"] = all_objects
            record["Known interactions"] = touch_record + contact_record

            # 保存为 JSON 文件
            with open(f"{self.interactions_save_path}/interaction_records.json", "w") as f:
                json.dump(record, f, indent=2)

            print(json.dumps(record, indent=2))

            

            # query LLM to get target object
            feed_prompt = f"This is a human object interaction record: \"{record}\". The query is \"{self.get_query}\". What is the target object? Only reply the name of the object."
            print("feed_prompt:", feed_prompt)
            
            response = self.get_llm_response(
                prompt=feed_prompt
            )
            target_object = response.strip().lower()
            print("target_object:", target_object)

            # get target object's position
            for oi, obj in enumerate(self.objects):
                if obj["id"] == target_object:
                    obj_bbox_center = obj["aabbox"][:3]
                    print(f"<<--<< Target Object Position >>-->> {obj_bbox_center}")

            np.save("./outputs/target_object_position.npy", np.asarray(obj_bbox_center))
            print(f"<<--<< Saved Target Object Position at \"./outputs/target_object_position.npy\"")


        total_time = time.time() - start_time
        other_time = total_time - detection_time

        
        self.observation_step += 1

        if total_time > self.max_total_time:
            self.max_total_time = total_time
        print(f"[Frame {self.observation_step}] Max Total Time: {self.max_total_time}")
        print(f"[Frame {self.observation_step}] Processing frame total time: {total_time} | detection time: {detection_time} | other time: {other_time} | Detected instances amount: {detected_amount}")

        self.D_sum_time_accu += D_sum_time
        self.E_sum_time_accu += E_sum_time
        self.G_time_accu += G_time
        self.detection_time_accu += detection_time
        self.total_time_accu += total_time
        D_sum_time_average = self.D_sum_time_accu / self.observation_step
        print(f"[Frame {self.observation_step}] D_sum_time_average: {D_sum_time_average}")
        E_sum_time_average = self.E_sum_time_accu / self.observation_step
        print(f"[Frame {self.observation_step}] E_sum_time_average: {E_sum_time_average}")
        G_time_average = self.G_time_accu / self.observation_step
        print(f"[Frame {self.observation_step}] G_time_average: {G_time_average}")
        detection_time_average = self.detection_time_accu / self.observation_step
        print(f"[Frame {self.observation_step}] detection_time_average: {detection_time_average}")
        total_time_average = self.total_time_accu / self.observation_step
        print(f"[Frame {self.observation_step}] total_time_average: {total_time_average}")

    def off_line_instance_load(self):
        object_files = os.listdir(self.objects_save_path)
        obj_count = 0
        for object_file in object_files:
            object_id = object_file.split(".")[0]
            with open(f"{self.objects_save_path}/{object_file}", "rb") as f:
                loaded_data = pickle.load(f) 
            loaded_object = {
                "image_idx": loaded_data["image_idx"],
                "detect_idx": loaded_data["detect_idx"],
                "caption": "_".join(object_id.split("_")[:-1]),
                "id": object_id,
                "point_cloud": loaded_data["point_cloud"],
                "aabbox": loaded_data["aabbox"],
                "track_id": loaded_data["track_id"],
                "touch_person": loaded_data["touch_person"],
                "touch_speed": loaded_data["touch_speed"],
                
            }
            self.objects.append(loaded_object)
            self.objects_idx_diction[object_id] = obj_count
            obj_count += 1
            print(f"[off_line_instance_load] Loaded object {object_id}")

        person_files = os.listdir(self.persons_save_path)
        per_count = 0
        for person_file in person_files:
            person_id = person_file.split(".")[0]
            with open(f"{self.persons_save_path}/{person_file}", "rb") as f:
                loaded_data = pickle.load(f) 
            loaded_person = {
                "image_idx": loaded_data["image_idx"],
                "detect_idx": loaded_data["detect_idx"],
                "caption": "_".join(person_id.split("_")[:-1]),
                "id": person_id,
                "point_cloud": loaded_data["point_cloud"],
                "aabbox": loaded_data["aabbox"],
            }

            self.persons.append(loaded_person)
            self.persons_idx_diction[person_id] = per_count
            per_count += 1
            print(f"[off_line_instance_load] Loaded person {person_id}")
    
    def build_dynamic_scene_graph(self, observations):
        run_mode = "on_line"
        self.save_flag = 386 # 260 for MPMMO & SPMMO-A | 195 for SPMMO-B
        spatial_mode = "goal"
        refine_interaction = False
        interaction_record_name = "interactions_2025-08-04_12-11-54"

        try:

            if run_mode == "on_line":
                self.on_line_process(observations)


            elif run_mode == "off_line":
                if self.initialize:
                    self.initialize = False

                    self.off_line_instance_load()

                    if spatial_mode == "load":
                        loaded_interactions_count = self.load_spatial_condition(f"{self.interactions_save_path}/{interaction_record_name}")
                        print("loaded_interactions_count:", loaded_interactions_count)

                rgb = np.load(f"{self.observations_save_path}/rgb/{self.observation_step}.npy")
                mask_image = np.load(f"{self.observations_save_path}/mask/{self.observation_step}.npy")

                if spatial_mode == "load":
                    self.read_loaded_spatial_condition(self.observation_step)
                elif spatial_mode == "check":
                    self.check_spatial_condition(rgb, mask_image, self.observation_step)


                self.observation_step += 1
                self.observation_step %= self.save_flag

                if self.observation_step == self.save_flag - 1:
                    if spatial_mode == "load":
                        if refine_interaction == True:
                            self.refine_interactions()
                            self.save_spatial_condition()
                    elif spatial_mode == "check":
                        self.save_spatial_condition()
                    

            return self.observation_step - 1, self.save_flag

        except Exception as e:
            print(f"Error build dynamic scene graph: {str(e)}")
            print(traceback.format_exc())
            return