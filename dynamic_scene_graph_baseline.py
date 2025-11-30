import os

import torch
import torch.nn.functional as F

import numpy as np

import time

import cv2
import traceback

from grounded_sam2_tracking_baseline import IncrementalObjectTracker
# from grounded_sam2_tracking_chain_link import IncrementalObjectTracker

from scipy.spatial.transform import Rotation
from scipy.ndimage import binary_erosion
from sklearn.cluster import DBSCAN
from skimage.morphology import binary_dilation, disk
import open3d as o3d
from scipy.spatial import KDTree

from io import BytesIO
from openai import OpenAI
import base64

from PIL import Image

import shutil

import pickle

import json
from datetime import datetime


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

        self.goal_distance = 0
        self.success = False
        self.available_range = 1.5
        self.observation_update_interval = 0.1
        self.world_frame = "map"
        self.camera_frame = "RobotRGBCamera"

        self.rgb_height = 360
        self.rgb_weight = 640
        
            # Parameter settings
        self.output_dir = "./outputs/isaacsim/"
        # self.detection_prompt = "person. table. chair. refrigerator. bucket. bin. device. computer. lamp. controller. bag."
        self.detection_prompt = "person. cleaning agent."

        self.objects = []
        self.persons = []
        self.edges = []
        self.interactions = {}
        self.per_count = 0
        self.obj_count = 0
        self.persons_idx_diction = {}
        self.objects_idx_diction = {}
        self.observed_persons = {}

        self.save_flag = 0
        self.max_total_time = 0

        os.makedirs(self.output_dir, exist_ok=True)

        print("start initializing Grounded SAM2")

        # Initialize the object tracker
        self.tracker = IncrementalObjectTracker(
            grounding_model_id="IDEA-Research/grounding-dino-tiny",
            sam2_model_cfg="configs/sam2.1/sam2.1_hiera_l.yaml",
            sam2_ckpt_path="./checkpoints/sam2.1_hiera_large.pt",
            device="cuda",
            prompt_text="hand.",
            detection_interval=20,
        )
        self.tracker.set_prompt(self.detection_prompt)

        self.llm_name = "gpt-4.1-2025-04-14"
        self.vlm_name = "gpt-4.1-2025-04-14"
        self.api_key = ""
        self.base_url = "https://api.openai.com/v1/"
        self.LLM_client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        self.VLM_client = OpenAI(api_key=self.api_key, base_url=self.base_url)

        # self.processor = ThreadPoolExecutor(max_workers=1)

        self.img_save_path = f"./outputs/observation/"
        if os.path.exists(self.img_save_path):
            shutil.rmtree(self.img_save_path)
        os.makedirs(self.img_save_path, exist_ok=True)
        self.scene = "hospital_tri"
        self.objects_save_path = f"./outputs/{self.scene}/objects/"
        self.persons_save_path = f"./outputs/{self.scene}/persons/"
        self.observations_save_path = f"./outputs/{self.scene}/observations/"
        self.interactions_save_path = f"./outputs/{self.scene}/interactions/"
        os.makedirs(self.objects_save_path, exist_ok=True)
        os.makedirs(self.persons_save_path, exist_ok=True)
        os.makedirs(self.interactions_save_path, exist_ok=True)
        os.makedirs(f"{self.observations_save_path}/mask", exist_ok=True)
        os.makedirs(f"{self.observations_save_path}/rgb", exist_ok=True)

        current_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.interaction_folder_name_with_time = f"interactions_{current_timestamp}"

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
    
    def process_pointcloud(self, points, caption):
        points = points
        points = points[points[:,2]>=self.pc_altitude_threshold]
        if caption == "person":
            points = self.keep_largest_cluster_dbscan(point_cloud=points, eps=0.2)
        else:
            points = self.remove_small_clusters(point_cloud=points, eps=0.1, min_cluster_size=50)
        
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
            "point_cloud": detection[3],
            "aabbox": detection[4],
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

    def _try_merge_pointcloud(
            self, 
            new_points, 
            known_points, 
            dist_threshold=0.01, 
            min_overlap_ratio=0.1,
            keep_size = 1000,
        ):
        if len(new_points) == 0 or len(known_points) == 0:
            return None
        
        # 构建KDTree
        tree = KDTree(known_points)
        dists, _ = tree.query(new_points, k=1)
        
        # 计算重叠比例
        overlap_ratio = (dists < dist_threshold).mean()

        if overlap_ratio >= min_overlap_ratio:
            merged_points = np.vstack([known_points, new_points])
            sampled_points = self.voxel_downsample(merged_points, 0.01)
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
                # 尝试合并点云
                merged = self._try_merge_pointcloud(
                    det[3],  # point_cloud
                    self.objects[max_iou_idx]["point_cloud"]
                )
                if merged is not None:
                    otm = self.objects[max_iou_idx]["id"]
                    # 更新已知物体
                    self.objects[max_iou_idx]["image_idx"].append(det[0])
                    self.objects[max_iou_idx]["detect_idx"][det[0]] = [det[1]]
                    self.objects[max_iou_idx]["point_cloud"] = merged
                    self.objects[max_iou_idx]["aabbox"] = self.compute_aabb(merged)
                else:
                    otm = self.objects[max_iou_idx]["id"]
                    self.add_new_object(det)
            else:
                self.add_new_object(det)

    def add_detections_batch(self, detections):
        """
        批量处理多个检测对象
        detections: List[Tuple(img_idx, detect_idx, instance_name, point_cloud, aabbox)]
        """

        # for d in detections:
        #     print("detections' class name:", d[2])

        # 预处理：分离人和物体
        person_dets = [d for d in detections if d[2] == "person"]
        object_dets = [d for d in detections if d[2] != "person"]
        dynamic_object_dets = [d for d in object_dets if d[2].split("_")[-1] == "dynamic"]
        static_object_dets = [d for d in object_dets if d[2].split("_")[-1] != "dynamic"]

        # 处理人
        if person_dets:
            self._process_person_detections(person_dets)
        
        # # 处理物体
        # if object_dets:
        #     self._process_object_detections(object_dets)

        if dynamic_object_dets:
            self._process_person_detections(dynamic_object_dets)

        if static_object_dets:
            self._process_object_detections(object_dets)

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
                # iid = self.objects[i]["id"]
                # jid = self.objects[max_sim_arg]["id"]
                # print(f"spatial similiarity {iid} -> {jid} :", iou_matrix[i][max_sim_arg])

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
    
    def get_vlm_response(self, prompt, image):
        buffered = BytesIO()
        image.save(buffered, format='PNG')
        image_bytes = base64.b64encode(buffered.getvalue())
        image_str = str(image_bytes, 'utf-8')

        # print(">>>>>>>>>VLM_sent_message>>>>>>>>>\n", prompt)
        # print(">>>>>>>>>VLM_sent_message>>>>>>>>>")
        
        chat_completion = self.VLM_client.chat.completions.create(
            messages=[
                {
                    'role': 'user',
                    'content': [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image_str}}
                    ]
                }
            ],
            model=self.vlm_name,
        )
        # print("<<<<<<<<<VLM_reponse<<<<<<<<<\n", chat_completion.choices[0].message.content)
        # print("<<<<<<<<<VLM_reponse<<<<<<<<<")
        return chat_completion.choices[0].message.content
    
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
                observe_idx = round(float(interaction["time_stamp"]) / 0.1) # TODO add time stamp adjustment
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

        person_boxes = np.array([per["aabbox"][per["image_idx"][observation_idx]] for per in self.persons])  # aabbox
        object_boxes = np.array([obj["aabbox"] for obj in self.objects])
        
        persons_speed = np.zeros((len(self.persons),3))
        objects_speed = np.zeros((len(self.objects),3))


        # print(f"person_boxes: {person_boxes} | object_boxes: {object_boxes}")

        touch_matrix = self.batch_compute_iou_person(person_boxes, object_boxes, person_boxes_extend=[0.1,0.1,0.1])

        spatial_matrix = self.batch_compute_iou_person(person_boxes, object_boxes, person_boxes_extend=[1,1,1], object_boxes_scale=1)

        communicate_matrix = self.batch_compute_iou_person(person_boxes, person_boxes, person_boxes_extend=[0.5,0.5,0.5], object_boxes_extend=[0.5,0.5,0.5])
        np.fill_diagonal(communicate_matrix, 0)
        # print("touch_matrix:", touch_matrix)

        self.edges = []

        for person_idx, person in enumerate(self.persons):

            touch_object_list = {}
            near_object_list = {}
            communicate_list = {}

            touch_object_list[person_idx] = [idx for idx, ti in enumerate(touch_matrix[person_idx]) if ti > 0]
            near_object_list[person_idx] = [idx for idx, ni in enumerate(spatial_matrix[person_idx]) if ni > 0]
            communicate_list[person_idx] = [idx for idx, ci in enumerate(communicate_matrix[person_idx]) if ci > 0]

            # print("touch_object_list:", touch_object_list)


            if (observation_idx-1) in self.persons[person_idx]["point_cloud"]:
                current_point_cloud = self.persons[person_idx]["point_cloud"][observation_idx]
                previous_point_cloud = self.persons[person_idx]["point_cloud"][observation_idx-1]
                persons_speed[person_idx] = self.cloud_mean_speed(current_point_cloud, previous_point_cloud, 0.1) # TODO add time stamp for accurate speed calculation

            scalar_speed = np.linalg.norm(persons_speed[person_idx])
            self.persons[person_idx]["speed"] = scalar_speed


            for c_idx in communicate_list[person_idx]:
                relative_speed = persons_speed[person_idx] - persons_speed[c_idx]
                scalar_relative_speed = np.linalg.norm(relative_speed)
                if scalar_relative_speed <= 0.1:
                    last_observation_idx = self.persons[person_idx]["image_idx"][observation_idx]
                    subject_person_mask = (mask_image[...,None] == self.persons[person_idx]["detect_idx"][last_observation_idx]).any(axis=-1)
                    if last_observation_idx in self.persons[c_idx]["detect_idx"]:
                        object_person_mask = (mask_image[...,None] == self.persons[c_idx]["detect_idx"][last_observation_idx]).any(axis=-1)
                        interaction_mask = subject_person_mask | object_person_mask
                    else:
                        interaction_mask = subject_person_mask
                    masked_image = np.where(interaction_mask[:,:,None], rgb, 255)

                    concatenated_image = np.concatenate([masked_image, rgb], axis=0)
                    concatenated_image = concatenated_image[:,:,[2,1,0]]

                    response = "no"
                    feed_image = Image.fromarray(concatenated_image)
                    response = self.get_vlm_response(
                        image=feed_image,
                        prompt=f"Here is a concatenated photo. The top half of the concatenated photo shows the segmentation of two person who maybe have an interaction relation with each other. The lower half of the concatenated photo shows the original image from which the segmentation comes. According to the concatenated photo, determine the interaction type between these two persons. If the interaction can be clearly defined, then only reply brief words, such as \"talk to\" etc. If no clear interaction, only reply \"no\""
                    )
                    
                    subject_p_id = self.persons[person_idx]["id"]
                    object_p_id = self.persons[c_idx]["id"]
                    Image.fromarray(concatenated_image).save(f"{self.img_save_path}/{last_observation_idx}_{subject_p_id}_{object_p_id}_{response}.png")

                    new_edge = {
                        "start_end":np.asarray(self.persons[person_idx]["aabbox"][last_observation_idx][:3]) + [0,0,0.3],
                        "touch_end":np.asarray(self.persons[c_idx]["aabbox"][last_observation_idx][:3]) + [0,0,0.3],
                        "relation":response,
                    }
                    self.edges.append(new_edge)

                    p_p_distance = np.linalg.norm(person_boxes[person_idx][:3] - person_boxes[c_idx][:3])
                    time_stamp = f"{(observation_idx * 0.1):.2f}" # TODO add time stamp
                    record_interaction = {
                        "time_stamp": time_stamp, 
                        "subject": self.persons[person_idx]["id"],
                        "interaction": response,
                        "object": self.persons[c_idx]["id"],
                        "distance_between_subject_and_object": f"{p_p_distance:.3f}",
                        "interact_type": "ipp"
                    }
                    if observation_idx in self.interactions:
                        self.interactions[observation_idx].append(record_interaction)
                    else:
                        self.interactions[observation_idx] = [record_interaction]

            
            
            for t_idx in touch_object_list[person_idx]:
                relative_speed = persons_speed[person_idx] - objects_speed[t_idx]
                scalar_relative_speed = np.linalg.norm(relative_speed)
                if scalar_relative_speed <= 0.1:

                    last_observation_idx = self.persons[person_idx]["image_idx"][observation_idx]

                    person_mask = (mask_image[...,None] == self.persons[person_idx]["detect_idx"][last_observation_idx]).any(axis=-1)

                    if last_observation_idx in self.objects[t_idx]["detect_idx"]:
                        object_mask = (mask_image[...,None] == self.objects[t_idx]["detect_idx"][last_observation_idx]).any(axis=-1)
                        interaction_mask = person_mask | object_mask
                    else:
                        interaction_mask = person_mask
                    masked_image = np.where(interaction_mask[:,:,None], rgb, 255)
                    
                    
                    concatenated_image = np.concatenate([masked_image, rgb], axis=0)
                    concatenated_image = concatenated_image[:,:,[2,1,0]]

                    response = "no"
                    feed_image = Image.fromarray(concatenated_image)
                    response = self.get_vlm_response(
                        image=feed_image,
                        prompt=f"Here is a concatenated photo. The top half of the concatenated photo shows the segmentation of one object and one person who maybe have an interaction relation with this object. The lower half of the concatenated photo shows the original image from which the segmentation comes. According to the concatenated photo, determine the interaction between the object and the human. If the interaction can be clearly defined, then only reply brief words, such as \"watching\", \"lie on\", \"read\" etc. If no clear interaction, only reply \"no\""
                    )

                    obj_id = self.objects[t_idx]["id"]
                    Image.fromarray(concatenated_image).save(f"{self.img_save_path}/{last_observation_idx}_{person_idx}_{obj_id}_{response}.png")

                    new_edge = {
                        "start_end":self.persons[person_idx]["aabbox"][last_observation_idx][:3],
                        "touch_end":self.objects[t_idx]["aabbox"][:3],
                        "relation":response,
                    }
                    self.edges.append(new_edge)

                    sub_obj_distance = np.linalg.norm(person_boxes[person_idx][:3] - object_boxes[t_idx][:3])
                    time_stamp = f"{(observation_idx * 0.1):.2f}" # TODO add time stamp
                    record_interaction = {
                        "time_stamp": time_stamp, 
                        "subject": self.persons[person_idx]["id"],
                        "interaction": response,
                        "object": self.objects[t_idx]["id"],
                        "distance_between_subject_and_object": f"{sub_obj_distance:.3f}",
                        "interact_type": "ipo" 
                    }
                    if observation_idx in self.interactions:
                        self.interactions[observation_idx].append(record_interaction)
                    else:
                        self.interactions[observation_idx] = [record_interaction]
                    # self.save_dict_with_time(record_interaction, self.persons[person_idx]["id"])

            # for n_idx in near_object_list[person_idx]:

            # # # compare experiment 1:
            # # # LLM spatial edge:
            # #     p_bbox_c = person_boxes[person_idx][:3]
            # #     p_bbox_e = person_boxes[person_idx][3:]
            # #     o_bbox_c = object_boxes[n_idx][:3]
            # #     o_bbox_e = object_boxes[n_idx][3:]
            # #     feed_prompt = f"person's axis-aligned bounding box center: \"{p_bbox_c}\". person's axis-aligned bounding box extent: \"{p_bbox_e}\". object's axis-aligned bounding box center: \"{o_bbox_c}\". object's axis-aligned bounding box extent: \"{o_bbox_e}\". According to the given informations, what is the spatial relation between the person and the object? Only reply brief words, such as near, on, below."
            # #     response = self.get_llm_response(
            # #         prompt=feed_prompt
            # #     )
            
            # # bbox-based spatial edge:
            #     response = self.define_spatial_edge(person_boxes[person_idx], object_boxes[n_idx])

            #     new_edge = {
            #         "start_end":person_boxes[person_idx][:3],
            #         "touch_end":object_boxes[n_idx][:3],
            #         "relation":response,
            #     }
            #     self.edges.append(new_edge)

            #     sub_obj_distance = np.linalg.norm(person_boxes[person_idx][:3] - object_boxes[n_idx][:3])
            #     time_stamp = f"{(observation_idx * 0.1):.2f}" # TODO add time stamp
            #     record_interaction = {
            #         "time_stamp": time_stamp, 
            #         "subject": self.persons[person_idx]["id"],
            #         "interaction": response,
            #         "object": self.objects[n_idx]["id"],
            #         "distance_between_subject_and_object": f"{sub_obj_distance:.3f}",
            #         "interact_type": "spo" 
            #     }

            #     if observation_idx in self.interactions:
            #         self.interactions[observation_idx].append(record_interaction)
            #     else:
            #         self.interactions[observation_idx] = [record_interaction]

    
    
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


        # detection and segmentation

        detect_start_time = time.time()

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            detected_amount = self.tracker.add_image_link(rgb)



        detect_done_time = time.time()

        detection_time = detect_done_time - detect_start_time

        if detected_amount == 0:
            print(f"[Warning] Skipped frame {self.observation_step} due to empty result.")
            return

        frame_masks = self.tracker.last_mask_dict

        human_mask = self.obtain_person_mask(frame_masks)

        B_sum_time = 0
        C_sum_time = 0
        D_sum_time = 0
        E_sum_time = 0
        F_sum_time = 0

        detections = []
        detect_idx = 0
        mask_image = np.full((frame_masks.mask_height, frame_masks.mask_width), -1)
        for obj_id, obj_info in frame_masks.labels.items():
            
            instance_name = obj_info.class_name.strip().lower()
            
            processed_bool_mask = self.process_mask(obj_info.mask, instance_name, human_mask)

            points = self.depth_to_pc_world(depth, processed_bool_mask, observations['transl'], observations['quat'])


            sampled_points = points

            if points.shape[0] <= 0:
                continue

            D_start_time = time.time()
            sampled_points = self.voxel_downsample(points, 0.02)
            D_end_time = time.time()
            D_time = D_end_time - D_start_time
            D_sum_time += D_time
            # print("D time:", D_time)

            # print(f"points {obj_id}:", points.shape, points.dtype)
            # print(f"sampled points {obj_id}:", sampled_points.shape, sampled_points.dtype)

            if sampled_points.shape[0] <= 0:
                continue

            E_start_time = time.time()
            processed_points = self.process_pointcloud(sampled_points, instance_name)
            E_end_time = time.time()
            E_time = E_end_time - E_start_time
            E_sum_time += E_time
            # print("E time:", E_time)


            F_start_time = time.time()
            if processed_points.shape[0] > 10:

                aabbox = self.compute_aabb(processed_points)
                detections.append((self.observation_step, detect_idx, instance_name, processed_points, aabbox, obj_id))

                mask_image[processed_bool_mask] = detect_idx

                detect_idx += 1

            F_end_time = time.time()
            F_time = F_end_time - F_start_time
            F_sum_time += F_time
            # print("F time:", F_time)

        # print(">>>->>>->>> D sum time:", D_sum_time)
        # print(">>>->>>->>> E sum time:", E_sum_time)
        # print(">>>->>>->>> F sum time:", F_sum_time)

        G_start_time = time.time()
        self.add_detections_batch(detections)
        G_end_time = time.time()
        G_time = G_end_time - G_start_time
        # print(">>>->>>->>> G time:", G_time)

        # print("self.observed_persons:", self.observed_persons)

        if (interval_step+1) == self.updata_interval:
            self.refine_objects()


        # self.check_spatial_condition(rgb, mask_image, self.observation_step)

        # if self.observation_step <= self.save_flag:
        #     np.save(f"{self.observations_save_path}/mask/{self.observation_step}.npy", mask_image)
        #     np.save(f"{self.observations_save_path}/rgb/{self.observation_step}.npy", rgb)

        if self.observation_step == self.save_flag:
            for oi in self.objects:
                obj_id = oi["id"]
                with open(f"{self.objects_save_path}/{obj_id}.pkl", "wb") as f:
                        pickle.dump(oi, f)
                print(f"Saved object {obj_id}")

            for pi in self.persons:
                per_id = pi["id"]
                with open(f"{self.persons_save_path}/{per_id}.pkl", "wb") as f:
                        pickle.dump(pi, f)

                print(f"Saved person {per_id}")


        self.observation_step += 1

        total_time = time.time() - start_time
        other_time = total_time - detection_time

        if total_time > self.max_total_time:
            self.max_total_time = total_time
        print(f"[Frame {self.observation_step}] Max Total Time: {self.max_total_time}")
        print(f"[Frame {self.observation_step}] Processing frame total time: {total_time} | detection time: {detection_time} | other time: {other_time} | Detected instances amount: {detected_amount}")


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
        self.save_flag = 326
        spatial_mode = "load"
        refine_interaction = False
        interaction_record_name = "interactions_2025-08-04_12-11-54"

        try:
            if self.initialize:
                self.initialize = False
                if run_mode == "off_line":

                    self.off_line_instance_load()

                    if spatial_mode == "load":
                        loaded_interactions_count = self.load_spatial_condition(f"{self.interactions_save_path}/{interaction_record_name}")
                        print("loaded_interactions_count:", loaded_interactions_count)

        
            if run_mode == "on_line":
                self.on_line_process(observations)
          
            elif run_mode == "off_line":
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
        
def main():
    # Example usage
    dsg = DynamicSceneGraph()
    max_frames = 500
    data_path = "./sim_data/hospital_tri"

    try:
        frame_idx = 0
        while True:

            rgb = cv2.imread(f"{data_path}/rgb/{frame_idx}.jpg")
            depth = np.load(f"{data_path}/depth/{frame_idx}.npy")
            transl = np.load(f"{data_path}/cam_transl/{frame_idx}.npy")
            quat = np.load(f"{data_path}/cam_quat/{frame_idx}.npy")
            
            observations = {}

            observations['rgb'] = rgb.astype(np.uint8)
            observations['depth'] = depth.astype(np.float32).squeeze()
            observations['transl'] = transl
            observations['quat'] = quat
            observations['fx'] = 458.1245542807029
            observations['fy'] = 458.1245542807029
            observations['cx'] = 640.0
            observations['cy'] = 360.0

            dsg.build_dynamic_scene_graph(observations)
            # if process_image is None or not isinstance(process_image, np.ndarray):
            #     print(f"[Warning] Skipped frame {frame_idx} due to empty result.")
            #     frame_idx += 1
            #     continue

            # process_image_bgr = cv2.cvtColor(process_image, cv2.COLOR_RGB2BGR)
            # cv2.imshow("Live Inference", process_image_bgr)

            
            # if cv2.waitKey(1) & 0xFF == ord('q'):
            #     print("[Info] Quit signal received.")
            #     break

            # tracker.save_current_state(output_dir=output_dir, raw_image=frame_rgb)

            frame_idx += 1

            if frame_idx >= max_frames:
                print(f"[Info] Reached max_frames {max_frames}. Stopping.")
                break


    except KeyboardInterrupt:
        print("[Info] Interrupted by user (Ctrl+C).")
        
        
    
if __name__ == "__main__":
    main()