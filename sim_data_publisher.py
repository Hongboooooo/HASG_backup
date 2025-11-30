import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import os
import time
from threading import Timer
import numpy as np
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray
from sensor_msgs.msg import PointCloud2, PointField, CameraInfo
from geometry_msgs.msg import TransformStamped, Point, PointStamped, PoseStamped
from std_msgs.msg import Header
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String


class SimDataPublisher(Node):
    def __init__(self):
        super().__init__('image_publisher')
        self.image_publisher = self.create_publisher(Image, 'sim_image', 10)
        self.depth_publisher = self.create_publisher(Image, 'sim_depth', 10)
        self.query_publisher = self.create_publisher(String, '/query_trigger', 10)
        # self.image_publisher = self.create_publisher(Image, 'sim_image', 10)
        self.bridge = CvBridge()
        self.sorted_names = []
        self.image_files = []
        self.depth_files = []
        self.cam_transl_files = []
        self.cam_quat_files = []
        self.current_index = 0
        self.total_index = 0


        self.tf_broadcaster = TransformBroadcaster(self)

        self.finished = False
        
    #camera parameter IsaacSim 360x640
        # self.data_folder = "./sim_data/hospital_tri_reid"
        # self.fx = 458.1245542807029
        # self.fy = 458.1245542807029
        # self.cx = 320.0
        # self.cy = 180.0
        # self.depth_rescale = 1 # for IsaacSim

    #camera parameter 720x1280
        self.data_folder = "./sim_data/MPMMO-B"
        self.fx = 916.2491085614058
        self.fy = 916.2491085614058
        self.cx = 640.0
        self.cy = 360.0
        self.depth_rescale = 1 # for IsaacSim
    
    # #D435i parameter
    #     self.data_folder = "./video_data/realsense_record_wg_cycle_many"
    #     self.fx = 905.6609497070312
    #     self.fy = 905.8185424804688
    #     self.cx = 638.27783203125
    #     self.cy = 371.99566650390625
    #     self.depth_rescale = 0.001 # for realsense D435i


        self.distortion_model = "plumb_bob"
        self.d = [0.0, 0.0, 0.0, 0.0, 0.0]  # 无畸变


        self.world_frame = "map"

        self.timer_period = 0.3  # default 10Hz
        self.timer = self.create_timer(self.timer_period, self.timer_callback)

        self.publish_camera = self.create_publisher(CameraInfo, '/camera_info', 10)

        self.transform_topic = TransformStamped()

        self.camera_info = CameraInfo()

    
    def load_data(self, folder_path):
        # 获取文件夹中所有jpg文件并按名称排序
        file_names = [f.split('.')[0] for f in os.listdir(f"{folder_path}/rgb") if f.lower().endswith('.jpg')]
        file_names_idx = [int(fi) for fi in file_names]
        self.sorted_names = sorted(file_names_idx)
        self.image_files = [os.path.join(f"{folder_path}/rgb", f"{str(f)}.jpg") for f in self.sorted_names]
        self.depth_files = [os.path.join(f"{folder_path}/depth", f"{str(f)}.npy") for f in self.sorted_names]
        self.cam_transl_files = [os.path.join(f"{folder_path}/cam_transl", f"{str(f)}.npy") for f in self.sorted_names]
        self.cam_quat_files = [os.path.join(f"{folder_path}/cam_quat", f"{str(f)}.npy") for f in self.sorted_names]
        self.get_logger().info(f"Loaded {len(self.image_files)} datas")

    def publish_rgb(self, img_path, current_time):
        cv_image = cv2.imread(img_path)
        if cv_image is not None:
            msg = self.bridge.cv2_to_imgmsg(cv_image, encoding="bgr8")
            msg.header.stamp = current_time
            msg.header.frame_id = 'cam'
            self.image_publisher.publish(msg)
            
        else:
            self.get_logger().error(f"Failed to read image: {img_path}")
        # return cv_image

    def publish_depth(self, depth_path, current_time):
        depth = np.load(depth_path)
        depth = depth * self.depth_rescale
        # output_depth = depth.copy()
        if depth is not None:
            depth = depth.squeeze().astype(np.float32)
            depth_msg = self.bridge.cv2_to_imgmsg(depth, encoding="32FC1")
            depth_msg.header.stamp = current_time
            depth_msg.header.frame_id = 'cam'
            self.depth_publisher.publish(depth_msg)
        else:
            self.get_logger().error(f"Failed to read depth: {depth_path}")
        # return depth
    
    def publish_transform(self, translation, rotation, current_time):
        
        # 设置时间戳
        self.transform_topic.header.stamp = current_time
        self.transform_topic.header.frame_id = 'map'  # 父坐标系
        self.transform_topic.child_frame_id = 'cam'    # 子坐标系
        
        # 设置平移
        self.transform_topic.transform.translation.x = float(translation[0])
        self.transform_topic.transform.translation.y = float(translation[1])
        self.transform_topic.transform.translation.z = float(translation[2])
        
        # 设置旋转 (假设npy文件中的旋转已经是四元数形式)
        self.transform_topic.transform.rotation.x = float(rotation[0])
        self.transform_topic.transform.rotation.y = float(rotation[1])
        self.transform_topic.transform.rotation.z = float(rotation[2])
        self.transform_topic.transform.rotation.w = float(rotation[3])
        
        # 发布TF
        self.tf_broadcaster.sendTransform(self.transform_topic)
        
        # self.get_logger().debug(f"Published frame {frame_idx}")

        # return transform.transform.translation, transform.transform.rotation
    
    def publish_cam_info(self):
        
        # 填充头信息
        self.camera_info.header.stamp = self.get_clock().now().to_msg()
        self.camera_info.header.frame_id = 'cam'  # 根据你的坐标系修改
        
        # 填充相机参数
        self.camera_info.height = int(self.cy * 2)
        self.camera_info.width = int(self.cx * 2)
        self.camera_info.distortion_model = self.distortion_model
        self.camera_info.d = self.d
        
        # 内参矩阵 (3x3 row-major)
        self.camera_info.k = [
            self.fx, 0.0,    self.cx,
            0.0,    self.fy, self.cy,
            0.0,    0.0,    1.0
        ]
        
        # 通常将P矩阵设置为与K相同，没有旋转或平移
        self.camera_info.p = [
            self.fx, 0.0,    self.cx, 0.0,
            0.0,    self.fy, self.cy, 0.0,
            0.0,    0.0,    1.0,     0.0
        ]
        
        # 发布消息
        self.publish_camera.publish(self.camera_info)

        
    def timer_callback(self):
        # 循环播放
        if self.current_index >= len(self.image_files):
            self.current_index = 0
            query_msg = String()
            query_msg.data = "Where is the cup last used by the woman?"
            self.query_publisher.publish(query_msg)
            self.get_logger().info(f'Publishing: "{query_msg.data}"')
            self.finished = True
            return
            
        try:

            current_time = self.get_clock().now().to_msg()

            # 发布TF
            transl_path = self.cam_transl_files[self.current_index]
            quat_path = self.cam_quat_files[self.current_index]
            cam_t = np.load(transl_path)
            cam_q = np.load(quat_path)
            self.publish_transform(cam_t, cam_q, current_time)

            # 发布相机参数
            self.publish_cam_info()

            # 读取并发布图像
            img_path = self.image_files[self.current_index]
            self.publish_rgb(img_path, current_time)

            # 读取并发布深度
            depth_path = self.depth_files[self.current_index]
            self.publish_depth(depth_path, current_time)
            

            self.current_index += int(self.timer_period / 0.1)
            

            import psutil, os
            self.total_index += 1
            process = psutil.Process(os.getpid())
            self.get_logger().info(f"{self.total_index} Memory usage: {process.memory_info().rss / 1024**2:.2f} MB")
                        
        except Exception as e:
            self.get_logger().error(f"Error publishing image: {str(e)}")


def main(args=None):
    rclpy.init(args=args)

    sim_data_publisher = SimDataPublisher()
    sim_data_publisher.load_data(sim_data_publisher.data_folder)

    try:
        while rclpy.ok() and not sim_data_publisher.finished:
            rclpy.spin_once(sim_data_publisher, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass

    # 停止 timer
    if sim_data_publisher.timer is not None:
        sim_data_publisher.timer.cancel()

    sim_data_publisher.destroy_node()
    rclpy.shutdown()




if __name__ == '__main__':
    main()