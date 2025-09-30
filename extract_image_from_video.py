import cv2
import os
import numpy as np



video_name = "17_childrendancing"
rgb_video_path = f"./video_data/{video_name}.mp4"
depth_video_path = f"./video_data/{video_name}_vis.mp4"

# 创建输出目录
output_dir = f"./video_data/{video_name}/"
rgb_output_dir = f"{output_dir}/rgb/"
os.makedirs(rgb_output_dir, exist_ok=True)

depth_output_dir = f"{output_dir}/depth/"
os.makedirs(depth_output_dir, exist_ok=True)

# 读取视频
rgb_video = cv2.VideoCapture(rgb_video_path)
success, image = rgb_video.read()
count = 0

while success:
    # 保存帧为JPG
    cv2.imwrite(f"{rgb_output_dir}/{count}.jpg", image)
    success, image = rgb_video.read()
    count += 1

print(f"成功提取 {count} 张RGB图片")

# 读取视频
depth_video = cv2.VideoCapture(depth_video_path)
success, image = depth_video.read()
count = 0


while success:
    # 保存帧为npy
    depth_float = image[:, :, 0].astype(np.float32) / 255.0
    depth_float = 1.0 - depth_float
    np.save(f"{depth_output_dir}/{count}.npy", depth_float)
    success, image = depth_video.read()
    count += 1

print(f"成功提取 {count} 张Depth图片")