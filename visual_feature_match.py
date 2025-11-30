import torch
import cv2
import time
import numpy as np
from transformers import AutoProcessor, AutoModel
from numpy.linalg import norm
from numpy import dot

def cosine_similarity(a, b):
    return dot(a, b) / (norm(a) * norm(b))

# 1. 选择模型并加载到设备
device = "cuda" if torch.cuda.is_available() else "cpu"
feature_extract_model_name = "google/siglip-base-patch16-224"  # 可选: "google/siglip-so400m-patch14-384" 更大可能更强
# 注意: 确认是否支持 `attn_implementation="sdpa"` 或 `"flash_attention_2"` 来加速
feature_image_processor = AutoProcessor.from_pretrained(feature_extract_model_name, padding="max_length")  # 必须设置 padding
feature_extract_model = AutoModel.from_pretrained(feature_extract_model_name).to(device)
feature_extract_model.eval()

# 2. 图像预处理函数
def preprocess_image_for_siglip(image_rgb):
    """
    使用 SigLIP 的处理器预处理图像
    Args:
        image_rgb: RGB 图像 numpy 数组 (H, W, 3)
    Returns:
        torch.Tensor: 预处理后的图像张量
    """
    # 处理器会自动调整大小、归一化、转换为Tensor等
    inputs = feature_image_processor(images=image_rgb, return_tensors="pt", padding="max_length")
    return inputs['pixel_values'].squeeze(0)  # 移除批处理维度以便后续堆叠

# 3. 特征提取函数
def extract_siglip_features(model, pixel_values, device):
    """
    用 SigLIP 提取图像特征
    Args:
        model: 加载的 SigLIP 模型
        pixel_values: 预处理后的图像张量 (C, H, W)
        device: 计算设备
    Returns:
        numpy.array: 归一化后的图像特征向量
    """
    # 添加批处理维度并移至设备
    pixel_values = pixel_values.unsqueeze(0).to(device)

    with torch.no_grad():
        # 获取模型输出
        outputs = model.get_image_features(pixel_values=pixel_values)
        # 对特征进行 L2 归一化
        image_features = torch.nn.functional.normalize(outputs, dim=-1)

    return image_features.squeeze(0).cpu().numpy()  # 移除批处理维度并转回CPU和NumPy

# 4. 读取图像 (BGR -> RGB)
img_bgr = cv2.imread("outputs/_instance_visual.jpg")
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

img_bgr1 = cv2.imread("outputs/_instance_visual_2.jpg")
img_rgb1 = cv2.cvtColor(img_bgr1, cv2.COLOR_BGR2RGB)

# 5. 预处理图像
img_tensor_1 = preprocess_image_for_siglip(img_rgb)
img_tensor_2 = preprocess_image_for_siglip(img_rgb1)

# 6. 提取特征并计算相似度
start_time = time.time()

feat_1 = extract_siglip_features(feature_extract_model, img_tensor_1, device)
feat_2 = extract_siglip_features(feature_extract_model, img_tensor_2, device)

elapsed_time = time.time() - start_time

sim = cosine_similarity(feat_1, feat_2)

print(f"SigLIP特征维度: {feat_1.shape}")
print(f"余弦相似度: {sim:.6f}")
print(f"特征提取耗时: {elapsed_time:.4f} 秒")