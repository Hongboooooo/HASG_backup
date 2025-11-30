import copy
import os

import cv2
import numpy as np
import supervision as sv
import torch
from PIL import Image
from sam2.build_sam import build_sam2, build_sam2_video_predictor
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from utils.common_utils import CommonUtils
from utils.mask_dictionary_model import MaskDictionaryModel, ObjectInfo
from utils.track_utils import sample_points_from_masks
from utils.video_utils import create_video_from_images
from transformers import AutoProcessor, AutoModel
import matplotlib.pyplot as plt

import time
from scipy.optimize import linear_sum_assignment
from numpy.linalg import norm
from numpy import dot

# Setup environment
torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
if torch.cuda.get_device_properties(0).major >= 8:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


class GroundingDinoPredictor:
    """
    Wrapper for using a GroundingDINO model for zero-shot object detection.
    """

    def __init__(self, model_id="IDEA-Research/grounding-dino-tiny", device="cuda"):
        """
        Initialize the GroundingDINO predictor.
        Args:
            model_id (str): HuggingFace model ID to load.
            device (str): Device to run the model on ('cuda' or 'cpu').
        """
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(
            device
        )

    def predict(
        self,
        image: "PIL.Image.Image",
        text_prompts: str,
        box_threshold=0.25,
        text_threshold=0.25,
    ):
        """
        Perform object detection using text prompts.
        Args:
            image (PIL.Image.Image): Input RGB image.
            text_prompts (str): Text prompt describing target objects.
            box_threshold (float): Confidence threshold for box selection.
            text_threshold (float): Confidence threshold for text match.
        Returns:
            Tuple[Tensor, List[str]]: Bounding boxes and matched class labels.
        """
        inputs = self.processor(
            images=image, text=text_prompts, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)

        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[image.size[::-1]],
        )

        return results[0]["boxes"], results[0]["labels"]


class SAM2ImageSegmentor:
    """
    Wrapper class for SAM2-based segmentation given bounding boxes.
    """

    def __init__(self, sam_model_cfg: str, sam_model_ckpt: str, device="cuda"):
        """
        Initialize the SAM2 image segmentor.
        Args:
            sam_model_cfg (str): Path to the SAM2 config file.
            sam_model_ckpt (str): Path to the SAM2 checkpoint file.
            device (str): Device to load the model on ('cuda' or 'cpu').
        """

        self.device = device
        sam_model = build_sam2(sam_model_cfg, sam_model_ckpt, device=device)
        self.predictor = SAM2ImagePredictor(sam_model)
        self.any_predictor = SAM2AutomaticMaskGenerator(sam_model)


    def set_image(self, image: np.ndarray):
        """
        Set the input image for segmentation.
        Args:
            image (np.ndarray): RGB image array with shape (H, W, 3).
        """
        self.predictor.set_image(image)

    def predict_masks_any(self, image: np.ndarray):
        # st = time.time()
        # full any seg use 1.2s
        
        segments = self.any_predictor.generate(image) # ndarray(n, h, w) bool 

        # et= time.time()
        # print("anything segmentation used time:", et - st)
        print("num of any segments:", len(segments))
        print("segments_0 shape_0", segments[0]["segmentation"].shape[0])
        print("segments_0 shape_1", segments[0]["segmentation"].shape[1])
        print(type(segments))

        any_masks = np.zeros((len(segments), segments[0]["segmentation"].shape[0], segments[0]["segmentation"].shape[1]))
        any_boxes = np.zeros((len(segments), 4))
        any_labels_list = []
        for si, seg in enumerate(segments):
            am = seg["segmentation"]
            amm = np.zeros_like(am)
            amm[am] = 1.0
            any_masks[si] = amm
            bbox_x, bbox_y, bbox_w, bbox_h = seg["bbox"]
            bbox_x1 = bbox_x - bbox_w / 2
            bbox_y1 = bbox_y - bbox_h / 2
            bbox_x2 = bbox_x + bbox_w / 2
            bbox_y2 = bbox_y + bbox_h / 2
            any_boxes[si] = [bbox_x1, bbox_y1, bbox_x2, bbox_y2]
            any_labels_list.append("person")

        print("any_boxes:", any_boxes)
        

        return any_masks, any_boxes, any_labels_list

    def predict_masks_from_boxes(self, boxes: torch.Tensor):
        """
        Predict segmentation masks from given bounding boxes.
        Args:
            boxes (torch.Tensor): Bounding boxes as (N, 4) tensor.
        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray]:
                - masks: Binary masks per box, shape (N, H, W)
                - scores: Confidence scores for each mask
                - logits: Raw logits from the model
        """
        masks, scores, logits = self.predictor.predict(
            point_coords=None,
            point_labels=None,
            box=boxes,
            multimask_output=False,
        )

        # Normalize shape to (N, H, W)
        if masks.ndim == 2:
            masks = masks[None]
            scores = scores[None]
            logits = logits[None]
        elif masks.ndim == 4:
            masks = masks.squeeze(1)

        return masks, scores, logits
    

def crop_image_with_bbox(image_np:np.ndarray, bbox:np.ndarray):
        """
        使用边界框裁切RGB图像
        
        Args:
            image_np: numpy数组表示的RGB图像 (H, W, 3)
            bbox_tensor: torch.Tensor of shape [4] 
            bbox_format: 'xyxy', 'xywh', or 'normalized_xyxy'
        
        Returns:
            cropped_image: 裁切后的图像
        """
        
        # 获取图像尺寸
        height, width = image_np.shape[:2]
        
        x_min, y_min, x_max, y_max = bbox
        
        # 确保坐标在图像范围内
        x_min = max(0, int(round(x_min)))
        y_min = max(0, int(round(y_min)))
        x_max = min(width, int(round(x_max)))
        y_max = min(height, int(round(y_max)))
        
        # 裁切图像
        cropped_image = image_np[y_min:y_max, x_min:x_max]
        
        return cropped_image

class IncrementalObjectTracker:
    def __init__(
        self,
        grounding_model_id="IDEA-Research/grounding-dino-tiny",
        # sam2_model_cfg="configs/sam2.1/sam2.1_hiera_b+.yaml",
        # sam2_ckpt_path="./checkpoints/sam2.1_hiera_base_plus.pt",
        sam2_model_cfg="configs/sam2.1/sam2.1_hiera_t.yaml",
        sam2_ckpt_path="./checkpoints/sam2.1_hiera_tiny.pt",
        device="cuda",
        prompt_text="car.",
        detection_interval=20,
        max_wait_steps=10,
    ):
        """
        Initialize an incremental object tracker using GroundingDINO and SAM2.
        Args:
            grounding_model_id (str): HuggingFace model ID for GroundingDINO.
            sam2_model_cfg (str): Path to SAM2 model config file.
            sam2_ckpt_path (str): Path to SAM2 model checkpoint.
            device (str): Device to run the models on ('cuda' or 'cpu').
            prompt_text (str): Initial text prompt for detection.
            detection_interval (int): Frame interval between full detections.
        """
        self.device = device
        self.detection_interval = detection_interval
        self.max_wait_steps = max_wait_steps
        self.prompt_text = prompt_text

        self.tracking_count = 0

        # Load models
        self.grounding_predictor = GroundingDinoPredictor(
            model_id=grounding_model_id, device=device
        )
        self.sam2_segmentor = SAM2ImageSegmentor(
            sam_model_cfg=sam2_model_cfg,
            sam_model_ckpt=sam2_ckpt_path,
            device=device,
        )
        self.video_predictor = build_sam2_video_predictor(
            sam2_model_cfg, sam2_ckpt_path
        )

        # Initialize inference state
        self.inference_state = self.video_predictor.init_state()
        self.inference_state["images"] = torch.empty((0, 3, 1024, 1024), device=device)
        self.total_frames = 0
        self.objects_count = 0
        self.frame_cache_limit = detection_interval - 1  # or higher depending on memory
        self.tracking_mode = False

        # Store tracking results
        self.last_mask_dict = MaskDictionaryModel()
        self.start_tracking_dict = MaskDictionaryModel()

        # 1. 选择模型并加载到设备
        self.feature_extract_model_name = "google/siglip-base-patch16-224"  # 可选: "google/siglip-so400m-patch14-384" 更大可能更强
        # 注意: 确认是否支持 `attn_implementation="sdpa"` 或 `"flash_attention_2"` 来加速
        self.feature_image_processor = AutoProcessor.from_pretrained(self.feature_extract_model_name, padding="max_length", use_fast=True)  # 必须设置 padding
        self.feature_extract_model = AutoModel.from_pretrained(self.feature_extract_model_name).to(device)
        self.feature_extract_model.eval()

        self.person_feature_dict = {}
        self.tracking_persons_id = []

        self.test_any_segment = False

        self.obj_to_rm = []

    
    # 2. 图像预处理函数
    def preprocess_image_for_siglip(self, image_rgb):
        """
        使用 SigLIP 的处理器预处理图像
        Args:
            image_rgb: RGB 图像 numpy 数组 (H, W, 3)
        Returns:
            torch.Tensor: 预处理后的图像张量
        """
        # 处理器会自动调整大小、归一化、转换为Tensor等
        inputs = self.feature_image_processor(images=image_rgb, return_tensors="pt", padding="max_length")
        return inputs['pixel_values'].squeeze(0)  # 移除批处理维度以便后续堆叠

    # 3. 特征提取函数
    def extract_siglip_features(self, pixel_values):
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
        pixel_values = pixel_values.unsqueeze(0).to(self.device)

        with torch.no_grad():
            # 获取模型输出
            outputs = self.feature_extract_model.get_image_features(pixel_values=pixel_values)
            # 对特征进行 L2 归一化
            image_features = torch.nn.functional.normalize(outputs, dim=-1)

        return image_features.squeeze(0).cpu().numpy()  # 移除批处理维度并转回CPU和NumPy
    
    def image_embedding(self, mask, box, image, fi, bi):
        mask = mask.cpu().numpy() if torch.is_tensor(mask) else mask
        box = box.cpu().numpy() if torch.is_tensor(box) else box
        bool_mask = mask > 0.0
        white = np.ones_like(image) * 255
        white[bool_mask] = image[bool_mask]

        cropped_image = crop_image_with_bbox(white, box)

        # print("cropped_image:", cropped_image.shape)
        # print("box:", box)

    # # save image to debug
    #     image_bgr = cv2.cvtColor(cropped_image, cv2.COLOR_RGB2BGR)
    #     cv2.imwrite(os.path.join("./outputs", f"_instance_visual_{fi}_{bi}" + ".jpg"), image_bgr)

        img_tensor = self.preprocess_image_for_siglip(cropped_image)

        embedding = self.extract_siglip_features(img_tensor)

        return embedding

    def build_new_detect_dict(self, boxes, labels, masks, image_np, frame_idx, background_value = 0):
        mask_dict = MaskDictionaryModel(
            promote_type="mask", mask_name=f"mask_{self.total_frames:05d}.npy"
        )

        if boxes.shape[0] == 0:
            return mask_dict

        box_list=torch.tensor(boxes).to(self.device)
        label_list=labels
        mask_list=torch.tensor(masks).to(self.device)
        mask_img = torch.zeros(mask_list.shape[-2:])
        anno_2d = {}

        for idx, (mask, box, label) in enumerate(zip(mask_list, box_list, label_list)):
            final_index = background_value + idx + 1

            if mask.shape[0] != mask_img.shape[0] or mask.shape[1] != mask_img.shape[1]:
                raise ValueError("The mask shape should be the same as the mask_img shape.")

            mask_img[mask == True] = final_index

            name = label
            box = box # .numpy().tolist()
            if name == "person":
                embedding = self.image_embedding(mask, box, image_np, frame_idx, idx)
                new_annotation = ObjectInfo(instance_id = final_index, mask = mask, class_name = name, embedding = embedding)
                new_annotation.update_box()
            else:
                new_annotation = ObjectInfo(instance_id = final_index, mask = mask, class_name = name)
                new_annotation.update_box()
            anno_2d[final_index] = new_annotation
            print(f"detected new id: {final_index} | {name}")

        # np.save(os.path.join(output_dir, output_file_name), mask_img.numpy().astype(np.uint16))
        mask_dict.mask_height = mask_img.shape[0]
        mask_dict.mask_width = mask_img.shape[1]
        mask_dict.labels = anno_2d

        return mask_dict
    
    def filter_contained_detections(self, boxes, masks_np, bbox_thr=0.95, mask_thr=0.3, device="cuda"):
        """
        boxes: (N,4) torch.tensor, xyxy 格式
        masks_np: (N,H,W) numpy array, 0/1 float mask
        bbox_thr: bbox containment 阈值
        mask_thr: mask containment 阈值
        """
        # --- Step 0: 转成 torch tensor ---
        masks = torch.from_numpy(masks_np).to(device=device, dtype=torch.bool)  # (N,H,W)
        boxes = boxes.to(device)

        N, H, W = masks.shape

        # --- Step 1: BBox containment check ---
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

        inter_x1 = torch.max(boxes[:, None, 0], boxes[None, :, 0])
        inter_y1 = torch.max(boxes[:, None, 1], boxes[None, :, 1])
        inter_x2 = torch.min(boxes[:, None, 2], boxes[None, :, 2])
        inter_y2 = torch.min(boxes[:, None, 3], boxes[None, :, 3])
        inter_w = (inter_x2 - inter_x1).clamp(min=0)
        inter_h = (inter_y2 - inter_y1).clamp(min=0)
        inter_area = inter_w * inter_h

        ratio = inter_area / areas[:, None].clamp(min=1)

        area_i = areas[:, None]
        area_j = areas[None, :]
        candidate = (area_i < area_j) & (ratio > bbox_thr)

        # print("candidate:", candidate)

        # --- Step 2: Mask containment check ---
        if candidate.any():
            flat_masks = masks.reshape(N, -1).to(torch.float32)  # (N, H*W)

            # (N,N) 矩阵，pairwise intersection
            inter_mask = torch.matmul(flat_masks, flat_masks.T)

            mask_area = flat_masks.sum(dim=1)

            mask_ratio = inter_mask / mask_area[:, None].clamp(min=1)

            # print("mask_ratio:", mask_ratio)

            contained = candidate & (mask_ratio > mask_thr)
        else:
            contained = torch.zeros((N, N), dtype=torch.bool, device=device)

        # --- Step 3: 删除被包含的 ---
        keep = ~contained.any(dim=1)

        return keep
    
    def remove_blur_person(self, boxes, labels, masks_np):
        remove_list = []
        for bi, mask in enumerate(masks_np): 
            if labels[bi] == "person":
                bool_mask = mask > 0.0
                if bool_mask.sum() < 3000: # 1000 for IsaacSim | 10000 for D435i
                    remove_list.append(bi)

        remove_mask = torch.ones(boxes.size(0), dtype=torch.bool)
        remove_mask[remove_list] = False
        return remove_mask
    
    def reset_tracker_and_add_new_image(self, image_np: np.ndarray, mask_dict: MaskDictionaryModel):

        self.inference_state = self.video_predictor.init_state()
        self.inference_state["images"] = torch.empty(
            (0, 3, 1024, 1024), device=self.device
        )
        (
            self.inference_state["video_height"],
            self.inference_state["video_width"],
        ) = image_np.shape[:2]

        self.video_predictor.reset_state(self.inference_state)

        frame_idx = self.video_predictor.add_new_frame(
            self.inference_state, image_np
        )

        for object_id, object_info in mask_dict.labels.items():
            frame_idx, _, _ = self.video_predictor.add_new_mask( # cannot dynamically add new masks without reset
                self.inference_state,
                frame_idx,
                object_id,
                object_info.mask,
            )
        return frame_idx
    
    def add_new_image(self, image_np: np.ndarray):
        frame_idx = self.video_predictor.add_new_frame(
                self.inference_state, image_np
            )
        return frame_idx
    
    def infer_and_get_result(self, frame_idx):
        # Step 3: Tracking propagation using the video predictor
        frame_idx, obj_ids, video_res_masks = self.video_predictor.infer_single_frame(
            inference_state=self.inference_state,
            frame_idx=frame_idx,
        )

        bad_tracking_condition = {}
        bad_tracking = False
        # Step 4: Update the mask dictionary based on tracked masks
        frame_masks_dict = MaskDictionaryModel()
        person_count = 0
        lost_person_count = 0
        for i, obj_id in enumerate(obj_ids):
            out_mask = video_res_masks[i] > 0.0 # video_res_masks[i] (1,320,480)
            if self.start_tracking_dict.get_target_class_name(obj_id) == "person":
                person_count += 1
                if out_mask.sum() < 1000:
                    bad_tracking = True
                    bad_tracking_condition[obj_id] = out_mask.sum()
                if out_mask.sum() == 0:
                    lost_person_count += 1

            if self.start_tracking_dict.get_target_class_name(obj_id) != "person":
                if out_mask.sum() < 50:
                    bad_tracking = True
                    bad_tracking_condition[obj_id] = out_mask.sum()

            object_info = ObjectInfo(
                instance_id=obj_id,
                mask=out_mask[0],
                class_name=self.start_tracking_dict.get_target_class_name(obj_id),
                logit=self.start_tracking_dict.get_target_logit(obj_id),
            )
            object_info.update_box()
            frame_masks_dict.labels[obj_id] = object_info
            frame_masks_dict.mask_name = f"mask_{frame_idx:05d}.npy"
            frame_masks_dict.mask_height = out_mask.shape[-2]
            frame_masks_dict.mask_width = out_mask.shape[-1]

        print("current tracking instances amount:", len(frame_masks_dict.labels))
        for k, v in frame_masks_dict.labels.items():
            print(f"    tracking id {k}: tracking name: {v.class_name} | mask_size: {v.mask.sum()}")

        no_person_to_track = False
        if person_count == lost_person_count:
            no_person_to_track = True

        return frame_masks_dict, bad_tracking_condition, bad_tracking, no_person_to_track
        
    def detect_and_seg(self, image_np: np.ndarray):
        img_pil = Image.fromarray(image_np)

        # 1.1 GroundingDINO object detection
        boxes, labels = self.grounding_predictor.predict(img_pil, self.prompt_text, 0.25, 0.25) # boxes tensor
        labels = np.array(labels)

        if boxes.shape[0] == 0: # no qualified detection
            return boxes, labels.tolist(), None

        # # 1.1.1 Remove unqualified detections
        # remove_list = []
        # for bi, box in enumerate(boxes): 
        #     if labels[bi] == "person":
        #         if box[0] < 3 or box[2] > image_np.shape[1] - 3:
        #             remove_list.append(bi)
        
        # remove_mask = torch.ones(boxes.size(0), dtype=torch.bool)
        # remove_mask[remove_list] = False
        # boxes = boxes[remove_mask]
        # labels = labels[remove_mask.cpu().numpy()]

        # if boxes.shape[0] == 0: # no qualified detection
        #     return boxes, labels.tolist(), None

        # 1.2 Feed Image to SAM2
        self.sam2_segmentor.set_image(image_np)

        # 1.2a.1 SAM2 segmentation from detection boxes
        
        masks, scores, logits = self.sam2_segmentor.predict_masks_from_boxes(boxes) # masks ndarray(ni, 320, 480) max: 1.0 | min: 0.0 

        remove_mask = self.filter_contained_detections(boxes, masks)
        print("remove_mask:", remove_mask)
        boxes = boxes[remove_mask]
        labels = labels[remove_mask.cpu().numpy()]
        masks = masks[remove_mask.cpu().numpy()]

        if boxes.shape[0] == 0: # no qualified detection
            return boxes, labels.tolist(), None

        remove_mask = self.remove_blur_person(boxes, labels, masks)
        boxes = boxes[remove_mask]
        labels = labels[remove_mask.cpu().numpy()]
        masks = masks[remove_mask.cpu().numpy()]

        print(f"labels of new detections: {labels}")

        return boxes, labels.tolist(), masks
    
    def cosine_similarity(self, a, b):
        return dot(a, b) / (norm(a) * norm(b))

    def person_reid(self, new_embedding):
        similarity_list = []
        id_list = []
        for person_id, person_feature in self.person_feature_dict.items():  # grounded_sam masks
            similarity_list.append(self.cosine_similarity(new_embedding, person_feature["embedding"]))
            id_list.append(person_id)
        max_similarity = max(similarity_list)
        max_id = similarity_list.index(max_similarity)
        heri_person_id = id_list[max_id]
        return max_similarity, heri_person_id
    
    def accumulate_person_embedding(self, person_id, person_embedding):
        self.person_feature_dict[person_id]["detect_count"] += 1
        detect_count = self.person_feature_dict[person_id]["detect_count"]
        old_features = self.person_feature_dict[person_id]["embedding"]
        self.person_feature_dict[person_id]["embedding"] = (detect_count-1) / detect_count * old_features + person_embedding / detect_count

    def add_new_person_embedding(self, person_id, person_embedding):
        self.person_feature_dict[person_id] = {"embedding":person_embedding, "detect_count":1}
    
    def batch_mask_iou(self, masks1: torch.Tensor, masks2: torch.Tensor) -> torch.Tensor:
        """
        批量计算 mask IoU
        Args:
            masks1: (N, H, W) torch.bool 或 torch.uint8
            masks2: (M, H, W) torch.bool 或 torch.uint8
        Returns:
            iou: (N, M) torch.float32
        """
        # 转换为布尔型，节省显存
        masks1 = masks1.bool()
        masks2 = masks2.bool()

        N, H, W = masks1.shape
        M = masks2.shape[0]

        # 展平为 (N, H*W) 和 (M, H*W)
        masks1_flat = masks1.view(N, -1).to(torch.float32)
        masks2_flat = masks2.view(M, -1).to(torch.float32)

        # 交集: (N, M) = (N, HW) @ (HW, M)
        intersection = masks1_flat @ masks2_flat.T  

        # 各自面积
        area1 = masks1_flat.sum(dim=1).unsqueeze(1)  # (N, 1)
        area2 = masks2_flat.sum(dim=1).unsqueeze(0)  # (1, M)

        # 并集
        union = area1 + area2 - intersection

        # IoU
        iou = intersection / union.clamp(min=1e-6)

        iou = torch.clamp(iou, 0.0, 1.0)

        return iou

    def add_new_detection_to_tracking_dict(self, new_detection_id, new_detecion:ObjectInfo, tracking_detections:MaskDictionaryModel, objects_count, cos_sim_threshold=0.85):

        if new_detecion.class_name == "person":
            if new_detecion.mask.sum() >= 1000:
                person_flag = 0
                if self.person_feature_dict:

                    max_similarity, heri_person_id = self.person_reid(new_detecion.embedding)

                    print("ReID max_similarity:", max_similarity, "heri_person_id:", heri_person_id)
                    print("self.tracking_persons_id:", self.tracking_persons_id)

                    if max_similarity > cos_sim_threshold and heri_person_id not in self.tracking_persons_id:
                        person_flag = heri_person_id
                        new_detection = ObjectInfo(instance_id = heri_person_id, mask = new_detecion.mask, class_name = new_detecion.class_name)
                        tracking_detections.labels[heri_person_id] = new_detection
                        self.accumulate_person_embedding(heri_person_id, new_detecion.embedding)
                        print(f"MERGE: new detected <<PERSON>> id:{new_detection_id} --> tracking PERSON id:{heri_person_id}")

                if person_flag == 0:
                    objects_count += 1
                    new_detection = ObjectInfo(instance_id = objects_count, mask = new_detecion.mask, class_name = new_detecion.class_name)
                    tracking_detections.labels[objects_count] = new_detection
                    self.add_new_person_embedding(objects_count, new_detecion.embedding)
                    print(f"ADD: new <<PERSON>> with id:{objects_count} to track")

        else:
            objects_count += 1
            new_detection = ObjectInfo(instance_id = objects_count, mask = new_detecion.mask, class_name = new_detecion.class_name)
            tracking_detections.labels[objects_count] = new_detection
            print(f"ADD: new OBJECT with id:{objects_count} to track")
        
        return objects_count, tracking_detections

    def merge_annotations(self, annotation_New, annotation_Tracking, objects_count=0, cos_sim_threshold=0.85, iou_thresh=0.8, device="cuda"):
        if len(annotation_New.labels.items()) == 0:
            return objects_count, annotation_Tracking
        
        if len(annotation_Tracking.labels.items()) == 0:
            self.tracking_persons_id = []
            for aNk, aNv in annotation_New.labels.items():
                objects_count, annotation_Tracking = self.add_new_detection_to_tracking_dict(aNk, aNv, annotation_Tracking, objects_count)
            return objects_count, annotation_Tracking

        # 提取 mask and id
        ano_new_masks = []
        ano_new_ids = []
        for ank, ani in annotation_New.labels.items():
            ano_new_masks.append(ani.mask)
            ano_new_ids.append(ank)

        ano_trk_masks = []
        ano_trk_ids = []
        for atk, ati in annotation_Tracking.labels.items():
            ano_trk_masks.append(ati.mask)
            ano_trk_ids.append(atk)

        masks_new = torch.stack(ano_new_masks).to(device)
        masks_trk = torch.stack(ano_trk_masks).to(device)

        # 计算 IoU
        ious = self.batch_mask_iou(masks_new, masks_trk).cpu().numpy()  # (N,M)

        print("ious:\n", ious)

        # 转换为代价矩阵 (匈牙利算法是最小化，因此用 1 - IoU)
        cost_matrix = 1.0 - ious

        # Hungarian matching
        row_idx, col_idx = linear_sum_assignment(cost_matrix)
        print("row_idx:", row_idx)
        print("col_idx:", col_idx)

        merged_new_id_to_trk_id = {}
        for r, c in zip(row_idx, col_idx):
            if ious[r][c] > iou_thresh:
                new_id = ano_new_ids[r]
                trk_id = ano_trk_ids[c]
                merged_new_id_to_trk_id[new_id] = trk_id

        print("merged_new_id_to_trk_id:", merged_new_id_to_trk_id)

        self.tracking_persons_id = []
        for aNk, aNv in annotation_New.labels.items(): # TODO should process aNk in merged_new_id_to_trk_id first, then process aNk not in 
            if aNk in merged_new_id_to_trk_id: # merge detection
                aTk = merged_new_id_to_trk_id[aNk]
                if aNv.class_name == "person":
                    self.accumulate_person_embedding(aTk, aNv.embedding)
                    self.tracking_persons_id.append(aTk)
                    print(f"MERGE: previous detected PERSON id:{aNk} --> tracking PERSON id:{aTk}")
                else:
                    print(f"MERGE: previous detected OBJECT id:{aNk} --> tracking OBJECT id:{aTk}")

        for aNk, aNv in annotation_New.labels.items():
            if aNk not in merged_new_id_to_trk_id: # add new detection
                objects_count, annotation_Tracking = self.add_new_detection_to_tracking_dict(aNk, aNv, annotation_Tracking, objects_count)
                

        return objects_count, annotation_Tracking

    def merge_masks(self, tracking_annotation_dict, new_annotation_dict, person_feature_dict, iou_threshold=0.8, cos_sim_threshold=0.85, objects_count=0):
        
        updated_masks = {}

        for seg_obj_id, seg_info in self.labels.items():  # tracking_masks
            flag = 0 
            new_mask_copy = ObjectInfo()

            if seg_info.class_name == "person":
                if seg_info.mask.sum() < 1000:
                    continue

            for object_id, object_info in tracking_annotation_dict.labels.items():  # grounded_sam masks
                iou = self.calculate_iou(seg_info.mask, object_info.mask)  # tensor, numpy
                # print("iou", iou)
                if iou > iou_threshold:
                    flag = object_info.instance_id
                    new_mask_copy.mask = seg_info.mask
                    new_mask_copy.instance_id = object_info.instance_id
                    new_mask_copy.class_name = seg_info.class_name
                    person_feature_dict[flag]["detect_count"] += 1
                    detect_count = person_feature_dict[flag]["detect_count"]
                    old_features = person_feature_dict[flag]["embedding"]
                    person_feature_dict[flag]["embedding"] = (detect_count-1) / detect_count * old_features + seg_info.embedding / detect_count
                    break
            
            if not flag:
                if person_feature_dict:
                    similarity_list = []
                    id_list = []
                    for person_id, person_feature in person_feature_dict.items():  # grounded_sam masks
                        similarity_list.append(self.cosine_similarity(seg_info.embedding, person_feature["embedding"]))
                        id_list.append(person_id)
                    max_similarity = max(similarity_list)
                    if max_similarity > cos_sim_threshold:
                        max_id = similarity_list.index(max_similarity)
                        heri_person_id = id_list[max_id]
                        flag = heri_person_id
                        new_mask_copy.mask = seg_info.mask
                        new_mask_copy.instance_id = heri_person_id
                        new_mask_copy.class_name = seg_info.class_name
                        person_feature_dict[heri_person_id]["detect_count"] += 1
                        detect_count = person_feature_dict[heri_person_id]["detect_count"]
                        old_features = person_feature_dict[heri_person_id]["embedding"]
                        person_feature_dict[heri_person_id]["embedding"] = (detect_count-1) / detect_count * old_features + seg_info.embedding / detect_count

            if not flag:
                objects_count += 1
                flag = objects_count
                new_mask_copy.instance_id = objects_count
                new_mask_copy.mask = seg_info.mask
                new_mask_copy.class_name = seg_info.class_name
                
                person_feature_dict[flag] = {"embedding":seg_info.embedding, "detect_count":1}

            updated_masks[flag] = new_mask_copy

        self.labels = updated_masks
        return objects_count, person_feature_dict
    
    def visualize_segmentation(self, image_np, work_mode):
        # Step 5: Build mask array
        H, W = image_np.shape[:2]
        mask_img = torch.zeros((H, W), dtype=torch.int32)
        for obj_id, obj_info in self.last_mask_dict.labels.items():
            mask_img[obj_info.mask == True] = obj_id

        mask_array = mask_img.cpu().numpy()

        # Step 6: Visualization
        annotated_frame = self.visualize_frame_with_mask_and_metadata(
            image_np=image_np,
            mask_array=mask_array,
            json_metadata=self.last_mask_dict.to_dict(),
        )

        process_image_bgr = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(f"./outputs/dynamic_detection/{self.total_frames}_{work_mode}.jpg", process_image_bgr)
    

    def add_image_person_aware(self, image_np: np.ndarray, tracking_remove_list, observation_idx):
        
        self.total_frames = observation_idx

        if self.tracking_mode == False:
            boxes, labels, masks = self.detect_and_seg(image_np=image_np)
            if len(labels) == 0:
                self.last_mask_dict.labels = {}
                tracking = 0
                return 0, tracking
            else:
                if "person" not in labels:
                    self.last_mask_dict = self.build_new_detect_dict(boxes, labels, masks, image_np, self.total_frames)
                    self.visualize_segmentation(image_np, "static")
                    tracking = 0
                    return len(self.last_mask_dict.labels), tracking
                else:
                    new_mask_dict = self.build_new_detect_dict(boxes, labels, masks, image_np, self.total_frames)
                    self.last_mask_dict.labels = {}
                    self.objects_count, merged_masks_dict = self.merge_annotations(new_mask_dict, self.last_mask_dict, self.objects_count)
                    self.start_tracking_dict = copy.deepcopy(merged_masks_dict)
                    frame_idx = self.reset_tracker_and_add_new_image(image_np=image_np, mask_dict=merged_masks_dict)
                    self.last_mask_dict, bad_tracking_condition, bad_tracking, _ = self.infer_and_get_result(frame_idx=frame_idx)
                    self.visualize_segmentation(image_np, "start_tracking")
                    self.tracking_count = 0
                    self.tracking_mode = True
                    tracking = 1
                    return len(self.last_mask_dict.labels), tracking

        if self.tracking_mode == True:
            if self.tracking_count >= self.detection_interval:
                frame_idx = self.add_new_image(image_np=image_np)
                for ori in tracking_remove_list.keys():
                    self.video_predictor.remove_object( # remove object of tracking works, but be careful not to remove all objects of tracking
                        self.inference_state,
                        obj_id=ori,
                        need_output=False,
                    )
                tracking_masks_dict, bad_tracking_condition, bad_tracking, no_person = self.infer_and_get_result(frame_idx=frame_idx)

                if self.tracking_count < self.detection_interval + self.max_wait_steps:
                    if bad_tracking:
                        self.last_mask_dict = copy.deepcopy(tracking_masks_dict)
                        self.tracking_count += 1
                        print(">=>=>=>=>=> tracking frame:", self.tracking_count, "| Bed tracking:", bad_tracking)
                        self.visualize_segmentation(image_np, "tracking")

                        if no_person:
                            self.tracking_mode = False

                        tracking = 2
                        return len(tracking_masks_dict.labels), tracking

                if bad_tracking:
                    for btk in bad_tracking_condition.keys():
                        del tracking_masks_dict.labels[btk]

                boxes, labels, masks = self.detect_and_seg(image_np=image_np)

                # here decide objects tracking status

                new_mask_dict = self.build_new_detect_dict(boxes, labels, masks, image_np, self.total_frames)

                self.objects_count, merged_masks_dict = self.merge_annotations(new_mask_dict, tracking_masks_dict, self.objects_count)
            
                self.start_tracking_dict = copy.deepcopy(merged_masks_dict)

                print("person's feature dictionary:")
                for ki, vi in self.person_feature_dict.items():
                    print(f"person id: <{ki}>:", vi["detect_count"])
                
                frame_idx = self.reset_tracker_and_add_new_image(image_np=image_np, mask_dict=merged_masks_dict)
                self.tracking_count = 0
                tracking = 1

            else:
                frame_idx = self.add_new_image(image_np=image_np)
                tracking = 2


            for ori in tracking_remove_list.keys():
                self.video_predictor.remove_object( # remove object of tracking works, but be careful not to remove all objects of tracking
                    self.inference_state,
                    obj_id=ori,
                    need_output=False,
                )

            print("frame_idx:", frame_idx)
            self.last_mask_dict, bad_tracking_condition, bad_tracking, no_person = self.infer_and_get_result(frame_idx=frame_idx)
            self.tracking_count += 1
            print(">=>=>=>=>=> tracking frame:", self.tracking_count, "| Bed tracking:", bad_tracking, "| No person:", no_person)

            if no_person:
                self.tracking_mode = False

            self.visualize_segmentation(image_np, "tracking")

            
            return len(self.last_mask_dict.labels), tracking
    

    def set_prompt(self, new_prompt: str):
        """
        Dynamically update the GroundingDINO prompt and reset tracking state
        to force a new object detection.
        """
        self.prompt_text = new_prompt
        self.total_frames = 0  # Trigger immediate re-detection
        self.inference_state = self.video_predictor.init_state()
        self.inference_state["images"] = torch.empty(
            (0, 3, 1024, 1024), device=self.device
        )
        self.inference_state["video_height"] = None
        self.inference_state["video_width"] = None

        print(f"[Prompt Updated] New prompt: '{new_prompt}'. Tracker state reset.")

    def save_current_state(self, output_dir, raw_image: np.ndarray = None):
        """
        Save the current mask, metadata, raw image, and annotated result.
        Args:
            output_dir (str): The root output directory.
            raw_image (np.ndarray, optional): The original input image (RGB).
        """
        mask_data_dir = os.path.join(output_dir, "mask_data")
        json_data_dir = os.path.join(output_dir, "json_data")
        image_data_dir = os.path.join(output_dir, "images")
        vis_data_dir = os.path.join(output_dir, "result")

        os.makedirs(mask_data_dir, exist_ok=True)
        os.makedirs(json_data_dir, exist_ok=True)
        os.makedirs(image_data_dir, exist_ok=True)
        os.makedirs(vis_data_dir, exist_ok=True)

        frame_masks = self.last_mask_dict

        # Ensure mask_name is valid
        if not frame_masks.mask_name or not frame_masks.mask_name.endswith(".npy"):
            frame_masks.mask_name = f"mask_{self.total_frames:05d}.npy"

        base_name = f"image_{self.total_frames:05d}"

        # Save segmentation mask
        mask_img = torch.zeros(frame_masks.mask_height, frame_masks.mask_width)
        for obj_id, obj_info in frame_masks.labels.items():
            mask_img[obj_info.mask == True] = obj_id
        np.save(
            os.path.join(mask_data_dir, frame_masks.mask_name),
            mask_img.numpy().astype(np.uint16),
        )

        # Save metadata as JSON
        json_path = os.path.join(json_data_dir, base_name + ".json")
        frame_masks.to_json(json_path)

        # Save raw input image
        if raw_image is not None:
            image_bgr = cv2.cvtColor(raw_image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(image_data_dir, base_name + ".jpg"), image_bgr)

            # Save annotated image with mask, bounding boxes, and labels
            annotated_image = self.visualize_frame_with_mask_and_metadata(
                image_np=raw_image,
                mask_array=mask_img.numpy().astype(np.uint16),
                json_metadata=frame_masks.to_dict(),
            )
            annotated_bgr = cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(
                os.path.join(vis_data_dir, base_name + "_annotated.jpg"), annotated_bgr
            )
            print(
                f"[Saved] {base_name}.jpg and {base_name}_annotated.jpg saved successfully."
            )

    def visualize_frame_with_mask_and_metadata(
        self,
        image_np: np.ndarray,
        mask_array: np.ndarray,
        json_metadata: dict,
    ):
        image = image_np.copy()
        H, W = image.shape[:2]

        # Step 1: Parse metadata and build object entries
        metadata_lookup = json_metadata.get("labels", {})

        all_object_ids = []
        all_object_boxes = []
        all_object_classes = []
        all_object_masks = []

        for obj_id_str, obj_info in metadata_lookup.items():
            instance_id = obj_info.get("instance_id")
            if instance_id is None or instance_id == 0:
                continue
            if instance_id not in np.unique(mask_array):
                continue

            object_mask = mask_array == instance_id
            all_object_ids.append(instance_id)
            x1 = obj_info.get("x1", 0)
            y1 = obj_info.get("y1", 0)
            x2 = obj_info.get("x2", 0)
            y2 = obj_info.get("y2", 0)
            all_object_boxes.append([x1, y1, x2, y2])
            all_object_classes.append(obj_info.get("class_name", "unknown"))
            all_object_masks.append(object_mask[None])  # Shape (1, H, W)

        # Step 2: Check if valid objects exist
        if len(all_object_ids) == 0:
            print("No valid object instances found in metadata.")
            return image

        # Step 3: Sort by instance ID
        paired = list(
            zip(all_object_ids, all_object_boxes, all_object_masks, all_object_classes)
        )
        paired.sort(key=lambda x: x[0])

        all_object_ids = [p[0] for p in paired]
        all_object_boxes = [p[1] for p in paired]
        all_object_masks = [p[2] for p in paired]
        all_object_classes = [p[3] for p in paired]

        # Step 4: Build detections
        all_object_masks = np.concatenate(all_object_masks, axis=0)
        detections = sv.Detections(
            xyxy=np.array(all_object_boxes),
            mask=all_object_masks,
            class_id=np.array(all_object_ids, dtype=np.int32),
        )
        labels = [
            f"{instance_id}: {class_name}"
            for instance_id, class_name in zip(all_object_ids, all_object_classes)
        ]

        # Step 5: Annotate image
        annotated_frame = image.copy()
        mask_annotator = sv.MaskAnnotator()
        box_annotator = sv.BoxAnnotator()
        label_annotator = sv.LabelAnnotator()

        annotated_frame = mask_annotator.annotate(annotated_frame, detections)
        annotated_frame = box_annotator.annotate(annotated_frame, detections)
        annotated_frame = label_annotator.annotate(annotated_frame, detections, labels)

        return annotated_frame


# import os

# import cv2
# import torch
# from utils.common_utils import CommonUtils


# def main():
#     # Parameter settings
#     output_dir = "./outputs"
#     prompt_text = "hand."
#     detection_interval = 20
#     max_frames = 10  # Maximum number of frames to process (prevents infinite loop)

#     os.makedirs(output_dir, exist_ok=True)

#     # Initialize the object tracker
#     tracker = IncrementalObjectTracker(
#         grounding_model_id="IDEA-Research/grounding-dino-tiny",
#         sam2_model_cfg="configs/sam2.1/sam2.1_hiera_l.yaml",
#         sam2_ckpt_path="./checkpoints/sam2.1_hiera_large.pt",
#         device="cuda",
#         prompt_text=prompt_text,
#         detection_interval=detection_interval,
#     )
#     tracker.set_prompt("person.")

#     # Open the camera (or replace with local video file, e.g., cv2.VideoCapture("video.mp4"))
#     cap = cv2.VideoCapture(0)
#     if not cap.isOpened():
#         print("[Error] Cannot open camera.")
#         return

#     print("[Info] Camera opened. Press 'q' to quit.")
#     frame_idx = 0

#     try:
#         while True:
#             current_time = time.time()
#             ret, frame = cap.read()
#             if not ret:
#                 print("[Warning] Failed to capture frame.")
#                 break

#             # print("frame:", type(frame), frame.shape, frame.dtype)

#             frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
#             process_image = tracker.add_image(frame_rgb)

#             # if process_image is None or not isinstance(process_image, np.ndarray):
#             #     print(f"[Warning] Skipped frame {frame_idx} due to empty result.")
#             #     frame_idx += 1
#             #     continue

#             # process_image_bgr = cv2.cvtColor(process_image, cv2.COLOR_RGB2BGR)
#             # cv2.imshow("Live Inference", process_image_bgr)

            
#             # if cv2.waitKey(1) & 0xFF == ord('q'):
#             #     print("[Info] Quit signal received.")
#             #     break

#             # tracker.save_current_state(output_dir=output_dir, raw_image=frame_rgb)
#             frame_idx += 1

#             print(f"[Frame {frame_idx}] Processing live frame with speed {time.time() - current_time}")

#             if frame_idx >= max_frames:
#                 print(f"[Info] Reached max_frames {max_frames}. Stopping.")
#                 break
#     except KeyboardInterrupt:
#         print("[Info] Interrupted by user (Ctrl+C).")
#     finally:
#         cap.release()
#         cv2.destroyAllWindows()
#         print("[Done] Live inference complete.")


# if __name__ == "__main__":
#     main()