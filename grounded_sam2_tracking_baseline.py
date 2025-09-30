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
        # self.any_predictor = SAM2AutomaticMaskGenerator(
        #                         model=sam_model,
        #                         points_per_side=64,
        #                         points_per_batch=128,
        #                         pred_iou_thresh=0.7,
        #                         stability_score_thresh=0.92,
        #                         stability_score_offset=0.7,
        #                         crop_n_layers=1,
        #                         box_nms_thresh=0.7,
        #                         crop_n_points_downscale_factor=2,
        #                         min_mask_region_area=25.0,
        #                         use_m2m=True,
        #                     )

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
    

def crop_image_with_bbox(image_np, bbox_tensor):
        """
        使用边界框裁切RGB图像
        
        Args:
            image_np: numpy数组表示的RGB图像 (H, W, 3)
            bbox_tensor: torch.Tensor of shape [4] 
            bbox_format: 'xyxy', 'xywh', or 'normalized_xyxy'
        
        Returns:
            cropped_image: 裁切后的图像
        """
        # 确保bbox_tensor在CPU上且为numpy数组
        bbox = bbox_tensor.cpu().numpy() if torch.is_tensor(bbox_tensor) else bbox_tensor
        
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
        sam2_model_cfg="configs/sam2.1/sam2.1_hiera_b+.yaml",
        sam2_ckpt_path="./checkpoints/sam2.1_hiera_base_plus.pt",
        device="cuda",
        prompt_text="car.",
        detection_interval=20,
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
        self.prompt_text = prompt_text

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

        # Store tracking results
        self.last_mask_dict = MaskDictionaryModel()
        self.track_dict = MaskDictionaryModel()

        # 1. 选择模型并加载到设备
        self.feature_extract_model_name = "google/siglip-base-patch16-224"  # 可选: "google/siglip-so400m-patch14-384" 更大可能更强
        # 注意: 确认是否支持 `attn_implementation="sdpa"` 或 `"flash_attention_2"` 来加速
        self.feature_image_processor = AutoProcessor.from_pretrained(self.feature_extract_model_name, padding="max_length", use_fast=True)  # 必须设置 padding
        self.feature_extract_model = AutoModel.from_pretrained(self.feature_extract_model_name).to(device)
        self.feature_extract_model.eval()

        self.person_feature_dict = {}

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
        bool_mask = mask > 0.0
        white = np.ones_like(image) * 255
        white[bool_mask] = image[bool_mask]

        cropped_image = crop_image_with_bbox(white, box)

        # print("cropped_image:", cropped_image.shape)
        # print("box:", box)

    # save image to debug
        image_bgr = cv2.cvtColor(cropped_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join("./outputs", f"_instance_visual_{fi}_{bi}" + ".jpg"), image_bgr)

        img_tensor = self.preprocess_image_for_siglip(cropped_image)

        embedding = self.extract_siglip_features(img_tensor)

        return embedding
    
    def filter_contained_detections(self, boxes, masks_np, bbox_thr=0.95, mask_thr=0.9, device="cuda"):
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

        # --- Step 2: Mask containment check ---
        if candidate.any():
            flat_masks = masks.reshape(N, -1).to(torch.float32)  # (N, H*W)

            # (N,N) 矩阵，pairwise intersection
            inter_mask = torch.matmul(flat_masks, flat_masks.T)

            mask_area = flat_masks.sum(dim=1)

            mask_ratio = inter_mask / mask_area[:, None].clamp(min=1)

            contained = candidate & (mask_ratio > mask_thr)
        else:
            contained = torch.zeros((N, N), dtype=torch.bool, device=device)

        # --- Step 3: 删除被包含的 ---
        keep = ~contained.any(dim=1)

        return keep.cpu()


    def add_image(self, image_np: np.ndarray):
        """
        Add a new image frame to the tracker and perform detection or tracking update.
        Args:
            image_np (np.ndarray): Input RGB image as (H, W, 3), dtype=uint8.
        Returns:
            np.ndarray: Annotated image with object masks and labels.
        """
        
        img_pil = Image.fromarray(image_np)
        

        # Step 1: Perform detection every detection_interval frames
        if self.total_frames % self.detection_interval == 0:
            if (
                self.inference_state["video_height"] is None
                or self.inference_state["video_width"] is None
            ):
                (
                    self.inference_state["video_height"],
                    self.inference_state["video_width"],
                ) = image_np.shape[:2]

            # print("self.inference_state[images]:", self.inference_state["images"].shape)
            # print("self.frame_cache_limit:", self.frame_cache_limit)
            # print("self.total_frames:", self.total_frames)
            # print("self.detection_interval:", self.detection_interval)

            if self.inference_state["images"].shape[0] > self.frame_cache_limit:
                print(
                    f"[Reset] Resetting inference state after {self.frame_cache_limit} frames to free memory."
                )
                self.inference_state = self.video_predictor.init_state()
                self.inference_state["images"] = torch.empty(
                    (0, 3, 1024, 1024), device=self.device
                )
                (
                    self.inference_state["video_height"],
                    self.inference_state["video_width"],
                ) = image_np.shape[:2]

            # 1.1 GroundingDINO object detection
            boxes, labels = self.grounding_predictor.predict(img_pil, self.prompt_text, 0.25, 0.2) # boxes tensor
            labels = np.array(labels)

            print("labels labels labels labels labels labels:", labels)

            # 1.1.1 Remove unqualified detections
            remove_list = []
            for bi, box in enumerate(boxes): 
                if labels[bi] == "person":
                    if box[0] < 3 or box[2] > self.inference_state["video_width"] - 3:
                        remove_list.append(bi)

            remove_mask = torch.ones(boxes.size(0), dtype=torch.bool)
            remove_mask[remove_list] = False
            boxes = boxes[remove_mask]
            labels = labels[remove_mask]

            print("labels labels labels labels labels labels:", labels)

            if boxes.shape[0] == 0: # no qualified detection
                return
            
            if "person" not in labels:
                object_process = True
            else:
                person_process = True

            # print("[][][][][][][][][][][][][] boxes:", boxes)
            # print("[][][][][][][][][][][][][] labels:", labels)

            # 1.2 Feed Image to SAM2
            self.sam2_segmentor.set_image(image_np)

            # 1.2a.1 SAM2 segmentation from detection boxes
            
            masks, scores, logits = self.sam2_segmentor.predict_masks_from_boxes(boxes) # masks ndarray(ni, 320, 480) max: 1.0 | min: 0.0 

            remove_mask = self.filter_contained_detections(boxes, masks)
            boxes = boxes[remove_mask]
            labels = labels[remove_mask]
            masks = masks[remove_mask.numpy()]

            # 1.2a.2 extract newly detected person's feature
            embeddings = []
            for bi, box in enumerate(boxes): 
                embedding = self.image_embedding(masks[bi], box, image_np, self.total_frames, bi)
                embeddings.append(embedding)

            # 1.3a Build MaskDictionaryModel
            mask_dict = MaskDictionaryModel(
                promote_type="mask", mask_name=f"mask_{self.total_frames:05d}.npy"
            )

            labels = labels.tolist() 
            for li in range(len(labels)):
                if str(labels[li]) != "person":
                    labels[li] = f"{labels[li]}_dynamic"


            mask_dict.add_new_frame_annotation_with_embedding(
                mask_list=torch.tensor(masks).to(self.device),
                box_list=torch.tensor(boxes),
                label_list=labels,
                embeddings=embeddings
            )

            print("mask_dict size size size ", len(mask_dict.labels))

            # 1.4a Object ID tracking and IOU-based update
            self.objects_count, self.person_feature_dict = mask_dict.update_masks_person( # Here has problem
                tracking_annotation_dict=self.last_mask_dict,
                person_feature_dict=self.person_feature_dict,
                objects_count=self.objects_count,
                iou_threshold=0.3,
            )

            print("mask_dict size size size ", len(mask_dict.labels))


            for ki, vi in self.person_feature_dict.items():
                print(f"person_<{ki}>:", vi["detect_count"])

            # 1.5 Reset video tracker state
            frame_idx = self.video_predictor.add_new_frame(
                self.inference_state, image_np
            )
            
            ###### modify mask_dict, then run this part to change mask to track
            self.video_predictor.reset_state(self.inference_state)

            # self.obj_to_rm = []
            for object_id, object_info in mask_dict.labels.items():
                frame_idx, _, _ = self.video_predictor.add_new_mask( # cannot dynamically add new masks without reset
                    self.inference_state,
                    frame_idx,
                    object_id,
                    object_info.mask,
                )
            #     if object_info.class_name == "person":
            #         self.obj_to_rm.append(object_id)
            # print("IIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII should have something to remove!!!:", self.obj_to_rm)
            ######

            self.track_dict = copy.deepcopy(mask_dict)
            # self.last_mask_dict = mask_dict

        else:
            # Step 2: Use incremental tracking for intermediate frames
            frame_idx = self.video_predictor.add_new_frame(
                self.inference_state, image_np
            )

        # if self.total_frames % self.detection_interval == 10:
        #     print("IIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII should remove something!!!:", self.obj_to_rm)
        #     for ori in self.obj_to_rm:
        #         self.video_predictor.remove_object( # remove object of tracking works, but be careful not to remove all objects of tracking
        #             self.inference_state,
        #             obj_id=ori,
        #             need_output=False,
        #         )

        #     new_masks, _, _ = self.sam2_segmentor.predict_masks_from_boxes(torch.tensor([0,0,200,200]))
        #     frame_idx, _, _ = self.video_predictor.add_new_mask( # we have add new mask function
        #         self.inference_state,
        #         frame_idx,
        #         100,
        #         new_masks[0],
        #     )

        # Step 3: Tracking propagation using the video predictor
        frame_idx, obj_ids, video_res_masks = self.video_predictor.infer_single_frame(
            inference_state=self.inference_state,
            frame_idx=frame_idx,
        )

        # Step 4: Update the mask dictionary based on tracked masks
        frame_masks = MaskDictionaryModel()
        for i, obj_id in enumerate(obj_ids):
            out_mask = video_res_masks[i] > 0.0 # video_res_masks[i] (1,320,480)
            object_info = ObjectInfo(
                instance_id=obj_id,
                mask=out_mask[0],
                class_name=self.track_dict.get_target_class_name(obj_id),
                logit=self.track_dict.get_target_logit(obj_id),
            )
            object_info.update_box()
            frame_masks.labels[obj_id] = object_info
            frame_masks.mask_name = f"mask_{frame_idx:05d}.npy"
            frame_masks.mask_height = out_mask.shape[-2]
            frame_masks.mask_width = out_mask.shape[-1]

        self.last_mask_dict = copy.deepcopy(frame_masks)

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

        print(f"[Tracker] Total processed frames: {self.total_frames}")
        self.total_frames += 1
        # torch.cuda.empty_cache()

        process_image_bgr = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)
        cv2.imwrite(f"./outputs/dynamic_object_detection/{self.total_frames}.jpg", process_image_bgr)

        return len(frame_masks.labels)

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
        box_annotator = sv.BoundingBoxAnnotator()
        label_annotator = sv.LabelAnnotator()

        annotated_frame = mask_annotator.annotate(annotated_frame, detections)
        annotated_frame = box_annotator.annotate(annotated_frame, detections)
        annotated_frame = label_annotator.annotate(annotated_frame, detections, labels)

        return annotated_frame


import os

import cv2
import torch
from utils.common_utils import CommonUtils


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