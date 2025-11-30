import os

import cv2
import torch
from utils.common_utils import CommonUtils
from grounded_sam2_tracking_baseline import IncrementalObjectTracker
import time


def main():
    # Parameter settings
    output_dir = "./outputs"
    prompt_text = "hand."
    detection_interval = 20
    max_frames = 500  # Maximum number of frames to process (prevents infinite loop)

    os.makedirs(output_dir, exist_ok=True)

    # Initialize the object tracker
    tracker = IncrementalObjectTracker(
        grounding_model_id="IDEA-Research/grounding-dino-tiny",
        sam2_model_cfg="configs/sam2.1/sam2.1_hiera_l.yaml",
        sam2_ckpt_path="./checkpoints/sam2.1_hiera_large.pt",
        device="cuda",
        prompt_text=prompt_text,
        detection_interval=detection_interval,
    )
    tracker.set_prompt("person. chair. table. refrigerator. display screen.")

    # Open the camera (or replace with local video file, e.g., cv2.VideoCapture("video.mp4"))
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[Error] Cannot open camera.")
        return

    print("[Info] Camera opened. Press 'q' to quit.")
    frame_idx = 0

    try:
        while True:
            
            # ret, frame = cap.read()
            # if not ret:
            #     print("[Warning] Failed to capture frame.")
            #     break

            frame = cv2.imread(f"./sim_data/hospital_tri/rgb/{frame_idx}.jpg")

            print("frame:", type(frame), frame.shape, frame.dtype)

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            current_time = time.time()
            
            detected_amount = tracker.add_image(frame_rgb)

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

            print(f"[Frame {frame_idx}] Processing live frame with speed {time.time() - current_time}; Detected instances amount: {detected_amount}")

            frame_idx += 1

            

            if frame_idx >= max_frames:
                print(f"[Info] Reached max_frames {max_frames}. Stopping.")
                break
    except KeyboardInterrupt:
        print("[Info] Interrupted by user (Ctrl+C).")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[Done] Live inference complete.")


if __name__ == "__main__":
    main()