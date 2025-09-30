import time
from multi_process_query import VLMModule
import os
from PIL import Image

def load_pngs_to_dict(directory):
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

def main():
    vlm = VLMModule(num_workers=10)

    persons_id = {"1":0, "2":1, "11":2}	

    objects_id = {"chair_0":0, "chair_1":1, "chair_2":2, "chair_3":3, "chair_4":4}

    results_segments = {(0,2):[(16,64),(68,355)], (1,2):[(69,128)], (1,0):[(245,285)]}

    interaction_record = {}

    image_path = "./outputs/hospital_tri_reid/observations/touch"
    img_dict = load_pngs_to_dict(image_path)
    for img_n in img_dict.keys():
        print(img_n)
        frame = int(img_n.split("_")[0])
        person_id = img_n.split("_")[1]
        object_id = "_".join(str(x) for x in img_n.split("_")[2:-1])
        # print("key:", (persons_id[person_id],objects_id[object_id]))
        seg_key = (persons_id[person_id],objects_id[object_id])
        if seg_key in results_segments:
            print("frame:",frame)
            print("segments:",results_segments[seg_key])
            for start, end in results_segments[seg_key]:
                if start <= frame <= end:
                    vlm.submit_single("what happened? Only return one word", img_dict[img_n], persons_id[person_id], objects_id[object_id], start, end)

     # 收尾阶段
    print("\n[收尾] 等待剩余结果...")
    for (per_idx, obj_idx, start, end), res in vlm.gather_all().items():
        interaction_record[(per_idx, obj_idx, start, end)] = res
        print(f"[收尾结果] 来自 person {per_idx}, object {obj_idx}: start {start} -> end {end}: {res}")

    print(interaction_record)




    # try:
    #     for loop_id in range(20):  # 主循环
    #         if loop_id < 10:
    #             for i in range(3):
    #                 images = f"img_{loop_id}_{i}"  # 每次提交 3 个任务
    #                 vlm.submit_single("what happened? Only return one word", images, loop_id, i)
    #                 print(f"\n[主循环 {loop_id}] 提交任务{i}")
    #         else:
    #             print(f"\n[主循环 {loop_id}]")
                

    #         if vlm.tasks:
    #             results = vlm.poll()
    #             for lid, tid, res in results:
    #                 print(f"[即时结果] 来自循环 {lid}, 任务 {tid}: {res}")

    #     # 收尾阶段
    #     print("\n[收尾] 等待剩余结果...")
    #     for (per_idx, obj_idx, start, end), res in vlm.gather_all().items():
    #         print(f"[收尾结果] 来自循环 {lid}, 任务 {tid}: {res}")

    # finally:
    #     vlm.close()

if __name__ == "__main__":
    main()
