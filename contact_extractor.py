import json
from collections import defaultdict

def process_contacts(scene_contacts, min_duration=3, merge_gap=3):
    """
    scene_contacts: dict
        {object_id: {frame: [person_ids]}}
    min_duration: int
        最小持续帧数
    merge_gap: int
        两段接触之间允许的最大间隔帧数
    """
    results = []

    for object_id, contacts in scene_contacts.items():
        # 对每个物体的接触日志处理
        for person_id in set(p for plist in contacts.values() for p in plist):
            # 筛选出该人和物体的所有接触帧
            person_frames = sorted([f for f, plist in contacts.items() if person_id in plist])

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
                results.append({
                    "subject": f"person_{person_id}",
                    "action": "hold",
                    "object": f"{object_id}",
                    "start_time": s,
                    "end_time": e
                })

    return results


if __name__ == "__main__":
    # 示例数据：一个物体的接触记录
    scene_contacts = {
        "cup": {
            312: [1], 313: [1], 314: [1], 315: [1], 316: [1],
            317: [1], 318: [1], 319: [1], 320: [1],
            340: [1], 341: [1],
            541: [2], 542: [2], 543: [2], 544: [2]
        },
        "bottle": {
            340: [2], 341: [2],
            541: [2], 542: [2], 543: [2], 544: [2]
        },
        "bottle_1": {
        }
    }

    p1 = {"id": 1}
    p2 = {"id": 2}
    p3 = {"id": 3}

    persons = [p1, p2, p3]

    all_persons = [pi["id"] for pi in persons]

    o1 = {"id": "cup"}
    o2 = {"id": "bottle"}
    o3 = {"id": "bottle_1"}
    objects = [o1, o2, o3]
    all_objects = [oi["id"] for oi in objects]

    contact_records = process_contacts(scene_contacts)

    records = {}
    records["All persons"] = all_persons
    records["All objects"] = all_objects
    records["interactions"] = contact_records

    # 保存为 JSON 文件
    with open("contact_records.json", "w") as f:
        json.dump(records, f, indent=2)

    print(json.dumps(records, indent=2))
