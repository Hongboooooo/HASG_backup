import numpy as np
import json
from typing import Dict, List, Tuple

def extract_successful_segments(frame_matrices: Dict[int, np.ndarray],
                                target: int = 3,
                                merge_gap: int = 3) -> List[dict]:
    """
    从按帧记录的矩阵中提取“达到 target 的交互片段”，
    并把间隔 <= merge_gap 的片段合并。
    frame_matrices: {frame_index: np.ndarray}, 矩阵会随时间扩展（新增行/列）
    返回: [{subject, action, object, start_time, end_time}, ...]
    """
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

    # 构造最终记录
    records = []
    for (i, j), segs in results_segments.items():
        for s, e in segs:
            records.append({
                "subject": f"person_{i}",
                "action": "contact",
                "object": f"object_{j}",
                "start_time": int(s),
                "end_time": int(e)
            })

    return records


if __name__ == "__main__":
    # —— 手写测试实例（矩阵规模随时间扩展，数值逐帧累加）
    # target = 3
    frame_matrices = {
        0: np.array([[0, 0],
                     [0, 0]]),                # 2x2
        1: np.array([[1, 0],
                     [0, 0]]),                # p0 starts touching o0
        2: np.array([[2, 0],
                     [0, 0]]),
        3: np.array([[3, 0],
                     [0, 0]]),                # p0,o0 reaches 3 (first)
        4: np.array([[0, 0],
                     [1, 0]]),                # p1 starts touching o0
        5: np.array([[1, 0, 0],               # expand columns (new object_2)
                     [2, 0, 1]]),             # p0 second touch on o0 starts; p1,o0=2; p1,o2=1
        6: np.array([[2, 0, 0],
                     [3, 0, 2]]),             # p1,o0 reaches 3 here
        7: np.array([[3, 0, 0],
                     [0, 0, 3]]),             # p0,o0 reaches 3 again; p1,o2 reaches 3
        8: np.array([[0, 0, 0],
                     [0, 0, 0],
                     [1, 0, 0]]),             # expand rows (new person_2) and p2 starts touching o0
        9: np.array([[0, 0, 0],
                     [0, 0, 0],
                     [2, 0, 0]]),
        10: np.array([[0, 0, 0],
                      [0, 0, 0],
                      [3, 0, 0]])             # p2,o0 reaches 3
    }

    records = extract_successful_segments(frame_matrices, target=3, merge_gap=2)

    # 保存并打印
    with open("contact_records.json", "w") as f:
        json.dump(records, f, indent=2)

    print(json.dumps(records, indent=2))
