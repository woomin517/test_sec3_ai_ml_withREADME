import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq, jump_ranges=None):
    """
    raw_seq: (T, 33, 3)

    jump_ranges:
        (시작 프레임, 끝 프레임, 최대 높이[m]) 목록
        시작과 끝에서는 높이 0, 중간에서는 양발이 함께 상승
    """
    seq = raw_seq.copy()

    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 1) 기존 높이 보정: 낮은 발을 바닥에 맞춤
    foot_y = np.minimum(
        seq[:, LEFT_FOOT, 1],
        seq[:, RIGHT_FOOT, 1]
    )
    frame_ground = foot_y[:, None]

    seq[:, :, 1] -= frame_ground
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    # 2) 프레임별로 추가할 점프 높이
    jump_height = np.zeros(len(seq), dtype=seq.dtype)

    if jump_ranges is not None:
        for start, end, height in jump_ranges:
            if not (0 <= start < end < len(seq)) or height < 0:
                raise ValueError(
                    f"Invalid jump range: {(start, end, height)}"
                )

            phase = np.linspace(
                0.0, 1.0, end - start + 1
            )

            curve = 4.0 * height * phase * (1.0 - phase)

            jump_height[start:end + 1] = np.maximum(
                jump_height[start:end + 1],
                curve
            )

    seq[:, :, 1] += jump_height[:, None]

    return seq

## 스무딩 함수 추가
def smooth_motion(seq, window_size=5):
    """
    Apply moving average smoothing.
    seq: (T,33,3)
    """

    smoothed = seq.copy()

    half = window_size // 2

    for t in range(len(seq)):
        start = max(0, t - half)
        end = min(len(seq), t + half + 1)

        smoothed[t] = np.mean(
            seq[start:end], axis=0
        )

    return smoothed


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")
        
         # ---------------------------------------
        # 1.5) 스무딩 추가
        # ---------------------------------------
        smooth_seq = smooth_motion(raw_seq, window_size=5)
        

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        jump_ranges = None

        if base == "{거울모드}_세븐틴_HIT_1배속":
            jump_ranges = [
                (283, 291, 0.15),
                (306, 313, 0.15),
                (329, 335, 0.10),
                (373, 378, 0.06),
            ]

        target_seq = create_height_corrected_target(smooth_seq, jump_ranges=jump_ranges)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    vis = PoseViser(fps=34)
    raw = np.load("data\processed\{거울모드}_세븐틴_HIT_1배속_target.npy")
    print(raw.shape)
    vis.play_sequence(raw)


if __name__ == "__main__":
    main()