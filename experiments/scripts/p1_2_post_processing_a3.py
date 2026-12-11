# scripts/p1_2_post_processing_a3.py
# [추가] 과제3용 복사본 (원본: p1_2_post_processing.py)
#        원본 함수는 그대로 두고, 바꾼 곳에만 [추가] / [수정] 표시
#
# 실행: final_project 폴더에서
#       python scripts/p1_2_post_processing_a3.py            → 처리 후 짱구 3D를 교수님 방법(A) vs 내 후처리 최종(F)으로 재생
#       python scripts/p1_2_post_processing_a3.py SC_real    → 짧은 이름으로 영상 고르기 (SC_3D, SC_real, Chika_anime, Juno_3D, CRAZY_real)
#       Unity용 csv는 data/unity_a3/ 에 짧은 이름으로 저장 (예: 3_SC_real_A.csv, 3_SC_real_F.csv)
#       → 브라우저에서 http://localhost:8080 , 끌 때는 Ctrl+C

import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
import cv2                                       # [추가] 영상 fps 읽기 (스무딩 창을 초 단위로 맞추려고)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")              # [추가]
VIDEO_INFO_CSV = os.path.join(ROOT, "data", "video_info_a3.csv")      # [추가] 원본 영상 없이도 fps·프레임 수를 알 수 있게 기록
# [수정] 과제3 결과는 따로 저장 (기말에서 쓰는 data/processed 와 섞이지 않게)
# OUT_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "data", "processed_a3")

os.makedirs(OUT_DIR, exist_ok=True)

# [추가] 과제3에서 쓰는 영상 (지금 5개): [파일 이름 앞부분, 짧은 이름]
#        짧은 이름은 Unity csv 파일 이름과 재생할 영상 고르기에 씀 (앞 번호 = Unity에서 고르는 순서)
A3_VIDEOS = [
    # ["짱구는_못말려_부리부리_마신_소환_춤__cut", "1_SC_anime"],    # [수정] 제외: 화면 위쪽이 잘려 전신이 안 나옴 (Viser로 직접 확인)
    ["부리부리왕국_댄스_재현",                     "2_SC_3D"],         # 3D 모델 (같은 짱구 춤)
    ["이게_실제로_가능한_춤이였다고",              "3_SC_real"],       # 실제 사람 (짱구 춤 따라 하기)
    ["Chika_dance__cut",                         "4_Chika_anime"],   # 애니
    ["NEW_Crazy_Choreography_Emote",             "5_Juno_3D"],       # 3D 게임 (오버워치 2 Juno)
    ["LE_SSERAFIM",                              "6_CRAZY_real"],    # 실제 사람 (CRAZY 커버)
]
UNITY_DIR = os.path.join(ROOT, "data", "unity_a3")                    # [추가] Unity용 csv (짧은 이름)
os.makedirs(UNITY_DIR, exist_ok=True)
UNITY_FPS = 30                                                        # [추가] Unity·Viser 재생 속도 → 60fps 영상은 2프레임마다 1개

# [추가] 내 후처리 파라미터 (값은 p1_4 실험으로 정함)
SMOOTH_SIGMA_SEC = 0.04   # ① 가우시안 스무딩의 σ (초) — 강도: 교수님 Unity 로더의 ±2프레임 이동평균과 떨림이 같아지는 값,
                          #    방식: 그 떨림에서 이동평균/가우시안/중앙값/속도 적응형을 비교해 가우시안 선택 (p1_4 실험 4)
GROUND_SMOOTH_SEC = 0.0   # ② 바닥 높이 스무딩 σ (초) — 실험 6: 스무딩하면 관절이 바닥 아래로 가서 0(안 함)으로 정함
JUMP_ANGLE = 75           # ④ 한 프레임 사이에 뼈 방향이 이 각도(도) 넘게 바뀌면 "튐" — 실험 2
JUMP_MAX_SEC = 0.3        # ④ 튀었다가 이 시간 안에 원래 방향으로 돌아와야 오류로 봄 (초) — 실험 2
VIS_TH = 0.7              # ④ 그 구간에 visibility(신뢰도)가 이 값보다 낮은 프레임이 있어야 오류로 봄 — 실험 2
FILL_SIGMA_SEC = 0.15     # ④ 튄 뼈 방향을 채울 때 쓰는 가우시안 σ (초)
TORSO_FLIP_ANGLE = 90     # ④-0 상체(골반 → 어깨)가 한 프레임에 이 각도(도) 넘게 돌아갔다가 JUMP_MAX_SEC 안에 돌아오면 "몸 전체 뒤집힘" — 실험 1

# [추가] ③ 뼈 길이 고정에 쓰는 뼈 (부모 → 자식). 몸통(어깨·골반)에서 바깥쪽 순서
BONE_CHAIN = [
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),   # 왼팔: 어깨 → 팔꿈치 → 손목 → 손
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),   # 오른팔
    (23, 25), (25, 27), (27, 29), (27, 31),             # 왼다리: 골반 → 무릎 → 발목 → 뒤꿈치, 발끝
    (24, 26), (26, 28), (28, 30), (28, 32),             # 오른다리
]

# [추가] 마지막에 재생할 영상 (짧은 이름의 일부). 터미널에서 바꿀 수 있음
VIEW_VIDEO = "SC_3D"                             # [수정] 짱구 애니 제외로 기본 영상 변경
if len(sys.argv) > 1:
    VIEW_VIDEO = sys.argv[1]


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


# [수정] 옵션 추가 (기본값이면 원본과 똑같이 동작)
#   clamp=False      : 바닥 아래 자르기를 하지 않음
#   ground="lowest"  : ② 발끝 대신 33개 관절 중 가장 낮은 점을 바닥으로 쓰고,
#                      sigma > 0 이면 그 높이를 시간 방향으로 스무딩 (frames 필요)
# def create_height_corrected_target(raw_seq):
def create_height_corrected_target(raw_seq, clamp=True, ground="foot", frames=None, sigma=0):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])

    # [수정] ② 가장 낮은 관절을 바닥으로 + 바닥 높이 스무딩
    if ground == "lowest":
        foot_y = seq[:, :, 1].min(axis=1)
        if sigma > 0:
            foot_y = smooth_motion(foot_y, frames, sigma)

    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    if clamp:                                      # [수정] clamp=False 이면 이 줄을 건너뜀
        seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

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


# [추가] ① 스무딩 (가우시안 가중 이동평균)
def smooth_motion(seq, frames, sigma):
    """
    seq    : (T,33,3) 또는 (T,) — 시간 방향으로 평균낼 값
    frames : (T,) 각 행의 원래 프레임 번호
    sigma  : 가우시안 σ (프레임 단위). 앞뒤 3σ 프레임까지 보고, 가까운 프레임일수록 큰 비중
    사람을 놓친 프레임이 있으면 행이 붙어 있으므로, 행 순서가 아니라
    "원래 프레임 번호" 차이로 거리를 잼 (끊긴 자세가 섞이지 않게)
    """
    if sigma <= 0:
        return seq.copy()
    out = np.zeros_like(seq)
    for i in range(len(seq)):
        d = frames - frames[i]                     # 원래 프레임 번호 차이
        near = np.abs(d) <= 3 * sigma
        w = np.exp(-(d[near] ** 2) / (2 * sigma ** 2))
        w = w.reshape([-1] + [1] * (seq.ndim - 1))  # (n,) → (n,1,1) 처럼 seq 모양에 맞춤
        out[i] = (seq[near] * w).sum(axis=0) / w.sum()
    return out


# [추가] ③ 뼈 길이 고정
def fix_bone_lengths(seq):
    """
    뼈마다 영상 전체의 중간값 길이를 구하고,
    몸통에서 바깥쪽으로 가면서 뼈 방향은 그대로 두고 길이만 그 값으로 맞춤
    """
    out = seq.copy()
    for parent, child in BONE_CHAIN:
        length = np.median(np.linalg.norm(seq[:, child] - seq[:, parent], axis=1))
        direction = seq[:, child] - seq[:, parent]                        # 원래 방향
        direction = direction / np.linalg.norm(direction, axis=1, keepdims=True)
        out[:, child] = out[:, parent] + direction * length               # 고친 부모 위치에서 출발
    return out


# [추가] ④ 관절별 visibility (load_raw_keypoints 와 같은 순서)
def load_visibility(npz_path):
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])
    vis_seq = []
    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        vis_seq.append(group["visibility"].values.astype(float))   # (33,)
    return np.array(vis_seq)   # (T,33)


# [추가] ④ 두 방향 사이의 각도 (도)
def angle_between(a, b):
    return np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1)))


# [추가] ④-0 몸 전체가 갑자기 뒤집혔다가 돌아온 프레임 찾기
def find_flipped_frames(seq, frames, fps):
    """
    상체 방향(골반 가운데 → 어깨 가운데)이 한 프레임에 TORSO_FLIP_ANGLE 넘게 바뀌고,
    JUMP_MAX_SEC 안에 다시 크게 바뀌어 원래 방향으로 돌아오면 그 사이 프레임을 표시
    (치카 11.0~11.2초: 영상은 두 팔을 머리 위로 든 채 서 있는데 MediaPipe는 거꾸로 인식, 신뢰도는 0.99)
    팔다리 ④와 달리 신뢰도 조건은 없음 (MediaPipe가 확신하면서 틀리기 때문)
    반환: (T,) True / False
    """
    up = (seq[:, 11] + seq[:, 12]) / 2 - (seq[:, 23] + seq[:, 24]) / 2
    up = up / np.linalg.norm(up, axis=1, keepdims=True)
    flipped = np.zeros(len(seq), dtype=bool)
    t = 1
    while t < len(seq) - 1:
        if angle_between(up[t], up[t - 1]) > TORSO_FLIP_ANGLE:                 # 갑자기 뒤집힘
            for e in range(t, len(seq) - 1):
                if frames[e] - frames[t] > JUMP_MAX_SEC * fps:
                    break
                back = angle_between(up[e + 1], up[e]) > TORSO_FLIP_ANGLE       # 다시 크게 바뀜
                same = angle_between(up[e + 1], up[t - 1]) < TORSO_FLIP_ANGLE   # 원래 방향으로 돌아옴
                if back and same:
                    flipped[t:e + 1] = True
                    t = e
                    break
        t += 1
    return flipped


# [추가] ④-0 뒤집힌 프레임은 자세 전체를 앞뒤 정상 프레임 사이에서 선형 보간
def fill_flipped_frames(seq, frames, flipped):
    out = seq.copy()
    good = np.where(~flipped)[0]
    for i in np.where(flipped)[0]:
        before = good[good < i][-1]
        after = good[good > i][0]
        w = (frames[i] - frames[before]) / (frames[after] - frames[before])   # 시간 비율
        out[i] = (1 - w) * seq[before] + w * seq[after]
    return out


# [추가] ④ 방향이 갑자기 튀었다가 돌아온 뼈 찾기
def find_flipped_bones(seq, vis, fps):
    """
    뼈마다 아래 세 가지를 모두 만족하는 구간(s ~ e)을 "튐"으로 표시
      1) s 에서 방향이 JUMP_ANGLE 넘게 바뀌고, e 다음 프레임에서 다시 JUMP_ANGLE 넘게 바뀜
      2) 튀기 직전(s-1)과 끝난 직후(e+1) 방향이 비슷함 (JUMP_ANGLE 이내) → 원래대로 돌아옴
         (실제로 빠르게 휘두른 팔은 중간 각도를 거쳐 가고, 바로 돌아오지 않음)
      3) 구간 길이는 JUMP_MAX_SEC 이하이고, 구간 안에 visibility < VIS_TH 인 프레임이 있음
    (예: 코트에 가려진 다리, 애니 잔상 프레임에서 MediaPipe가 지어낸 자세)
    반환: (T, 뼈 개수) True / False
    """
    max_len = max(1, int(round(JUMP_MAX_SEC * fps)))
    flipped = np.zeros((len(seq), len(BONE_CHAIN)), dtype=bool)
    for k in range(len(BONE_CHAIN)):
        parent, child = BONE_CHAIN[k]
        direction = seq[:, child] - seq[:, parent]
        direction = direction / np.linalg.norm(direction, axis=1, keepdims=True)
        low_vis = np.minimum(vis[:, parent], vis[:, child]) < VIS_TH

        t = 1
        while t < len(seq) - 1:
            if angle_between(direction[t], direction[t - 1]) > JUMP_ANGLE:            # 1) 튀기 시작
                for e in range(t, min(len(seq) - 1, t + max_len)):
                    back = angle_between(direction[e + 1], direction[e]) > JUMP_ANGLE      # 1) 다시 튐
                    same = angle_between(direction[e + 1], direction[t - 1]) < JUMP_ANGLE  # 2) 원래 방향
                    if back and same:
                        if low_vis[t:e + 1].any():                                         # 3) 신뢰도 낮음
                            flipped[t:e + 1, k] = True
                        t = e
                        break
            t += 1
    return flipped


# [추가] ④ 튄 뼈를 앞뒤의 믿을 만한 방향·길이로 채우기
def fill_flipped_bones(seq, frames, flipped, fps):
    """
    튄 뼈: 앞뒤 프레임 중 튀지 않은 것들의 방향과 길이를 가우시안 가중 평균
    나머지 뼈: 원래 방향·길이 그대로 (부모가 옮겨졌으면 같이 따라감)
    몸통(어깨·골반)에서 바깥쪽 순서로 다시 쌓음
    """
    out = seq.copy()
    sigma = FILL_SIGMA_SEC * fps
    for k in range(len(BONE_CHAIN)):
        parent, child = BONE_CHAIN[k]
        bone = seq[:, child] - seq[:, parent]
        length = np.linalg.norm(bone, axis=1)
        direction = bone / length[:, None]
        for i in range(len(seq)):
            new_dir = direction[i]
            new_len = length[i]
            if flipped[i, k]:
                d = frames - frames[i]
                near = np.abs(d) <= 3 * sigma
                w = np.exp(-(d[near] ** 2) / (2 * sigma ** 2)) * (~flipped[near, k])   # 튄 프레임은 가중치 0
                if w.sum() > 0:
                    new_dir = (direction[near] * w[:, None]).sum(axis=0)
                    new_dir = new_dir / np.linalg.norm(new_dir)
                    new_len = (length[near] * w).sum() / w.sum()
            out[i, child] = out[i, parent] + new_dir * new_len
    return out


# [추가] 영상 fps 읽기 (영상이 없으면 30으로 가정)
def get_fps(base):
    """영상이 있으면 영상에서 fps를 읽고 video_info_a3.csv 에 기록,
    영상이 없으면 (제출 폴더처럼) video_info_a3.csv 에서 읽음"""
    cap = cv2.VideoCapture(os.path.join(RAW_VIDEO_DIR, base + ".mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if os.path.exists(VIDEO_INFO_CSV):
        info = pd.read_csv(VIDEO_INFO_CSV)
    else:
        info = pd.DataFrame(columns=["video", "fps", "total_frames"])

    if fps > 0:
        info = info[info["video"] != base]
        info = pd.concat([info, pd.DataFrame([[base, fps, total]], columns=["video", "fps", "total_frames"])], ignore_index=True)
        info.to_csv(VIDEO_INFO_CSV, index=False, encoding="utf-8-sig")
        return fps

    row = info[info["video"] == base]
    if len(row) > 0:
        return float(row["fps"].values[0])
    print(f"[경고] {base} 영상도 기록도 없어서 30fps로 가정")
    return 30.0


# [추가] 사람을 잡은 프레임 번호 (load_raw_keypoints 와 같은 순서)
def load_frame_numbers(npz_path):
    data = np.load(npz_path, allow_pickle=True)["data"]
    return np.unique(data[:, 0].astype(int))


# [추가] 버전 B ~ F 만들기 (A = 교수님 방법 = target)
def make_versions(raw_seq, frames, fps, vis):
    sigma = SMOOTH_SIGMA_SEC * fps                 # 초 → 프레임 (영상마다 fps가 달라서)
    ground_sigma = GROUND_SMOOTH_SEC * fps

    smooth = smooth_motion(raw_seq, frames, sigma)                # ①
    fixed = fix_bone_lengths(smooth)                              # ① + ③
    whole = fill_flipped_frames(raw_seq, frames, find_flipped_frames(raw_seq, frames, fps))   # ④-0 몸 전체 뒤집힘 메우기
    flipped = find_flipped_bones(whole, vis, fps)                 # ④ 튄 뼈 찾기 (스무딩 전에)
    filled = smooth_motion(fill_flipped_bones(whole, frames, flipped, fps), frames, sigma)   # ④ → ①

    versions = {}
    versions["B"] = create_height_corrected_target(smooth)                                           # ①
    versions["C"] = create_height_corrected_target(smooth, False, "lowest", frames, ground_sigma)    # ① + ②
    versions["D"] = create_height_corrected_target(fixed)                                            # ① + ③
    versions["E"] = create_height_corrected_target(fixed, False, "lowest", frames, ground_sigma)     # ① + ② + ③
    versions["F"] = create_height_corrected_target(filled, False, "lowest", frames, ground_sigma)    # ④ + ① + ②  ← 최종
    return versions

def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")

    # [추가] 폴더의 npz 중 과제3 영상 6개만 고름
    a3_paths = []
    short_names = []                     # [추가] 같은 순서로 짧은 이름도 기억
    for key, short in A3_VIDEOS:
        for p in paths:
            if os.path.basename(p).startswith(key):
                a3_paths.append(p)
                short_names.append(short)
    paths = a3_paths

    print(f"Found {len(paths)} raw keypoint files")

    for path, short in zip(paths, short_names):      # [수정] 짧은 이름도 같이
    # for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)

        # [추가] 비교용: 바닥 아래 자르기(clamp)를 하지 않은 버전
        noclamp_seq = create_height_corrected_target(raw_seq, clamp=False)
        noclamp_out_path = os.path.join(OUT_DIR, f"{base}_noclamp.npy")
        np.save(noclamp_out_path, noclamp_seq)
        print(f"Saved noclamp → {noclamp_out_path}")

        # ---------------------------------------
        # 3) [추가] 내 후처리: ① 스무딩 / ② 바닥 / ③ 뼈 길이 / ④ 튄 뼈 조합 B ~ F
        # ---------------------------------------
        frames = load_frame_numbers(path)
        fps = get_fps(base)
        vis = load_visibility(path)
        versions = make_versions(raw_seq.astype(float), frames, fps, vis)
        for key in ["B", "C", "D", "E", "F"]:
            np.save(os.path.join(OUT_DIR, f"{base}_{key}.npy"), versions[key])
        export_unity_csv(versions["F"], os.path.join(OUT_DIR, f"{base}_F.csv"))   # 최종(F = ④-0 + ④ + ① + ②)은 Unity용 csv도 (③은 p1_4 실험 7 결과 악화시켜서 뺌)
        print(f"Saved B~F (fps={fps:.0f})")

        # [추가] Unity용: 교수님 방법(A)과 내 최종(F)을 30fps로 맞춰 짧은 이름으로 저장
        step = max(1, int(round(fps / UNITY_FPS)))      # 60fps → 2, 30fps → 1
        export_unity_csv(target_seq[::step], os.path.join(UNITY_DIR, f"{short}_A.csv"))
        export_unity_csv(versions["F"][::step], os.path.join(UNITY_DIR, f"{short}_F.csv"))

        # [추가] 재생할 영상이면 원본과 후처리 결과를 기억해 둠
        if VIEW_VIDEO in short:
            view_name = short
            view_raw = target_seq[::step]          # [수정] 왼쪽: 교수님 방법(A), 30fps로 맞춤
            view_target = versions["F"][::step]    # [수정] 오른쪽: 내 후처리 최종(F)

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    # [수정] 마지막 영상 하나 대신, 고른 영상을 "원본(왼쪽) vs 후처리(오른쪽)"로 나란히 재생
    # vis = PoseViser(fps=60)
    # raw = np.load(f"./data/processed/{base}_target.npy")
    # print(raw.shape)
    # vis.play_sequence(raw)
    vis = PoseViser(fps=30)
    vis.server.scene.set_up_direction("+y")      # [추가] 이 데이터는 y축이 위쪽
    print(f"재생: {view_name}  {view_raw.shape}")
    vis.play_two_sequences(view_raw, view_target)


if __name__ == "__main__":
    main()
