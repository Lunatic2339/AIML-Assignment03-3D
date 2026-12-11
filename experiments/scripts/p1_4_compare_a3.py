# scripts/p1_4_compare_a3.py
# [과제3] 결과 비교 (교수님 코드에 대응하는 파일이 없어서 새로 만든 파일)
#   (0) 원래 데이터 상태: 애니 / 3D / 실제 사람 → 검출률, 떨림, 좌우 뒤바뀜, 뼈 길이 변동, 자신 없는 관절 비율
#   실험마다 입력 = 앞 실험에서 정한 단계까지 적용한 데이터 (prepared 함수)
#
#   실험 순서 = 생각한 순서 (raw를 눈으로 보고 → 큰 오류부터 고치고 → 떨림 → 바닥 → 뼈 길이 → 합치기 → 영상 종류 비교)
#   [큰 인식 오류]  실험 1: ④-0 몸 전체 뒤집힘 (치카)
#                   실험 2: ④ 팔다리 튐 (2-a 가짜 오류 복원 / 2-b 눈으로 판정 / 2-c 최종 후보 비교)
#                   실험 3: 좌우 뒤바뀜이 있나
#   [떨림]          실험 4: ① 스무딩 방식 (강도는 교수님 Unity 로더와 같은 떨림)
#   [바닥]          실험 5: 교수님 바닥 방식(clamp)이 관절을 얼마나 자르나
#                   실험 6: ② 내 바닥 방식 — 바닥 높이 스무딩 강도
#   [뼈 길이]       실험 7: ③ 뼈 길이 고정이 쓸모 있나 → 뺌
#   [합치기]        실험 8: 하나씩 빼 보기 + 순서 바꿔 보기 → 최종 F = ④-0 → ④ → ① → ②
#                   [최종 비교] A = 교수님 vs F = 최종
#   [영상 종류]     실험 9: 후처리 뒤 인식 오류율 — 영상마다 무작위 15프레임을 영상과 나란히 놓고 눈으로 판정
#
#   실행: python scripts/p1_4_compare_a3.py        → 전부
#         python scripts/p1_4_compare_a3.py exp2   → 실험 2만 (가장 오래 걸림). exp1 ~ exp9 모두 가능
#
# 먼저 p1_2_post_processing_a3.py 를 실행해서 data/processed_a3 에 결과가 있어야 함
# 실행: submission 폴더에서  python scripts/p1_4_compare_a3.py
# 결과: data/processed_a3/report/compare.csv , compare.png

import os
import sys
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import POSE_CONNECTIONS   # 실험 3 그림에서 뼈대 연결 정보
SCRIPT_DIR = os.path.join(ROOT, "scripts")
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
# 내 후처리 함수 (p1_2_post_processing_a3.py) — 버전 A~F와 파라미터 실험에 사용
import p1_2_post_processing_a3 as pp            # 실험 1, 2에서 ④-0, ④ 기준값(pp.JUMP_ANGLE 등)을 바꿔 보려고
from p1_2_post_processing_a3 import (create_height_corrected_target, smooth_motion, fix_bone_lengths,
                                     load_visibility, find_flipped_bones, fill_flipped_bones,
                                     find_flipped_frames, fill_flipped_frames,
                                     SMOOTH_SIGMA_SEC, GROUND_SMOOTH_SEC, BONE_CHAIN)

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
VIDEO_INFO_CSV = os.path.join(ROOT, "data", "video_info_a3.csv")   # p1_2 가 영상에서 읽어 기록해 둔 fps·프레임 수
PROCESSED_DIR = os.path.join(ROOT, "data", "processed_a3")
REPORT_DIR = os.path.join(PROCESSED_DIR, "report")
VISUAL_LABELS_CSV = os.path.join(ROOT, "data", "visual_labels_a3.csv")   # 눈으로 판정한 결과 (실험 2-b, 9)
os.makedirs(REPORT_DIR, exist_ok=True)

# -------------------------------------------------
# 설정: [파일 이름 (확장자 없이), 그래프에 쓸 이름, 그룹]
# -------------------------------------------------
VIDEOS = [
    # ["짱구는_못말려_부리부리_마신_소환_춤__cut", "Shin-chan\nanime", "anime"],   # 제외: 화면 위쪽이 잘려 전신이 안 나옴
    ["부리부리왕국_댄스_재현_+_여러각도에서_봐보자__cut", "Shin-chan\n3D", "3d"],
    ["이게_실제로_가능한_춤이였다고_#부리부리마신소환춤", "Shin-chan\nreal", "real"],
    ["Chika_dance__cut", "Chika\nanime", "anime"],
    ["NEW_Crazy_Choreography_Emote__Overwatch_2__URAVITY_Juno", "Juno\n3D game", "3d"],
    ["LE_SSERAFIM_(르세라핌)_-_CRAZY_Dance_Cover__Kristallisya__cut", "CRAZY\nreal", "real"],
]
GROUP_COLOR = {"anime": "tab:orange", "3d": "tab:green", "real": "tab:blue"}

COMMON_FPS = 30     # 떨림·좌우 뒤바뀜은 fps가 높을수록 크게 나오므로 모두 30fps로 맞춰서 계산
LR_RATIO = 0.75     # 좌우 뒤바뀜 기준 (실험 3): 좌우를 바꾼 자세가 이전 프레임과 75% 이하 거리면 뒤바뀐 것
CLIP_MM = 5         # 잘림 기준 (실험 5): 자르기 때문에 뼈 길이가 5mm 넘게 바뀐 프레임만 셈

# 몸 관절 (얼굴·손가락 제외): 어깨, 팔꿈치, 손목, 골반, 무릎, 발목
BODY = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
# 팔다리 뼈 8개: 위팔, 아래팔, 허벅지, 정강이 (왼쪽/오른쪽)
BONES = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28)]
# 왼쪽/오른쪽 관절 짝 (같은 순서끼리 짝)
LEFT = [11, 13, 15, 23, 25, 27, 29, 31]
RIGHT = [12, 14, 16, 24, 26, 28, 30, 32]


def prepared(name, upto):
    """실험 입력 = 앞 실험에서 정한 단계까지 적용한 데이터 (생각한 순서를 지키려고)
    upto: "raw" / "④-0" (실험 1 적용) / "④" (실험 1, 2 적용) / "①" (실험 1, 2, 4 적용)
    반환: frames, 그 단계까지 적용한 seq, fps, visibility"""
    frames = load_frame_numbers(os.path.join(RAW_KEYPOINTS_DIR, name + ".npz"))
    seq = np.load(os.path.join(PROCESSED_DIR, name + "_raw.npy")).astype(float)
    vis = load_visibility(os.path.join(RAW_KEYPOINTS_DIR, name + ".npz"))
    fps, total = get_video_info(name)
    steps = ["raw", "④-0", "④", "①"]
    if steps.index(upto) >= 1:
        seq = fill_flipped_frames(seq, frames, find_flipped_frames(seq, frames, fps))
    if steps.index(upto) >= 2:
        seq = fill_flipped_bones(seq, frames, find_flipped_bones(seq, vis, fps), fps)
    if steps.index(upto) >= 3:
        seq = smooth_motion(seq, frames, SMOOTH_SIGMA_SEC * fps)
    return frames, seq, fps, vis


def load_frame_numbers(npz_path):
    """npz에서 사람을 잡은 프레임 번호만 꺼냄 (load_raw_keypoints 와 같은 순서)"""
    data = np.load(npz_path, allow_pickle=True)["data"]
    return np.unique(data[:, 0].astype(int))


def get_video_info(name):
    """원본 영상의 fps와 전체 프레임 수 (영상이 없으면 video_info_a3.csv 에서 읽음)"""
    cap = cv2.VideoCapture(os.path.join(RAW_VIDEO_DIR, name + ".mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if fps <= 0:
        info = pd.read_csv(VIDEO_INFO_CSV)
        row = info[info["video"] == name]
        fps = float(row["fps"].values[0])
        total = int(row["total_frames"].values[0])
    return fps, total


def to_common_fps(frames, seq, fps):
    """60fps 영상은 2프레임마다 1개만 남겨서 30fps로 맞춤"""
    step = int(round(fps / COMMON_FPS))
    keep = frames % step == 0
    return frames[keep] // step, seq[keep]


def jitter(frames, seq):
    """떨림: 몸 관절의 가속도 크기 평균 (m/s^2)
    연속된 3프레임(t-1, t, t+1)이 모두 있을 때만 계산 (빠진 프레임 사이는 건너뜀)"""
    values = []
    for i in range(1, len(frames) - 1):
        if frames[i] - frames[i - 1] == 1 and frames[i + 1] - frames[i] == 1:
            acc = seq[i + 1, BODY] - 2 * seq[i, BODY] + seq[i - 1, BODY]
            values.append(np.linalg.norm(acc, axis=1).mean() * COMMON_FPS ** 2)
    return np.mean(values)


def lr_ratios(frames, seq):
    """프레임마다 r = (좌우를 바꾼 자세와 이전 프레임의 거리) / (지금 자세와 이전 프레임의 거리)
    r이 1보다 작으면 좌우를 바꾼 쪽이 더 자연스럽다 = 뒤바뀌었을 가능성
    반환: r 목록, 그 r이 나온 위치(seq의 인덱스) 목록"""
    ratios = []
    index = []
    for i in range(1, len(frames)):
        if frames[i] - frames[i - 1] != 1:      # 연속된 프레임끼리만 비교
            continue
        cur = seq[i]
        prev = seq[i - 1]
        swapped = cur.copy()
        swapped[LEFT] = cur[RIGHT]
        swapped[RIGHT] = cur[LEFT]
        d_now = np.linalg.norm(cur[LEFT + RIGHT] - prev[LEFT + RIGHT], axis=1).sum()
        d_swap = np.linalg.norm(swapped[LEFT + RIGHT] - prev[LEFT + RIGHT], axis=1).sum()
        ratios.append(d_swap / d_now)
        index.append(i)
    return np.array(ratios), np.array(index)


def left_right_flips(frames, seq):
    """좌우 뒤바뀜 횟수: r < LR_RATIO 인 프레임 수"""
    ratios, index = lr_ratios(frames, seq)
    return int((ratios < LR_RATIO).sum())


def bone_lengths(seq):
    """(T, 뼈 8개) 뼈 길이"""
    lengths = np.zeros((len(seq), len(BONES)))
    for k in range(len(BONES)):
        a, b = BONES[k]
        lengths[:, k] = np.linalg.norm(seq[:, a] - seq[:, b], axis=1)
    return lengths


def bone_cv(seq):
    """뼈 길이 변동 (%): 뼈마다 표준편차/평균 을 구해서 8개 평균"""
    lengths = bone_lengths(seq)
    return (lengths.std(axis=0) / lengths.mean(axis=0)).mean() * 100


def experiment_lr_ratio():
    """실험 3: 좌우 뒤바뀜이 있나
    - 왜: MediaPipe는 사람이 돌 때 왼쪽·오른쪽을 헷갈리는 약점이 있고, 춤에는 도는 동작이 많음
    - 입력: 실험 1, 2 (④-0, ④) 적용 후
    - 기준값을 바꿔가며 영상별로 몇 프레임이 걸리는지 셈 → exp3_lr_ratio.csv
    - r < 1 인 후보 프레임을 (이전 / 지금 / 다음) 뼈대로 그려서 눈으로 확인 → exp3_lr_candidates.png"""
    thresholds = [0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0]
    rows = []
    cands = []     # [r, 영상 이름, 이전 자세, 지금 자세, 다음 자세]
    for name, label, group in VIDEOS:
        frames, x, fps, vis = prepared(name, "④")                 # 입력: 실험 1, 2 적용 후
        f30, s30 = to_common_fps(frames, x, fps)
        ratios, index = lr_ratios(f30, s30)

        row = [label.replace("\n", " "), round(ratios.min(), 2), round(np.median(ratios), 1)]
        for th in thresholds:
            row.append(int((ratios < th).sum()))
        rows.append(row)

        for k in range(len(ratios)):
            i = index[k]
            if ratios[k] < 1.0 and i + 1 < len(s30):
                cands.append([ratios[k], label.replace("\n", " "), s30[i - 1], s30[i], s30[i + 1]])

    columns = ["video", "min_r", "median_r"] + [f"r<{th}" for th in thresholds]
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(os.path.join(REPORT_DIR, "exp3_lr_ratio.csv"), index=False, encoding="utf-8-sig")
    print("\n[실험 3] 좌우 뒤바뀜 기준별 걸리는 프레임 수")
    print(df.to_string(index=False))

    # 후보 그림: 정면에서 본 뼈대 (빨강 = 왼쪽 팔다리, 파랑 = 오른쪽)
    cands.sort(key=lambda c: c[0])
    cols = 4
    n_rows = (len(cands) + cols - 1) // cols
    fig, axes = plt.subplots(max(n_rows, 1), cols * 3, figsize=(cols * 3 * 1.1, max(n_rows, 1) * 1.6))
    axes = np.array(axes).reshape(-1, cols * 3)
    for ax in axes.flat:
        ax.axis("off")
    for k in range(len(cands)):
        r, label, a, b, c = cands[k]
        row = k // cols
        col = (k % cols) * 3
        poses = [a, b, c]
        for j in range(3):
            ax = axes[row, col + j]
            p = poses[j]
            for s, e in POSE_CONNECTIONS:
                if s in LEFT and e in LEFT:
                    color = "red"
                elif s in RIGHT and e in RIGHT:
                    color = "blue"
                else:
                    color = "gray"
                ax.plot([-p[s, 0], -p[e, 0]], [p[s, 1], p[e, 1]], color=color, linewidth=1.5)
            ax.set_xlim(-1, 1)
            ax.set_ylim(-1, 0.9)
        axes[row, col].set_title(f"#{k} {label[:12]} r={r:.2f}", fontsize=6, loc="left")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "exp3_lr_candidates.png"), dpi=80)
    plt.close()


def experiment_clip_mm():
    """실험 5: 교수님 바닥 방식(발끝 = 바닥 + 바닥 아래 관절 자르기)이 관절을 얼마나 자르나
    - 왜: 교수님 결과(A)를 보면 몸 모양이 찌그러지는 장면이 있었음
    - 입력: 실험 1, 2, 4 (④-0, ④, ①) 적용 후 → 큰 오류 때문이 아니라 자르기 자체 때문에 생긴 것만 셈
    - 자르기 전 / 후를 비교: 관절이 올라간 높이, 그 때문에 바뀐 뼈 길이 (MediaPipe가 원래 뼈 길이를 흔드는 정도와 비교)
    → exp5_clip_mm.csv"""
    thresholds_mm = [1, 5, 10, 20]
    rows = []
    for name, label, group in VIDEOS:
        frames, x, fps, vis = prepared(name, "①")
        noclamp = create_height_corrected_target(x, clamp=False)     # 교수님 방식: 발끝 = 바닥 (자르기 전)
        target = create_height_corrected_target(x)                   # 교수님 방식: + 바닥 아래 관절 자르기
        lift = (target[:, :, 1] - noclamp[:, :, 1]) * 100                                   # 관절이 올라간 높이 (cm)
        changed = np.abs(bone_lengths(target) - bone_lengths(noclamp)).max(axis=1) * 1000   # 프레임별 뼈 길이 변화 (mm)
        natural = np.abs(np.diff(bone_lengths(noclamp), axis=0)) * 1000                    # 원래 흔들림 (mm)

        row = [label.replace("\n", " "), round(np.median(natural), 1),
               round((lift > 0).any(axis=1).mean() * 100, 1), round(lift.max(), 1), round(changed.max() / 10, 1)]
        for th in thresholds_mm:
            row.append(int((changed > th).sum()))
        rows.append(row)

    columns = ["video", "natural_change_median_mm", "clamped_frames_%", "max_lift_cm", "max_bone_change_cm"] \
              + [f">{th}mm" for th in thresholds_mm]
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(os.path.join(REPORT_DIR, "exp5_clip_mm.csv"), index=False, encoding="utf-8-sig")
    print("\n[실험 5] 교수님 바닥 방식 (④-0, ④, ① 적용 후): 잘린 프레임, 최대로 올라간 높이, 뼈 길이 변화별 프레임 수")
    print(df.to_string(index=False))


def motion_range(seq):
    """동작 범위: 손목·발목이 골반 기준으로 오간 폭 (m)
    축(x,y,z)마다 위치의 2.5% ~ 97.5% 범위를 구하고, 관절 4개 평균
    스무딩을 세게 할수록 동작이 작아져서 이 값이 줄어듦
    (속도로 재면 원래 떨림이 속도를 부풀려서, 떨림이 줄어든 것까지 '동작 손실'로 잡혀서 범위로 잼)"""
    hip = (seq[:, 23] + seq[:, 24]) / 2
    rel = seq[:, [15, 16, 27, 28]] - hip[:, None]
    width = np.percentile(rel, 97.5, axis=0) - np.percentile(rel, 2.5, axis=0)   # (4, 3)
    return np.linalg.norm(width, axis=1).mean()


def evaluate_version(seq, before, frames, fps, raw_range):
    """한 버전의 지표: 떨림, 뼈 길이 변동, 바닥 아래, 잘림, 동작 범위 유지율"""
    f30, s30 = to_common_fps(frames, seq, fps)
    diff = np.abs(bone_lengths(seq) - bone_lengths(before)).max(axis=1)
    return [round(jitter(f30, s30), 2),
            round(bone_cv(seq), 2),
            round((seq[:, :, 1] < 0).mean() * 100, 2),
            round((diff > CLIP_MM / 1000).mean() * 100, 2),
            round(motion_range(seq) / raw_range * 100, 1)]


def final_compare():
    """최종 비교: A = 교수님 p1_2 (발끝 = 바닥 + 자르기) vs F = 내 최종 (④-0 → ④ → ① → ②)
    (단계별로 빼 보거나 순서를 바꾼 비교는 실험 8)"""
    rows = []
    for name, label, group in VIDEOS:
        frames, raw, fps, vis = prepared(name, "raw")
        raw_range = motion_range(raw)
        a = create_height_corrected_target(raw)
        a_before = create_height_corrected_target(raw, clamp=False)
        f = run_pipeline(raw, frames, fps, vis)
        rows.append([label.replace("\n", " "), "A"] + evaluate_version(a, a_before, frames, fps, raw_range))
        rows.append([label.replace("\n", " "), "F"] + evaluate_version(f, f, frames, fps, raw_range))
    columns = ["video", "version", "jitter_m/s2", "bone_cv_%", "below_ground_%", "clip_changed_frames_%", "range_kept_%"]
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(os.path.join(REPORT_DIR, "final_compare.csv"), index=False, encoding="utf-8-sig")
    mean = df.groupby("version")[columns[2:]].mean().round(2)
    mean.to_csv(os.path.join(REPORT_DIR, "final_compare_mean.csv"), encoding="utf-8-sig")
    print(f"\n[최종 비교] A = 교수님 / F = ④-0 → ④ → ① → ②  (영상 {len(VIDEOS)}개 평균)")
    print(mean.to_string())


def moving_average(seq, frames, half):
    """실험 4 비교용: 이동평균 (앞뒤 half 프레임을 똑같은 비중으로)"""
    out = np.zeros_like(seq)
    for i in range(len(seq)):
        near = np.abs(frames - frames[i]) <= half
        out[i] = seq[near].mean(axis=0)
    return out


def median_filter(seq, frames, half):
    """실험 4 비교용: 중앙값 필터 (앞뒤 half 프레임의 가운데 값)"""
    out = np.zeros_like(seq)
    for i in range(len(seq)):
        near = np.abs(frames - frames[i]) <= half
        out[i] = np.median(seq[near], axis=0)
    return out


def adaptive_smooth(seq, frames, fps, short_sigma, long_sigma, v_ref):
    """실험 4 비교용: 속도 적응형 — 관절이 빠르게 움직이면 약한 스무딩, 느리면 강한 스무딩
    a = 관절 속도 / v_ref (0~1로 자름), 결과 = a * 약한 결과 + (1 - a) * 강한 결과"""
    weak = smooth_motion(seq, frames, short_sigma)
    strong = smooth_motion(seq, frames, long_sigma)
    speed = np.zeros(seq.shape[:2])
    for i in range(len(seq)):
        i0 = max(i - 1, 0)
        i1 = min(i + 1, len(seq) - 1)
        dt = max(frames[i1] - frames[i0], 1) / fps
        speed[i] = np.linalg.norm(strong[i1] - strong[i0], axis=1) / dt
    a = np.clip(speed / v_ref, 0, 1)
    a = smooth_motion(a, frames, long_sigma)[:, :, None]   # 섞는 비율이 갑자기 바뀌면 그 자체가 떨림이라 부드럽게
    return a * weak + (1 - a) * strong


def experiment_smooth_methods():
    """실험 4: ① 스무딩 방식 정하기
    - 왜: 큰 오류를 고쳐도 전체가 떨림 (Unity 캐릭터가 덜덜 떪). 너무 세게 펴면 춤 동작이 뭉개짐
    - 교수님 p1_2 에는 스무딩이 없고, 교수님 Unity 로더(BlazePoseDataFile.cs)가 불러올 때 앞뒤 2프레임 이동평균을 함
      → 강도는 이 로더와 같은 떨림으로 맞추고, 그 떨림에서 어느 방식이 동작을 더 많이 남기는지만 비교
    - 방식 4가지(이동평균 / 가우시안 / 중앙값 / 속도 적응형)를 강도를 바꿔가며 적용 → 곡선에서 로더와 같은 떨림일 때 값을 읽음
    - 데이터는 큰 오류(④-0, ④)를 먼저 고친 것 (최종 F와 같은 순서)"""
    settings = []
    for half30 in [1, 2, 3, 4, 6]:                           # 30fps 기준 앞뒤 몇 프레임 (60fps는 2배)
        settings.append(["moving_average", f"±{half30} frames", lambda x, f, fps, h=half30: moving_average(x, f, h * int(round(fps / 30)))])
    for sec in [0.015, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.07, 0.1]:
        settings.append(["gaussian", f"sigma {sec}s", lambda x, f, fps, sec=sec: smooth_motion(x, f, sec * fps)])
    for half30 in [1, 2, 3, 4, 6]:
        settings.append(["median", f"±{half30} frames", lambda x, f, fps, h=half30: median_filter(x, f, h * int(round(fps / 30)))])
    for long_sec in [0.05, 0.07, 0.1]:
        for v_ref in [1.0, 2.0, 4.0]:
            settings.append(["adaptive", f"sigma 0.025/{long_sec}s v_ref {v_ref}",
                             lambda x, f, fps, l=long_sec, v=v_ref: adaptive_smooth(x, f, fps, 0.025 * fps, l * fps, v)])

    # 영상 데이터 한 번만 읽기 (큰 오류를 먼저 고친 것)
    data = []
    for name, label, group in VIDEOS:
        frames, x, fps, vis = prepared(name, "④")                 # 입력: 실험 1, 2 적용 후
        f30, s30 = to_common_fps(frames, x, fps)
        data.append([label.replace("\n", " "), frames, x, fps, jitter(f30, s30), motion_range(x)])

    rows = []
    for method, param, fn in settings:
        for label, frames, x, fps, raw_jitter, raw_range in data:
            sm = fn(x, frames, fps)
            f30, sm30 = to_common_fps(frames, sm, fps)
            rows.append([method, param, label,
                         round(jitter(f30, sm30) / raw_jitter * 100, 1),
                         round(motion_range(sm) / raw_range * 100, 1)])
    df = pd.DataFrame(rows, columns=["method", "param", "video", "jitter_vs_raw_%", "range_kept_%"])
    df.to_csv(os.path.join(REPORT_DIR, "exp4_smooth_methods_all.csv"), index=False, encoding="utf-8-sig")
    mean = df.groupby(["method", "param"], sort=False)[["jitter_vs_raw_%", "range_kept_%"]].mean().round(1).reset_index()
    mean.to_csv(os.path.join(REPORT_DIR, "exp4_smooth_methods.csv"), index=False, encoding="utf-8-sig")
    print(f"\n[실험 4] 스무딩 방식·강도별 (영상 {len(VIDEOS)}개 평균, 오류 고친 뒤 = 100%)")
    print(mean.to_string(index=False))

    # 공정 비교: 영상마다 교수님 로더(이동평균 ±2프레임)와 같은 떨림일 때 동작 유지율 (곡선에서 보간)
    rows = []
    for label, frames, x, fps, raw_jitter, raw_range in data:
        loader = df[(df["video"] == label) & (df["method"] == "moving_average") & (df["param"] == "±2 frames")]
        target = loader["jitter_vs_raw_%"].values[0]
        row = [label, target, loader["range_kept_%"].values[0]]
        for method in ["gaussian", "median"]:
            part = df[(df["video"] == label) & (df["method"] == method)].sort_values("jitter_vs_raw_%")
            row.append(round(np.interp(target, part["jitter_vs_raw_%"], part["range_kept_%"]), 1))
        part = df[(df["video"] == label) & (df["method"] == "gaussian")].sort_values("jitter_vs_raw_%")
        sig = [float(p.split()[1][:-1]) for p in part["param"]]
        row.append(round(np.interp(target, part["jitter_vs_raw_%"], sig), 3))        # 같은 떨림이 되는 가우시안 σ
        rows.append(row)
    fair = pd.DataFrame(rows, columns=["video", "loader_jitter_%", "loader_MA±2_range_%", "gauss_range_%",
                                       "median_range_%", "gauss_sigma_same_jitter_s"])
    fair.to_csv(os.path.join(REPORT_DIR, "exp4_fair_vs_loader.csv"), index=False, encoding="utf-8-sig")
    print("\n[실험 4] 교수님 로더(이동평균 ±2프레임)와 같은 떨림일 때 동작 유지율 (%) + 그때 가우시안 σ")
    print(fair.to_string(index=False))
    print(f"→ 가우시안 σ 평균 {fair['gauss_sigma_same_jitter_s'].mean():.3f}초 (p1_2 에서 {SMOOTH_SIGMA_SEC}초 사용)")

    # 그래프: 오른쪽 위일수록 좋음 (떨림 적고 동작 많이 남음)
    plt.figure(figsize=(7, 4.5))
    marks = {"moving_average": "o-", "gaussian": "s-", "median": "^-"}
    for method in ["moving_average", "gaussian", "median"]:
        part = mean[mean["method"] == method]
        plt.plot(part["jitter_vs_raw_%"], part["range_kept_%"], marks[method], label=method)
    part = mean[mean["method"] == "adaptive"]
    plt.plot(part["jitter_vs_raw_%"], part["range_kept_%"], "x", color="purple", label="adaptive")
    loader = mean[(mean["method"] == "moving_average") & (mean["param"] == "±2 frames")]
    plt.axvline(loader["jitter_vs_raw_%"].values[0], color="gray", ls="--", lw=0.8, label="professor's Unity loader (MA ±2)")
    chosen = mean[(mean["method"] == "gaussian") & (mean["param"] == f"sigma {SMOOTH_SIGMA_SEC}s")]
    plt.scatter(chosen["jitter_vs_raw_%"], chosen["range_kept_%"], s=160, facecolors="none", edgecolors="red", label="chosen")
    plt.gca().invert_xaxis()
    plt.xlabel("Jitter left (% of input)  <- smoother")
    plt.ylabel("Motion range kept (% of input)")
    plt.title(f"Smoothing methods ({len(VIDEOS)} videos mean)")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "exp4_smooth_methods.png"), dpi=130)
    plt.close()


def experiment_ground_sec():
    """실험 6: ② 내 바닥 방식 (가장 낮은 관절 = 바닥, 몸 전체를 옮김, 자르기 없음) — 바닥 높이 스무딩 σ 정하기
    - 왜: 매 프레임 따로 바닥에 맞추면 몸이 위아래로 들썩일 수 있음 → 바닥 높이도 스무딩할지
    - 입력: 실험 1, 2, 4 (④-0, ④, ①) 적용 후
    - 몸 전체가 위아래로 떨리는 정도 vs 바닥 아래로 내려가는 관절"""
    secs = [0.0, 0.035, 0.05, 0.1, 0.2, 0.3]
    data = [prepared(name, "①") for name, label, group in VIDEOS]
    rows = []
    for sec in secs:
        jit = []
        below = []
        for frames, x, fps, vis in data:
            c = create_height_corrected_target(x, False, "lowest", frames, sec * fps)
            f30, c30 = to_common_fps(frames, c, fps)
            jit.append(jitter(f30, c30))
            below.append((c[:, :, 1] < 0).mean() * 100)
        rows.append([sec, round(np.mean(jit), 2), round(np.mean(below), 2)])
    df = pd.DataFrame(rows, columns=["ground_sigma_sec", "jitter_m/s2", "below_ground_%"])
    df.to_csv(os.path.join(REPORT_DIR, "exp6_ground_sec.csv"), index=False, encoding="utf-8-sig")
    print(f"\n[실험 6] ② 바닥 높이 스무딩 σ별 (④-0, ④, ① 적용 후, 영상 {len(VIDEOS)}개 평균)")
    print(df.to_string(index=False))


def fix_outlier_bones(seq, tol):
    """③' 변형: 중간값보다 tol(비율) 넘게 튄 뼈만 중간값 길이로 고침 (나머지 프레임은 그대로)"""
    out = seq.copy()
    for parent, child in BONE_CHAIN:
        lengths = np.linalg.norm(seq[:, child] - seq[:, parent], axis=1)
        median = np.median(lengths)
        direction = (seq[:, child] - seq[:, parent]) / lengths[:, None]
        new_lengths = lengths.copy()
        bad = np.abs(lengths / median - 1) > tol
        new_lengths[bad] = median
        out[:, child] = out[:, parent] + direction * new_lengths[:, None]
    return out


def lowest_hand_foot_gap(pose):
    """한 프레임에서 가장 낮은 손 점과 가장 낮은 발 점의 높이 차이 (cm)"""
    hand = pose[[15, 16, 17, 18, 19, 20, 21, 22], 1].min()
    foot = pose[[27, 28, 29, 30, 31, 32], 1].min()
    return abs(hand - foot) * 100


def experiment_bone_fix():
    """실험 7: ③ 뼈 길이 고정이 쓸모 있었나
    - 왜: 실제 사람 뼈 길이는 안 변하는데 raw는 프레임마다 13~17% 흔들림. Unity 캐릭터는 뼈 길이가 고정
    - 입력: 실험 1, 2, 4 (④-0, ④, ①) 적용 후, 바닥은 실험 6의 ② 로 맞춤
    (a) 영상 평균: 떨림 / 손목·발목을 옮긴 거리 / 뼈 길이 변동 — ③ 전부 고정 vs ③' 튄 뼈만 고정
    (b) 손·발이 둘 다 바닥에 닿은 짱구 사람 1.5초(45), 5.4초(163) 프레임: 가장 낮은 손과 발의 높이 차이"""
    methods = [["①만", None], ["③ 전부 고정", "all"], ["③' 20% 넘게", 0.2], ["③' 30% 넘게", 0.3], ["③' 50% 넘게", 0.5]]

    def apply(seq, m):
        if m is None:
            return seq
        if m == "all":
            return fix_bone_lengths(seq)
        return fix_outlier_bones(seq, m)

    data = [prepared(name, "①") for name, label, group in VIDEOS]
    rows = []
    for label_m, m in methods:
        jit = []
        shift = []
        cv = []
        for frames, smooth, fps, vis in data:
            x = apply(smooth, m)
            c = create_height_corrected_target(x, False, "lowest", frames, 0)
            f30, c30 = to_common_fps(frames, c, fps)
            jit.append(jitter(f30, c30))
            shift.append(np.linalg.norm(x[:, [15, 16, 27, 28]] - smooth[:, [15, 16, 27, 28]], axis=2).mean() * 100)
            cv.append(bone_cv(x))
        rows.append([label_m, round(np.mean(jit), 2), round(np.mean(shift), 1), round(np.mean(cv), 1)])
    df = pd.DataFrame(rows, columns=["method", "jitter_m/s2", "wrist_ankle_shift_cm", "bone_cv_%"])
    df.to_csv(os.path.join(REPORT_DIR, "exp7_bone_fix.csv"), index=False, encoding="utf-8-sig")
    print(f"\n[실험 7-a] ③ 뼈 길이 고정 방식별 (① + ② 위에서, 영상 {len(VIDEOS)}개 평균)")
    print(df.to_string(index=False))

    # (b) 손과 발이 둘 다 바닥에 닿은 프레임
    name = "이게_실제로_가능한_춤이였다고_#부리부리마신소환춤"
    raw = np.load(os.path.join(PROCESSED_DIR, name + "_raw.npy")).astype(float)
    frames, smooth, fps, vis = prepared(name, "①")
    rows = []
    for f in [45, 163]:
        i = int(np.searchsorted(frames, f))
        row = [f"{f} ({f / fps:.1f}s)", round(lowest_hand_foot_gap(raw[i]), 1)]
        for label_m, m in methods:
            row.append(round(lowest_hand_foot_gap(apply(smooth, m)[i]), 1))
        rows.append(row)
    df = pd.DataFrame(rows, columns=["frame", "raw"] + [m[0] for m in methods])
    df.to_csv(os.path.join(REPORT_DIR, "exp7_hand_foot_gap.csv"), index=False, encoding="utf-8-sig")
    print("\n[실험 7-b] 손·발이 둘 다 바닥에 닿은 프레임에서 가장 낮은 손과 발의 높이 차이 (cm, 0에 가까울수록 맞음)")
    print(df.to_string(index=False))


# =================================================
# 실험 2: ④ 팔다리 튐을 어떻게 찾을까
# =================================================
def median_reference_flags(seq, frames, fps, angle, win_sec):
    """처음 시도한 방법: 앞뒤 win_sec 동안의 방향 중앙값과 angle 넘게 다르면 튄 뼈로 봄"""
    flipped = np.zeros((len(seq), len(BONE_CHAIN)), dtype=bool)
    for k in range(len(BONE_CHAIN)):
        parent, child = BONE_CHAIN[k]
        d = seq[:, child] - seq[:, parent]
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        for i in range(len(seq)):
            near = np.abs(frames - frames[i]) <= win_sec * fps
            ref = np.median(d[near], axis=0)
            ref = ref / (np.linalg.norm(ref) + 1e-9)
            if np.degrees(np.arccos(np.clip(np.dot(d[i], ref), -1, 1))) > angle:
                flipped[i, k] = True
    return flipped


def jump_flags(seq, fps, angle, vis=None):
    """최종 방법: 튀었다가 돌아온 구간 (p1_2의 find_flipped_bones).
    vis=None 이면 visibility 조건 없이 (가짜 오류에는 진짜 visibility가 없으므로)"""
    keep = pp.JUMP_ANGLE
    pp.JUMP_ANGLE = angle
    if vis is None:
        vis = np.zeros((len(seq), 33))          # 모든 관절 신뢰도 0 → 조건 3)이 항상 통과
    flipped = find_flipped_bones(seq, vis, fps)
    pp.JUMP_ANGLE = keep
    return flipped


def rotation_matrix(axis, theta):
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * K @ K


def inject_flips(seq, fps, seed, angle_range, durations):
    """가짜 인식 오류 넣기: 팔다리 큰 뼈 8개 중 하나를 골라, 몇 프레임 동안
    그 뼈(와 아래쪽 관절 전체)를 angle_range 만큼 돌리고 길이도 ±50% 바꿈
    반환: 오류 넣은 seq, 오류 영향 구간 표시 (T,33)"""
    major = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28)]
    below = {}                                   # 각 관절 아래쪽 관절들 (자기 포함)
    for parent, child in reversed(BONE_CHAIN):
        below.setdefault(child, {child})
        below.setdefault(parent, {parent})
        below[parent] = below[parent] | below[child]
    rng = np.random.default_rng(seed)
    out = seq.copy()
    region = np.zeros((len(seq), 33), dtype=bool)
    used = np.zeros(len(seq), dtype=bool)
    gap = int(0.6 * fps)
    ext = int(np.ceil(3 * SMOOTH_SIGMA_SEC * fps))   # 스무딩 때문에 오류가 앞뒤로 번지는 범위
    count = 0
    for _ in range(5000):
        if count == 40:
            break
        parent, child = major[rng.integers(len(major))]
        dur = max(1, int(round(rng.choice(durations) * fps / 30)))
        s = rng.integers(int(fps), len(seq) - dur - int(fps))
        if used[max(0, s - gap):s + dur + gap].any():
            continue
        used[s:s + dur] = True
        theta = np.radians(rng.uniform(*angle_range))
        scale = 1 + rng.uniform(-0.5, 0.5)
        joints = sorted(below[child])
        for i in range(s, s + dur):
            bone = out[i, child] - out[i, parent]
            R = rotation_matrix(np.cross(bone, rng.normal(size=3)), theta)
            out[i, joints] = (out[i, joints] - out[i, parent]) @ R.T + out[i, parent]
            shift = (out[i, child] - out[i, parent]) * (scale - 1)
            out[i, joints] += shift
        region[max(0, s - ext):s + dur + ext, joints] = True
        count += 1
    return out, region


def experiment_flip_fill():
    """실험 2: ④ 팔다리 튐
    - 왜: Viser에서 팔·다리 하나가 1~2프레임 엉뚱한 방향으로 튀었다 돌아오는 게 보임.
           그런데 춤에는 실제로 빠르게 팔을 휘두르는 동작도 있음 → 진짜 오류만 잡는 기준이 필요
    (a) 가짜 오류 복원: 정상 데이터에 가짜 오류를 넣고 ④가 얼마나 원래대로 돌리는지 (복원 오차, cm)
        + 오류가 없는 원래 데이터를 ④가 얼마나 바꾸는지 (괜히 바뀐 양, cm)
        방법 2개 (중앙값 기준 / 튀었다 돌아옴) x 각도 4개, 오류 종류 3개 (뒤집힘 / 덜 뒤집힘 / 오래 지속)
    (b) 실제 데이터에서 잡힌 곳을 영상과 겹쳐 눈으로 판정 (visual_labels_a3.csv)
    (c) 최종 후보 비교 (실제 데이터)
    - 입력: 실험 1 (④-0) 적용 후. 스무딩·바닥은 뒤에서 정하므로 여기서는 안 함"""
    kinds = {"flip": [(100, 180), (1, 2, 3, 5, 8)],
             "partial": [(50, 100), (1, 2, 3, 5, 8)],
             "long": [(100, 180), (8, 12, 15)]}
    methods = [["median", a] for a in [60, 75, 90, 105]] + [["jump", a] for a in [60, 75, 90, 105]]

    def run_fourth(seq, frames, fps, method):
        kind, angle = method
        if kind == "median":
            flipped = median_reference_flags(seq, frames, fps, angle, 0.3)
        else:
            flipped = jump_flags(seq, fps, angle)
        return fill_flipped_bones(seq, frames, flipped, fps)       # 스무딩은 아직 안 정했으므로 ④만

    err = {}          # (오류 종류, 방법) → [합, 개수]
    changed = {}      # 방법 → 영상별 값
    for name, label, group in VIDEOS:
        frames, raw, fps, vis = prepared(name, "④-0")              # 입력: 실험 1 적용 후
        clean = raw                                                 # 기준 = 가짜 오류를 넣기 전
        for m in methods:
            x = run_fourth(raw, frames, fps, m)
            changed.setdefault(tuple(m), []).append(np.linalg.norm(x - clean, axis=2)[:, 11:].mean() * 100)
        for kind, (angle_range, durations) in kinds.items():
            for seed in [1, 2, 3]:
                bad, region = inject_flips(raw, fps, seed, angle_range, durations)
                for m in [["none", 0]] + methods:
                    if m[0] == "none":
                        x = bad
                    else:
                        x = run_fourth(bad, frames, fps, m)
                    e = np.linalg.norm(x - clean, axis=2)[region]
                    key = (kind, m[0], m[1])
                    err.setdefault(key, [0, 0])
                    err[key][0] += e.sum()
                    err[key][1] += e.size
    rows = []
    for m in [["none", 0]] + methods:
        row = [m[0], m[1]]
        for kind in kinds:
            s, n = err[(kind, m[0], m[1])]
            row.append(round(s / n * 100, 2))
        row.append(0.0 if m[0] == "none" else round(np.mean(changed[tuple(m)]), 2))
        rows.append(row)
    df = pd.DataFrame(rows, columns=["method", "angle", "restore_err_flip_cm", "restore_err_partial_cm",
                                     "restore_err_long_cm", "changed_clean_cm"])
    df.to_csv(os.path.join(REPORT_DIR, "exp2a_injected_flips.csv"), index=False, encoding="utf-8-sig")
    print("\n[실험 2-a] 가짜 오류 복원 오차 (cm, 작을수록 좋음) / 원래 데이터를 괜히 바꾼 양 (cm)")
    print(df.to_string(index=False))

    plt.figure(figsize=(5, 4))
    for kind, color in [["median", "tab:gray"], ["jump", "tab:red"]]:
        d = df[df["method"] == kind]
        plt.plot(d["changed_clean_cm"], d["restore_err_flip_cm"], "o-", color=color,
                 label="median reference" if kind == "median" else "jump-and-return")
        for _, r in d.iterrows():
            plt.annotate(f"{r['angle']}°", (r["changed_clean_cm"], r["restore_err_flip_cm"]), fontsize=7)
    plt.axhline(df[df["method"] == "none"]["restore_err_flip_cm"].values[0], color="k", ls="--", lw=0.8, label="no ④")
    plt.xlabel("change to clean data (cm)")
    plt.ylabel("restore error on injected flips (cm)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "exp2a_injected_flips.png"), dpi=150)
    plt.close()

    # (b) 눈으로 판정한 결과: E = 진짜 오류, M = 실제 빠른 동작, U = 애매, X = 다시 돌린 MediaPipe가 원래와 달라 판정 제외
    labels = pd.read_csv(VISUAL_LABELS_CSV)
    labels = labels[labels["video"].isin([v[0] for v in VIDEOS])]     # 지금 쓰는 영상의 판정만
    flags = labels[labels["check"] != "random_final"]
    table = flags.groupby(["check", "label"]).size().unstack(fill_value=0)
    table.to_csv(os.path.join(REPORT_DIR, "exp2b_visual_check.csv"), encoding="utf-8-sig")
    print("\n[실험 2-b] 잡힌 곳을 영상과 겹쳐 본 판정 (E 진짜 오류 / M 실제 빠른 동작 / U 애매 / X 제외)")
    print(table.to_string())

    # (c) 최종 후보 비교 (실제 데이터, 영상 평균 + 짱구 사람 5.4초 다리)
    candidates = ["no ④", "median 90° / 0.5s", "median 90° / 0.3s", "jump 75°", "jump 75° + vis 0.7 (final)"]
    rows = []
    for cand in candidates:
        touched, jit, rng_, cv = [], [], [], []
        for name, label, group in VIDEOS:
            frames, raw, fps, vis = prepared(name, "④-0")          # 입력: 실험 1 적용 후
            if cand == "no ④":
                flipped = np.zeros((len(raw), len(BONE_CHAIN)), dtype=bool)
            elif cand.startswith("median 90° / 0.5"):
                flipped = median_reference_flags(raw, frames, fps, 90, 0.5)
            elif cand.startswith("median"):
                flipped = median_reference_flags(raw, frames, fps, 90, 0.3)
            elif cand == "jump 75°":
                flipped = jump_flags(raw, fps, 75)
            else:
                flipped = find_flipped_bones(raw, vis, fps)
            c = fill_flipped_bones(raw, frames, flipped, fps)
            f30, c30 = to_common_fps(frames, c, fps)
            touched.append(flipped.mean() * 100)
            jit.append(jitter(f30, c30))
            rng_.append(motion_range(c) / motion_range(raw) * 100)
            cv.append(bone_cv(c))
            if name.startswith("이게_실제로"):
                i = int(np.searchsorted(frames, 163))
                shin = c[:, 28] - c[:, 26]
                shin = shin / np.linalg.norm(shin, axis=1, keepdims=True)
                ref = shin[i - 1] + shin[i + 1]
                ref = ref / np.linalg.norm(ref)
                spike = np.degrees(np.arccos(np.clip(np.dot(shin[i], ref), -1, 1)))   # 앞뒤 프레임과 다른 정도
                gap = lowest_hand_foot_gap(c[i])
        rows.append([cand, round(np.mean(touched), 2), round(np.mean(jit), 2), round(np.mean(rng_), 1),
                     round(np.mean(cv), 1), round(spike), round(gap, 1)])
    df = pd.DataFrame(rows, columns=["version", "bones_touched_%", "jitter_m/s2", "range_kept_%", "bone_cv_%",
                                     "shin_spike_5.4s_deg", "hand_foot_gap_5.4s_cm"])
    df.to_csv(os.path.join(REPORT_DIR, "exp2c_final_compare.csv"), index=False, encoding="utf-8-sig")
    print(f"\n[실험 2-c] 최종 후보 비교 (영상 {len(VIDEOS)}개 평균, 오른쪽 2개는 짱구 사람 5.4초)")
    print(df.to_string(index=False))


# =================================================
# 실험 8: 합치기 — 하나씩 빼 보기 + 순서 바꿔 보기
# =================================================
def upside_down_frames(seq):
    """상체(골반 → 어깨)가 위쪽(+y)에서 90° 넘게 기운 프레임 수 = 몸이 뒤집힌 프레임"""
    up = (seq[:, 11] + seq[:, 12]) / 2 - (seq[:, 23] + seq[:, 24]) / 2
    tilt = np.degrees(np.arccos(np.clip(up[:, 1] / np.linalg.norm(up, axis=1), -1, 1)))
    return int((tilt > 90).sum())


def run_pipeline(raw, frames, fps, vis, torso=True, jump=True, smooth=True, floor="mine",
                 errors_first=True, floor_last=True):
    """실험 8용: 최종 F 를 단계별로 켜고 끄거나 순서를 바꿔서 만듦
    floor: "mine" = ② 가장 낮은 관절 / "prof" = 교수님 방식 (발끝 + 자르기) / "prof_noclamp" = 교수님 방식에서 자르기 전
    errors_first: True = ④-0 → ④ → ① (최종), False = ① → ④-0 → ④
    floor_last  : True = 바닥을 맨 마지막에 (최종), False = 바닥 먼저 맞추고 ① 스무딩"""
    sigma = SMOOTH_SIGMA_SEC * fps

    def fix(x):
        if torso:
            x = fill_flipped_frames(x, frames, find_flipped_frames(x, frames, fps))
        if jump:
            x = fill_flipped_bones(x, frames, find_flipped_bones(x, vis, fps), fps)
        return x

    def put_floor(x):
        if floor == "prof":
            return create_height_corrected_target(x)
        if floor == "prof_noclamp":
            return create_height_corrected_target(x, clamp=False)
        return create_height_corrected_target(x, False, "lowest", frames, GROUND_SMOOTH_SEC * fps)

    x = raw.copy()
    if not floor_last:
        x = put_floor(fix(x))
        return smooth_motion(x, frames, sigma) if smooth else x
    if errors_first:
        x = fix(x)
        if smooth:
            x = smooth_motion(x, frames, sigma)
    else:
        if smooth:
            x = smooth_motion(x, frames, sigma)
        x = fix(x)
    return put_floor(x)


def experiment_combine():
    """실험 8: 실험 1~7 에서 하나씩 정한 것들을 합쳤을 때
    - 왜: 실험 1~7 은 앞에서 정한 것 위에 하나씩 얹어 가며 정함 → 합쳤을 때 각 단계가 정말 도움이 되는지, 순서가 맞는지는 아직 모름
    (a) 하나씩 빼 보기: 최종 F 에서 ④-0 / ④ / ① 을 빼거나, ② 를 교수님 바닥 방식으로 바꿈
    (b) 순서 바꿔 보기: 오류 고치기 ↔ 스무딩 순서, 바닥 맨 마지막 ↔ 바닥 먼저
        + 가짜 팔다리 튐(실험 2-a 와 같은 것)을 넣었을 때 복원 오차"""
    variants = [["F (final) = ④-0 → ④ → ① → ②", {}],
                ["without ④-0 (torso flip)", {"torso": False}],
                ["without ④ (limb jump)", {"jump": False}],
                ["without ① (smoothing)", {"smooth": False}],
                ["② → professor floor (clamp)", {"floor": "prof"}],
                ["order: ① smoothing first, then ④-0 ④", {"errors_first": False}],
                ["order: floor first, then ① smoothing", {"floor_last": False}]]
    rows = []
    restore = {}
    for name, label, group in VIDEOS:
        frames = load_frame_numbers(os.path.join(RAW_KEYPOINTS_DIR, name + ".npz"))
        raw = np.load(os.path.join(PROCESSED_DIR, name + "_raw.npy")).astype(float)
        vis = load_visibility(os.path.join(RAW_KEYPOINTS_DIR, name + ".npz"))
        fps, total = get_video_info(name)
        raw_range = motion_range(raw)
        for title, opt in variants:
            seq = run_pipeline(raw, frames, fps, vis, **opt)
            before = seq                                           # 잘린 프레임을 세려면 자르기 전과 비교
            if opt.get("floor") == "prof":
                before = run_pipeline(raw, frames, fps, vis, floor="prof_noclamp")
            float_cm = seq[:, :, 1].min(axis=1) * 100                # 가장 낮은 관절이 바닥 위로 뜬 높이 (0 = 바닥에 닿음)
            rows.append([title, label.replace("\n", " "), upside_down_frames(seq),
                         round(float_cm.mean(), 2), round(float_cm.max(), 1)]
                        + evaluate_version(seq, before, frames, fps, raw_range))

        # 가짜 팔다리 튐 복원 (visibility 조건 없이 — 가짜 오류에는 진짜 visibility가 없으므로)
        # 바닥 때문에 위아래로 옮겨진 것은 빼고 비교하려고 골반 기준 위치로 비교
        clean = smooth_motion(raw, frames, SMOOTH_SIGMA_SEC * fps)
        clean = clean - ((clean[:, 23] + clean[:, 24]) / 2)[:, None]
        no_vis = np.zeros((len(raw), 33))
        for seed in [1, 2, 3]:
            bad, region = inject_flips(raw, fps, seed, (100, 180), (1, 2, 3, 5, 8))
            for order in ["fix → smooth (final)", "smooth → fix"]:
                x = run_pipeline(bad, frames, fps, no_vis, torso=False, errors_first=order.startswith("fix"))
                x = x - ((x[:, 23] + x[:, 24]) / 2)[:, None]
                e = np.linalg.norm(x - clean, axis=2)[region]
                restore.setdefault(order, []).append(e.mean() * 100)

    columns = ["variant", "video", "upside_down_frames", "float_mean_cm", "float_max_cm", "jitter_m/s2", "bone_cv_%",
               "below_ground_%", "clip_changed_frames_%", "range_kept_%"]
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(os.path.join(REPORT_DIR, "exp8_combine_all.csv"), index=False, encoding="utf-8-sig")
    mean = df.groupby("variant", sort=False)[columns[3:]].mean().round(2)
    mean["float_max_cm"] = df.groupby("variant", sort=False)["float_max_cm"].max()
    # 뒤집힌 프레임은 치카만: 다른 영상의 상체 90° 이상은 실제로 허리를 숙인 동작 (짱구 3D, 짱구 사람 5.4초)
    chika = df[df["video"] == "Chika anime"].set_index("variant")["upside_down_frames"]
    mean.insert(0, "chika_upside_down_frames", chika)
    mean.to_csv(os.path.join(REPORT_DIR, "exp8_combine.csv"), encoding="utf-8-sig")
    print(f"\n[실험 8-a, 8-b] 하나씩 빼 보기 / 순서 바꿔 보기 (영상 {len(VIDEOS)}개 평균, 뜬 높이 max 와 치카 뒤집힌 프레임은 그대로)")
    print(mean.to_string())

    order_df = pd.DataFrame([[k, round(np.mean(v), 2)] for k, v in restore.items()],
                            columns=["order", "restore_err_cm"])
    order_df.to_csv(os.path.join(REPORT_DIR, "exp8_order_restore.csv"), index=False, encoding="utf-8-sig")
    print("\n[실험 8-b] 가짜 팔다리 튐 복원 오차 (cm, 작을수록 좋음): 오류 고치기 ↔ 스무딩 순서")
    print(order_df.to_string(index=False))


# =================================================
# 실험 9: 후처리 뒤에도 남은 인식 오류 — 애니가 정말 부적절한가
# =================================================
def experiment_recognition_rate():
    """실험 9
    - 왜: 과제 주제가 애니 / 3D / 실사 인식 비교. raw 숫자만 보면 애니가 가장 나쁜데, 후처리 뒤에도 정말 못 쓸 수준인지 판단
    영상마다 무작위 15프레임: 영상 vs 최종(F) 뼈대(정면)를 나란히 놓고 팔다리가 확실히 틀렸는지 판정
    (OK / W 틀림 / U 애매). + MediaPipe 스스로의 신뢰도: visibility < 0.5 인 몸 관절 비율"""
    labels = pd.read_csv(VISUAL_LABELS_CSV)
    rand = labels[labels["check"] == "random_final"]
    rows = []
    for name, label, group in VIDEOS:
        r = rand[rand["video"] == name]
        judged = r[r["label"] != "U"]
        wrong = (judged["label"] == "W").sum()
        vis = load_visibility(os.path.join(RAW_KEYPOINTS_DIR, name + ".npz"))[:, 11:33]
        rows.append([label.replace("\n", " "), group, f"{wrong}/{len(judged)}",
                     round(wrong / len(judged) * 100), round((vis < 0.5).mean() * 100, 1)])
    df = pd.DataFrame(rows, columns=["video", "group", "wrong_frames", "wrong_%", "low_visibility_%"])
    df.to_csv(os.path.join(REPORT_DIR, "exp9_recognition_after.csv"), index=False, encoding="utf-8-sig")
    print("\n[실험 9] 후처리 뒤 인식 오류율 (무작위 15프레임 눈으로 판정) + visibility < 0.5 인 관절 비율")
    print(df.to_string(index=False))


def experiment_torso_flip():
    """실험 1: ④-0 몸 전체 뒤집힘 (치카 11.0~11.2초, 영상은 두 팔을 머리 위로 든 채 서 있음)
    - 왜: 영상 속 사람은 서 있는데 MediaPipe 결과는 거꾸로 뒤집힘. visibility가 0.99라 '자신 없는 관절만 고치기'로는 못 잡음
    (a) 기준 각도: 정상 프레임 사이 상체 회전 크기 + 각도별로 잡히는 구간 수
    (b) 메우는 방법: 안 고침 / 앞 프레임 유지 / 앞뒤 선형 보간 → 치카 구간의 상체 기울기, 머리가 골반보다 위인 비율"""
    keep = pp.TORSO_FLIP_ANGLE
    rows = []
    for name, label, group in VIDEOS:
        frames = load_frame_numbers(os.path.join(RAW_KEYPOINTS_DIR, name + ".npz"))
        raw = np.load(os.path.join(PROCESSED_DIR, name + "_raw.npy")).astype(float)
        fps, total = get_video_info(name)
        pp.TORSO_FLIP_ANGLE = keep
        flipped = find_flipped_frames(raw, frames, fps)
        up = (raw[:, 11] + raw[:, 12]) / 2 - (raw[:, 23] + raw[:, 24]) / 2
        up = up / np.linalg.norm(up, axis=1, keepdims=True)
        turn = np.degrees(np.arccos(np.clip(np.sum(up[1:] * up[:-1], axis=1), -1, 1)))   # 프레임 사이 상체 회전
        normal = turn[~(flipped[1:] | flipped[:-1])]
        row = [label.replace("\n", " "), round(normal.max()), round(np.percentile(normal, 99))]
        for angle in [30, 60, 90, 120, 150]:
            pp.TORSO_FLIP_ANGLE = angle
            f2 = find_flipped_frames(raw, frames, fps)
            row.append(int(np.sum(np.diff(np.r_[0, f2.astype(int)]) == 1)))       # 잡힌 구간 수
        rows.append(row)
    pp.TORSO_FLIP_ANGLE = keep
    df = pd.DataFrame(rows, columns=["video", "normal_turn_max_deg", "normal_turn_p99_deg",
                                     "segments@30", "segments@60", "segments@90", "segments@120", "segments@150"])
    df.to_csv(os.path.join(REPORT_DIR, "exp1_torso_flip_angle.csv"), index=False, encoding="utf-8-sig")
    print("\n[실험 1-a] 정상 프레임 사이 상체 회전 (도) + 기준 각도별로 잡힌 구간 수")
    print(df.to_string(index=False))

    name = "Chika_dance__cut"
    frames = load_frame_numbers(os.path.join(RAW_KEYPOINTS_DIR, name + ".npz"))
    raw = np.load(os.path.join(PROCESSED_DIR, name + "_raw.npy")).astype(float)
    fps, total = get_video_info(name)
    flipped = find_flipped_frames(raw, frames, fps)
    rows = []
    for method in ["none", "hold previous", "linear interpolation (final)"]:
        if method == "none":
            x = raw.copy()
        elif method == "hold previous":
            x = raw.copy()
            good = np.where(~flipped)[0]
            for i in np.where(flipped)[0]:
                x[i] = raw[good[good < i][-1]]
        else:
            x = fill_flipped_frames(raw, frames, flipped)
        idx = np.where(flipped)[0]
        up = (x[idx, 11] + x[idx, 12]) / 2 - (x[idx, 23] + x[idx, 24]) / 2
        tilt = np.degrees(np.arccos(np.clip(up[:, 1] / np.linalg.norm(up, axis=1), -1, 1)))
        head_up = np.mean(x[idx, 0, 1] > (x[idx, 23, 1] + x[idx, 24, 1]) / 2) * 100
        rows.append([method, round(tilt.mean()), round(tilt.max()), round(head_up)])
    df = pd.DataFrame(rows, columns=["method", "torso_tilt_mean_deg", "torso_tilt_max_deg", "head_above_hip_%"])
    df.to_csv(os.path.join(REPORT_DIR, "exp1_torso_flip_fill.csv"), index=False, encoding="utf-8-sig")
    print(f"\n[실험 1-b] 치카 뒤집힘 프레임 {frames[flipped].tolist()} 메우는 방법 (영상: 똑바로 서 있음 = 기울기 작을수록, 머리가 위일수록 맞음)")
    print(df.to_string(index=False))


def main():
    if len(sys.argv) > 1:
        for fn in EXPERIMENTS[sys.argv[1]]:
            fn()
        return
    rows = []
    for name, label, group in VIDEOS:
        frames = load_frame_numbers(os.path.join(RAW_KEYPOINTS_DIR, name + ".npz"))
        raw = np.load(os.path.join(PROCESSED_DIR, name + "_raw.npy")).astype(float)
        vis = load_visibility(os.path.join(RAW_KEYPOINTS_DIR, name + ".npz"))[:, 11:33]
        fps, total = get_video_info(name)

        # ---- (0) 원래 데이터 상태 (raw, 아무 처리 안 함) ----
        f30, s30 = to_common_fps(frames, raw, fps)
        detect = len(frames) / total * 100
        rows.append([label.replace("\n", " "), group, round(fps), total, len(frames),
                     round(detect, 1), round(jitter(f30, s30), 2), left_right_flips(f30, s30),
                     round(bone_cv(raw), 2), round((vis < 0.5).mean() * 100, 1)])

    columns = ["video", "group", "fps", "total_frames", "detected_frames",
               "detect_%", "jitter_m/s2", "lr_flips", "bone_cv_%", "low_visibility_%"]
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(os.path.join(REPORT_DIR, "compare.csv"), index=False, encoding="utf-8-sig")
    print("[0] 원래 데이터 상태 (raw)")
    print(df.to_string(index=False))

    # ---- 그래프: 인식 비교 4개 ----
    labels = [v[1] for v in VIDEOS]
    colors = [GROUP_COLOR[v[2]] for v in VIDEOS]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    items = [["detect_%", "Detection rate (%)"],
             ["jitter_m/s2", "Jitter (m/s^2, 30fps)"],
             ["lr_flips", "Left-right flips (count)"],
             ["bone_cv_%", "Bone length variation (CV %)"]]
    for k in range(4):
        col, title = items[k]
        axes[k].bar(range(len(labels)), df[col], color=colors)
        axes[k].set_xticks(range(len(labels)))
        axes[k].set_xticklabels(labels, fontsize=8)
        axes[k].set_title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "compare.png"), dpi=150)
    plt.close()

    # ---- 실험: 생각한 순서대로 ----
    for key in ["exp1", "exp2", "exp3", "exp4", "exp5", "exp6", "exp7", "exp8"]:
        for fn in EXPERIMENTS[key]:
            fn()
    final_compare()                  # 최종 비교 A vs F
    experiment_recognition_rate()    # 실험 9
    print(f"\nSaved → {REPORT_DIR}")


EXPERIMENTS = {"exp1": [experiment_torso_flip],
               "exp2": [experiment_flip_fill],
               "exp3": [experiment_lr_ratio],
               "exp4": [experiment_smooth_methods],
               "exp5": [experiment_clip_mm],
               "exp6": [experiment_ground_sec],
               "exp7": [experiment_bone_fix],
               "exp8": [experiment_combine],
               "exp9": [experiment_recognition_rate]}


if __name__ == "__main__":
    main()
