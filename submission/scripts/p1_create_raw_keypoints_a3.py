# scripts/download_and_extract.py
# [추가] 과제3용 복사본 (원본: p1_create_raw_keypoints.py)
#        원본 구조와 함수는 그대로 두고, 바꾼 곳에만 [추가] / [수정] 표시

import os
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def download_youtube(url):
    yt = YouTube(url)
    name = yt.title.replace(" ", "_").replace("/", "_")
    # [추가] 윈도우 파일 이름에 쓸 수 없는 문자 제거
    for ch in ["\\", ":", "*", "?", '"', "<", ">", "|"]:
        name = name.replace(ch, "")
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints → {out_path}")

# [추가] 영상에서 필요한 구간(start_sec ~ end_sec)만 잘라 새 mp4로 저장
def cut_video(video_path, start_sec, end_sec):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start = int(start_sec * fps)
    end = None
    if end_sec is not None:
        end = int(end_sec * fps)

    out_path = video_path.replace(".mp4", "") + "__cut.mp4"
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    idx = 0
    n = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx >= start and (end is None or idx < end):
            out.write(frame)
            n += 1
        idx += 1

    cap.release()
    out.release()
    print(f"✂ cut {start_sec}s ~ {end_sec}s → {n} frames")
    return out_path

def main():
    # url_list=["https://youtube.com/shorts/fNvA0dU5fZM?si=FFBbj_IprAQ4S_fs",
    # "https://youtube.com/shorts/rCECyHdKGnA?si=CQ_qbTmh2p0k3oJ3",
    # "https://youtube.com/shorts/GX6Tl9KtQgE?si=hNApdx7ZNOY_U0su",
    # 'https://youtube.com/shorts/Xuzazm0VAik?si=2ugZmNk6XtKHCkxe',
    # "https://youtube.com/shorts/Z5IKezdRTKU?si=n7hRZHvkP2Z809hy",
    # "https://youtube.com/shorts/-XgnHvuScP8?si=yxnOz7JfpsjHnv7q"]
    # url_list = ["https://youtube.com/shorts/vl8sBA0oIYU?si=4qZn3gt-5u2hs2YY",
    #             "https://youtube.com/shorts/xXNFSn_GU7Y?si=xh9T-XFXJxbsSA5I",
    #             "https://youtube.com/shorts/cakv_6_PTBA?si=gqxtP8QKsfpJGsoY",
    #             "https://youtube.com/shorts/N62KmR7zN0A?si=vstkCnOmTsC60D1x",
    #             "https://youtube.com/shorts/3tvVRaFbKKE?si=afZR4ymGQJWGhvRQ"
    #             ]
    #url_list=["https://youtube.com/shorts/ogufY7Ak7dU?si=QnjmZOwAR0nAhRn-"]
    # url_list=["https://youtube.com/shorts/-5LhNSMBrEs?si=2QPPzJ2rRr5jDduz",
    #           "https://youtube.com/shorts/bT2iY8IjEU0?si=oeAC9nITvjEihN4N",
    #           "https://youtube.com/shorts/pILmKQe5V94?si=NxizuiMq1_wAk0oW"]
    # url_list=["https://youtube.com/shorts/636IhyuvN-4?si=mbA9cwv1UcDXlG-_",
    #           "https://youtube.com/shorts/4Ntle88WdKU?si=CaS2ZVKJzPsHAEHr",
    #           "https://youtube.com/shorts/p8eMhRdeX4g?si=Rn84gSdaR0aLualY",]
    url_list=["https://youtube.com/shorts/ATYX9LAbpdY?si=ZYhnxaaltSJROsCA"]

    # [추가] 과제3 영상: [주소, 시작 초, 끝 초]  (끝 초가 None이면 끝까지)
    video_list = [
        # 1) 애니메이션 vs 3D 모델 vs 실제 사람 - 짱구 부리부리 마신 소환 춤 (같은 춤)
        # ["https://youtu.be/pc35ohhKITs", 9.0, None],               # [수정] 애니 — 제외: 화면 위쪽이 잘려 전신이 안 나옴 (원본의 한계)
        ["https://youtube.com/shorts/P-B6ZafVbEk", 0.0, None],       # 따라 한 실제 사람
        ["https://www.youtube.com/watch?v=YgQnIDn7HoU", 0.0, 14.4],  # 3D 모델이 재현한 같은 춤 (정면 시점 구간만)
        # 2) 애니메이션 - 치카 댄스 (카구야 님은 고백받고 싶어 ED)
        #    4K 원본(eqjFmsZGBSc)은 AV1 코덱이라 OpenCV가 못 읽음 → H.264로 올라온 같은 영상
        ["https://www.youtube.com/watch?v=DMH1LLxXNQ8", 15.9, 35.9],  # 교실에서 전신으로 춤추는 한 컷 (20초)
        # 3) 3D 게임 캐릭터 vs 실제 사람 - 오버워치 2 Juno "Crazy Choreography" (르세라핌 CRAZY 안무)
        ["https://www.youtube.com/shorts/pa4M_D9HGeA", 0.0, None],   # 게임 이모트 (10.7초 전체)
        ["https://www.youtube.com/watch?v=t8OLO_L7yr8", 26.6, 37.4], # CRAZY 커버 - 이모트와 같은 동작 구간
    ]

    # [수정] url_list 대신 video_list를 돌면서, 필요한 구간만 잘라서 추출
    # for url in url_list:
    #     video_path, name = download_youtube(url)
    #     extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)
    for url, start_sec, end_sec in video_list:
        video_path, name = download_youtube(url)
        if start_sec > 0 or end_sec is not None:
            video_path = cut_video(video_path, start_sec, end_sec)
            name = name + "__cut"
        extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)
        # Optional : Diverse Types of Data

if __name__ == "__main__":
    main()
