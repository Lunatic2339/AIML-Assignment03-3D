# scripts/p1_5_view_a3.py
# [추가] 과제3: 저장된 모션 6개를 Viser 한 화면에 나란히 보기 (후처리는 다시 안 돌림)
#        먼저 p1_2_post_processing_a3.py 를 한 번 돌려서 data/processed_a3/ 가 있어야 함
#
# 실행: final_project 폴더에서
#       python scripts/p1_5_view_a3.py          → 6개 영상의 raw
#       python scripts/p1_5_view_a3.py F        → 6개 영상의 F (처음 보여줄 버전)
#       python scripts/p1_5_view_a3.py raw SC_anime 0.25          → 짱구 애니만, 0.25배 속도로
#       python scripts/p1_5_view_a3.py raw SC_anime,SC_real      → 고른 영상만 (쉼표로 여러 개)
#       → 브라우저에서 http://localhost:8080 , 끌 때는 Ctrl+C
#
# 오른쪽 패널
#   - 버전: raw (MediaPipe 그대로) / target (A, 교수님 p1_2) / noclamp / B / C / D / E / F (최종) — 바로 바뀜
#   - 보이는 영상: 체크한 영상만 나란히 (반복 길이 = 체크한 영상 중 가장 긴 것)
#   - 재생 속도 (0.05 ~ 1배), 재생 / 멈춤, 시간 슬라이더, ◀ ▶ 한 프레임씩 (멈춘 상태에서)
#   - 원본 영상: 고른 영상 하나의 같은 순간 화면
#
# raw 는 매 프레임 골반이 원점(0,0,0)이라 바닥이 없음 → 그대로 그리면 다리가 격자 아래로 내려감 (이게 실제 raw)
#   패널의 "raw 0.95m 올려 보기" 를 켜면 모양만 보기 쉽게 위로 올려서 그림 (기본은 꺼짐)

import os
import sys
import time
import cv2
import numpy as np
import pandas as pd
import viser
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
OUT_DIR = os.path.join(ROOT, "data", "processed_a3")
VIDEO_INFO_CSV = os.path.join(ROOT, "data", "video_info_a3.csv")

# p1_2_post_processing_a3.py 와 같은 목록: [파일 이름 앞부분, 짧은 이름]
A3_VIDEOS = [
    ["짱구는_못말려_부리부리_마신_소환_춤__cut", "1_SC_anime"],
    ["부리부리왕국_댄스_재현",                     "2_SC_3D"],
    ["이게_실제로_가능한_춤이였다고",              "3_SC_real"],
    ["Chika_dance__cut",                         "4_Chika_anime"],
    ["NEW_Crazy_Choreography_Emote",             "5_Juno_3D"],
    ["LE_SSERAFIM",                              "6_CRAZY_real"],
]
VERSIONS = ["raw", "target", "noclamp", "B", "C", "D", "E", "F"]
SPACING = 1.6       # 캐릭터 사이 간격 (m)

# 뼈 연결은 교수님 utils/viser_test.py 것을 그대로 씀
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import POSE_CONNECTIONS
CONNECTIONS = list(POSE_CONNECTIONS)
LEFT = [1, 2, 3, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]
RIGHT = [4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32]


def bone_colors():
    """왼쪽 = 빨강, 오른쪽 = 파랑, 가운데 = 회색"""
    colors = np.zeros((len(CONNECTIONS), 2, 3))
    for i in range(len(CONNECTIONS)):
        a, b = CONNECTIONS[i]
        if a in LEFT and b in LEFT:
            colors[i] = [0.85, 0.15, 0.15]
        elif a in RIGHT and b in RIGHT:
            colors[i] = [0.15, 0.35, 0.9]
        else:
            colors[i] = [0.4, 0.4, 0.4]
    return colors


def main():
    first = "raw"
    chosen = [short for key, short in A3_VIDEOS]          # 처음에 보이는 영상 (기본: 전부)
    speed0 = 1.0
    if len(sys.argv) > 1:
        first = sys.argv[1]
    if len(sys.argv) > 2:
        chosen = []
        for name in sys.argv[2].split(","):
            for key, short in A3_VIDEOS:
                if name in short:
                    chosen.append(short)
    if len(sys.argv) > 3:
        speed0 = float(sys.argv[3])

    # 1) 영상 6개: 모든 버전 모션 + 프레임 번호 + fps
    info = pd.read_csv(VIDEO_INFO_CSV)
    videos = []
    for key, short in A3_VIDEOS:
        path = glob(os.path.join(RAW_KEYPOINTS_DIR, key + "*.npz"))[0]
        base = os.path.basename(path).replace(".npz", "")
        data = np.load(path, allow_pickle=True)["data"]
        frames = np.unique(data[:, 0].astype(int))
        fps = float(info[info["video"] == base]["fps"].values[0])
        seqs = {}
        for v in VERSIONS:
            seqs[v] = np.load(os.path.join(OUT_DIR, f"{base}_{v}.npy")).astype(float)
        videos.append({"base": base, "short": short, "frames": frames, "fps": fps,
                       "times": frames / fps, "seqs": seqs})
        print(f"{short}: 프레임 {len(frames)}개, fps {fps:.0f}")
    longest = max(v["times"][-1] for v in videos)

    # 2) Viser 화면: 바닥 격자, 이름표
    server = viser.ViserServer()
    server.scene.set_up_direction("+y")
    width = SPACING * (len(videos) - 1)
    server.scene.add_grid("/ground", width=width + 2.0, height=3.0, plane="xz",
                          position=(width / 2, 0, 0), cell_size=0.2, section_size=1.0)
    server.initial_camera.position = (width / 2, 1.2, 6.0)              # 정면에서 6개가 다 보이게
    server.initial_camera.look_at = (width / 2, 0.9, 0.0)
    names = []
    for k in range(len(videos)):
        names.append(server.scene.add_label(f"/name{k}", videos[k]["short"], position=(k * SPACING, 2.1, 0)))
    colors = bone_colors()

    # 3) 오른쪽 패널
    version = server.gui.add_dropdown("버전", options=VERSIONS, initial_value=first)
    checks = []
    with server.gui.add_folder("보이는 영상"):
        for v in videos:
            checks.append(server.gui.add_checkbox(v["short"], initial_value=v["short"] in chosen))
    speed = server.gui.add_slider("재생 속도 (배)", min=0.05, max=1.0, step=0.05, initial_value=speed0)
    playing = server.gui.add_checkbox("재생", initial_value=True)
    back = server.gui.add_button("◀ 한 프레임")
    forward = server.gui.add_button("한 프레임 ▶")
    lift_raw = server.gui.add_checkbox("raw 0.95m 올려 보기", initial_value=False)
    slider = server.gui.add_slider("시간 (초)", min=0.0, max=float(longest), step=1 / 30, initial_value=0.0)
    label = server.gui.add_markdown("")
    pick = server.gui.add_dropdown("원본 영상", options=[v["short"] for v in videos], initial_value=videos[0]["short"])
    image = server.gui.add_image(np.zeros((180, 320, 3), dtype=np.uint8), label="원본 영상")
    cap = None
    cap_name = None
    last_read = -10
    handles = {}

    def one_frame_sec():
        """한 프레임 길이 (초): 체크한 영상이 하나면 그 영상 fps, 여러 개면 1/30초"""
        on = [videos[k] for k in range(len(videos)) if checks[k].value]
        if len(on) == 1:
            return 1 / on[0]["fps"]
        return 1 / 30

    @back.on_click
    def _(event):
        playing.value = False
        slider.value = max(0.0, float(slider.value) - one_frame_sec())

    @forward.on_click
    def _(event):
        playing.value = False
        slider.value = min(float(longest), float(slider.value) + one_frame_sec())

    # 4) 재생 반복
    #    - 시간은 실제로 흐른 시간만큼 진행 (그리는 데 걸린 시간 때문에 느려지지 않게)
    #    - 짧은 영상은 끝나면 마지막 자세로 멈춰 있다가, 가장 긴 영상이 끝나면 6개가 같이 처음부터
    t = 0.0
    prev = time.time()
    try:
        while True:
            now = time.time()
            end = 0.0                                                    # 반복 길이 = 체크한 영상 중 가장 긴 것
            for k in range(len(videos)):
                if checks[k].value:
                    end = max(end, videos[k]["times"][-1])
            if end == 0.0:
                end = longest
            if playing.value:
                t = t + (now - prev) * speed.value
                if t > end:
                    t = 0.0
                slider.value = t
            else:
                t = float(slider.value)
            prev = now

            text = f"**{version.value}** · {t:.2f}초  \n"
            slot = 0                                                     # 체크한 영상만 왼쪽부터 붙여서 배치
            for k in range(len(videos)):
                v = videos[k]
                visible = checks[k].value
                names[k].visible = visible
                if not visible:
                    if k in handles:
                        handles[k].visible = False
                    continue
                names[k].position = (slot * SPACING, 2.1, 0)
                tk = min(t, v["times"][-1])                              # 이 영상이 끝났으면 마지막 자세로 멈춤
                i = int(np.searchsorted(v["times"], tk, side="right")) - 1
                i = max(i, 0)
                pose = v["seqs"][version.value][i].copy()
                pose[:, 0] += slot * SPACING
                slot += 1
                if version.value == "raw" and lift_raw.value:
                    pose[:, 1] += 0.95                                   # 켰을 때만: raw는 골반이 원점 → 보기 쉽게 올림
                segments = np.zeros((len(CONNECTIONS), 2, 3))
                for c in range(len(CONNECTIONS)):
                    a, b = CONNECTIONS[c]
                    segments[c, 0] = pose[a]
                    segments[c, 1] = pose[b]
                handles[k] = server.scene.add_line_segments(f"/pose{k}", points=segments, colors=colors, line_width=4.0)
                done = "  (끝)" if t > v["times"][-1] else ""
                text += f"{v['short']}: 프레임 {v['frames'][i]}{done}  \n"

                # 원본 영상 패널 (고른 영상 하나)
                if v["short"] == pick.value:
                    if cap_name != v["short"]:
                        video_path = os.path.join(RAW_VIDEO_DIR, v["base"] + ".mp4")
                        cap = cv2.VideoCapture(video_path) if os.path.exists(video_path) else None
                        cap_name = v["short"]
                        last_read = -10
                    f = int(v["frames"][i])
                    if cap is not None and f != last_read:
                        if f != last_read + 1:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                        ok, img = cap.read()
                        last_read = f
                        if ok:
                            h = 360
                            w = int(img.shape[1] * h / img.shape[0])
                            image.image = cv2.cvtColor(cv2.resize(img, (w, h)), cv2.COLOR_BGR2RGB)
            label.content = text + f"속도 {speed.value:.2f}배"
            time.sleep(1 / 30)
    except KeyboardInterrupt:
        print("🛑 Stopped.")


if __name__ == "__main__":
    main()
