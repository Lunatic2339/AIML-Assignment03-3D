> 실험용 작업 폴더 (제출 안 함). 제출물은 `../submission/` (최종 코드만).
> 여기서는 `python scripts/p1_2_post_processing_a3.py` (B~F 전부 저장) → `python scripts/p1_4_compare_a3.py` (실험 1~9) → `python scripts/p1_5_view_a3.py` (뷰어)

# 과제3: 3D Motion Data Post-Processing — 제출물

같은 춤을 **애니 / 3D 캐릭터 / 실제 사람**이 출 때, MediaPipe 3D 모션 데이터의 문제와 후처리 효과를 비교.
발표 자료: 상위 폴더의 `Assignment_3D_motiondata_SunwooPark.pptx`

- 영상 6개 중 **짱구 애니는 제외** (화면 위쪽이 잘려 전신이 안 나옴 = 원본의 한계) → 5개 비교
- 최종 후처리 **F = ④-0 몸 전체 뒤집힘 → ④ 팔다리 튐 → ① 가우시안 스무딩(σ 0.04초) → ② 가장 낮은 관절 = 바닥**, ③ 뼈 길이 고정은 뺌
- 실험은 생각한 순서대로 1~9, 각 실험의 입력은 "앞 실험에서 정한 단계까지 적용한 데이터"

| 실험 | 내용 | 결정 |
|---|---|---|
| 1 | ④-0 몸 전체 뒤집힘 (치카 11초) | 상체가 한 프레임에 90° 넘게 돌았다 0.3초 안에 돌아오면 선형 보간 |
| 2 | ④ 팔다리 튐 (2-a 가짜 오류 / 2-b 눈 판정 / 2-c 후보 비교) | 75° 튀었다 돌아옴 + visibility < 0.7 |
| 3 | 좌우 뒤바뀜 | 0건 → 처리 안 함 |
| 4 | ① 스무딩 방식 (강도 = 교수님 Unity 로더 ±2프레임 이동평균과 같은 떨림) | 가우시안 σ 0.04초 |
| 5 | 교수님 바닥(clamp)이 자르는 양 | 오류 고친 뒤엔 최대 1~4cm → 차이 작음 (취향 차이) |
| 6 | ② 바닥 높이 스무딩 | σ 0 (스무딩하면 바닥 아래로) |
| 7 | ③ 뼈 길이 고정 | 손발 밀림·떨림 증가 → 뺌 |
| 8 | 합치기: 하나씩 빼 보기 + 순서 바꿔 보기 | 모든 단계 필요, 오류 → 스무딩 → 바닥 순서 |
| 9 | 후처리 뒤 인식 오류율 (영상당 15프레임 눈 판정) | 애니 7% / 3D 0~7% / 실사 0% |

## 폴더
| 위치 | 내용 |
|---|---|
| `scripts/p1_create_raw_keypoints_a3.py` | 1단계 추출 — 교수님 `p1_create_raw_keypoints.py` 복사본 (바꾼 곳 `[추가]`/`[수정]`) |
| `scripts/p1_2_post_processing_a3.py` | 3단계 후처리 — 교수님 `p1_2_post_processing.py` 복사본 + 내 후처리 (④-0, ④, ①, ②) → 최종 F (비교용 B~E도 저장) |
| `scripts/p1_4_compare_a3.py` | 4단계 비교·실험 1~9 (새 파일) |
| `scripts/p1_5_view_a3.py` | Viser로 영상 여러 개를 한 화면에 보기 (보이는 영상·버전 선택, 원본 영상 같이) |
| `utils/viser_test.py` | 교수님 제공 Viser 시각화 |
| `data/raw_keypoints/` | 추출한 키포인트 6개 (영상 원본은 용량 때문에 제외) |
| `data/video_info_a3.csv` | 영상별 fps·전체 프레임 수 (영상 없이 재현하려고 기록) |
| `data/visual_labels_a3.csv` | 영상과 뼈대를 겹쳐 눈으로 판정한 결과 (실험 2-b, 9) |
| `results/` | 실험 결과 표(csv)·그래프, 치카 뒤집힘 수정 전/후 그림 (`exp<번호>_...`, `final_compare.csv` = A vs F) |

## 실행 (이 폴더에서, Python 3.10)
```
pip install -r requirements.txt
python scripts/p1_2_post_processing_a3.py      # 후처리 → data/processed_a3/  (마지막에 Viser 재생, Ctrl+C로 종료)
python scripts/p1_4_compare_a3.py              # 비교·실험 → data/processed_a3/report/  (약 2분, 실험 하나만: 뒤에 exp1 ~ exp9)
python scripts/p1_5_view_a3.py                 # 영상 한 화면에 보기 → http://localhost:8080 (원본 영상은 data/raw_videos/ 에 있을 때만)
```
`p1_create_raw_keypoints_a3.py` 는 유튜브에서 영상을 다시 받아 추출할 때만 실행 (키포인트는 이미 포함).

## 영상
| 구분 | 영상 | 구간 |
|---|---|---|
| 애니 (제외) | https://youtu.be/pc35ohhKITs (짱구 부리부리 마신 소환 춤) | 9초~끝 |
| 3D 모델 | https://www.youtube.com/watch?v=YgQnIDn7HoU (같은 춤 재현) | 0~14.4초 (정면) |
| 실제 사람 | https://youtube.com/shorts/P-B6ZafVbEk (같은 춤 따라 하기) | 전체 |
| 애니 | https://www.youtube.com/watch?v=DMH1LLxXNQ8 (치카 댄스) | 15.9~35.9초 |
| 3D 게임 | https://www.youtube.com/shorts/pa4M_D9HGeA (오버워치 2 Juno 이모트) | 전체 |
| 실제 사람 | https://www.youtube.com/watch?v=t8OLO_L7yr8 (르세라핌 CRAZY 커버) | 26.6~37.4초 |
