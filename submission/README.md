# 과제3: 3D Motion Data Post-Processing — 박선우 (20220584, AIML 2분반)

같은 춤을 **애니 / 3D 캐릭터 / 실제 사람**이 출 때 MediaPipe 3D 모션 데이터의 문제를 찾고, 후처리로 얼마나 고칠 수 있는지 비교.
발표 자료: `Assignment_3D_motiondata_SunwooPark.pptx`

## 폴더
| 위치 | 내용 |
|---|---|
| `scripts/p1_create_raw_keypoints_a3.py` | 1단계 추출 — 교수님 `p1_create_raw_keypoints.py` 복사본 (바꾼 곳 `[추가]`/`[수정]`) |
| `scripts/p1_2_post_processing_a3.py` | 3단계 후처리 — 교수님 `p1_2_post_processing.py` 복사본 (교수님 방법 A) + 내 최종 후처리 F |
| `utils/viser_test.py` | 교수님 제공 Viser 시각화 (수정 안 함) |
| `data/raw_keypoints/` | 추출한 키포인트 5개 (원본 영상은 용량 때문에 제외) |
| `data/video_info_a3.csv` | 영상별 fps·전체 프레임 수 (원본 영상 없이 실행할 때 사용) |

## 내 최종 후처리 F (순서대로)
1. **④-0 몸 전체 뒤집힘**: 상체(골반 → 어깨)가 한 프레임에 90° 넘게 돌았다가 0.3초 안에 돌아오면 그 사이 프레임을 앞뒤 정상 프레임으로 선형 보간 (치카 11.0~11.2초)
2. **④ 팔다리 튐**: 뼈 방향이 75° 넘게 튀었다가 0.3초 안에 돌아오고, 그 구간에 visibility < 0.7 인 프레임이 있으면 앞뒤 방향·길이로 채움
3. **① 스무딩**: 가우시안 σ 0.04초 (교수님 Unity 로더의 ±2프레임 이동평균과 같은 떨림)
4. **② 바닥**: 33개 관절 중 가장 낮은 점을 바닥(y = 0)에 맞춰 몸 전체를 옮김 (자르기 없음)

각 단계·값·순서는 실험으로 정함 (근거와 숫자는 PPT). 뼈 길이 고정은 실험 결과 악화시켜서 뺌.

## 실행 (이 폴더에서, Python 3.10)
```
pip install -r requirements.txt
python scripts/p1_2_post_processing_a3.py           # → data/processed_a3/ , 끝나면 짱구 3D를 A(왼쪽) vs F(오른쪽)로 재생
python scripts/p1_2_post_processing_a3.py Chika      # 재생할 영상 고르기: SC_3D, SC_real, Chika_anime, Juno_3D, CRAZY_real
```
결과: `<영상>_raw.npy`, `<영상>_target.npy/.csv` (교수님 방법 A), `<영상>_F.npy/.csv` (내 최종 F).
브라우저에서 http://localhost:8080 , 끌 때는 Ctrl+C.
`p1_create_raw_keypoints_a3.py` 는 유튜브에서 영상을 다시 받아 추출할 때만 실행 (키포인트는 이미 포함).

## 영상
| 구분 | 영상 | 구간 |
|---|---|---|
| 3D 모델 | https://www.youtube.com/watch?v=YgQnIDn7HoU (짱구 부리부리 춤 재현) | 0~14.4초 (정면) |
| 실제 사람 | https://youtube.com/shorts/P-B6ZafVbEk (같은 춤 따라 하기) | 전체 |
| 애니 | https://www.youtube.com/watch?v=DMH1LLxXNQ8 (치카 댄스) | 15.9~35.9초 |
| 3D 게임 | https://www.youtube.com/shorts/pa4M_D9HGeA (오버워치 2 Juno 이모트) | 전체 |
| 실제 사람 | https://www.youtube.com/watch?v=t8OLO_L7yr8 (르세라핌 CRAZY 커버) | 26.6~37.4초 |

짱구 애니 원본(https://youtu.be/pc35ohhKITs)은 화면 위쪽이 잘려 전신이 안 나와서 제외 (원본의 한계).
