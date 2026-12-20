# 인터랙티브 전시용 동작 인식

MediaPipe Pose 키포인트 시퀀스를 입력받아 `daily`, `greet`, `pet`, `reach` 네 동작을 분류합니다. 이 저장소에는 코드, 학습용 키포인트, 평가용 키포인트, 체크포인트가 들어갑니다. 원본 영상과 데모 영상은 포함하지 않습니다.

## 동작 라벨

| 라벨 | 정의 |
|---|---|
| `greet` | 오른팔을 들고 좌우로 흔드는 인사 |
| `reach` | 오른팔을 앞으로 내밀고 멈춤 |
| `pet` | 팔을 내민 상태에서 팔꿈치와 손목을 함께 좌우로 반복 이동 |
| `daily` | 머리 정리, 옷의 먼지 털기 등 전시와 무관한 일상 행동 |

## 실행 환경 및 설치

- 운영체제: Windows 10/11, PowerShell
- Python: **3.9** (실험 환경 Python 3.9.25)
- 의존성 목록: 저장소 루트의 `requirements.txt` (README.md와 같은 폴더)

프로젝트 루트에서 실행합니다.

```powershell
Set-Location 'C:\ai_ml\final_project (1)\final_project'
conda create -n ai_ml python=3.9 -y
conda activate ai_ml
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

환경을 이미 만들었다면 생성 명령은 건너뜁니다.

```powershell
conda activate ai_ml
python -m pip install -r requirements.txt
python --version
python -c "import cv2, mediapipe, pandas, torch, viser; print('설치 확인 완료')"
```

## 저장소 구성

```text
README.md
requirements.txt
checkpoints/                 학습된 모델 가중치와 설정 JSON
data/raw_keypoints/          학습용 MediaPipe 키포인트 (.npz)
data/test_keypoints/         평가용 MediaPipe 키포인트 (.npz)
data/dataset/                p2가 만든 학습/검증 윈도우와 라벨
scripts/                     전처리, 학습, 예측, 평가 스크립트
report_final_test/           신규 테스트 보고서와 시각 자료
```

`data/raw_videos/`와 `data/test_videos/`의 원본 영상 및 `results/demo_annotated.mp4` 같은 데모 영상은 Git에 올리지 않습니다. 키포인트 `.npz`는 포함합니다. `.gitignore`는 영상, 생성된 데모 MP4, 임시 출력물을 제외합니다.

## 재실행 순서

### 저장소에 포함된 키포인트로 모델을 다시 학습하는 경우

프로젝트 루트에서 다음 순서로 실행합니다. 저장소에 키포인트가 있으므로 영상에서 다시 추출하는 p1은 건너뜁니다. `p2`는 키포인트에서 학습/검증 데이터셋을 만들고, `p3`는 최종 설정으로 모델을 학습합니다. `p3`는 지정한 이름의 체크포인트를 새로 저장합니다.

```powershell
# p2: 원본 학습용 키포인트를 60프레임 창, 30프레임 간격으로 데이터셋화
python scripts/p2_create_dataset.py --seq-len 60 --stride 30

# p3: 최종 small CNN 학습
python scripts/p3_2_train_my_model.py --exp exp14_upper60 --features rot_upper_vel --model small_cnn --balanced-loss --weight-decay 0.001 --seq-len 60 --stride 30 --motion-override --motion-threshold 0.3

# p4: 저장된 키포인트로 예측 대시보드 실행
python scripts/p4_predict.py --input 'data\test_keypoints\reach\reach_final.npz' --exp exp14_upper60
```

`exp14_upper60` 이름으로 p3를 다시 실행하면 기존 체크포인트가 덮어써집니다. 현재 체크포인트를 보존하고 재학습 결과를 따로 저장하려면 `--exp exp14_reproduced`처럼 다른 이름을 사용하고 p4에서도 같은 이름을 지정합니다.

새 동영상을 추가해 키포인트가 없을 때만 `python scripts/p1_create_raw_keypoints.py`를 먼저 실행합니다. 저장소에 포함된 키포인트로 모델을 재현할 때는 `p2 → p3 → p4`가 실행 순서입니다.

### 저장된 최종 모델로 바로 데모 실행

학습을 다시 하지 않고 현재 저장된 체크포인트를 확인하려면 다음 한 줄을 실행합니다.

```powershell
python scripts/p4_predict.py --input 'data\test_keypoints\reach\reach_final.npz' --exp exp14_upper60
```

3D 포즈, 예측 라벨, 클래스 확률이 로컬 Viser 화면에 표시됩니다. 입력은 원본 동영상이 아니라 키포인트 `.npz`입니다. 저장소에 포함된 다른 키포인트를 지정하려면 `--input` 뒤의 경로만 바꿉니다. 터미널 결과만 보고 싶으면 `--no-view`를 추가합니다.

교수님 MLP 및 이전 CNN도 실행할 수 있습니다.

```powershell
# 교수님 MLP 기준 모델
python scripts/p4_predict.py --input 'data\test_keypoints\reach\reach_final.npz' --exp baseline

# motion override 없는 CNN
python scripts/p4_predict.py --input 'data/test_keypoints/reach/reach_final.npz' --exp my_fail_model
```

### 새 영상을 직접 키포인트로 만들 때

원본 영상은 Git에 포함하지 않으므로 새 영상을 직접 넣는 경우에만 `data/test_videos/<클래스>/`에 둡니다. 이 영상 폴더는 사용자의 로컬 폴더입니다.

```text
data/test_videos/
  daily/
  greet/
  pet/
  reach/
```

그 후 `p1`을 실행해 키포인트를 추출합니다. 만든 `.npz`는 `data/test_keypoints/<클래스>/`에 저장됩니다.

```powershell
python scripts/p1_create_raw_keypoints.py
```

모델 평가 CSV를 만들려면 p5를 실행합니다.

```powershell
python scripts/p5_evaluate.py --exp exp14_upper60 --tag final_cnn
```

예측 영상 파일을 만들 때는 p5가 만든 CSV를 사용합니다. 이 결과 MP4는 로컬에만 두고 Git에는 올리지 않습니다.

```powershell
python scripts/create_demo_video.py --results results/final_cnn_test_videos.csv --output results/demo_annotated.mp4
```

## 학습 및 평가 결과 요약

서로 다른 평가 묶음과 단위의 수치를 구분했습니다.

| 평가 묶음 | 결과 | 해석 |
|---|---:|---|
| 5-fold 교차검증, 학습/검증 영상 33개 | 창 정확도 155/173 = **89.6%**; 영상 다수결 32/33 = **97.0%** | 영상 단위로 fold를 분리한 out-of-fold 결과 |
| 개발 중 반복 확인한 기존 평가 영상 24개 | 교수님 MLP 16/24; 최종 CNN 24/24 | 반복해 모델을 확인한 자료이며 독립 테스트가 아님 |
| 모델 확정 후 추가한 새 테스트 영상 5개 | 최종 CNN 4/5 = **80.0%**; 창 정확도 19/27 = **70.4%**; Macro F1 **0.667** | 별도 신규 묶음. daily 오반응 0/2, reach를 pet으로 오분류 1건 |

새 테스트 결과에서 교감 동작 자체는 3/3을 교감 클래스로 인식했으나, 세부 라벨은 2/3만 맞았습니다. 새 테스트는 한 촬영자·한 장소의 5개 영상이므로 높은 일반화 성능이나 전시 환경 전체의 성능으로 확대 해석하지 않습니다. 상세 표와 실패 사례는 `report_final_test/FINAL_TEST_REPORT.md` 및 같은 폴더의 CSV에 있습니다.

## 결과 파일

- 학습 데이터셋: `data/dataset/`
- 체크포인트: `checkpoints/exp14_upper60.pth` 및 `checkpoints/exp14_upper60.json`
- p5 평가 CSV와 혼동 행렬: `results/` (새로 생성한 결과는 Git에서 제외)
- 신규 테스트 보고서/지표/그림: `report_final_test/`

## 문제 해결

- `ModuleNotFoundError`: `conda activate ai_ml` 후 `python -m pip install -r requirements.txt`를 실행하고 `python -c "import sys; print(sys.executable)"`로 Python 경로를 확인합니다.
- p4 입력 파일을 찾을 수 없음: 실제 `.npz`가 `data/test_keypoints/<클래스>/`에 있는지 확인합니다. p4에는 MP4/MOV가 아니라 `.npz`를 넣습니다.
- 원본 영상을 넣고 키포인트가 없는 경우: 영상을 `data/test_videos/<클래스>/`에 놓고 `python scripts/p1_create_raw_keypoints.py`를 실행합니다.
- 대시보드가 바로 보이지 않음: 터미널에 나온 로컬 주소를 브라우저에서 열거나 `--no-view`로 콘솔 예측을 확인합니다.
