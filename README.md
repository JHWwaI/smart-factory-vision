# 🔍 Real-time Object Detection

YOLO 기반 **실시간 객체 탐지** 프로젝트입니다. 웹캠/영상/이미지에서 객체를 탐지하고,
직접 모은 데이터로 모델을 학습한 뒤, 웹 데모로 보여주는 것까지를 목표로 합니다.
GTX 1060 (3GB) 같은 가벼운 GPU에서도 돌아가도록 nano 모델 + FP16 추론을 기본값으로 둡니다.

## ✨ 기능

- **실시간 탐지** — 웹캠/영상에서 박스 + FPS 오버레이 (`detect.py`)
- **단일 이미지 추론** — 결과 이미지 저장 (`detect.py --source img.jpg --save`)
- **커스텀 학습** — 내 데이터셋으로 fine-tuning + 자동 평가 (`train.py`)
- **웹 데모** — 브라우저에서 이미지 업로드 → 탐지 (`app.py`, Gradio)
- **환경 점검** — Torch/CUDA/Ultralytics 동작 확인 (`check_env.py`)

## 🛠️ 설치

이 프로젝트는 [uv](https://docs.astral.sh/uv/)로 환경을 관리합니다.

```powershell
# 의존성 설치 (.venv 자동 생성)
#  - Windows: PyTorch CUDA 12.4 빌드 (NVIDIA GPU)
#  - macOS  : 기본 PyTorch 빌드 (Apple Silicon MPS/Metal 가속 포함)
uv sync

# 환경이 제대로 잡혔는지 확인 (CUDA / MPS 자동 인식)
uv run python -m realtime_detect.check_env
```

> 모든 스크립트는 **NVIDIA(CUDA) → Apple Silicon(MPS) → CPU** 순으로 가용 장치를
> 자동 선택합니다. 같은 코드를 Windows 데스크톱과 MacBook M1에서 그대로 사용할 수 있어요.

## 🚀 사용법

```powershell
# 웹캠 실시간 탐지 (사전학습 COCO 모델)
uv run python -m realtime_detect.detect --source 0

# 영상 파일 → 결과 저장
uv run python -m realtime_detect.detect --source clip.mp4 --save

# 웹 데모 실행
uv run python -m realtime_detect.app
```

## 🎓 커스텀 데이터로 학습하기 (3단계)

1. 데이터셋 준비 — NEU 강판 결함 데이터셋은 스크립트 한 줄로 받습니다:

   ```bash
   uv run python scripts/get_data.py     # datasets/neu/ 에 자동 준비 + data.yaml 생성
   ```

   (다른 데이터셋은 YOLO 포맷으로 두고 `data.yaml`만 직접 작성하면 됩니다.)
2. 학습:

   ```bash
   uv run python -m realtime_detect.train --data datasets/neu/data.yaml --epochs 100 --imgsz 320 --batch 8 --workers 2
   ```
   > 메모리 여유가 큰 기기(예: M1 16GB)면 `--batch 16 --workers 4` 로 키워도 됩니다.

3. `runs/detect/train/weights/best.pt` 가 생성되면 그 가중치로 탐지:

   ```powershell
   uv run python -m realtime_detect.detect --source 0 --weights runs/detect/train/weights/best.pt
   ```

> **3GB VRAM 팁:** `CUDA out of memory`가 나면 `--imgsz 512 --batch 4` 처럼
> 입력 크기와 배치를 줄이세요. `--batch -1` 은 안전한 배치를 자동 선택합니다.

## 🗺️ 로드맵 (고도화 단계)

- [x] 1. 환경 세팅 (uv + PyTorch CUDA + Ultralytics)
- [x] 2. 사전학습 모델로 실시간 탐지 데모
- [ ] 3. 커스텀 도메인 데이터셋으로 학습
- [ ] 4. 평가·시각화 (mAP, confusion matrix, 학습곡선)
- [ ] 5. 웹 데모 + README 정리 + GitHub 공개
- [ ] 6. 고도화 — 객체 추적(tracking)·계수, ONNX 변환, 추론 속도 최적화

## 📁 구조

```
프로젝트/
├── pyproject.toml            # 의존성 & uv 설정
├── README.md
└── src/realtime_detect/
    ├── detect.py             # 실시간/이미지 탐지
    ├── train.py              # 커스텀 학습 + 평가
    ├── app.py                # Gradio 웹 데모
    └── check_env.py          # 환경 점검
```

## 🧰 기술 스택

Python 3.12 · PyTorch (CUDA 12.4) · Ultralytics YOLO · OpenCV · Gradio
