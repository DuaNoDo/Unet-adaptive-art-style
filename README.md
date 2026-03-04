# unet-adaptive-style

위성 영상 시맨틱 세그멘테이션을 위한 **5가지 모델** 학습·평가 코드입니다.

- **Baseline UNet**: 4채널 위성 입력 → L2 랜드커버 클래스 예측  
- **Adaptive UNet (4종)**: 위성 + 예술 스타일 이미지 입력, 스타일 강도에 따라  
  - **Soft** · **Balanced** · **Strong** · **Ultra Strong**

학습(train) / 평가(eval) / 추론(infer) 가능

핵심 아이디어:
- 예술이미지들의 특징을 Unet 스테이지에 주입하여 결과를 개선?..
- 실험에서 사용한 화가 Vincent Willem van Gogh, Claude Monet, Egon Schiele, Elesy Dodge(https://www.elysedodge.com/)
- Style Diffusion Injection paper를 참조하여 특징 융합 모듈을 설계
- 이를 Baseline U-Net 모델의 특징 레이어에 주입하여 Image Transfer 구현
- Baseline 대비, 19퍼센트의 파라메터 증가.
- Dice score, Accuracy, Buffer-based-Accuracy 향상

## 요구 사항

- Python 3.8+
- PyTorch, torchvision
- 데이터: 위성 TIF, 마스크 TIF (L3 인덱스 0/1~33), (선택) 아트 스타일 JPG

```
data/
├── train_imgs/                    # 학습 위성 영상 (*.TIF)
├── train_masks/   # 학습 마스크 (*.TIF, 픽셀값 0 또는 L3 인덱스 1~33)
├── test_imgs/                     # 테스트 위성 영상 (*.TIF)
├── test_masks/    # 테스트 마스크 (*.TIF)
├── art_imgs/                      # (기본 UNet은 사용 안 함)
└── artimage/
    └── art/
        └── art_imgs/             # Adaptive용 스타일 이미지 (*.jpg)
```

- **Baseline UNet (index 0)**: `train_imgs` + `train_masks_mid_class_fixed`만 사용  
- **Adaptive (index 1~4)**: 위 경로 + `data/artimage/art/art_imgs/` 필요


## 실행 준비
```bash
pip3 install -r requirements.txt
```

## 학습

- **5개 모델 모두 학습 후 평가** (기본):

```bash
python train.py --data-root ./data
```

- **특정 실험만** (예: 0=baseline, 2=balanced):

```bash
python train.py --index 0 --data-root ./data
python train.py --indices 0,2,4 --data-root ./data
```

- **학습 옵션**: `--lr-scheduler cosine`, `--eval-every N` (N 에포크마다 테스트 정확도로 best 저장), `--results-base ../results`

## 추론 (학습된 모델으로 새 이미지 예측)

단일 이미지 또는 디렉터리 내 모든 TIF에 대해 예측 마스크를 저장합니다.
```bash

# 디렉터리 내 모든 TIF 추론
python predict.py --index 0 --input /path/to/test_imgs/ --output-dir ./out

# TTA 사용 (정확도 향상)
python predict.py --index 2 --input ./data/test_imgs/ -o ./out --tta --tta-mode full
```

# TTA 적용
python evaluate.py --data-root ./data --tta --tta-mode full
```

## 평가만 실행 (train.py로)

이미 학습된 체크포인트가 `results/` (또는 `--results-base`) 아래 있을 때, train.py로도 평가만 할 수 있습니다.

```bash
python train.py --skip-train --data-root ./data --results-base ./results
```

- **TTA 사용** (정확도 향상): `--tta` (기본 3뷰), `--tta-mode full` (8뷰), `--tta-scales 0.75,1.0,1.25` (멀티스케일)



- **Baseline UNet (index 0)**: `--art-dir` 불필요  
- **Adaptive (index 1~4)**: 아트 이미지가 필요합니다. `--art-dir` 미지정 시 `data/artimage/art/art_imgs/` 사용  
- 출력: `--output-dir/pred_masks/` 에 예측 클래스 인덱스 PNG, `--output-dir/visualizations/` 에 컬러 마스크 (비활성화: `--no-viz`)

## 평가 (테스트 세트 Dice / Accuracy)

학습된 모델에 대해 **테스트 세트**로 메트릭을 계산하고, 예측 마스크·그리드 시각화를 저장합니다.

```bash
# 5개 모델 모두 평가
python evaluate.py --data-root ./data --results-base ./results

```
## 실험 인덱스 (0~4)

| Index | 스타일   | 모델명                    | 설명           |
|-------|----------|---------------------------|----------------|
| 0     | default  | unet_baseline             | 기본 UNet      |
| 1     | art      | unet_adaptive_soft_style   | Adaptive Soft  |
| 2     | art      | unet_adaptive_balanced     | Adaptive Balanced |
| 3     | art      | unet_adaptive_strong_style | Adaptive Strong   |
| 4     | art      | unet_adaptive_ultra_strong| Adaptive Ultra Strong |

결과는 `results/default/` 또는 `results/art/` 아래 각 모델 이름 폴더에 저장됩니다 (`best_model.pth`, `last_model.pth`, `evaluation_results_final/` 등).

## 코드 디렉터리
- `unet/`
- `utils/`
- `config/`

## 환경 파일
- `requirements.txt`
- `environment.yml`

## License

This project is licensed under the GNU General Public License v3.0 (GPL-3.0).

### Third-Party Code

This project includes or adapts code from:

- Pytorch-UNet (GPL-3.0)
- StyleID (MIT License)

All modifications are distributed under GPL-3.0 in compliance with
the original licenses.
