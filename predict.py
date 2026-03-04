#!/usr/bin/env python3
"""
추론 스크립트: 학습된 모델로 위성 영상에 대해 세그멘테이션 예측을 수행합니다.
입력: TIF 이미지(또는 디렉터리), 출력: 예측 마스크(PNG) 및 선택 시 컬러 시각화.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import cv2
from PIL import Image

# 프로젝트 루트
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unet import create_model
from config.l2_config import L2_CODE_TO_RGB, get_l2_order
from utils.data_loading_fixed import load_image

# train 모듈의 _predict, _tta_predict 사용
from train import _predict, _tta_predict, EXPERIMENTS, RESULTS_BASE


def preprocess_image(pil_img, scale=1.0):
    """PIL 이미지를 (1, 4, H, W) 텐서로, [0,1] 정규화. 3채널이면 4채널로 패딩."""
    w, h = pil_img.size
    new_w, new_h = int(scale * w), int(scale * h)
    assert new_w > 0 and new_h > 0
    pil_img = pil_img.resize((new_w, new_h), resample=Image.BICUBIC)
    arr = np.asarray(pil_img)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr, np.zeros_like(arr)], axis=0)
    elif arr.ndim == 3:
        if arr.shape[2] == 3:
            arr = np.concatenate([arr, np.zeros((*arr.shape[:2], 1), dtype=arr.dtype)], axis=2)
        arr = arr.transpose(2, 0, 1)
    arr = arr.astype(np.float32) / 255.0
    return torch.from_numpy(arr).float().unsqueeze(0)


def load_art_image(art_path, size_hw):
    """아트 이미지 로드 후 (1, 3, H, W) 텐서, [0,1]."""
    pil = load_image(str(art_path))
    arr = np.asarray(pil.resize((size_hw[1], size_hw[0]), resample=Image.BICUBIC))
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[2] == 4:
        arr = arr[:, :, :3]
    arr = arr.transpose(2, 0, 1).astype(np.float32) / 255.0
    return torch.from_numpy(arr).float().unsqueeze(0)


def create_colormap_mask_l2(mask_array, l2_order):
    """클래스 인덱스 -> L2 코드 -> RGB (가시화)."""
    colored = np.zeros((*mask_array.shape, 3), dtype=np.uint8)
    for class_id in range(len(l2_order)):
        l2_code = l2_order[class_id]
        rgb = L2_CODE_TO_RGB.get(l2_code, (128, 128, 128))
        colored[mask_array == class_id] = rgb
    return colored


def run_inference(
    model,
    model_type,
    image_tensor,
    art_tensor,
    device,
    use_tta=False,
    tta_mode='basic',
):
    """단일 배치 (1, 4, H, W) 추론. probs (1, C, H, W) 반환."""
    image_tensor = image_tensor.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
    if art_tensor is not None:
        art_tensor = art_tensor.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
    with torch.no_grad():
        if use_tta:
            probs = _tta_predict(model, model_type, image_tensor, art_tensor, mode=tta_mode)
        else:
            out = _predict(model, model_type, image_tensor, art_tensor)
            probs = F.softmax(out, dim=1)
    return probs


def main():
    parser = argparse.ArgumentParser(description='학습된 UNet/Adaptive UNet으로 위성 영상 추론')
    parser.add_argument('--experiment-dir', type=str, default=None,
                        help='실험 디렉터리 (예: results/art/unet_adaptive_balanced). --index 사용 시 무시.')
    parser.add_argument('--index', type=int, default=None, choices=[0, 1, 2, 3, 4],
                        help='실험 인덱스 0=baseline, 1=soft, 2=balanced, 3=strong, 4=ultra_strong. --results-base와 함께 사용.')
    parser.add_argument('--results-base', type=str, default=None,
                        help='결과 루트 (기본: results). --index 사용 시 필요.')
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='입력 TIF 이미지 경로 또는 디렉터리(내부 *.TIF 모두 추론)')
    parser.add_argument('--output-dir', '-o', type=str, default='./predictions',
                        help='예측 마스크 및 시각화 저장 디렉터리')
    parser.add_argument('--art-dir', type=str, default=None,
                        help='Adaptive 모델용 아트 이미지 디렉터리(*.jpg). 미지정 시 data/artimage/art/art_imgs 사용')
    parser.add_argument('--scale', type=float, default=1.0, help='입력 리사이즈 스케일')
    parser.add_argument('--tta', action='store_true', help='Test-time augmentation 사용')
    parser.add_argument('--tta-mode', choices=['basic', 'full'], default='basic')
    parser.add_argument('--no-viz', action='store_true', help='컬러 시각화 PNG 저장 안 함')
    parser.add_argument('--device', type=str, default=None, help='cuda 또는 cpu')
    args = parser.parse_args()

    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))

    # 실험 디렉터리 결정
    if args.experiment_dir:
        experiment_dir = Path(args.experiment_dir).resolve()
    elif args.index is not None:
        base = Path(args.results_base or RESULTS_BASE).resolve()
        exp = EXPERIMENTS[args.index]
        style = exp['style']
        name = exp['name']
        experiment_dir = base / ('default' if style == 'default' else style) / name
    else:
        print('--experiment-dir 또는 --index 중 하나를 지정하세요.', file=sys.stderr)
        sys.exit(1)

    if not (experiment_dir / 'experiment_info.json').exists():
        print(f'experiment_info.json 없음: {experiment_dir}', file=sys.stderr)
        sys.exit(1)
    if not (experiment_dir / 'best_model.pth').exists():
        print(f'best_model.pth 없음: {experiment_dir}', file=sys.stderr)
        sys.exit(1)

    with open(experiment_dir / 'experiment_info.json', 'r') as f:
        info = json.load(f)
    l2_order = info['dataset_info']['l2_order']
    n_classes = len(l2_order)
    model_type = info.get('model_type', 'unet')

    # 모델 로드
    model = create_model(model_type, n_channels=4, n_classes=n_classes, bilinear=False)
    state = torch.load(experiment_dir / 'best_model.pth', map_location=device)
    model.load_state_dict({k: v for k, v in state.items() if k not in ('epoch', 'loss', 'val_metrics', 'learning_rate')})
    model.to(device)
    model.eval()

    # 입력 경로 목록
    input_path = Path(args.input).resolve()
    if input_path.is_file():
        input_files = [input_path]
    else:
        input_files = sorted(input_path.glob('*.TIF')) + sorted(input_path.glob('*.tif'))
    if not input_files:
        print(f'입력 이미지 없음: {args.input}', file=sys.stderr)
        sys.exit(1)

    # Adaptive용 아트 이미지
    art_path = None
    if model_type == 'unet-adaptive':
        art_dir = Path(args.art_dir) if args.art_dir else ROOT / 'data' / 'artimage' / 'art' / 'art_imgs'
        art_list = sorted(art_dir.glob('*.jpg')) if art_dir.is_dir() else []
        if art_list:
            art_path = art_list[0]
        else:
            print(f'Adaptive 모델인데 아트 이미지 없음: {art_dir}', file=sys.stderr)
            sys.exit(1)

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out_dir / 'pred_masks'
    pred_dir.mkdir(exist_ok=True)
    if not args.no_viz:
        viz_dir = out_dir / 'visualizations'
        viz_dir.mkdir(exist_ok=True)

    print(f'Model: {experiment_dir.name}, device: {device}, inputs: {len(input_files)}')

    for fp in input_files:
        pil_img = load_image(str(fp))
        img_arr = np.asarray(pil_img)
        if img_arr.ndim == 2:
            pil_img = Image.fromarray(np.stack([img_arr, img_arr, img_arr, np.zeros_like(img_arr)], axis=-1))
        elif img_arr.shape[2] == 3:
            pil_img = Image.fromarray(np.concatenate([img_arr, np.zeros((*img_arr.shape[:2], 1), dtype=img_arr.dtype)], axis=2))
        image_tensor = preprocess_image(pil_img, scale=args.scale)
        _, _, h, w = image_tensor.shape
        art_tensor = load_art_image(art_path, (h, w)) if art_path is not None else None

        probs = run_inference(model, model_type, image_tensor, art_tensor, device, use_tta=args.tta, tta_mode=args.tta_mode)
        pred = probs.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

        stem = fp.stem
        cv2.imwrite(str(pred_dir / f'{stem}_pred.png'), pred)
        if not args.no_viz:
            colored = create_colormap_mask_l2(pred, l2_order)
            cv2.imwrite(str(viz_dir / f'{stem}_pred_colored.png'), cv2.cvtColor(colored, cv2.COLOR_RGB2BGR))
    print(f'Done. Predictions: {pred_dir}')


if __name__ == '__main__':
    main()
