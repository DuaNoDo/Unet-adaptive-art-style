#!/usr/bin/env python3
"""
평가 전용 스크립트: 학습된 5개 모델에 대해 테스트 세트로 Dice/Accuracy 등을 계산하고
예측 마스크·그리드 시각화를 저장합니다.
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

# 프로젝트 루트
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train import (
    EXPERIMENTS,
    RESULTS_BASE,
    evaluate_one_v2,
    run_performance_comparison,
)


def main():
    parser = argparse.ArgumentParser(description='학습된 5개 모델 평가 (테스트 세트 Dice/Accuracy, 시각화)')
    parser.add_argument('--index', type=int, default=None, choices=[0, 1, 2, 3, 4],
                        help='평가할 실험 인덱스 (0~4). 미지정 시 5개 모두.')
    parser.add_argument('--indices', type=str, default=None,
                        help='쉼표 구분 인덱스 (예: 0,2,4). --index보다 우선.')
    parser.add_argument('--results-base', type=str, default=None,
                        help='결과 루트 (기본: results)')
    parser.add_argument('--data-root', type=str, default=None,
                        help='데이터 루트 (test_imgs/, test_masks/ 포함 경로)')
    parser.add_argument('--img-scale', type=float, default=1.0, help='테스트 이미지 스케일')
    parser.add_argument('--batch-size', type=int, default=1, help='평가 배치 크기')
    parser.add_argument('--tta', action='store_true', help='Test-time augmentation 사용')
    parser.add_argument('--tta-mode', choices=['basic', 'full'], default='basic',
                        help='TTA: basic(3뷰) 또는 full(8뷰)')
    parser.add_argument('--tta-scales', type=str, default=None, metavar='S1,S2,...',
                        help='멀티스케일 TTA (예: 0.75,1.0,1.25). --tta와 함께 사용.')
    parser.add_argument('--no-csv', action='store_true', help='model_performance_comparison.csv 생성 안 함')
    args = parser.parse_args()

    if args.indices:
        indices = [int(x.strip()) for x in args.indices.split(',') if x.strip()]
    elif args.index is not None:
        indices = [args.index]
    else:
        indices = list(range(len(EXPERIMENTS)))

    log_format = '%(asctime)s - %(levelname)s: %(message)s'
    logging.basicConfig(level=logging.INFO, format=log_format)
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(logging.StreamHandler(sys.stdout))
    log_file = ROOT / 'eval_log.txt'
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setFormatter(logging.Formatter(log_format))
    root.addHandler(fh)
    logging.info(f'Eval log: {log_file}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        logging.info(f'Device: {device} ({torch.cuda.get_device_name(0)})')
    else:
        logging.warning('CUDA not available, using CPU.')

    results_base = Path(args.results_base) if args.results_base else RESULTS_BASE
    results_base = results_base.resolve()
    data_root = Path(args.data_root).resolve() if args.data_root else None
    tta_scales_list = None
    if args.tta_scales:
        tta_scales_list = [float(x.strip()) for x in args.tta_scales.split(',') if x.strip()]

    logging.info(f'Results base: {results_base}')
    if data_root is not None:
        logging.info(f'Data root: {data_root}')
    logging.info(f'Indices: {indices}')

    for i in indices:
        if i < 0 or i >= len(EXPERIMENTS):
            logging.warning(f'Invalid index {i}, skip')
            continue
        exp = EXPERIMENTS[i]
        logging.info(f'[{i+1}/{len(EXPERIMENTS)}] Eval {exp["style"]}/{exp["name"]}')
        evaluate_one_v2(
            exp,
            device,
            img_scale=args.img_scale,
            batch_size=args.batch_size,
            experiment_dir=None,
            use_tta=args.tta,
            tta_mode=args.tta_mode,
            tta_scales=tta_scales_list,
            results_base=results_base,
            data_root=data_root,
        )

    if not args.no_csv:
        run_performance_comparison(results_base=results_base)
    logging.info('Evaluation done.')


if __name__ == '__main__':
    main()
