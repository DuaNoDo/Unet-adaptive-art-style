#!/usr/bin/env python3
"""
향상된 Tolerance 메트릭 - 효율적인 계산을 위한 최적화된 버전
- Buffer-based Accuracy (1, 2, 3 픽셀)
- Morphological Tolerance (간소화)
- Fuzzy Accuracy (메모리 효율적)
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from scipy import ndimage
import warnings
warnings.filterwarnings('ignore')


def calculate_enhanced_tolerance_metrics(pred_mask, true_mask, n_classes, buffer_sizes=[1, 2, 3], 
                                       morph_kernels=[3, 5], fuzzy_tolerance=0.1):
    """
    향상된 tolerance 메트릭 계산 (효율적인 버전)
    
    Args:
        pred_mask: 예측 마스크 (B, H, W) 또는 (H, W)
        true_mask: 실제 마스크 (B, H, W) 또는 (H, W)
        n_classes: 클래스 수
        buffer_sizes: 버퍼 크기 리스트 [1, 2, 3]
        morph_kernels: 형태학적 커널 크기 리스트 [3, 5]
        fuzzy_tolerance: 퍼지 허용 오차 (0.1)
    
    Returns:
        dict: 모든 tolerance 메트릭
    """
    if pred_mask.dim() == 3:  # 배치 차원이 있는 경우
        batch_size = pred_mask.shape[0]
        results = []
        for i in range(batch_size):
            result = _calculate_single_tolerance_metrics(
                pred_mask[i], true_mask[i], n_classes, buffer_sizes, morph_kernels, fuzzy_tolerance
            )
            results.append(result)
        
        # 배치 평균 계산
        avg_result = {}
        for key in results[0].keys():
            avg_result[key] = np.mean([r[key] for r in results])
        return avg_result
    else:
        return _calculate_single_tolerance_metrics(
            pred_mask, true_mask, n_classes, buffer_sizes, morph_kernels, fuzzy_tolerance
        )


def _calculate_single_tolerance_metrics(pred_mask, true_mask, n_classes, buffer_sizes, morph_kernels, fuzzy_tolerance):
    """단일 이미지에 대한 모든 tolerance 메트릭 계산"""
    
    # 텐서를 numpy로 변환
    if isinstance(pred_mask, torch.Tensor):
        pred_mask = pred_mask.cpu().numpy()
    if isinstance(true_mask, torch.Tensor):
        true_mask = true_mask.cpu().numpy()
    
    results = {}
    
    # 1. Buffer-based Accuracy
    for buffer_size in buffer_sizes:
        buffer_acc = _calculate_buffer_accuracy(pred_mask, true_mask, n_classes, buffer_size)
        results[f'buffer_{buffer_size}'] = buffer_acc
    
    # 2. Morphological Tolerance (간소화)
    for kernel_size in morph_kernels:
        morph_acc = _calculate_morphological_tolerance(pred_mask, true_mask, n_classes, kernel_size)
        results[f'morph_{kernel_size}'] = morph_acc
    
    # 3. Fuzzy Accuracy (메모리 효율적)
    fuzzy_acc = _calculate_fuzzy_accuracy_efficient(pred_mask, true_mask, n_classes, fuzzy_tolerance)
    results['fuzzy'] = fuzzy_acc
    
    return results


def _calculate_buffer_accuracy(pred_mask, true_mask, n_classes, buffer_size):
    """Buffer-based Accuracy 계산"""
    try:
        # 각 클래스에 대해 버퍼 생성
        total_correct = 0
        total_pixels = 0
        
        for class_id in range(n_classes):
            pred_class = (pred_mask == class_id)
            true_class = (true_mask == class_id)
            
            if not np.any(true_class):
                continue
                
            # 버퍼 생성 (dilation)
            kernel = np.ones((2*buffer_size+1, 2*buffer_size+1), dtype=np.uint8)
            true_buffered = cv2.dilate(true_class.astype(np.uint8), kernel, iterations=1).astype(bool)
            
            # 정확도 계산
            correct = np.sum(pred_class & true_buffered)
            total_correct += correct
            total_pixels += np.sum(true_class)
        
        if total_pixels == 0:
            return 0.0
        
        return total_correct / total_pixels
    except Exception as e:
        print(f"Buffer accuracy calculation failed: {e}")
        return 0.0


def _calculate_morphological_tolerance(pred_mask, true_mask, n_classes, kernel_size):
    """Morphological Tolerance 계산 (간소화)"""
    try:
        # 간단한 형태학적 연산
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        
        # Opening과 Closing 적용
        pred_opened = cv2.morphologyEx(pred_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        pred_closed = cv2.morphologyEx(pred_opened, cv2.MORPH_CLOSE, kernel)
        
        true_opened = cv2.morphologyEx(true_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        true_closed = cv2.morphologyEx(true_opened, cv2.MORPH_CLOSE, kernel)
        
        # 정확도 계산
        correct = np.sum(pred_closed == true_closed)
        total = pred_mask.size
        
        return correct / total
    except Exception as e:
        print(f"Morphological tolerance calculation failed: {e}")
        return 0.0


def _calculate_fuzzy_accuracy_efficient(pred_mask, true_mask, n_classes, tolerance):
    """메모리 효율적인 Fuzzy Accuracy 계산"""
    try:
        # 간단한 픽셀 기반 퍼지 매칭 (메모리 효율적)
        total_score = 0
        total_pixels = 0
        
        for class_id in range(n_classes):
            pred_class = (pred_mask == class_id)
            true_class = (true_mask == class_id)
            
            if not np.any(true_class):
                continue
            
            # 샘플링을 통한 효율적인 계산
            pred_coords = np.argwhere(pred_class)
            true_coords = np.argwhere(true_class)
            
            if len(pred_coords) == 0 or len(true_coords) == 0:
                continue
            
            # 샘플링 (최대 1000개 픽셀만 사용)
            max_samples = 1000
            if len(pred_coords) > max_samples:
                pred_coords = pred_coords[np.random.choice(len(pred_coords), max_samples, replace=False)]
            if len(true_coords) > max_samples:
                true_coords = true_coords[np.random.choice(len(true_coords), max_samples, replace=False)]
            
            # 간단한 거리 계산 (벡터화)
            pred_coords = pred_coords.astype(np.float32)
            true_coords = true_coords.astype(np.float32)
            
            # 각 pred 픽셀에 대해 가장 가까운 true 픽셀 찾기
            min_distances = []
            for pred_coord in pred_coords:
                distances = np.sqrt(np.sum((true_coords - pred_coord)**2, axis=1))
                min_distances.append(np.min(distances))
            
            min_distances = np.array(min_distances)
            
            # 허용 오차 내 매칭
            fuzzy_matches = np.sum(min_distances <= tolerance * 10)  # 스케일 조정
            total_score += fuzzy_matches
            total_pixels += len(pred_coords)
        
        if total_pixels == 0:
            return 0.0
        
        return total_score / total_pixels
    except Exception as e:
        print(f"Fuzzy accuracy calculation failed: {e}")
        return 0.0


def calculate_safe_tolerance_metrics(pred_mask, true_mask, n_classes):
    """
    안전한 tolerance 메트릭 계산 (기존 호환성 유지)
    """
    return calculate_enhanced_tolerance_metrics(
        pred_mask, true_mask, n_classes, 
        buffer_sizes=[1, 2, 3], 
        morph_kernels=[3, 5], 
        fuzzy_tolerance=0.1
    )


# 기존 함수들과의 호환성을 위한 래퍼
def calculate_comprehensive_tolerance_metrics(pred_mask, true_mask, n_classes):
    """기존 호환성을 위한 래퍼 함수"""
    return calculate_enhanced_tolerance_metrics(pred_mask, true_mask, n_classes)
