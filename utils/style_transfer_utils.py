"""
스타일 변환 유틸리티 함수들
"""

import torch
import torch.nn.functional as F
import numpy as np


def apply_adaptive_style_transfer(satellite_img, art_img, gamma=1.0, temperature=1.0, adaptive_scale=1.0):
    """간단한 스타일 변환을 위한 AdaIN 적용"""
    try:
        # AdaIN (Adaptive Instance Normalization) 적용
        def adaptive_instance_norm(content, style, gamma=1.0):
            """AdaIN을 사용한 스타일 변환"""
            content_mean = torch.mean(content, dim=[2, 3], keepdim=True)
            content_std = torch.std(content, dim=[2, 3], keepdim=True)
            style_mean = torch.mean(style, dim=[2, 3], keepdim=True)
            style_std = torch.std(style, dim=[2, 3], keepdim=True)
            
            # 정규화 후 스타일 적용
            normalized = (content - content_mean) / (content_std + 1e-8)
            stylized = normalized * (style_std * gamma) + style_mean
            return stylized
        
        # 스타일 변환 적용
        stylized = adaptive_instance_norm(satellite_img, art_img, gamma)
        
        # 온도 조정
        if temperature != 1.0:
            stylized = torch.sigmoid((stylized - 0.5) / temperature + 0.5)
        
        # 스케일 조정
        if adaptive_scale != 1.0:
            stylized = stylized * adaptive_scale
            stylized = torch.clamp(stylized, 0, 1)
        
        return stylized
        
    except Exception as e:
        print(f"Style transfer failed: {e}")
        # 실패 시 원본 위성 이미지 반환
        return satellite_img


def create_artified_satellite(satellite_img, art_img, model):
    """모델의 스타일 파라미터를 사용하여 아트화된 위성 이미지 생성"""
    try:
        # 4채널 위성 이미지를 3채널로 변환 (스타일 변환용)
        if satellite_img.shape[1] == 4:
            satellite_3ch = satellite_img[:, :3, :, :]  # RGB 채널만 사용
        else:
            satellite_3ch = satellite_img
        
        # 모델에서 현재 스타일 파라미터 가져오기
        gamma, temperature, scale = model.get_style_parameters()
        
        # 스타일 변환 적용
        artified = apply_adaptive_style_transfer(
            satellite_3ch, art_img, 
            gamma=gamma.item(), 
            temperature=temperature.item(), 
            adaptive_scale=scale.item()
        )
        
        return artified
        
    except Exception as e:
        print(f"Artified satellite creation failed: {e}")
        # 실패 시 원본 위성 이미지 반환 (3채널로 변환)
        if satellite_img.shape[1] == 4:
            return satellite_img[:, :3, :, :]
        else:
            return satellite_img
