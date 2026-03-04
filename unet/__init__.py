# UNet 모델 팩토리

from .unet_model import UNet
from .style_adaptive_unet import AdaptiveDetailUNet


def create_model(model_type, n_channels=4, n_classes=19, bilinear=False):
    if model_type == 'unet':
        return UNet(n_channels=n_channels, n_classes=n_classes, bilinear=bilinear)
    elif model_type == 'unet-adaptive':
        return AdaptiveDetailUNet(n_channels=n_channels, n_classes=n_classes, bilinear=bilinear)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Supported types: 'unet', 'unet-adaptive'")


__all__ = ['UNet', 'AdaptiveDetailUNet', 'create_model']
