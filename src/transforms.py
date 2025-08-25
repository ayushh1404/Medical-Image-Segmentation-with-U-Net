# src/transforms.py
import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_transforms(image_size=(256, 256)):
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.5),
        A.Resize(image_size[0], image_size[1]),
        A.Normalize(mean=0.0, std=1.0),
        ToTensorV2()
    ])

    val_test_transform = A.Compose([
        A.Resize(image_size[0], image_size[1]),
        A.Normalize(mean=0.0, std=1.0),
        ToTensorV2()
    ])

    return train_transform, val_test_transform
