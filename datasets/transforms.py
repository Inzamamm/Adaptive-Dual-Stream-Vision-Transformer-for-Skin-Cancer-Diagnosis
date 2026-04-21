from torchvision import transforms


def build_transforms(config, train: bool = True):
    image_size = config["model"]["image_size"]
    aug = config["augmentation"]
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(aug["train_horizontal_flip"]),
            transforms.RandomVerticalFlip(aug["train_vertical_flip"]),
            transforms.RandomRotation(aug["train_rotation_degrees"]),
            transforms.ColorJitter(brightness=aug["color_jitter_brightness"], contrast=aug["color_jitter_contrast"]),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
