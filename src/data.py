import torch
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms


CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def get_dataloaders(cfg: dict):
    """Trả về train_loader, test_loader, test_set, class_names.
    Giữ pixel ở miền [0, 1] (không Normalize) để chuẩn Lp và clamp(0, 1) chính xác.
    """
    ds_name = cfg.get("dataset", "cifar10").lower()
    data_dir = cfg.get("data_dir", "./data")
    batch_size = cfg.get("batch_size", 128)
    num_workers = cfg.get("num_workers", 2)
    eval_limit = cfg.get("eval_limit", 500)
    pin_mem = torch.cuda.is_available()

    if ds_name == "cifar10":
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])
        transform_test = transforms.Compose([transforms.ToTensor()])

        train_set = torchvision.datasets.CIFAR10(
            root=data_dir, train=True, download=True, transform=transform_train
        )
        test_set = torchvision.datasets.CIFAR10(
            root=data_dir, train=False, download=True, transform=transform_test
        )
        classes = CIFAR10_CLASSES
    elif ds_name == "imagefolder":
        img_size = cfg.get("image_size", 64)
        transform_train = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])
        transform_test = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
        train_set = torchvision.datasets.ImageFolder(f"{data_dir}/train", transform=transform_train)
        test_set = torchvision.datasets.ImageFolder(f"{data_dir}/test", transform=transform_test)
        classes = tuple(train_set.classes)
    else:
        raise ValueError(f"Unsupported dataset: {ds_name}")

    eval_set = Subset(test_set, range(min(eval_limit, len(test_set)))) if eval_limit else test_set
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_mem
    )
    test_loader = DataLoader(
        eval_set, batch_size=min(100, batch_size), shuffle=False, num_workers=num_workers, pin_memory=pin_mem
    )
    return train_loader, test_loader, test_set, classes
