print("Train script started")
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import os
import argparse
import numpy as np
import random
from model import DogCatClassifier, SimpleCNN

print("Train script started")

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

if __name__ == '__main__':
    set_seed()

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='dogcat', choices=['dogcat', 'cifar10'],
                        help='选择数据集: dogcat (默认) 或 cifar10')
    parser.add_argument('--data_root', type=str, default='dataset', help='数据集根目录 (用于dogcat)')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--epochs', type=int, default=10, help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--model', type=str, default='resnet18', choices=['resnet18', 'simplecnn'], help='选择模型')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载线程数')
    parser.add_argument('--image_size', type=int, default=224, help='输入图像大小 (用于dogcat)')
    parser.add_argument('--val_split', type=float, default=0.2, help='从训练集中划分验证集比例(如果val文件夹不存在)')
    parser.add_argument('--max_train_samples', type=int, default=None,
                        help='限制训练集使用的样本数（默认使用全部）')
    parser.add_argument('--max_val_samples', type=int, default=None,
                        help='限制验证集使用的样本数（默认使用全部）')
    parser.add_argument('--balanced', action='store_true', help='使用类别平衡策略（加权损失或重采样）')
    parser.add_argument('--balance_method', type=str, default='weight', choices=['weight', 'sampler'],
                        help='平衡方法: weight (损失加权) 或 sampler (重采样)')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')

    # 根据数据集设置图像尺寸和类别数
    if args.dataset == 'cifar10':
        image_size = 32
        num_classes = 10
        print("使用 CIFAR-10 数据集，图像尺寸 32x32，类别数=10")
    else:
        image_size = args.image_size
        num_classes = 2
        print(f"使用狗猫数据集，图像尺寸 {image_size}x{image_size}，类别数=2")

    # 数据预处理
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # ---------- 加载数据集 ----------
    if args.dataset == 'cifar10':
        train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=train_transform)
        val_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=val_transform)
    else:
        train_dir = os.path.join(args.data_root, 'train')
        val_dir = os.path.join(args.data_root, 'val')
        if os.path.exists(train_dir) and os.path.exists(val_dir):
            train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
            val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)
        else:
            # 从 train 文件夹划分验证集
            full_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
            train_size = int((1 - args.val_split) * len(full_dataset))
            val_size = len(full_dataset) - train_size
            train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
            print("验证集从训练集划分而来，注意验证集仍使用 train_transform（含增强），可能影响验证准确性。")

    # ---------- 限制样本数（随机子集）----------
    if args.max_train_samples is not None and args.max_train_samples < len(train_dataset):
        indices = torch.randperm(len(train_dataset))[:args.max_train_samples]
        train_dataset = Subset(train_dataset, indices)
        print(f"训练集限制为 {args.max_train_samples} 张图片，实际使用 {len(train_dataset)} 张")

    if args.max_val_samples is not None and args.max_val_samples < len(val_dataset):
        indices = torch.randperm(len(val_dataset))[:args.max_val_samples]
        val_dataset = Subset(val_dataset, indices)
        print(f"验证集限制为 {args.max_val_samples} 张图片，实际使用 {len(val_dataset)} 张")

    # ---------- 处理数据不平衡（兼容子集）----------
    if args.balanced:
        # 获取标签（兼容 Subset 和原始数据集）
        if args.dataset == 'cifar10':
            # CIFAR-10 数据集
            if hasattr(train_dataset, 'targets'):
                targets = train_dataset.targets
            else:
                # 如果是 Subset，从原始数据集中提取
                targets = [train_dataset.dataset.targets[i] for i in train_dataset.indices]
        else:
            # ImageFolder 数据集
            if hasattr(train_dataset, 'targets'):
                targets = train_dataset.targets
            elif isinstance(train_dataset, Subset):
                # 从 Subset 中提取（假设原始数据集有 targets 属性）
                targets = [train_dataset.dataset.targets[i] for i in train_dataset.indices]
            else:
                # 如果 random_split 产生的 Subset，可能无法直接获取 targets，这里简单处理为 None
                print("警告：无法获取训练集标签，跳过类别平衡处理。")
                targets = None

        if targets is not None:
            class_counts = np.bincount(targets)
            print(f"各类别样本数: {class_counts}")

            if args.balance_method == 'weight':
                # 方法1: 损失加权
                weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
                weights = weights / weights.sum()  # 可选归一化
                criterion = nn.CrossEntropyLoss(weight=weights.to(device))
                sampler = None  # 不使用 sampler
                print("使用加权损失函数")
            else:
                # 方法2: 重采样
                class_weights = 1. / class_counts
                sample_weights = class_weights[targets]
                sampler = torch.utils.data.WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
                criterion = nn.CrossEntropyLoss()  # 标准损失
                print("使用重采样器")
        else:
            # 无法获取标签时，回退到标准损失
            criterion = nn.CrossEntropyLoss()
            sampler = None
    else:
        criterion = nn.CrossEntropyLoss()
        sampler = None

    # ---------- DataLoader ----------
    if sampler:
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers)
    else:
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)

    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    print(f'训练集大小: {len(train_dataset)}，验证集大小: {len(val_dataset)}')

    # ---------- 初始化模型 ----------
    if args.model == 'resnet18':
        model = DogCatClassifier(num_classes=num_classes)
    else:
        model = SimpleCNN(num_classes=num_classes, input_size=image_size)
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    # ---------- 训练循环 ----------
    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = correct / total

        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_acc = val_correct / val_total
        print(f'Epoch {epoch}/{args.epochs} | Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f} | Val Acc: {val_acc:.4f}')

        scheduler.step()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_model.pth')
            print(f'保存最佳模型，验证准确率: {val_acc:.4f}')

    print(f'训练完成，最佳验证准确率: {best_val_acc:.4f}')