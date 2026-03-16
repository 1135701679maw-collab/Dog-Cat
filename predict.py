import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import os
import pandas as pd
from PIL import Image
from model import DogCatClassifier   # 改为导入 DogCatClassifier

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_dir = 'dataset/test'
    model_path = 'best_model.pth'
    image_size = 224   # 注意：ResNet 也需要 224x224 输入
    batch_size = 32

    test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    class TestDataset(torch.utils.data.Dataset):
        def __init__(self, root, transform=None):
            self.root = root
            self.transform = transform
            self.images = sorted([f for f in os.listdir(root) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])

        def __len__(self):
            return len(self.images)

        def __getitem__(self, idx):
            img_name = self.images[idx]
            img_path = os.path.join(self.root, img_name)
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, img_name

    test_dataset = TestDataset(test_dir, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # 使用 DogCatClassifier 加载权重
    model = DogCatClassifier(num_classes=2)   # 注意这里
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    all_preds = []
    all_ids = []
    with torch.no_grad():
        for inputs, img_names in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_ids.extend(img_names)

    df = pd.DataFrame({'ID': all_ids, 'label': all_preds})
    df.to_csv('submission.csv', index=False)
    print('预测完成，结果已保存至 submission.csv')