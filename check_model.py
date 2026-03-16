import torch
state = torch.load('best_model.pth', map_location='cpu')
print("分类器权重形状:", state['classifier.4.weight'].shape)