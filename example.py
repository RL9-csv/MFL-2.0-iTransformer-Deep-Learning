import torch

from model import ITransformer

torch.manual_seed(0)

batch, window, n_channels = 4, 10, 10
x = torch.randn(batch, window, n_channels)

model = ITransformer(window=window, n_channels=n_channels)
model.eval()

with torch.no_grad():
    pred = model(x)

n_params = sum(p.numel() for p in model.parameters())

print("입력 (샘플, 바, 센서):", tuple(x.shape))
print("예측 (샘플, 센서):", tuple(pred.shape))
print("파라미터 수:", f"{n_params:,}")
