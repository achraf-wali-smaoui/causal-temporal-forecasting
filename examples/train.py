"""Train on a generated series and compare against last-value persistence."""

import numpy as np
import torch
from causal_forecasting import Forecaster, chronological_windows, fit_standardizer

torch.set_num_threads(1)
torch.manual_seed(7)
rng = np.random.default_rng(7)
t = np.arange(420)
raw = np.sin(t / 17) + 0.1 * rng.normal(size=t.size)
mean, scale = fit_standardizer(raw[:300])
values = (raw - mean) / scale
x, y = chronological_windows(values, 24, 24, 300)
xv, yv = chronological_windows(values, 24, 300, 420)
model = Forecaster()
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
tx, ty = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
model.train()
for _ in range(100):
    optimizer.zero_grad()
    loss = ((model(tx) - ty) ** 2).mean()
    loss.backward()
    optimizer.step()
model.eval()
with torch.no_grad():
    prediction = model(torch.tensor(xv, dtype=torch.float32)).numpy()
print(f"synthetic held-out MAE: model={np.mean(np.abs(prediction-yv))*scale:.4f}; "
      f"persistence={np.mean(np.abs(xv[:, -1, 0]-yv))*scale:.4f}")
