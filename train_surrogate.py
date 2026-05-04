import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
data = np.loadtxt("cfd_dataset.csv",delimiter=",",skiprows=1)

X_np = data[:,0:1]
Y_np = data[:,1:2]

X_train, X_test, Y_train, Y_test = train_test_split(
    X_np, Y_np, test_size=0.2, random_state=42
)

X_train = torch.tensor(X_train, dtype=torch.float32)
Y_train = torch.tensor(Y_train, dtype=torch.float32)

X_test = torch.tensor(X_test, dtype=torch.float32)
Y_test = torch.tensor(Y_test, dtype=torch.float32)
X_mean = X_train.mean()
X_std = X_train.std()

Y_mean = Y_train.mean()
Y_std = Y_train.std()
X_test_original = X_test.clone()
X_train = (X_train - X_mean) / X_std
X_test = (X_test - X_mean) / X_std

Y_train = (Y_train - Y_mean) / Y_std
Y_test = (Y_test - Y_mean) / Y_std
model = nn.Sequential(
    nn.Linear(1,64),
    nn.Tanh(),
    nn.Linear(64,64),
    nn.Tanh(),
    nn.Linear(64,1)
)

optimizer = torch.optim.Adam(model.parameters(),lr=1e-3)
loss_history = []
for epoch in range(3000):

    pred = model(X_train)
    loss = ((pred - Y_train)**2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    loss_history.append(loss.item())
    if epoch % 500 == 0:
        print("epoch",epoch,"loss",loss.item())
model.eval()

with torch.no_grad():
    Y_pred = model(X_test).numpy()
    Y_pred = Y_pred * Y_std.numpy() + Y_mean.numpy()
    Y_true = Y_test.numpy() * Y_std.numpy() + Y_mean.numpy()

plt.figure()
plt.scatter(Y_true, Y_pred)

plt.plot(
    [Y_true.min(), Y_true.max()],
    [Y_true.min(), Y_true.max()],
    'r--'
)

plt.xlabel("Actual Drag")
plt.ylabel("Predicted Drag")
plt.title("Actual vs Predicted")

plt.savefig("actual_vs_predicted.png", dpi=300)
plt.close()
plt.figure()
plt.plot(loss_history)

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Training Loss")

plt.savefig("loss_curve.png", dpi=300)
plt.close()
errors = Y_true - Y_pred

plt.figure()
plt.hist(errors, bins=20)

plt.xlabel("Error")
plt.ylabel("Frequency")
plt.title("Error Distribution")

plt.savefig("error_histogram.png", dpi=300)
plt.close()
plt.figure()
plt.scatter(X_test_original.numpy(), errors)

plt.axhline(0, linestyle='--')

plt.xlabel("Radius")
plt.ylabel("Error")
plt.title("Residual Plot")

plt.savefig("residual_plot.png", dpi=300)
plt.close()
mse = mean_squared_error(Y_true, Y_pred)
r2 = r2_score(Y_true, Y_pred)

print("\nEvaluation Metrics:")
print("MSE:", mse)
print("R2:", r2)

torch.save({
    "model": model,
    "X_mean": X_mean,
    "X_std": X_std,
    "Y_mean": Y_mean,
    "Y_std": Y_std
}, "surrogate_model.pt")
print("\nModel saved as surrogate_model.pt")