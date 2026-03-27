import numpy as np

from models.mlp import MLP

rng = np.random.default_rng(42)
n = 64
features = rng.uniform(0.0, 1.0, size=(n, 2))
x = features.tolist()
# Label 1 when the point lies above the diagonal (feature sum > 1); 0 otherwise.
y = (features.sum(axis=1) > 1.0).astype(float).tolist()

model = MLP(2, [32, 16], 1, ["relu", "relu", "sigmoid"])

model.train(x, y, epochs=100, learning_rate=0.05, loss_function="cross_entropy")

pred = model.predict(x)
correct = sum(1 for p, t in zip(pred, y) if p == t)
print(f"dataset size: {n}")
print(f"training accuracy: {correct / n:.3f}")
print("sample (first 10 labels vs pred):", list(zip(y[:10], pred[:10])))
