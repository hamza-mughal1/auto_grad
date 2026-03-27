# auto_grad

A tiny from-scratch **automatic differentiation** engine and a small **MLP** on top of it. For learning and experimenting because I was getting bored :) Last time I built a NN from scratch I used JAX, so I thought: let’s build the autograd too.

## What this is

- **`engine/`** — `GradScalar` values, basic ops (`+`, `*`, `relu`, `sigmoid`, …), and `backward()` to walk the graph and fill in gradients.
- **`models/`** — A plain `MLP` trained with plain SGD: forward pass, loss, backward, weight update. No batches, no GPU, no drama. (Wanted to keep things simple.)
- **`visualizers/`** — Optional HTML graphs of the network / last trace (uses **pyvis**).

## How it works (short version)

1. Each operation builds a little graph: who depends on whom.
2. You compute a scalar loss at the end.
3. `backward()` runs reverse-mode autodiff so every parameter gets a `grad`.
4. We nudge weights with something like `w -= lr * grad` and repeat until the loss stops embarrassing itself.

That’s it. That’s all I managed in a free Friday evening.

## Run it

You’ll want **Python 3** and **NumPy**. For the trace HTML after training, install **pyvis** too.

```bash
pip install numpy pyvis
python main.py
```

You should see loss prints, a `computation_graph.html` (from the last backward pass), and whatever metrics `main.py` prints (accuracy, sample predictions, that sort of thing).

## Screenshots

**Last backward trace (computation graph)**

![Backward trace from a training step](/screenshot-1.png)

**Network layout**

![MLP as a graph](/screenshot-2.png)

---

*If something breaks, blame the learning rate. It’s always the learning rate.*

**Future work:** a NumPy-backed tensor engine so this stops training like it’s 1998, and maybe CUDA kernels if I’m feeling brave.
