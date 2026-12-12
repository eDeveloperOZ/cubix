"""MLX behavior cloning. The same feedback network is applied to every joint."""

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim


def network(seed):
    if not mx.metal.is_available():
        raise RuntimeError("Cubix training and inference require a Metal GPU")
    mx.set_default_device(mx.gpu)
    mx.random.seed(seed)
    # Odd symmetry maps zero error to zero movement, including after training.
    return nn.Sequential(
        nn.Linear(1, 16, bias=False), nn.Tanh(), nn.Linear(16, 1, bias=False), nn.Tanh()
    )


def train(data, scale, output, seed=0, steps=300):
    model = network(seed)
    optimizer = optim.Adam(learning_rate=0.01)
    q = mx.array(data["q"][:-1])
    x = ((mx.array(data["goal"]) - q) / scale).reshape(-1, 1)
    y = ((mx.array(data["action"]) - q) / scale).reshape(-1, 1)
    mx.eval(x, y)
    if not mx.isfinite(x).all().item() or not mx.isfinite(y).all().item():
        raise ValueError("Non-finite demonstration")

    # Sample from all episodes, including early large errors.
    def loss(net, i):
        return mx.mean(mx.square(net(x[i]) - y[i]))

    grad = nn.value_and_grad(model, loss)
    initial = loss(model, slice(None)).item()
    for _ in range(steps):
        _, gradients = grad(model, mx.random.randint(0, x.shape[0], (1024,)))
        optimizer.update(model, gradients)
        mx.eval(model.parameters(), optimizer.state)
    final = loss(model, slice(None)).item()
    if not np.isfinite(final) or final >= initial:
        raise RuntimeError("Optimization failed to reduce training error")
    model.save_weights(str(output))
    return {
        "device": str(mx.default_device()),
        "initial_mse": initial,
        "final_mse": final,
    }


def load(path, scale):
    model = network(0)
    model.load_weights(str(path))
    model.eval()
    mx.eval(model.parameters())

    def policy(q, goals):
        state = q if isinstance(q, mx.array) else mx.array(q)
        goal = goals if isinstance(goals, mx.array) else mx.array(goals)
        error = (goal - state) / scale
        targets = state + scale * model(error[..., None]).squeeze(-1)
        return targets

    return policy
