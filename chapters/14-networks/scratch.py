"""Chapter 14: networks and their gradients, first by hand and then with PyTorch.   python scratch.py"""
import math

import numpy as np
import torch
from torch import nn


# ---------------------------------------------------------------- the curve to learn
def dust(x):
    """Dust along a corridor from 0 to 1: a gentle slope, and a narrow heap in front of the door."""
    return 0.5 * x + np.exp(-((x - 0.7) / 0.05) ** 2)


# ---------------------------------------------------------------- a network without a library
def relu(z):
    return np.maximum(z, 0)


def forward(x, w, b, a, c):
    """x is one number. w and b belong to the hidden units, a and c to the output."""
    hidden = relu(w * x + b)
    return a @ hidden + c


# ---------------------------------------------------------------- slopes, computed backwards
class Value:
    """A number that remembers what it was computed from."""

    def __init__(self, data, parents=()):
        self.data = data
        self.parents = parents                        # pairs (value, local slope)
        self.grad = 0.0

    def __add__(self, other):
        return Value(self.data + other.data, [(self, 1.0), (other, 1.0)])

    def __mul__(self, other):
        return Value(self.data * other.data, [(self, other.data), (other, self.data)])

    def apply(self, value, slope):
        """Any function of one number, given its value and its slope here."""
        return Value(value, [(self, slope)])

    def relu(self):
        return self.apply(max(self.data, 0.0), float(self.data > 0))

    def backward(self):
        order, seen = [], set()

        def visit(node):
            if node not in seen:
                seen.add(node)
                for parent, _ in node.parents:
                    visit(parent)
                order.append(node)

        visit(self)
        self.grad += 1.0
        for node in reversed(order):                  # a node comes after everything that uses it
            for parent, slope in node.parents:
                parent.grad += node.grad * slope


# ---------------------------------------------------------------- the same with PyTorch
def make_net(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, outputs))


def fit(net, x, y, steps, lr=0.01, batch=32, seed=0):
    """Lower the squared error on random minibatches. x and y have one row per example."""
    pick = torch.Generator().manual_seed(seed)
    optimiser = torch.optim.Adam(net.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        rows = torch.randint(len(x), (batch,), generator=pick)
        loss = ((net(x[rows]) - y[rows]) ** 2).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
    return losses


class Adam:
    """The optimiser of the last function, written out."""

    def __init__(self, params, lr=0.001, b1=0.9, b2=0.999, eps=1e-8):
        self.params, self.lr, self.b1, self.b2, self.eps = list(params), lr, b1, b2, eps
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    @torch.no_grad()
    def step(self):
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            m += (1 - self.b1) * (p.grad - m)                       # running average of the slope
            v += (1 - self.b2) * (p.grad ** 2 - v)                  # and of its square
            m_hat, v_hat = m / (1 - self.b1 ** self.t), v / (1 - self.b2 ** self.t)
            p -= self.lr * m_hat / (v_hat.sqrt() + self.eps)


# ---------------------------------------------------------------- hand-made bends, for comparison
def fixed_bends(x, y, count):
    """The best sum of a line and `count` evenly spaced bends. Returns the predictions at x."""
    F = np.column_stack([np.ones_like(x), x] + [relu(x - c) for c in np.linspace(0, 1, count + 1)[1:-1]])
    return F @ np.linalg.lstsq(F, y, rcond=None)[0]


def curve_data(points=512):
    x = np.linspace(0, 1, points)
    return torch.tensor(x, dtype=torch.float32)[:, None], torch.tensor(dust(x), dtype=torch.float32)[:, None]


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("three units at 0.6:", forward(0.6, np.array([1.0, 1, 1]), np.array([0, -0.2, -0.5]), np.array([1.0, -2, 4]), 0.0))

    x, w1, w2, t = Value(2.0), Value(0.5), Value(3.0), Value(-1.0)
    error = w2 * (w1 * x).relu() + t
    loss = error * error
    loss.backward()
    print(f"loss {loss.data}, slope of w2 {w2.grad}, slope of w1 {w1.grad}")

    a = Value(3.0)
    (a * a + a).backward()
    print("a fork, a * a + a at 3:", a.grad)

    w1, w2 = torch.tensor(0.5, requires_grad=True), torch.tensor(3.0, requires_grad=True)
    loss = (w2 * torch.relu(w1 * 2) - 1) ** 2
    loss.backward()
    print("PyTorch:", w2.grad.item(), w1.grad.item())

    torch.manual_seed(0)
    net, (x, y) = make_net(1, 32, 1), curve_data()
    print("weights:", sum(p.numel() for p in net.parameters()))
    losses = fit(net, x, y, 3000)
    print(f"mean squared error {np.mean(losses[:10]):.3f} at first, {np.mean(losses[-100:]):.5f} after 3000 steps")
    print(f"33 evenly spaced bends: {np.mean((fixed_bends(x.numpy()[:, 0].astype(float), y.numpy()[:, 0], 33) - y.numpy()[:, 0]) ** 2):.5f}")
