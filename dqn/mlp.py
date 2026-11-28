import numpy as np

class QNet:
    """Two-hidden-layer MLP with hand-written backprop for the DQN loss.

    The loss touches only the selected actions' heads, so the output-layer
    gradient is the zeroed-out delta: dL/dz_out = 2 (q - y) on the taken
    action, 0 elsewhere."""

    def __init__(self, obs_dim, n_actions, hidden, seed=0):
        r = np.random.default_rng(seed)
        self.W1 = r.normal(0, np.sqrt(2.0 / obs_dim), (obs_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = r.normal(0, np.sqrt(2.0 / hidden), (hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.W3 = r.normal(0, np.sqrt(2.0 / hidden), (hidden, n_actions))
        self.b3 = np.zeros(n_actions)
        self.params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x):
        self.x = x
        self.z1 = x @ self.W1 + self.b1
        self.a1 = np.maximum(self.z1, 0.0)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = np.maximum(self.z2, 0.0)
        return self.a2 @ self.W3 + self.b3

    def loss_and_grads(self, x, actions, targets, huber=False):
        q = self.forward(x)
        n = x.shape[0]
        sel = q[np.arange(n), actions]
        diff = sel - targets
        if huber:
            loss = float(np.mean(np.where(np.abs(diff) <= 1,
                                          0.5 * diff ** 2, np.abs(diff) - 0.5)))
            dsel = np.clip(diff, -1.0, 1.0)
        else:
            loss = float(np.mean(diff ** 2))
            dsel = 2.0 * diff
        dq = np.zeros_like(q)
        dq[np.arange(n), actions] = dsel / n
        self.dW3 = self.a2.T @ dq
        self.db3 = dq.sum(axis=0)
        da2 = dq @ self.W3.T
        dz2 = da2 * (self.z2 > 0)
        self.dW2 = self.a1.T @ dz2
        self.db2 = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (self.z1 > 0)
        self.dW1 = x.T @ dz1
        self.db1 = dz1.sum(axis=0)
        return loss

    def grads(self):
        return [self.dW1, self.db1, self.dW2, self.db2, self.dW3, self.db3]

    def adam_step(self, grads, lr, betas=(0.9, 0.999), eps=1e-8):
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= betas[0]; m += (1 - betas[0]) * g
            v *= betas[1]; v += (1 - betas[1]) * g * g
            mh = m / (1 - betas[0] ** self.t)
            vh = v / (1 - betas[1] ** self.t)
            p -= lr * mh / (np.sqrt(vh) + eps)

    def copy_from(self, other):
        for p, q in zip(self.params, other.params):
            p[...] = q

    def soft_update(self, other, tau):
        for p, q in zip(self.params, other.params):
            p *= (1 - tau)
            p += tau * q
