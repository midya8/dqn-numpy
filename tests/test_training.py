import numpy as np
from dqn.cartpole import CartPole
from dqn.mlp import QNet

def test_training_reduces_td_error_on_fixed_batch():
    from dqn.replay import ReplayBuffer
    r = np.random.default_rng(5)
    q = QNet(4, 2, 32, seed=2)
    buf = ReplayBuffer(2000, 4)
    for _ in range(500):
        s = r.normal(size=4)
        buf.add(s, int(r.integers(2)), float(r.integers(2)), r.normal(size=4), False)
    obs, act, rew, nxt, dnf = buf.sample(128, r)
    targets = rew + 0.99 * (1 - dnf) * q.forward(nxt).max(axis=1)
    first = q.loss_and_grads(obs, act, targets)
    for _ in range(500):
        q.loss_and_grads(obs, act, targets)
        q.adam_step(q.grads(), 3e-3)
    last = q.loss_and_grads(obs, act, targets)
    assert last < 0.05 * first

def test_greedy_policy_is_deterministic():
    q = QNet(4, 2, 8, seed=4)
    s = np.random.default_rng(0).normal(size=(1, 4))
    assert np.array_equal(q.forward(s), q.forward(s))
