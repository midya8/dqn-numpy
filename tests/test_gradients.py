import numpy as np
from dqn.mlp import QNet

def test_dqn_loss_gradients_finite_differences():
    r = np.random.default_rng(3)
    net = QNet(4, 2, 8, seed=0)
    x = r.normal(size=(5, 4))
    act = np.array([0, 1, 0, 1, 1])
    tgt = r.normal(size=5)
    net.loss_and_grads(x, act, tgt)
    analytic = net.grads()
    eps = 1e-6
    for p, g in zip(net.params, analytic):
        p = p.ravel()
        g = g.ravel()
        for idx in r.choice(p.size, size=min(40, p.size), replace=False):
            old = p[idx]
            p[idx] = old + eps
            lp = net.loss_and_grads(x, act, tgt)
            p[idx] = old - eps
            lm = net.loss_and_grads(x, act, tgt)
            p[idx] = old
            num = (lp - lm) / (2 * eps)
            assert abs(num - g[idx]) < 1e-5 * max(1.0, abs(num)), (num, g[idx])

def test_untouched_action_head_gets_no_gradient():
    net = QNet(4, 2, 8, seed=1)
    x = np.random.default_rng(0).normal(size=(3, 4))
    net.loss_and_grads(x, np.array([1, 1, 1]), np.zeros(3))
    # the b3 gradient must be zero on the head that was never selected
    assert net.grads()[5][0] == 0.0
