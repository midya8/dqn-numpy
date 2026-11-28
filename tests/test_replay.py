import numpy as np
from dqn.replay import ReplayBuffer

def test_fifo_wraparound():
    buf = ReplayBuffer(8, 2)
    for i in range(10):
        buf.add(np.full(2, i), i % 2, float(i), np.full(2, i + 1), i % 3 == 0)
    assert buf.size == 8
    # oldest two entries were overwritten by items 8 and 9
    held = sorted(buf.obs[: buf.size, 0].astype(int))
    assert held == [2, 3, 4, 5, 6, 7, 8, 9]

def test_sample_matches_storage():
    buf = ReplayBuffer(16, 3)
    rng = np.random.default_rng(1)
    for i in range(16):
        buf.add(rng.normal(size=3), i % 2, float(i), rng.normal(size=3), False)
    obs, act, rew, nxt, dnf = buf.sample(4, np.random.default_rng(2))
    for o, a, r, n, d in zip(obs, act, rew, nxt, dnf):
        i = int(o[0] * 0)  # find by matching rew
        hits = np.where(buf.rew[: buf.size] == r)[0]
        assert len(hits) == 1
        i = int(hits[0])
        assert np.allclose(o, buf.obs[i]) and a == buf.act[i]
        assert np.allclose(n, buf.next_obs[i]) and d == buf.done[i]
