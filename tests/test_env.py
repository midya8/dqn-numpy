import numpy as np
from dqn.cartpole import CartPole

def simple_controller(env):
    """Bang-bang on the pole angle; the original 1960s balancing heuristic."""
    env.reset()
    total = 0
    while True:
        x, x_dot, theta, theta_dot = env.state
        a = 1 if (theta + 0.1 * theta_dot) > 0 else 0
        s, r, done, failed = env.step(a)
        total += r
        if done:
            break
    return total

def test_bang_bang_controller_survives_500_steps():
    for seed in range(5):
        assert simple_controller(CartPole(seed=seed)) == 500

def test_reward_and_termination():
    env = CartPole(seed=1)
    env.reset()
    env.state = np.array([2.5, 0.0, 0.0, 0.0])  # beyond the x threshold
    s, r, done, failed = env.step(0)
    assert failed and done and r == 0.0

def test_time_limit_is_truncation_not_failure():
    env = CartPole(seed=2)
    env.reset()
    env.state = np.array([0.0, 0.0, 0.0, 0.0])
    s, r, done, failed = env.step(0)
    env.steps = 499
    s, r, done, failed = env.step(0)
    assert done and not failed and r == 1.0
