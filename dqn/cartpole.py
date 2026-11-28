import numpy as np

class CartPole:
    """CartPole from the equations of motion (Barto, Sutton and Anderson's
    pole-balancing model, same constants as the classic control task)."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masscart + self.masspole
        self.length = 0.5          # half the pole's length
        self.polemass_length = self.masspole * self.length
        self.force_mag = 10.0
        self.tau = 0.02
        self.x_threshold = 2.4
        self.theta_threshold = 12 * 2 * np.pi / 360
        self.reset()

    def reset(self):
        self.state = self.rng.uniform(-0.05, 0.05, size=4)
        self.steps = 0
        return self.state.copy()

    def step(self, action):
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if action == 1 else -self.force_mag
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        temp = (force + self.polemass_length * theta_dot ** 2 * sin_t) / self.total_mass
        theta_acc = (self.gravity * sin_t - cos_t * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * cos_t ** 2 / self.total_mass))
        x_acc = temp - self.polemass_length * theta_acc * cos_t / self.total_mass
        x = x + self.tau * x_dot
        x_dot = x_dot + self.tau * x_acc
        theta = theta + self.tau * theta_dot
        theta_dot = theta_dot + self.tau * theta_acc
        self.state = np.array([x, x_dot, theta, theta_dot])
        self.steps += 1
        failed = (abs(x) > self.x_threshold or abs(theta) > self.theta_threshold)
        done = failed or self.steps >= 500
        reward = 0.0 if failed else 1.0
        return self.state.copy(), reward, done, failed

    def run_greedy(self, qnet, episodes=100, seed=12345):
        """Mean return of the greedy policy over fresh episodes."""
        rng = np.random.default_rng(seed)
        rets = []
        for _ in range(episodes):
            env = CartPole(seed=int(rng.integers(1 << 31)))
            s, total = env.reset(), 0.0
            while True:
                a = int(np.argmax(qnet.forward(s[None, :])[0]))
                s, r, done, _ = env.step(a)
                total += r
                if done:
                    break
            rets.append(total)
        return float(np.mean(rets)), float(np.std(rets))
