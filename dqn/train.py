import json
import numpy as np
from pathlib import Path

from .cartpole import CartPole
from .mlp import QNet
from .replay import ReplayBuffer

def lr_at(ep):
    # steady learning while it explores, then a gentler rate once the
    # policy is close to balanced
    return 1e-3 if ep < 300 else 2.5e-4

def train(out_dir="assets", episodes=800, batch=64, gamma=0.99,
          target_sync=200, warmup=1000, seed=0, use_target=True, double=True,
          log=print):
    """Double DQN on CartPole.

    Three conventions that matter here: a step that hits the 500-step limit
    is a truncation, so the target still bootstraps through it, and only a
    real failure (pole drops or cart leaves the track) cuts the bootstrap;
    every step pays 1.0, matching the classic task definition; and the
    action in the target comes from the online net with the value taken
    from the target net, which is what tames the Q-value overestimation
    that otherwise keeps this task unsolved."""
    rng = np.random.default_rng(seed)
    q = QNet(4, 2, 128, seed=seed)
    target = QNet(4, 2, 128, seed=seed + 1)
    target.copy_from(q)
    buf = ReplayBuffer(50000, 4)
    eps_hi, eps_lo, eps_decay = 1.0, 0.01, 200.0
    total_steps, returns = 0, []
    env = CartPole(seed=seed)
    solved_at = None
    for ep in range(episodes):
        eps = max(eps_lo, eps_hi - (eps_hi - eps_lo) * ep / eps_decay)
        s = env.reset()
        ret = 0.0
        while True:
            if rng.random() < eps:
                a = int(rng.integers(2))
            else:
                a = int(np.argmax(q.forward(s[None, :])[0]))
            s2, _, done, failed = env.step(a)
            rew = 1.0
            buf.add(s, a, rew, s2, failed)
            ret += rew
            total_steps += 1
            s = s2
            if buf.size >= warmup:
                obs, act, rws, nxt, dnf = buf.sample(batch, rng)
                if use_target:
                    if double:
                        # Double DQN: the online net picks the action, the
                        # target net scores it
                        act_star = np.argmax(q.forward(nxt), axis=1)
                        next_v = target.forward(nxt)[np.arange(batch), act_star]
                    else:
                        next_v = target.forward(nxt).max(axis=1)
                else:
                    next_v = q.forward(nxt).max(axis=1)
                targets = rws + gamma * (1 - dnf) * next_v
                q.loss_and_grads(obs, act, targets)
                q.adam_step(q.grads(), lr_at(ep))
                if use_target and total_steps % target_sync == 0:
                    target.copy_from(q)
            if done:
                break
        returns.append(ret)
        if ep % 100 == 99:
            log(f"episode {ep + 1}: mean100 {np.mean(returns[-100:]):.0f}")
        if ep >= 99 and np.mean(returns[-100:]) >= 475.0 and solved_at is None:
            solved_at = ep + 1
            log(f"solved at episode {ep + 1} (mean100 >= 475)")
            break
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    mean100 = float(np.mean(returns[-100:]))
    gmean, gstd = CartPole(seed=0).run_greedy(q)
    result = {"episodes_trained": len(returns), "steps": total_steps,
              "solved_at_episode": solved_at, "final_mean100": round(mean100, 2),
              "greedy_eval_mean": round(gmean, 2), "greedy_eval_std": round(gstd, 2),
              "use_target": use_target, "double": double}
    (out / "results.json").write_text(json.dumps(result, indent=2))
    np.savez(out / "q_net.npz", **dict(zip(
        ["W1", "b1", "W2", "b2", "W3", "b3"], q.params)))
    np.save(out / "returns.npy", np.array(returns))
    return q, result, returns

def ablation(episodes=300, seed=7, log=print):
    """Same recipe with the target network off (plain max bootstrap): the
    instability comparison."""
    _, result, returns = train(episodes=episodes, seed=seed, use_target=False,
                               out_dir="/tmp/dqn_ablation", log=log)
    return result, returns

if __name__ == "__main__":
    train()
