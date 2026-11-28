# dqn-numpy

Double DQN on CartPole from scratch in pure NumPy. The Q-network is a two-hidden-layer MLP with hand-written backprop; NumPy supplies the arrays, nothing here is an RL framework.

The pole is integrated from the equations of motion, the replay buffer is a plain ring of arrays, and the gradients come from differentiating the Bellman loss by hand: the loss touches only the selected action's head, so the output-layer gradient is zeroed everywhere else.

## Results

| run | episodes to solve (mean100 >= 475) | greedy eval, 100 fresh episodes |
| --- | --- | --- |
| double DQN, target network | 389 | 500.0 +/- 0.0 |
| same recipe, no target network | never, stuck near 264 at episode 300 | 8.3 +/- 0.7 |

The second row is the point of the repo. With plain max bootstrapping the Q values chase each other upward and the policy collapses: the same hyperparameters, the same network, the same replay, and the greedy policy fails after about 8 steps. Turning on the target network (with the online net picking the action for the target, which is the Double DQN half) takes the same recipe to a perfect 500 on every fresh evaluation episode.

![Learning curves with and without the target network](assets/learning_curve.png)

## Conventions that mattered

CartPole-v1's 500-step limit is a truncation, not a failure. Bootstrapping cuts only when the pole actually drops or the cart leaves the track; a target that treats the time limit as terminal quietly under-counts the value of surviving. Every step pays 1.0, matching the classic task definition.

Runs are seed-sensitive: two probe runs with different seeds solved at episodes 447 and 524, the shipped run at 389. And the published numbers need `OPENBLAS_NUM_THREADS=1`: with more threads the reduction order changes and the run lands somewhere else entirely, as it does for any float-reduction-sensitive training loop.

## Tests

Nine tests, run in CI on Python 3.10 and 3.11: finite-difference gradient checks on the DQN loss (sampled indices across every parameter), the untouched-action head carrying exactly zero gradient, replay FIFO wraparound and sample fidelity, a bang-bang controller surviving 500 steps as an environment sanity check, both termination conventions, TD error falling on a fixed batch, and greedy-policy determinism.

```sh
python -m pip install -e .
OPENBLAS_NUM_THREADS=1 python -m pytest tests/ -q
```

## Reproducing the run

```sh
OPENBLAS_NUM_THREADS=1 python -m dqn.train          # retrains from seed 0
python examples/make_figure.py                      # rebuilds the figure
```

A full run takes about four minutes on one CPU core. The trained network ships as `assets/q_net.npz`, the episode returns and both result files sit next to it.
