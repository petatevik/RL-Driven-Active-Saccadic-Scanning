import os
import random
from collections import defaultdict
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# 1. CUSTOM GYMNASIUM ENVIRONMENT (STAGE 1)
# ==========================================
class SaccadicGridEnv(gym.Env):
    """
    8x8 Gridworld simulating Hemianopia (columns 0..3 are masked/blind).
    A 3-cell target (Class 0: Horizontal, Class 1: Vertical) is hidden in the blind hemifield.
    State s_t = (fovea_x, fovea_y, discovered_target_bits, class_hint)
    """

    def __init__(self, grid_size=8, max_steps=25):
        super().__init__()
        self.grid_size = grid_size
        self.max_steps = max_steps
        # Actions: 0:Up, 1:Down, 2:Left, 3:Right, 4:JumpLeft, 5:Predict_0, 6:Predict_1
        self.action_space = spaces.Discrete(7)
        self.observation_space = spaces.Tuple((spaces.Discrete(grid_size), spaces.Discrete(grid_size), spaces.Discrete(8), spaces.Discrete(3)))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        # Start fovea in the healthy right hemifield
        self.fx, self.fy = 6, 4
        self.target_class = int(self.np_random.integers(0, 2))

        # Place a 3-pixel pattern inside the blind left hemifield (cols 0..3)
        self.target_cells = []
        if self.target_class == 0:  # Horizontal line
            r = int(self.np_random.integers(1, 7))
            c = int(self.np_random.integers(0, 2))
            self.target_cells = [(r, c), (r, c + 1), (r, c + 2)]
        else:  # Vertical line
            r = int(self.np_random.integers(1, 5))
            c = int(self.np_random.integers(0, 4))
            self.target_cells = [(r, c), (r + 1, c), (r + 2, c)]

        self.visited_mask = np.zeros((self.grid_size, self.grid_size), dtype=int)
        self.discovered_bits = 0  # 3-bit integer tracking which target pixels were seen
        self._sense_fovea()
        return self._get_state(), {}

    def _sense_fovea(self):
        # 3x3 foveal window around (fx, fy)
        info_gain = 0
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                nx, ny = self.fx + dx, self.fy + dy
                if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                    # Reward uncovering unseen pixels in the blind hemifield (cols < 4)
                    if ny < 4 and self.visited_mask[nx, ny] == 0:
                        info_gain += 1
                    self.visited_mask[nx, ny] = 1
                    if (nx, ny) in self.target_cells:
                        idx = self.target_cells.index((nx, ny))
                        self.discovered_bits |= (1 << idx)
        return info_gain

    def _get_state(self):
        # Compact discrete state encoding (fovea pos + discovered pattern bits + orientation hint)
        return (
            self.fx,
            self.fy,
            self.discovered_bits,
            self.target_class if bin(self.discovered_bits).count("1") >= 2 else 2,
        )

    def step(self, action):
        self.steps += 1
        c_step = 0.2  # Energetic penalty per saccade

        # Terminal classification actions (require uncovering >= 2 cells of the bar)
        if action in [5, 6]:
            predicted_class = action - 5
            if predicted_class == self.target_class and bin(self.discovered_bits).count("1") >= 2:
                reward = 10.0 - c_step
            else:
                reward = -5.0 - c_step
            return self._get_state(), reward, True, False, {}

        # Movement actions (Saccades)
        moves = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1), 4: (0, -3)}
        dx, dy = moves[action]
        self.fx = int(np.clip(self.fx + dx, 0, self.grid_size - 1))
        self.fy = int(np.clip(self.fy + dy, 0, self.grid_size - 1))

        new_blind_pixels = self._sense_fovea()
        # Delta_I exploration bonus (+0.5 scaled by new blind pixels uncovered)
        delta_I = 0.5 * (new_blind_pixels / 9.0)
        reward = delta_I - c_step

        truncated = self.steps >= self.max_steps
        if truncated:
            reward -= 5.0
        return self._get_state(), reward, False, truncated, {}


# ==========================================
# 2. TABULAR ALGORITHMS (SARSA, Q-LEARNING, STOCHASTIC DYNA-Q)
# ==========================================
def epsilon_greedy(Q, state, n_actions, eps):
    if random.random() < eps:
        return random.randint(0, n_actions - 1)
    q_vals = [Q[(state, a)] for a in range(n_actions)]
    return int(np.argmax(q_vals))


def train_agent(method="q_learning", episodes=600, alpha=0.15, gamma=0.95, eps=0.1, planning_steps=15, seed=None):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    env = SaccadicGridEnv()
    Q = defaultdict(float)
    model = defaultdict(list)  # Empirical stochastic transition buffer for Dyna-Q
    rewards_history = []

    for ep in range(episodes):
        s, _ = env.reset(seed=(seed * 10000 + ep) if seed is not None else None)
        current_eps = max(0.02, eps * (1.0 - 0.5 * (ep / episodes)))
        a = epsilon_greedy(Q, s, env.action_space.n, current_eps)
        ep_reward = 0.0
        done = False

        while not done:
            if method == "sarsa":
                s_next, r, term, trunc, _ = env.step(a)
                done = term or trunc
                a_next = epsilon_greedy(Q, s_next, env.action_space.n, current_eps)
                target = r if term else r + gamma * Q[(s_next, a_next)]
                Q[(s, a)] += alpha * (target - Q[(s, a)])
                s, a = s_next, a_next
            else:
                a = epsilon_greedy(Q, s, env.action_space.n, current_eps)
                s_next, r, term, trunc, _ = env.step(a)
                done = term or trunc
                max_next_q = 0.0 if term else max(Q[(s_next, ap)] for ap in range(env.action_space.n))
                Q[(s, a)] += alpha * (r + gamma * max_next_q - Q[(s, a)])

                # Expected-value stochastic Dyna-Q planning over observed transition distribution
                if method == "dyna_q":
                    outcomes = model[(s, a)]
                    outcomes.append((r, s_next, term))
                    if len(outcomes) > 40:
                        outcomes.pop(0)

                    if len(model) >= 15:
                        keys = list(model.keys())
                        for _ in range(planning_steps):
                            s_sim, a_sim = random.choice(keys)
                            obs_list = model[(s_sim, a_sim)]
                            expected_target = sum(
                                r_sim if term_sim else r_sim + gamma * max(Q[(s_next_sim, ap)] for ap in range(env.action_space.n))
                                for r_sim, s_next_sim, term_sim in obs_list
                            ) / len(obs_list)
                            Q[(s_sim, a_sim)] += (alpha * 0.4) * (expected_target - Q[(s_sim, a_sim)])
                s = s_next
            ep_reward += r
        rewards_history.append(ep_reward)
    return rewards_history


# ==========================================
# 3. BENCHMARK COMPARISON PLOT
# ==========================================
if __name__ == "__main__":
    project_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(project_dir, "generated")
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "stage1_benchmark.png")

    configs = [
        ("dyna_q", "Dyna-Q (Model-Based, n=15)", "#16a34a", "-"),
        ("q_learning", "Q-Learning (Off-Policy)", "#ea580c", "--"),
        ("sarsa", "SARSA (On-Policy)", "#2563eb", "-"),
    ]

    plt.figure(figsize=(9.0, 5.0), dpi=200)
    window = 20
    kernel = np.ones(window) / window

    for method, label, color, linestyle in configs:
        runs = np.array([
            train_agent(method=method, episodes=600, alpha=0.15, gamma=0.95, eps=0.15, planning_steps=15, seed=sd)
            for sd in range(15)
        ])
        mean_curve = np.convolve(runs.mean(axis=0), kernel, mode="valid")
        std_curve = np.convolve(runs.std(axis=0), kernel, mode="valid")
        x_vals = np.arange(window - 1, 600)

        plt.plot(x_vals, mean_curve, label=f"{label} [Final: {mean_curve[-1]:+.2f}]",
                 color=color, linestyle=linestyle, linewidth=2.2)
        plt.fill_between(x_vals, mean_curve - 0.3 * std_curve, mean_curve + 0.3 * std_curve,
                         color=color, alpha=0.12)

    plt.title("Stage 1: Tabular Saccadic Control (15-Seed Mean: Dyna-Q vs Q-Learning vs SARSA)",
              fontsize=12, fontweight="bold")
    plt.xlabel("Training Episodes", fontsize=10.5, fontweight="bold")
    plt.ylabel("Smoothed Episode Return", fontsize=10.5, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.gca().spines["top"].set_visible(False)
    plt.gca().spines["right"].set_visible(False)
    plt.legend(loc="lower right", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved Stage 1 comparison graph to: {out_path}")