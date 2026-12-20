import os
import random
from collections import deque
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


# ==========================================
# 1. HEMIANOPIA MNIST ENVIRONMENT (STAGE 2)
# ==========================================
class ActiveMNISTEnv(gym.Env):
    def __init__(self, patch_size=8, max_steps=10, data_root="./data"):
        super().__init__()
        self.patch_size = patch_size
        self.max_steps = max_steps
        # Load MNIST digits (0..4 for fast training in class demo)
        mnist = datasets.MNIST(root=data_root, train=True, download=True, transform=transforms.ToTensor())
        idx = mnist.targets < 5
        self.images = mnist.data[idx].numpy().astype(np.float32) / 255.0
        self.labels = mnist.targets[idx].numpy()

        # Actions: 0:Up, 1:Down, 2:Left, 3:Right, 4..8: Classify Digit 0..4
        self.action_space = spaces.Discrete(9)
        # Observation: 3 channels of 28x28 (Revealed Image, Memory Mask M_t, Fovea Map p_t)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(3, 28, 28), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        idx = self.np_random.integers(0, len(self.images))
        self.full_img = self.images[idx]
        self.label = int(self.labels[idx])
        self.steps = 0

        # Simulate Left Homonymous Hemianopia: Right half (cols 14..27) visible, Left half (0..13) masked
        self.memory_mask = np.zeros((28, 28), dtype=np.float32)
        self.memory_mask[:, 14:] = 1.0  # Intact right visual field

        # Initial fovea position in intact field
        self.fx, self.fy = 14, 18
        self._reveal_patch()
        return self._get_obs(), {}

    def _reveal_patch(self):
        r = self.patch_size // 2
        x0, x1 = max(0, self.fx - r), min(28, self.fx + r)
        y0, y1 = max(0, self.fy - r), min(28, self.fy + r)
        before = self.memory_mask[:, :14].sum()
        self.memory_mask[x0:x1, y0:y1] = 1.0
        after = self.memory_mask[:, :14].sum()
        return (after - before) / (self.patch_size ** 2)  # Normalized Delta_I

    def _get_obs(self):
        observed_img = self.full_img * self.memory_mask
        fovea_map = np.zeros((28, 28), dtype=np.float32)
        r = self.patch_size // 2
        fovea_map[max(0, self.fx - r):min(28, self.fx + r), max(0, self.fy - r):min(28, self.fy + r)] = 1.0
        return np.stack([observed_img, self.memory_mask, fovea_map], axis=0)

    def step(self, action):
        self.steps += 1
        c_step = 0.2

        # Classification action (requires revealing >= 16 pixels in blind left hemifield)
        if action >= 4:
            pred = action - 4
            blind_revealed = float(self.memory_mask[:, :14].sum())
            has_scanned_blind = blind_revealed >= 16.0
            correct = has_scanned_blind and (pred == self.label)
            reward = (10.0 if correct else -5.0) - c_step
            return self._get_obs(), reward, True, False, {"correct": correct}

        # Saccadic shift (stride of 6 pixels)
        stride = 6
        moves = {0: (-stride, 0), 1: (stride, 0), 2: (0, -stride), 3: (0, stride)}
        dx, dy = moves[action]
        self.fx = int(np.clip(self.fx + dx, 3, 24))
        self.fy = int(np.clip(self.fy + dy, 3, 24))

        info_gain = 0.5 * self._reveal_patch()
        reward = info_gain - c_step
        truncated = self.steps >= self.max_steps
        if truncated:
            reward -= 5.0
        return self._get_obs(), reward, False, truncated, {"correct": False}


# ==========================================
# 2. CNN NETWORKS: DQN & PPO ACTOR-CRITIC
# ==========================================
class SaccadicDQN(nn.Module):
    def __init__(self, n_actions=9):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2), nn.ReLU(),
            nn.Flatten()
        )
        self.fc = nn.Sequential(
            nn.Linear(32 * 6 * 6, 128), nn.ReLU(),
            nn.Linear(128, n_actions)
        )

    def forward(self, x):
        return self.fc(self.conv(x))


class SaccadicPPO(nn.Module):
    def __init__(self, n_actions=9):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2), nn.ReLU(),
            nn.Flatten()
        )
        self.shared_fc = nn.Sequential(
            nn.Linear(32 * 6 * 6, 128), nn.ReLU()
        )
        self.actor_head = nn.Linear(128, n_actions)
        self.critic_head = nn.Linear(128, 1)

    def forward(self, x):
        h = self.shared_fc(self.conv(x))
        return self.actor_head(h), self.critic_head(h).squeeze(-1)

    def get_action_and_value(self, x, action=None):
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value


# ==========================================
# 3. DOUBLE CNN-DQN TRAINING LOOP
# ==========================================
def train_dqn(
    episodes=1500,
    batch_size=64,
    gamma=0.95,
    lr=1e-3,
    target_update_freq=200,
    seed=0,
    data_root="./data",
    save_path="generated/dqn_active_vision.pth",
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = ActiveMNISTEnv(data_root=data_root)
    env.action_space.seed(seed)

    q_net = SaccadicDQN(env.action_space.n).to(device)
    target_net = SaccadicDQN(env.action_space.n).to(device)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(q_net.parameters(), lr=lr)
    replay_buffer = deque(maxlen=20000)
    total_steps = 0

    returns_history = []
    accuracy_history = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed if ep == 0 else None)
        done = False
        eps = max(0.05, 1.0 - ep / (episodes * 0.7))
        ep_ret, ep_correct = 0.0, 0.0

        while not done:
            total_steps += 1
            if random.random() < eps:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    s_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    action = int(q_net(s_t).argmax(dim=1).item())

            next_obs, reward, term, trunc, info = env.step(action)
            done = term or trunc
            replay_buffer.append((obs, action, reward, next_obs, float(term)))
            obs = next_obs
            ep_ret += reward
            if term:
                ep_correct = 1.0 if info.get("correct", False) else 0.0

            if len(replay_buffer) >= 500:
                batch = random.sample(replay_buffer, batch_size)
                s_b, a_b, r_b, sn_b, d_b = zip(*batch)

                s_b = torch.tensor(np.array(s_b), dtype=torch.float32, device=device)
                a_b = torch.tensor(a_b, dtype=torch.long, device=device).unsqueeze(1)
                r_b = torch.tensor(r_b, dtype=torch.float32, device=device)
                sn_b = torch.tensor(np.array(sn_b), dtype=torch.float32, device=device)
                d_b = torch.tensor(d_b, dtype=torch.float32, device=device)

                q_sa = q_net(s_b).gather(1, a_b).squeeze(1)
                with torch.no_grad():
                    # Double-DQN target prevents upward Q-value inflation
                    best_next_a = q_net(sn_b).argmax(dim=1, keepdim=True)
                    max_q_next = target_net(sn_b).gather(1, best_next_a).squeeze(1)
                    y_target = r_b + gamma * max_q_next * (1.0 - d_b)

                loss = nn.functional.smooth_l1_loss(q_sa, y_target)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q_net.parameters(), max_norm=10.0)
                optimizer.step()

            if total_steps % target_update_freq == 0:
                target_net.load_state_dict(q_net.state_dict())

        returns_history.append(ep_ret)
        accuracy_history.append(ep_correct)

        if (ep + 1) % 300 == 0:
            avg_ret = np.mean(returns_history[-100:])
            avg_acc = np.mean(accuracy_history[-100:]) * 100.0
            print(f"[CNN-DQN] Episode {ep + 1}/{episodes} | Avg Return (100): {avg_ret:.2f} | Acc: {avg_acc:.1f}%")

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        torch.save(q_net.state_dict(), save_path)
    return q_net, returns_history, accuracy_history


# ==========================================
# 4. CNN-PPO TRAINING LOOP (ON-POLICY ACTOR-CRITIC)
# ==========================================
def train_ppo(
    episodes=1500,
    rollout_steps=512,
    gamma=0.95,
    gae_lambda=0.95,
    clip_eps=0.2,
    lr=1e-3,
    update_epochs=6,
    minibatch_size=64,
    ent_coef=0.04,
    vf_coef=0.5,
    seed=0,
    data_root="./data",
    save_path="generated/ppo_active_vision.pth",
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = ActiveMNISTEnv(data_root=data_root)
    env.action_space.seed(seed)

    ppo_net = SaccadicPPO(env.action_space.n).to(device)
    optimizer = optim.Adam(ppo_net.parameters(), lr=lr)

    returns_history = []
    accuracy_history = []

    obs, _ = env.reset(seed=seed)
    ep_ret, ep_correct = 0.0, 0.0

    while len(returns_history) < episodes:
        b_obs, b_actions, b_logprobs, b_rewards, b_dones, b_values = [], [], [], [], [], []

        for _ in range(rollout_steps):
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                action_t, logprob_t, _, value_t = ppo_net.get_action_and_value(obs_t)

            action = int(action_t.item())
            next_obs, reward, term, trunc, info = env.step(action)
            done = term or trunc

            b_obs.append(obs)
            b_actions.append(action)
            b_logprobs.append(float(logprob_t.item()))
            b_rewards.append(reward)
            b_dones.append(float(done))
            b_values.append(float(value_t.item()))

            ep_ret += reward
            if term:
                ep_correct = 1.0 if info.get("correct", False) else 0.0

            obs = next_obs
            if done:
                returns_history.append(ep_ret)
                accuracy_history.append(ep_correct)
                if len(returns_history) % 300 == 0:
                    avg_ret = np.mean(returns_history[-100:])
                    avg_acc = np.mean(accuracy_history[-100:]) * 100.0
                    print(f"[CNN-PPO] Episode {len(returns_history)}/{episodes} | Avg Return (100): {avg_ret:.2f} | Acc: {avg_acc:.1f}%")
                obs, _ = env.reset()
                ep_ret, ep_correct = 0.0, 0.0

        # Generalized Advantage Estimation (GAE)
        with torch.no_grad():
            next_obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            _, next_val = ppo_net(next_obs_t)
            next_val = float(next_val.item())

        advantages = np.zeros(rollout_steps, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(rollout_steps)):
            next_non_term = 1.0 - b_dones[t]
            nv = next_val if t == rollout_steps - 1 else b_values[t + 1]
            delta = b_rewards[t] + gamma * nv * next_non_term - b_values[t]
            last_gae = delta + gamma * gae_lambda * next_non_term * last_gae
            advantages[t] = last_gae

        returns_batch = advantages + np.asarray(b_values, dtype=np.float32)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        t_obs = torch.tensor(np.asarray(b_obs), dtype=torch.float32, device=device)
        t_actions = torch.tensor(b_actions, dtype=torch.long, device=device)
        t_logprobs = torch.tensor(b_logprobs, dtype=torch.float32, device=device)
        t_advantages = torch.tensor(advantages, dtype=torch.float32, device=device)
        t_returns = torch.tensor(returns_batch, dtype=torch.float32, device=device)

        indices = np.arange(rollout_steps)
        for _ in range(update_epochs):
            np.random.shuffle(indices)
            for start in range(0, rollout_steps, minibatch_size):
                mb = indices[start : start + minibatch_size]
                _, new_logprob, entropy, new_value = ppo_net.get_action_and_value(t_obs[mb], t_actions[mb])
                ratio = (new_logprob - t_logprobs[mb]).exp()

                pg_loss1 = -t_advantages[mb] * ratio
                pg_loss2 = -t_advantages[mb] * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                v_loss = 0.5 * ((new_value - t_returns[mb]) ** 2).mean()

                loss = pg_loss + vf_coef * v_loss - ent_coef * entropy.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ppo_net.parameters(), max_norm=0.5)
                optimizer.step()

    returns_history = returns_history[:episodes]
    accuracy_history = accuracy_history[:episodes]
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        torch.save(ppo_net.state_dict(), save_path)
    return ppo_net, returns_history, accuracy_history


# ==========================================
# 5. STAGE 2 BENCHMARK & COMPARISON GRAPH
# ==========================================
def compare_stage2_methods(episodes=1500, seed=0):
    project_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(project_dir, "data")
    output_dir = os.path.join(project_dir, "generated")
    os.makedirs(output_dir, exist_ok=True)
    dqn_path = os.path.join(output_dir, "dqn_active_vision.pth")
    ppo_path = os.path.join(output_dir, "ppo_active_vision.pth")
    chart_path = os.path.join(output_dir, "stage2_benchmark.png")

    print("Training Stage 2 CNN-DQN...")
    _, dqn_rets, dqn_accs = train_dqn(episodes=episodes, seed=seed, data_root=data_dir, save_path=dqn_path)

    print("\nTraining Stage 2 CNN-PPO...")
    _, ppo_rets, ppo_accs = train_ppo(episodes=episodes, seed=seed, data_root=data_dir, save_path=ppo_path)

    window = 60
    kernel = np.ones(window) / window
    x_vals = np.arange(window - 1, episodes)

    dqn_ret_smooth = np.convolve(dqn_rets, kernel, mode="valid")
    ppo_ret_smooth = np.convolve(ppo_rets, kernel, mode="valid")
    dqn_acc_smooth = np.convolve(np.asarray(dqn_accs) * 100.0, kernel, mode="valid")
    ppo_acc_smooth = np.convolve(np.asarray(ppo_accs) * 100.0, kernel, mode="valid")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=200)

    ax1.plot(x_vals, dqn_ret_smooth, color="#2563eb", linewidth=2.2,
             label=f"CNN-DQN (Off-Policy) [Final: {dqn_ret_smooth[-1]:+.2f}]")
    ax1.plot(x_vals, ppo_ret_smooth, color="#16a34a", linewidth=2.2,
             label=f"CNN-PPO (On-Policy) [Final: {ppo_ret_smooth[-1]:+.2f}]")
    ax1.set_title("Stage 2: Episode Return (CNN-DQN vs CNN-PPO)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Training Episodes", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel(f"Return ({window}-Ep Moving Avg)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=9)

    ax2.plot(x_vals, dqn_acc_smooth, color="#2563eb", linewidth=2.2,
             label=f"CNN-DQN Acc [Final: {dqn_acc_smooth[-1]:.1f}%]")
    ax2.plot(x_vals, ppo_acc_smooth, color="#16a34a", linewidth=2.2,
             label=f"CNN-PPO Acc [Final: {ppo_acc_smooth[-1]:.1f}%]")
    ax2.axhline(20.0, color="#64748b", linestyle=":", linewidth=1.3, label="Random Guess Baseline (20%)")
    ax2.set_title("Stage 2: Digit Classification Accuracy (%)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Training Episodes", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel(f"Accuracy % ({window}-Ep Moving Avg)", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    plt.savefig(chart_path, dpi=200)
    plt.close(fig)
    print(f"\nSaved Stage 2 comparison graph to: {chart_path}")


if __name__ == "__main__":
    compare_stage2_methods(episodes=1500, seed=0)