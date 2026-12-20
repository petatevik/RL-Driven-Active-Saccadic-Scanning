import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque

# ==========================================
# 1. CONTINUOUS MOVING TARGET ENV (STAGE 3)
# ==========================================
class ContinuousSaccadeTrackingEnv(gym.Env):
    """
    Continuous 2D tracking [-1, 1]^2 with a simulated blind hemifield (x < 0).
    Target moves with velocity; agent only sees target's true position when fovea is within radius r_fovea.
    Otherwise, agent must rely on its memory buffer (last seen position & velocity).
    """
    def __init__(self, max_steps=60):
        super().__init__()
        self.max_steps = max_steps
        self.r_fovea = 0.25
        # Continuous Action: (dx, dy) in [-1, 1]^2
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        # State: [fovea_x, fovea_y, last_seen_tx, last_seen_ty, est_vx, est_vy, time_since_seen]
        self.observation_space = spaces.Box(low=-2.0, high=2.0, shape=(7,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.fovea = np.array([0.4, 0.0], dtype=np.float32)
        self.target = np.array([0.3, -0.5], dtype=np.float32)
        # Target moves leftward into the blind hemifield (x < 0)
        self.vel = np.array([-0.025, 0.02], dtype=np.float32)
        self.last_seen_pos = self.target.copy()
        self.est_vel = np.zeros(2, dtype=np.float32)
        self.time_since_seen = 0.0
        return self._get_state(), {}

    def _get_state(self):
        return np.concatenate([
            self.fovea,
            self.last_seen_pos,
            self.est_vel * 10.0,
            [min(self.time_since_seen / 20.0, 1.0)]
        ]).astype(np.float32)

    def step(self, action):
        self.steps += 1
        # Move fovea (scaled step size 0.15)
        self.fovea = np.clip(self.fovea + 0.15 * action, -1.0, 1.0)

        # Update moving target & bounce off walls
        self.target += self.vel
        for i in range(2):
            if abs(self.target[i]) > 0.95:
                self.vel[i] *= -1

        dist = np.linalg.norm(self.fovea - self.target)
        # Target is visible if in healthy right field (x >= 0) OR inside active foveal spotlight
        visible = (self.target[0] >= 0.0) or (dist <= self.r_fovea)

        if visible:
            if self.time_since_seen == 0:
                self.est_vel = self.target - self.last_seen_pos
            self.last_seen_pos = self.target.copy()
            self.time_since_seen = 0.0
        else:
            self.time_since_seen += 1.0

        # Reward: tracking accuracy + foveal lock bonus - energetic movement cost
        energy_cost = 0.1 * np.linalg.norm(action)
        fovea_lock = 1.0 if dist <= self.r_fovea else 0.0
        reward = -dist + fovea_lock - energy_cost

        done = self.steps >= self.max_steps
        return self._get_state(), float(reward), False, done, {"dist": dist}

# ==========================================
# 2. TD3 ACTOR & TWIN CRITICS (LECTURE 12)
# ==========================================
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, action_dim), nn.Tanh()  # Bounds output to [-1, 1]
        )
    def forward(self, s):
        return self.net(s)

class TwinCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        # Q1(s, a)
        self.q1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 1)
        )
        # Q2(s, a)
        self.q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 1)
        )
    def forward(self, s, a):
        sa = torch.cat([s, a], dim=1)
        return self.q1(sa), self.q2(sa)

# ==========================================
# 3. TD3 TRAINING LOOP (LECTURE 12, ALGO 12.13)
# ==========================================
def train_td3(episodes=350, batch_size=64, gamma=0.95, tau=0.01, policy_delay=2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = ContinuousSaccadeTrackingEnv()
    s_dim, a_dim = 7, 2

    actor = Actor(s_dim, a_dim).to(device)
    actor_target = Actor(s_dim, a_dim).to(device)
    actor_target.load_state_dict(actor.state_dict())

    critic = TwinCritic(s_dim, a_dim).to(device)
    critic_target = TwinCritic(s_dim, a_dim).to(device)
    critic_target.load_state_dict(critic.state_dict())

    actor_opt = optim.Adam(actor.parameters(), lr=1e-3)
    critic_opt = optim.Adam(critic.parameters(), lr=1e-3)
    buffer = deque(maxlen=50000)
    total_steps = 0

    for ep in range(episodes):
        s, _ = env.reset()
        ep_reward = 0
        done = False

        while not done:
            total_steps += 1
            if total_steps < 1000:
                a = env.action_space.sample()
            else:
                with torch.no_grad():
                    s_t = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
                    # Off-policy exploration noise added to deterministic action mu(s, theta)
                    noise = np.random.normal(0, 0.15, size=a_dim)
                    a = np.clip(actor(s_t).cpu().numpy()[0] + noise, -1.0, 1.0)

            sn, r, term, trunc, _ = env.step(a)
            done = term or trunc
            buffer.append((s, a, r, sn, float(done)))
            s = sn
            ep_reward += r

            if len(buffer) >= 1000:
                batch = random.sample(buffer, batch_size)
                sb, ab, rb, snb, db = [torch.tensor(np.array(x), dtype=torch.float32, device=device) for x in zip(*batch)]
                rb, db = rb.unsqueeze(1), db.unsqueeze(1)

                with torch.no_grad():
                    # TD3 Measure #2: Target Policy Smoothing (Eq. 12.11 - 12.12)
                    eps_noise = torch.clamp(torch.randn_like(ab) * 0.2, -0.3, 0.3)
                    next_a = torch.clamp(actor_target(snb) + eps_noise, -1.0, 1.0)

                    # TD3 Measure #1: Clipped Double Q-Learning (Eq. 12.10)
                    tq1, tq2 = critic_target(snb, next_a)
                    y = rb + gamma * torch.min(tq1, tq2) * (1.0 - db)

                q1, q2 = critic(sb, ab)
                critic_loss = nn.functional.mse_loss(q1, y) + nn.functional.mse_loss(q2, y)
                critic_opt.zero_grad()
                critic_loss.backward()
                critic_opt.step()

                # TD3 Measure #3: Delayed Policy Updates + Soft Polyak Averaging (Eq. 12.6)
                if total_steps % policy_delay == 0:
                    # Maximize Q1(s, mu(s, theta)) via gradient ascent
                    actor_loss = -critic.q1(torch.cat([sb, actor(sb)], dim=1)).mean()
                    actor_opt.zero_grad()
                    actor_loss.backward()
                    actor_opt.step()

                    for p, tp in zip(actor.parameters(), actor_target.parameters()):
                        tp.data.copy_(tau * p.data + (1.0 - tau) * tp.data)
                    for p, tp in zip(critic.parameters(), critic_target.parameters()):
                        tp.data.copy_(tau * p.data + (1.0 - tau) * tp.data)

        if (ep + 1) % 50 == 0:
            print(f"TD3 Episode {ep+1}/{episodes} | Tracking Return: {ep_reward:.2f}")

    return actor

if __name__ == "__main__":
    actor = train_td3()
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "generated")
    os.makedirs(output_dir, exist_ok=True)
    torch.save(actor.state_dict(), os.path.join(output_dir, "td3_active_tracking.pth"))