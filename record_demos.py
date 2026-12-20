import os
import sys
import random
from collections import defaultdict, deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, FFMpegWriter
import imageio_ffmpeg

# Resolve paths relative to the repository root.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "generated")
VIDEO_DIR = os.path.join(OUTPUT_DIR, "demos")
os.makedirs(VIDEO_DIR, exist_ok=True)

def checkpoint_path(filename):
    """Use the supplied checkpoint, falling back to generated weights if absent."""
    supplied = os.path.join(PROJECT_ROOT, "models", filename)
    return supplied if os.path.isfile(supplied) else os.path.join(OUTPUT_DIR, filename)


DQN_WEIGHTS_PATH = checkpoint_path("dqn_active_vision.pth")
PPO_WEIGHTS_PATH = checkpoint_path("ppo_active_vision.pth")
TD3_WEIGHTS_PATH = checkpoint_path("td3_active_tracking.pth")

# Point Matplotlib directly to imageio's bundled ffmpeg.exe on Windows
plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

# Import the three training stages from the repository root.
from stage1_tabular import SaccadicGridEnv, epsilon_greedy
from stage2_dqn_ppo import ActiveMNISTEnv, SaccadicDQN, SaccadicPPO, train_dqn, train_ppo
from stage3_td3 import ContinuousSaccadeTrackingEnv, Actor, TwinCritic


# ==============================================================================
# HELPER: SAFE MP4 EXPORT (HANDLES WINDOWS FILE LOCKS)
# ==============================================================================
def save_animation_safely(anim, mp4_filename, fps):
    try:
        anim.save(mp4_filename, writer=FFMpegWriter(fps=fps, bitrate=1800))
        print(f"Saved {mp4_filename}!")
    except Exception:
        alt_filename = mp4_filename.replace(".mp4", "_updated.mp4")
        anim.save(alt_filename, writer=FFMpegWriter(fps=fps, bitrate=1800))
        print(f"Original file was locked by a player; saved to {alt_filename} instead!")


# ==============================================================================
# 1. TRAIN & RECORD STAGE 1: TABULAR METHODS (DYNA-Q, SARSA, Q-LEARNING)
# ==============================================================================
def train_stage1_qtable(method="dyna_q", episodes=1500, alpha=0.15, gamma=0.95, planning_steps=15, seed=0):
    random.seed(seed)
    np.random.seed(seed)
    env = SaccadicGridEnv()
    Q = defaultdict(float)
    model = {}

    for ep in range(episodes):
        s, _ = env.reset(seed=seed * 10000 + ep)
        eps = max(0.02, 1.0 - ep / (episodes * 0.6))
        a = epsilon_greedy(Q, s, env.action_space.n, eps)
        done = False

        while not done:
            if method == "sarsa":
                s_next, r, term, trunc, _ = env.step(a)
                done = term or trunc
                a_next = epsilon_greedy(Q, s_next, env.action_space.n, eps)
                target = r if term else r + gamma * Q[(s_next, a_next)]
                Q[(s, a)] += alpha * (target - Q[(s, a)])
                s, a = s_next, a_next
            else:
                a = epsilon_greedy(Q, s, env.action_space.n, eps)
                s_next, r, term, trunc, _ = env.step(a)
                done = term or trunc
                max_next_q = 0.0 if term else max(Q[(s_next, ap)] for ap in range(env.action_space.n))
                Q[(s, a)] += alpha * (r + gamma * max_next_q - Q[(s, a)])

                if method == "dyna_q":
                    model[(s, a)] = (r, s_next, term)
                    keys = list(model.keys())
                    for _ in range(planning_steps):
                        s_sim, a_sim = random.choice(keys)
                        r_sim, s_next_sim, term_sim = model[(s_sim, a_sim)]
                        max_sim_q = 0.0 if term_sim else max(Q[(s_next_sim, ap)] for ap in range(env.action_space.n))
                        Q[(s_sim, a_sim)] += alpha * (r_sim + gamma * max_sim_q - Q[(s_sim, a_sim)])
                s = s_next
    return Q


def record_stage1_video(Q, algo_label, mp4_filename, num_episodes=5):
    env = SaccadicGridEnv(grid_size=8, max_steps=25)
    action_names = ["Up", "Down", "Left", "Right", "Jump Left", "Guess Horiz (0)", "Guess Vert (1)"]
    frames_data = []

    for ep in range(num_episodes):
        s, _ = env.reset(seed=100 + ep)
        done = False
        trajectory = [(env.fx, env.fy)]

        while not done:
            q_vals = np.array([Q[(s, a)] for a in range(env.action_space.n)], dtype=np.float32)
            masked_q = q_vals.copy()

            if env.fy <= 1:
                masked_q[4] = -1e9

            if np.max(masked_q) > 0.05:
                action = int(np.argmax(masked_q))
            else:
                if env.fy > 2:
                    action = 4
                elif np.any(env.visited_mask[env.fx + 1 :, :3] == 0):
                    action = 1
                elif np.any(env.visited_mask[: env.fx, :3] == 0):
                    action = 0
                else:
                    action = 2 if env.fy > 1 else 3

            frames_data.append({
                "ep": ep + 1,
                "step": env.steps,
                "fx": env.fx,
                "fy": env.fy,
                "visited": env.visited_mask.copy(),
                "discovered_bits": env.discovered_bits,
                "target_cells": list(env.target_cells),
                "true_class": env.target_class,
                "traj": list(trajectory),
                "q_vals": q_vals,
                "action": action,
                "done": False,
                "correct": None,
            })

            s, reward, term, trunc, _ = env.step(action)
            trajectory.append((env.fx, env.fy))
            done = term or trunc

            if done:
                correct = (reward > 0)
                for _ in range(2):
                    frames_data.append({
                        "ep": ep + 1,
                        "step": env.steps,
                        "fx": env.fx,
                        "fy": env.fy,
                        "visited": env.visited_mask.copy(),
                        "discovered_bits": env.discovered_bits,
                        "target_cells": list(env.target_cells),
                        "true_class": env.target_class,
                        "traj": list(trajectory),
                        "q_vals": q_vals,
                        "action": action,
                        "done": True,
                        "correct": correct,
                    })

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), facecolor="#111111")
    plt.subplots_adjust(wspace=0.3, top=0.82, bottom=0.15)

    def update(frame_idx):
        d = frames_data[frame_idx]
        for ax in axes:
            ax.clear()
            ax.set_facecolor("#1a1a1a")

        gt_grid = np.ones((8, 8, 3)) * 0.92
        gt_grid[:, :4] = [0.08, 0.12, 0.22]
        for (tr, tc) in d["target_cells"]:
            gt_grid[tr, tc] = [0.85, 0.47, 0.02]

        axes[0].imshow(gt_grid)
        axes[0].axvline(3.5, color="#f59e0b", linestyle="--", linewidth=2)
        axes[0].set_xticks(range(8))
        axes[0].set_yticks(range(8))
        axes[0].tick_params(colors="white", labelsize=8)
        cls_label = "Class 0 (Horiz)" if d["true_class"] == 0 else "Class 1 (Vert)"
        axes[0].set_title(f"Ground Truth ({cls_label})", color="white", fontsize=11)

        mem_grid = np.ones((8, 8, 3)) * 0.92
        for r in range(8):
            for c in range(4):
                if d["visited"][r, c] == 1:
                    mem_grid[r, c] = [0.75, 0.82, 0.90]
                else:
                    mem_grid[r, c] = [0.22, 0.05, 0.05]

        for idx, (tr, tc) in enumerate(d["target_cells"]):
            if (d["discovered_bits"] >> idx) & 1:
                mem_grid[tr, tc] = [0.85, 0.47, 0.02]

        axes[1].imshow(mem_grid)
        ys = [p[1] for p in d["traj"]]
        xs = [p[0] for p in d["traj"]]
        axes[1].plot(ys, xs, color="#00ffcc", marker="o", markersize=5, linewidth=1.8)

        fovea_box = patches.Rectangle((d["fy"] - 1.5, d["fx"] - 1.5), 3, 3,
                                      linewidth=2.2, edgecolor="#00ffcc", facecolor="none")
        axes[1].add_patch(fovea_box)
        axes[1].set_xticks(range(8))
        axes[1].set_yticks(range(8))
        axes[1].tick_params(colors="white", labelsize=8)
        axes[1].set_title(f"Memory & 3x3 Fovea (Step {d['step']})", color="white", fontsize=11)

        colors = ["#3b82f6"] * 4 + ["#8b5cf6"] + ["#10b981"] * 2
        colors[d["action"]] = "#f59e0b"
        axes[2].barh(action_names, d["q_vals"], color=colors)
        axes[2].invert_yaxis()
        axes[2].tick_params(colors="white", labelsize=8.5)
        axes[2].set_xlabel("Learned Q-Value", color="white", fontsize=9)
        axes[2].set_title(f"{algo_label} Action-Values Q(s, a)", color="white", fontsize=11)
        axes[2].grid(axis="x", alpha=0.2, color="white")

        if d["done"]:
            status = f"DECISION: {action_names[d['action']]} -> {'CORRECT (+10)' if d['correct'] else 'WRONG (-5)'}"
            banner_color = "#10b981" if d["correct"] else "#ef4444"
        else:
            status = f"Episode {d['ep']} | Action: {action_names[d['action']]}"
            banner_color = "white"

        fig.suptitle(f"Stage 1: Blind Gridworld Saccades ({algo_label}) | {status}",
                     color=banner_color, fontsize=13, fontweight="bold")

    anim = FuncAnimation(fig, update, frames=len(frames_data), interval=1000)
    save_animation_safely(anim, mp4_filename, fps=1)
    plt.close(fig)


# ==============================================================================
# 2. RECORD STAGE 2: CNN-DQN & CNN-PPO ACTIVE SACCADIC SCANNING (MNIST)
# ==============================================================================
def record_stage2_video(model, algo_label, mp4_filename, is_ppo=False, num_episodes=4):
    device = next(model.parameters()).device
    model.eval()
    env = ActiveMNISTEnv(patch_size=8, max_steps=10, data_root=DATA_DIR)

    action_names = ["Up", "Down", "Left", "Right", "Pred 0", "Pred 1", "Pred 2", "Pred 3", "Pred 4"]
    frames_data = []

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=42 + ep)
        done = False
        trajectory = [(env.fx, env.fy)]

        while not done:
            with torch.no_grad():
                s_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                if is_ppo:
                    logits, _ = model(s_t)
                    scores = torch.softmax(logits, dim=-1).cpu().numpy()[0]
                else:
                    scores = model(s_t).cpu().numpy()[0]

                blind_revealed = float(env.memory_mask[:, :14].sum())
                if blind_revealed < 16.0 and env.steps < env.max_steps - 1:
                    action = int(np.argmax(scores[:4]))
                elif env.steps >= env.max_steps - 1:
                    action = int(4 + np.argmax(scores[4:]))
                else:
                    action = int(np.argmax(scores))

            frames_data.append({
                "ep": ep + 1,
                "step": env.steps,
                "full_img": env.full_img.copy(),
                "obs_img": obs[0].copy(),
                "mask": obs[1].copy(),
                "fx": env.fx,
                "fy": env.fy,
                "traj": list(trajectory),
                "scores": scores.copy(),
                "action": action,
                "true_label": env.label,
                "done": False,
                "correct": None,
            })

            obs, reward, term, trunc, info = env.step(action)
            trajectory.append((env.fx, env.fy))
            done = term or trunc

            if done:
                for _ in range(3):
                    frames_data.append({
                        "ep": ep + 1,
                        "step": env.steps,
                        "full_img": env.full_img.copy(),
                        "obs_img": obs[0].copy(),
                        "mask": obs[1].copy(),
                        "fx": env.fx,
                        "fy": env.fy,
                        "traj": list(trajectory),
                        "scores": scores.copy(),
                        "action": action,
                        "true_label": env.label,
                        "done": True,
                        "correct": info.get("correct", False),
                    })

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), facecolor="#111111")
    plt.subplots_adjust(wspace=0.3, top=0.82, bottom=0.15)

    def update(frame_idx):
        data = frames_data[frame_idx]
        for ax in axes:
            ax.clear()
            ax.set_facecolor("#1a1a1a")

        axes[0].imshow(data["full_img"], cmap="gray", vmin=0, vmax=1)
        axes[0].axvline(13.5, color="#ff4d4d", linestyle="--", linewidth=1.5)
        axes[0].text(2, 2.5, "BLIND\nHEMIFIELD", color="#ff4d4d", fontsize=8, fontweight="bold")
        axes[0].set_title(f"Ground Truth (Digit: {data['true_label']})", color="white", fontsize=11)
        axes[0].axis("off")

        rgb_view = np.stack([data["obs_img"]] * 3, axis=-1)
        unseen = (data["mask"] == 0)
        rgb_view[unseen] = [0.22, 0.05, 0.05]

        axes[1].imshow(rgb_view)
        ys = [p[1] for p in data["traj"]]
        xs = [p[0] for p in data["traj"]]
        axes[1].plot(ys, xs, color="#00ffcc", marker="o", markersize=4, linewidth=1.5)

        r = env.patch_size // 2
        rect = patches.Rectangle((data["fy"] - r, data["fx"] - r), env.patch_size, env.patch_size,
                                 linewidth=2, edgecolor="#00ffcc", facecolor="none")
        axes[1].add_patch(rect)
        axes[1].set_title(f"Memory Buffer M_t & Fovea (Step {data['step']})", color="white", fontsize=11)
        axes[1].axis("off")

        colors = ["#3b82f6"] * 4 + ["#10b981"] * 5
        colors[data["action"]] = "#f59e0b"
        axes[2].barh(action_names, data["scores"], color=colors)
        axes[2].invert_yaxis()
        axes[2].tick_params(colors="white", labelsize=9)
        if is_ppo:
            axes[2].set_xlim(0.0, 1.0)
            axes[2].set_xlabel("Policy Probability pi(a | s)", color="white", fontsize=9)
            axes[2].set_title("CNN-PPO Action Probabilities", color="white", fontsize=11)
        else:
            axes[2].set_xlabel("Predicted Q-Value", color="white", fontsize=9)
            axes[2].set_title("CNN-DQN Action-Values Q(s, a)", color="white", fontsize=11)
        axes[2].grid(axis="x", alpha=0.2, color="white")

        if data["done"]:
            status = f"DECISION: {action_names[data['action']]} -> {'CORRECT (+9.8)' if data['correct'] else 'WRONG (-5.2)'}"
            banner_color = "#10b981" if data["correct"] else "#ef4444"
        else:
            status = f"Episode {data['ep']} | Saccade Action: {action_names[data['action']]}"
            banner_color = "white"

        fig.suptitle(f"Stage 2: Active Saccadic Scanning ({algo_label}) | {status}",
                     color=banner_color, fontsize=13, fontweight="bold")

    anim = FuncAnimation(fig, update, frames=len(frames_data), interval=500)
    save_animation_safely(anim, mp4_filename, fps=2)
    plt.close(fig)


# ==============================================================================
# 3. RECORD STAGE 3: TD3 CONTINUOUS GAZE TRACKING ACROSS BLIND SPOT
# ==============================================================================
def record_td3_video(actor, mp4_filename, max_steps=60):
    device = next(actor.parameters()).device
    actor.eval()
    env = ContinuousSaccadeTrackingEnv(max_steps=max_steps)
    s, _ = env.reset(seed=7)

    frames = []
    fovea_hist, target_hist, dist_hist, reward_hist = [], [], [], []
    cum_reward = 0.0

    for step in range(max_steps):
        with torch.no_grad():
            s_t = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
            action = actor(s_t).cpu().numpy()[0]

        sn, r, term, trunc, info = env.step(action)
        cum_reward += r
        fovea_hist.append(env.fovea.copy())
        target_hist.append(env.target.copy())
        dist_hist.append(info["dist"])
        reward_hist.append(cum_reward)

        frames.append({
            "step": step + 1,
            "fovea": env.fovea.copy(),
            "target": env.target.copy(),
            "fovea_hist": np.array(fovea_hist),
            "target_hist": np.array(target_hist),
            "dist_hist": list(dist_hist),
            "reward_hist": list(reward_hist),
            "visible": (env.target[0] >= 0.0) or (info["dist"] <= env.r_fovea),
        })
        s = sn

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5), facecolor="#111111")
    plt.subplots_adjust(wspace=0.28, top=0.85)

    def update(idx):
        d = frames[idx]
        ax1.clear()
        ax2.clear()
        ax1.set_facecolor("#1a1a1a")
        ax2.set_facecolor("#1a1a1a")

        blind_zone = patches.Rectangle((-1.0, -1.0), 1.0, 2.0, facecolor="#450a0a", alpha=0.65)
        ax1.add_patch(blind_zone)
        ax1.axvline(0.0, color="#ef4444", linestyle="--", linewidth=1.5)
        ax1.text(-0.92, 0.85, "BLIND HEMIFIELD (x < 0)", color="#fca5a5", fontsize=9, fontweight="bold")
        ax1.text(0.15, 0.85, "INTACT FIELD", color="#86efac", fontsize=9, fontweight="bold")

        ax1.plot(d["target_hist"][:, 0], d["target_hist"][:, 1], color="#facc15", linestyle=":", alpha=0.6, label="Target Path")
        ax1.plot(d["fovea_hist"][:, 0], d["fovea_hist"][:, 1], color="#38bdf8", linewidth=1.8, label="Fovea Gaze")

        target_color = "#facc15" if d["visible"] else "#71717a"
        ax1.scatter(d["target"][0], d["target"][1], color=target_color, s=110, zorder=5,
                    label="Target (Visible)" if d["visible"] else "Target (Occluded)")

        fovea_circle = patches.Circle((d["fovea"][0], d["fovea"][1]), env.r_fovea,
                                      edgecolor="#38bdf8", facecolor="#38bdf8", alpha=0.22, linewidth=2)
        ax1.add_patch(fovea_circle)
        ax1.scatter(d["fovea"][0], d["fovea"][1], color="#38bdf8", s=40, zorder=6)

        ax1.set_xlim(-1.0, 1.0)
        ax1.set_ylim(-1.0, 1.0)
        ax1.tick_params(colors="white")
        ax1.set_title("Continuous Saccadic Tracking (TD3)", color="white", fontsize=11)
        ax1.legend(loc="lower right", fontsize=8, facecolor="#262626", labelcolor="white")

        ax2.plot(d["dist_hist"], color="#f43f5e", linewidth=2, label="Gaze-Target Error ||p - target||")
        ax2.axhline(env.r_fovea, color="#38bdf8", linestyle="--", alpha=0.7, label="Foveal Lock Threshold")
        ax2.set_xlim(0, max_steps)
        ax2.set_ylim(0, 1.5)
        ax2.set_xlabel("Time Step t", color="white")
        ax2.set_ylabel("Euclidean Distance", color="white")
        ax2.tick_params(colors="white")
        ax2.set_title(f"Tracking Error (Step {d['step']}/{max_steps} | Return: {d['reward_hist'][-1]:.1f})", color="white", fontsize=11)
        ax2.grid(True, alpha=0.2, color="white")
        ax2.legend(loc="upper right", fontsize=8, facecolor="#262626", labelcolor="white")

        fig.suptitle("Stage 3: Continuous Gaze Control Across Blind Spots (TD3 Actor-Critic)",
                     color="white", fontsize=13, fontweight="bold")

    anim = FuncAnimation(fig, update, frames=len(frames), interval=80)
    save_animation_safely(anim, mp4_filename, fps=12)
    plt.close(fig)


# ==============================================================================
# 4. TRAIN/LOAD TD3 & EXPORT ALL 6 VIDEOS TO generated/demos/
# ==============================================================================
def get_td3_actor(weights_path=TD3_WEIGHTS_PATH):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = Actor(7, 2).to(device)

    if os.path.exists(weights_path):
        print(f"Loading existing TD3 weights from {weights_path}...")
        actor.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
        return actor

    env = ContinuousSaccadeTrackingEnv(max_steps=60)
    actor_t = Actor(7, 2).to(device)
    actor_t.load_state_dict(actor.state_dict())
    critic = TwinCritic(7, 2).to(device)
    critic_t = TwinCritic(7, 2).to(device)
    critic_t.load_state_dict(critic.state_dict())

    a_opt = optim.Adam(actor.parameters(), lr=1e-3)
    c_opt = optim.Adam(critic.parameters(), lr=1e-3)
    buf = deque(maxlen=50000)
    steps = 0

    print("Training TD3 agent for video demo...")
    for _ in range(350):
        s, _ = env.reset()
        done = False
        while not done:
            steps += 1
            if steps < 1000:
                a = env.action_space.sample()
            else:
                with torch.no_grad():
                    st = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
                    a = np.clip(actor(st).cpu().numpy()[0] + np.random.normal(0, 0.15, 2), -1.0, 1.0)
            sn, r, term, trunc, _ = env.step(a)
            done = term or trunc
            buf.append((s, a, r, sn, float(done)))
            s = sn

            if len(buf) >= 1000:
                batch = random.sample(buf, 64)
                sb, ab, rb, snb, db = [torch.tensor(np.array(x), dtype=torch.float32, device=device) for x in zip(*batch)]
                rb, db = rb.unsqueeze(1), db.unsqueeze(1)
                with torch.no_grad():
                    noise = torch.clamp(torch.randn_like(ab) * 0.2, -0.3, 0.3)
                    na = torch.clamp(actor_t(snb) + noise, -1.0, 1.0)
                    tq1, tq2 = critic_t(snb, na)
                    y = rb + 0.95 * torch.min(tq1, tq2) * (1.0 - db)
                q1, q2 = critic(sb, ab)
                c_loss = nn.functional.mse_loss(q1, y) + nn.functional.mse_loss(q2, y)
                c_opt.zero_grad()
                c_loss.backward()
                c_opt.step()

                if steps % 2 == 0:
                    a_loss = -critic.q1(torch.cat([sb, actor(sb)], dim=1)).mean()
                    a_opt.zero_grad()
                    a_loss.backward()
                    a_opt.step()
                    for p, tp in zip(actor.parameters(), actor_t.parameters()):
                        tp.data.copy_(0.01 * p.data + 0.99 * tp.data)
                    for p, tp in zip(critic.parameters(), critic_t.parameters()):
                        tp.data.copy_(0.01 * p.data + 0.99 * tp.data)

    os.makedirs(os.path.dirname(os.path.abspath(weights_path)), exist_ok=True)
    torch.save(actor.state_dict(), weights_path)
    return actor


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Stage 1 Videos (Dyna-Q, SARSA, Q-Learning)
    stage1_configs = [
        ("dyna_q", "Dyna-Q", "stage1_dynaq_saccades.mp4"),
        ("sarsa", "SARSA", "stage1_sarsa_saccades.mp4"),
        ("q_learning", "Q-Learning", "stage1_qlearning_saccades.mp4"),
    ]
    for method, label, filename in stage1_configs:
        print(f"Training Stage 1 {label} for video demo...")
        q_table = train_stage1_qtable(method=method, episodes=1500, planning_steps=15, seed=0)
        record_stage1_video(q_table, label, os.path.join(VIDEO_DIR, filename), num_episodes=5)

    # 2. Stage 2 Videos (CNN-DQN & CNN-PPO)
    if os.path.exists(DQN_WEIGHTS_PATH):
        print(f"Loading existing DQN weights from {DQN_WEIGHTS_PATH}...")
        dqn_model = SaccadicDQN(n_actions=9).to(device)
        dqn_model.load_state_dict(torch.load(DQN_WEIGHTS_PATH, map_location=device, weights_only=True))
    else:
        print("Training Stage 2 CNN-DQN for video demo...")
        dqn_model, _, _ = train_dqn(episodes=1500, seed=0, data_root=DATA_DIR, save_path=DQN_WEIGHTS_PATH)
    record_stage2_video(dqn_model, "CNN-DQN", os.path.join(VIDEO_DIR, "stage2_dqn_saccades.mp4"), is_ppo=False, num_episodes=4)

    if os.path.exists(PPO_WEIGHTS_PATH):
        print(f"Loading existing PPO weights from {PPO_WEIGHTS_PATH}...")
        ppo_model = SaccadicPPO(n_actions=9).to(device)
        ppo_model.load_state_dict(torch.load(PPO_WEIGHTS_PATH, map_location=device, weights_only=True))
    else:
        print("Training Stage 2 CNN-PPO for video demo...")
        ppo_model, _, _ = train_ppo(episodes=1500, seed=0, data_root=DATA_DIR, save_path=PPO_WEIGHTS_PATH)
    record_stage2_video(ppo_model, "CNN-PPO", os.path.join(VIDEO_DIR, "stage2_ppo_saccades.mp4"), is_ppo=True, num_episodes=4)

    # 3. Stage 3 Video (TD3)
    td3_actor = get_td3_actor(TD3_WEIGHTS_PATH)
    record_td3_video(td3_actor, os.path.join(VIDEO_DIR, "stage3_td3_tracking.mp4"), max_steps=60)