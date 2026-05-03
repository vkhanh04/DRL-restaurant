"""
test_restaurant.py
Kiểm tra policy TD3 đã train cho bài toán giao hộp.
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from restaurant_env import GazeboEnv, Phase


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.layer_1 = nn.Linear(state_dim, 800)
        self.layer_2 = nn.Linear(800, 600)
        self.layer_3 = nn.Linear(600, action_dim)
        self.tanh    = nn.Tanh()

    def forward(self, s):
        s = F.relu(self.layer_1(s))
        s = F.relu(self.layer_2(s))
        return self.tanh(self.layer_3(s))


class TD3(object):
    def __init__(self, state_dim, action_dim):
        self.actor = Actor(state_dim, action_dim).to(device)

    def get_action(self, state):
        state = torch.Tensor(state.reshape(1, -1)).to(device)
        return self.actor(state).cpu().data.numpy().flatten()

    def load(self, filename, directory):
        self.actor.load_state_dict(
            torch.load(f"{directory}/{filename}_actor.pth",
                       map_location=device)
        )


# ─────────────────────────────────────────────
#  Tham số
# ─────────────────────────────────────────────
device          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
seed            = 0
max_ep          = 1_000
file_name       = "TD3_restaurant"
environment_dim = 36
robot_dim       = 4
state_dim       = environment_dim + robot_dim   # 40
action_dim      = 2

# ─────────────────────────────────────────────
#  Khởi tạo
# ─────────────────────────────────────────────
env = GazeboEnv("multi_robot_scenario.launch", environment_dim)
time.sleep(5)

torch.manual_seed(seed)
np.random.seed(seed)

network = TD3(state_dim, action_dim)
try:
    network.load(file_name, "./pytorch_models")
    print(f"Đã load model: {file_name}")
except Exception as e:
    raise ValueError(f"Không load được model: {e}")

# ─────────────────────────────────────────────
#  Testing loop
# ─────────────────────────────────────────────
PHASE_NAME = {
    Phase.GO_TO_BOX:      "Đi lấy hộp",
    Phase.GO_TO_TABLE:    "Giao đến bàn",
    Phase.RETURN_KITCHEN: "Về bếp",
}

episode = 0
while True:
    episode += 1
    state             = env.reset()
    done              = False
    episode_timesteps = 0
    episode_reward    = 0.0
    print(f"\n{'='*50}")
    print(f"Episode {episode} bắt đầu | Tổng hộp: {env.total_boxes}")
    print(f"Box đầu tiên: {env.current_box[0]} -> Table {env.current_box[1]}")
    print(f"{'='*50}")

    while not done and episode_timesteps < max_ep:
        action = network.get_action(np.array(state))
        a_in   = [(action[0] + 1) / 2, action[1]]

        next_state, reward, done, info = env.step(a_in)
        episode_reward    += reward
        episode_timesteps += 1

        if episode_timesteps % 50 == 0 or info.get("target_reached"):
            print(f"  Step {episode_timesteps:4d} | "
                  f"Phase: {PHASE_NAME[info['phase']]:15s} | "
                  f"Box: {info['current_box']!s:18s} | "
                  f"Table: {info['target_table_id']!s:4s} | "
                  f"Delivered: {info['delivered']}/{info['total']} | "
                  f"Reward: {reward:7.2f}")

        if done:
            print(f"\n>>> Episode kết thúc | "
                  f"Tổng reward: {episode_reward:.2f} | "
                  f"Giao thành công: {info['delivered']}/{info['total']}")
            state = env.reset()
        else:
            state = next_state
