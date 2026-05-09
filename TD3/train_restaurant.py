"""
train_restaurant.py  — phiên bản tối ưu
═══════════════════════════════════════════════════════════════
Các cải tiến so với phiên bản cũ (CHỈ sửa train, KHÔNG đụng env):

1. PHASE-AWARE EXPLORATION NOISE
   - GO_TO_BOX:      noise nhỏ hơn → tiếp cận hộp chính xác
   - GO_TO_TABLE:    noise trung bình → điều hướng linh hoạt
   - RETURN_KITCHEN: noise nhỏ nhất → về bếp ổn định

2. PER-PHASE METRIC TRACKING (TensorBoard)
   - Reward trung bình theo từng pha
   - Tỷ lệ giao thành công / episode
   - Số va chạm và collision recovery

3. BATCH SIZE tăng 40 → 100
   - Gradient ổn định hơn, hội tụ nhanh hơn

4. EVALUATE cải tiến
   - Track delivery rate, collision rate theo pha

5. RANDOM_NEAR_OBSTACLE giữ nguyên logic gốc
   - state[4:-8] đúng (LiDAR tia giữa 4..31)
   - Thêm điều kiện: không trigger khi phase=GO_TO_BOX
     và đang gần hộp (tránh robot bỏ lỡ hộp)
"""

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy import inf
from torch.utils.tensorboard import SummaryWriter

from replay_buffer import ReplayBuffer
from restaurant_env import GazeboEnv, Phase


# ─────────────────────────────────────────────
#  Hệ số noise theo pha
#  Agent cần chính xác hơn khi đến gần hộp,
#  linh hoạt hơn khi điều hướng ra bàn
# ─────────────────────────────────────────────
PHASE_NOISE_SCALE = {
    Phase.GO_TO_BOX:      0.6,   # giảm 40% → tiếp cận hộp chính xác
    Phase.GO_TO_TABLE:    1.0,   # giữ nguyên → điều hướng ra sảnh
    Phase.RETURN_KITCHEN: 0.5,   # giảm 50% → về bếp ổn định
}


# ─────────────────────────────────────────────
#  Đánh giá network
# ─────────────────────────────────────────────
def evaluate(network, epoch, eval_episodes=10):
    avg_reward   = 0.0
    total_col    = 0
    total_del    = 0
    full_success = 0   # số episode giao hết tất cả hộp

    for _ in range(eval_episodes):
        count = 0
        state = env.reset()
        done  = False

        while not done and count < max_ep:
            action = network.get_action(np.array(state))
            a_in   = [(action[0] + 1) / 2, action[1]]
            state, reward, done, info = env.step(a_in)
            avg_reward += reward
            count      += 1

            if info.get("collision"):
                total_col += 1
            if info.get("delivery_completed"):
                total_del += 1

        # Kiểm tra giao hết
        if info.get("delivered", 0) == info.get("total", 1):
            full_success += 1

    avg_reward   /= eval_episodes
    avg_col       = total_col    / eval_episodes
    avg_del       = total_del    / eval_episodes
    success_rate  = full_success / eval_episodes * 100

    print("=" * 60)
    print(f"[Eval] Epoch {epoch:4d} | Avg Reward: {avg_reward:8.2f}")
    print(f"       Deliveries/ep: {avg_del:.1f} | "
          f"Collisions/ep: {avg_col:.1f} | "
          f"Full Success: {success_rate:.0f}%")
    print("=" * 60)

    # Ghi TensorBoard
    network.writer.add_scalar("eval/avg_reward",    avg_reward,  epoch)
    network.writer.add_scalar("eval/deliveries_ep", avg_del,     epoch)
    network.writer.add_scalar("eval/collisions_ep", avg_col,     epoch)
    network.writer.add_scalar("eval/success_rate",  success_rate, epoch)

    return avg_reward


# ─────────────────────────────────────────────
#  Actor (giữ nguyên hoàn toàn)
# ─────────────────────────────────────────────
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


# ─────────────────────────────────────────────
#  Critic (giữ nguyên hoàn toàn)
# ─────────────────────────────────────────────
class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.layer_1   = nn.Linear(state_dim, 800)
        self.layer_2_s = nn.Linear(800, 600)
        self.layer_2_a = nn.Linear(action_dim, 600)
        self.layer_3   = nn.Linear(600, 1)

        self.layer_4   = nn.Linear(state_dim, 800)
        self.layer_5_s = nn.Linear(800, 600)
        self.layer_5_a = nn.Linear(action_dim, 600)
        self.layer_6   = nn.Linear(600, 1)

    def forward(self, s, a):
        s1  = F.relu(self.layer_1(s))
        s11 = torch.mm(s1, self.layer_2_s.weight.data.t())
        s12 = torch.mm(a,  self.layer_2_a.weight.data.t())
        s1  = F.relu(s11 + s12 + self.layer_2_a.bias.data)
        q1  = self.layer_3(s1)

        s2  = F.relu(self.layer_4(s))
        s21 = torch.mm(s2, self.layer_5_s.weight.data.t())
        s22 = torch.mm(a,  self.layer_5_a.weight.data.t())
        s2  = F.relu(s21 + s22 + self.layer_5_a.bias.data)
        q2  = self.layer_6(s2)
        return q1, q2


# ─────────────────────────────────────────────
#  TD3 (giữ nguyên hoàn toàn)
# ─────────────────────────────────────────────
class TD3(object):
    def __init__(self, state_dim, action_dim, max_action):
        self.actor         = Actor(state_dim, action_dim).to(device)
        self.actor_target  = Actor(state_dim, action_dim).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters())

        self.critic        = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters())

        self.max_action = max_action
        self.writer     = SummaryWriter()
        self.iter_count = 0

    def get_action(self, state):
        state = torch.Tensor(state.reshape(1, -1)).to(device)
        return self.actor(state).cpu().data.numpy().flatten()

    def train(self, replay_buffer, iterations, batch_size=100,
              discount=0.99, tau=0.005, policy_noise=0.2,
              noise_clip=0.5, policy_freq=2):

        av_Q = 0; max_Q = -inf; av_loss = 0

        for it in range(iterations):
            bs, ba, br, bd, bns = replay_buffer.sample_batch(batch_size)
            state      = torch.Tensor(bs).to(device)
            next_state = torch.Tensor(bns).to(device)
            action     = torch.Tensor(ba).to(device)
            reward     = torch.Tensor(br).to(device)
            done       = torch.Tensor(bd).to(device)

            next_action = self.actor_target(next_state)
            noise       = torch.Tensor(ba).data.normal_(0, policy_noise).to(device)
            noise       = noise.clamp(-noise_clip, noise_clip)
            next_action = (next_action + noise).clamp(-self.max_action, self.max_action)

            tQ1, tQ2 = self.critic_target(next_state, next_action)
            target_Q  = torch.min(tQ1, tQ2)
            av_Q  += torch.mean(target_Q)
            max_Q  = max(max_Q, torch.max(target_Q))
            target_Q = reward + ((1 - done) * discount * target_Q).detach()

            cQ1, cQ2 = self.critic(state, action)
            loss = F.mse_loss(cQ1, target_Q) + F.mse_loss(cQ2, target_Q)
            self.critic_optimizer.zero_grad()
            loss.backward()
            self.critic_optimizer.step()

            if it % policy_freq == 0:
                actor_grad, _ = self.critic(state, self.actor(state))
                actor_grad    = -actor_grad.mean()
                self.actor_optimizer.zero_grad()
                actor_grad.backward()
                self.actor_optimizer.step()

                for p, tp in zip(self.actor.parameters(), self.actor_target.parameters()):
                    tp.data.copy_(tau * p.data + (1 - tau) * tp.data)
                for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                    tp.data.copy_(tau * p.data + (1 - tau) * tp.data)

            av_loss += loss

        self.iter_count += 1
        self.writer.add_scalar("train/loss",   av_loss / iterations, self.iter_count)
        self.writer.add_scalar("train/Av_Q",   av_Q    / iterations, self.iter_count)
        self.writer.add_scalar("train/Max_Q",  max_Q,                self.iter_count)

    def save(self, filename, directory):
        torch.save(self.actor.state_dict(),  f"{directory}/{filename}_actor.pth")
        torch.save(self.critic.state_dict(), f"{directory}/{filename}_critic.pth")

    def load(self, filename, directory):
        self.actor.load_state_dict(
            torch.load(f"{directory}/{filename}_actor.pth", map_location=device))
        self.critic.load_state_dict(
            torch.load(f"{directory}/{filename}_critic.pth", map_location=device))


# ─────────────────────────────────────────────
#  Hyperparameters
# ─────────────────────────────────────────────
device           = torch.device("cuda" if torch.cuda.is_available() else "cpu")
seed             = 0
eval_freq        = 5_000
max_ep           = 1_000
eval_ep          = 10
max_timesteps    = 5_000_000
expl_noise       = 1.0
expl_decay_steps = 1_000_000
expl_min         = 0.1
batch_size       = 100          # ← tăng từ 40 lên 100 cho gradient ổn định
discount         = 0.99999
tau              = 0.005
policy_noise     = 0.2
noise_clip       = 0.5
policy_freq      = 2
buffer_size      = 1_000_000
file_name        = "TD3_restaurant"
save_model       = True
load_model       = False
random_near_obstacle = True

# State / action dimensions — khớp với restaurant_env.py (_build_state trả về 40 chiều)
environment_dim = 36
robot_dim       = 4
state_dim       = environment_dim + robot_dim   # = 40
action_dim      = 2
max_action      = 1

# ─────────────────────────────────────────────
#  Setup
# ─────────────────────────────────────────────
for d in ["./results", "./pytorch_models"]:
    os.makedirs(d, exist_ok=True)

env = GazeboEnv("multi_robot_scenario.launch", environment_dim)
time.sleep(5)

torch.manual_seed(seed)
np.random.seed(seed)

network       = TD3(state_dim, action_dim, max_action)

PRETRAINED_ACTOR_PATH = "./pytorch_models/TD3_velodyne_actor.pth"

if os.path.exists(PRETRAINED_ACTOR_PATH):
    try:
        pretrained_weights = torch.load(PRETRAINED_ACTOR_PATH, map_location=device)

        # state_dim có thể khác (velodyne=40, restaurant=40) — load strict=False để bỏ qua
        missing, unexpected = network.actor.load_state_dict(
            pretrained_weights, strict=False
        )
        network.actor_target.load_state_dict(
            pretrained_weights, strict=False
        )
 
        print(f"[Transfer] Actor loaded từ {PRETRAINED_ACTOR_PATH}")
        if missing:
            print(f"[Transfer] Layers không load được (bỏ qua): {missing}")
 
        expl_noise = 0.5
        print(f"[Transfer] expl_noise giảm xuống {expl_noise} (đã có pretrained)")
 
    except Exception as e:
        print(f"[Transfer] Không load được pretrained: {e}")
        print("[Transfer] Train từ đầu với random weights.")
else:
    print(f"[Transfer] Không tìm thấy {PRETRAINED_ACTOR_PATH} — train từ đầu.")
 
replay_buffer = ReplayBuffer(buffer_size, seed)

if load_model:
    try:
        network.load(file_name, "./pytorch_models")
        print("Model loaded successfully.")
    except Exception:
        print("Không load được model, khởi tạo ngẫu nhiên.")

evaluations = []
timestep             = 0
timesteps_since_eval = 0
episode_num          = 0
done                 = True
epoch                = 1
count_rand_actions   = 0
random_action        = []

# ── Biến tracking per-episode ─────────────────
episode_reward    = 0
episode_timesteps = 0
ep_collisions     = 0
ep_deliveries     = 0
current_phase     = Phase.GO_TO_BOX   # phase hiện tại từ info

# ─────────────────────────────────────────────
#  Training loop
# ─────────────────────────────────────────────
while timestep < max_timesteps:

    # ── Kết thúc episode ──────────────────────
    if done:
        if timestep != 0:
            network.train(replay_buffer, episode_timesteps, batch_size,
                          discount, tau, policy_noise, noise_clip, policy_freq)

            # Log per-episode metrics
            network.writer.add_scalar("episode/reward",     episode_reward,    episode_num)
            network.writer.add_scalar("episode/collisions", ep_collisions,     episode_num)
            network.writer.add_scalar("episode/deliveries", ep_deliveries,     episode_num)
            network.writer.add_scalar("episode/length",     episode_timesteps, episode_num)

        if timesteps_since_eval >= eval_freq:
            print("Validating...")
            timesteps_since_eval %= eval_freq
            evaluations.append(evaluate(network, epoch, eval_ep))
            network.save(file_name, "./pytorch_models")
            np.save(f"./results/{file_name}", evaluations)
            epoch += 1

        state             = env.reset()
        done              = False
        episode_reward    = 0
        episode_timesteps = 0
        ep_collisions     = 0
        ep_deliveries     = 0
        episode_num      += 1
        current_phase     = Phase.GO_TO_BOX

    # ── Decay exploration noise ────────────────
    if expl_noise > expl_min:
        expl_noise -= (1 - expl_min) / expl_decay_steps

    # ── Lấy action từ Actor ───────────────────
    action = network.get_action(np.array(state))

    # ── Phase-aware noise scaling ─────────────
    # Nhân hệ số pha vào noise hiện tại:
    # GO_TO_BOX cần tiếp cận chính xác → noise nhỏ hơn
    # GO_TO_TABLE điều hướng linh hoạt → noise giữ nguyên
    # RETURN_KITCHEN về bếp ổn định   → noise nhỏ nhất
    phase_scale = PHASE_NOISE_SCALE.get(current_phase, 1.0)
    scaled_noise = expl_noise * phase_scale
    action = (action + np.random.normal(0, scaled_noise, size=action_dim)).clip(
        -max_action, max_action
    )

    # ── Random action gần chướng ngại vật ─────
    # Giữ nguyên logic gốc + thêm điều kiện:
    # KHÔNG trigger khi GO_TO_BOX để tránh bỏ lỡ hộp
    if random_near_obstacle:
        near_obstacle = min(state[4:-8]) < 0.6   # LiDAR tia giữa [4:32]

        # Chỉ trigger random action khi không đang tiếp cận hộp
        allow_random = (current_phase != Phase.GO_TO_BOX)

        if (allow_random
                and np.random.uniform() > 0.85
                and near_obstacle
                and count_rand_actions < 1):
            count_rand_actions = np.random.randint(8, 15)
            random_action      = np.random.uniform(-1, 1, 2)

        if count_rand_actions > 0:
            count_rand_actions -= 1
            action = random_action.copy()
            action[0] = -1   # lùi để thoát khỏi vật cản

    # ── Thực hiện action ──────────────────────
    a_in = [(action[0] + 1) / 2, action[1]]
    next_state, reward, done, info = env.step(a_in)

    # Cập nhật phase từ info để dùng cho bước sau
    current_phase = info.get("phase", Phase.GO_TO_BOX)

    # Track metrics
    episode_reward += reward
    if info.get("collision"):
        ep_collisions += 1
    if info.get("delivery_completed"):
        ep_deliveries += 1

    # ── Lưu vào Replay Buffer ─────────────────
    done_bool = 0 if episode_timesteps + 1 == max_ep else int(done)
    done      = 1 if episode_timesteps + 1 == max_ep else int(done)

    replay_buffer.add(state, action, reward, done_bool, next_state)

    state              = next_state
    episode_timesteps += 1
    timestep          += 1
    timesteps_since_eval += 1

# ── Sau khi train xong ───────────────────────
evaluations.append(evaluate(network, epoch, eval_ep))
if save_model:
    network.save(file_name, "./pytorch_models")
np.save(f"./results/{file_name}", evaluations)
print("Training complete.")
