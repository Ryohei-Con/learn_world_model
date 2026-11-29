"""
最小の SAC (Soft Actor-Critic) で Pendulum (振り子の振り上げ) を解く。
SAC は連続行動のためのアルゴリズムなので、連続行動の代表的な小問題 Pendulum を使う。
main.py (Actor-Critic) との主な違い:
  1. 目的関数にエントロピー項を加える (最大エントロピー強化学習)
  2. off-policy: リプレイバッファに経験を貯め、過去のデータも使い回す
  3. Critic は V(s) ではなく Q(s,a) を 2 つ学習し、小さい方を使う (+ ターゲットネットワーク)
  4. Actor は再パラメータ化トリックで Q を直接微分して更新する
  5. 温度 α (エントロピーの重み) も自動調整する
ネットワーク (mlp) は main.py のものを使う。
"""
import copy
import math
import torch
import torch.nn as nn
from torch.distributions import Normal

from RL.main import mlp, plot_returns


# ============================================================
# 1. 環境: Pendulum (OpenAI Gym の Pendulum-v1 と同じ物理)
#    状態 s = [cos θ, sin θ, θ'] (θ = 0 が真上)
#    行動 a ∈ [-1, 1] → トルク 2a
#    報酬 r = -(θ^2 + 0.1 θ'^2 + 0.001 u^2)  (真上で静止していれば 0, それ以外は負)
#    終端なし, 200 ステップで時間切れ
# ============================================================
class Pendulum:
    def __init__(self, max_steps=200):
        self.g, self.m, self.l, self.dt = 10.0, 1.0, 1.0, 0.05
        self.max_torque, self.max_speed = 2.0, 8.0
        self.max_steps = max_steps

    def obs(self):
        return torch.tensor([math.cos(self.th), math.sin(self.th), self.th_dot])

    def reset(self):
        self.th = torch.empty(1).uniform_(-math.pi, math.pi).item()
        self.th_dot = torch.empty(1).uniform_(-1, 1).item()
        self.t = 0
        return self.obs()

    def step(self, action):
        u = self.max_torque * max(-1.0, min(1.0, float(action)))
        th_norm = (self.th + math.pi) % (2 * math.pi) - math.pi  # [-π, π) に正規化
        reward = -(th_norm**2 + 0.1 * self.th_dot**2 + 0.001 * u**2)

        self.th_dot += (3 * self.g / (2 * self.l) * math.sin(self.th)
                        + 3.0 / (self.m * self.l**2) * u) * self.dt
        self.th_dot = max(-self.max_speed, min(self.max_speed, self.th_dot))
        self.th += self.th_dot * self.dt

        self.t += 1
        return self.obs(), reward, False, self.t >= self.max_steps


OBS_DIM, ACT_DIM = 3, 1


# ============================================================
# 2. ネットワーク
#    Actor : π_θ(a|s) = tanh(N(μ_θ(s), σ_θ(s)^2))   … ガウス分布を tanh で [-1, 1] に押し込む
#    Critic: Q_φ1(s,a), Q_φ2(s,a)  + それぞれのターゲットネットワーク
# ============================================================
class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(OBS_DIM, 2 * ACT_DIM, hidden=256)  # 出力: [μ, log σ]

    def forward(self, s):
        mu, log_std = self.net(s).chunk(2, dim=-1)
        dist = Normal(mu, log_std.clamp(-20, 2).exp())
        u = dist.rsample()                # 再パラメータ化: u = μ + σ·ε, ε ~ N(0,1)
        a = torch.tanh(u)
        # 変数変換 a = tanh(u) のヤコビアン補正: log π(a|s) = log N(u) - log(1 - tanh(u)^2)
        log_prob = (dist.log_prob(u) - torch.log(1 - a**2 + 1e-6)).sum(-1)
        return a, log_prob


class QNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(OBS_DIM + ACT_DIM, 1, hidden=256)

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1)).squeeze(-1)


# ============================================================
# 3. リプレイバッファ (off-policy なので過去の経験を貯めておく)
# ============================================================
class ReplayBuffer:
    def __init__(self, capacity):
        self.s = torch.zeros(capacity, OBS_DIM)
        self.a = torch.zeros(capacity, ACT_DIM)
        self.r = torch.zeros(capacity)
        self.s_next = torch.zeros(capacity, OBS_DIM)
        self.d = torch.zeros(capacity)
        self.capacity, self.ptr, self.size = capacity, 0, 0

    def add(self, s, a, r, s_next, d):
        i = self.ptr
        self.s[i], self.a[i], self.r[i], self.s_next[i], self.d[i] = s, a, r, s_next, d
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n):
        idx = torch.randint(0, self.size, (n,))
        return self.s[idx], self.a[idx], self.r[idx], self.s_next[idx], self.d[idx]


actor = Actor()
q1, q2 = QNet(), QNet()
q1_target, q2_target = copy.deepcopy(q1), copy.deepcopy(q2)  # ターゲットネットワーク
log_alpha = torch.zeros(1, requires_grad=True)                # α = exp(log α) > 0

actor_opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
q_opt = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=3e-4)
alpha_opt = torch.optim.Adam([log_alpha], lr=3e-4)

GAMMA = 0.99
TAU = 0.005                     # ターゲットネットワークの追従率
BATCH_SIZE = 256
TARGET_ENTROPY = -float(ACT_DIM)  # 目標エントロピー = -(行動の次元数)
WARMUP_STEPS = 1000             # 最初はランダム行動でバッファを埋める
TOTAL_STEPS = 15_000

buffer = ReplayBuffer(TOTAL_STEPS)
env = Pendulum()
s = env.reset()
ep_return, returns = 0.0, []

# ============================================================
# 4. 学習ループ: 「1 ステップ動く → バッファから 1 回更新」を繰り返す
# ============================================================
for step in range(1, TOTAL_STEPS + 1):
    # ---- (a) 1 ステップ動いてバッファに保存 ----
    if step <= WARMUP_STEPS:
        a = torch.empty(ACT_DIM).uniform_(-1, 1)
    else:
        with torch.no_grad():
            a, _ = actor(s)
    s_next, r, terminated, truncated = env.step(a.item())
    buffer.add(s, a, r, s_next, float(terminated))  # 時間切れは「終端」扱いしない

    ep_return += r
    s = s_next
    if terminated or truncated:
        returns.append(ep_return)
        ep_return = 0.0
        s = env.reset()

    if step <= WARMUP_STEPS:
        continue

    S, A, R, S_next, D = buffer.sample(BATCH_SIZE)
    alpha = log_alpha.exp().detach()

    # ---- (b) Critic: ソフトベルマン方程式の TD ターゲット ----
    #   y = r + γ(1-d) [ min_i Q_target_i(s', a') - α log π(a'|s') ],  a' ~ π(·|s')
    with torch.no_grad():
        a_next, log_prob_next = actor(S_next)
        q_next = torch.min(q1_target(S_next, a_next), q2_target(S_next, a_next))
        y = R + GAMMA * (1.0 - D) * (q_next - alpha * log_prob_next)
    q_loss = ((q1(S, A) - y) ** 2).mean() + ((q2(S, A) - y) ** 2).mean()
    q_opt.zero_grad()
    q_loss.backward()
    q_opt.step()

    # ---- (c) Actor:  min E[ α log π(a|s) - min_i Q_i(s, a) ],  a = tanh(μ + σε) ----
    a_new, log_prob = actor(S)
    q_new = torch.min(q1(S, a_new), q2(S, a_new))
    actor_loss = (alpha * log_prob - q_new).mean()
    actor_opt.zero_grad()
    actor_loss.backward()
    actor_opt.step()

    # ---- (d) 温度 α: エントロピーが目標値より低ければ α を上げる ----
    alpha_loss = -(log_alpha * (log_prob.detach() + TARGET_ENTROPY)).mean()
    alpha_opt.zero_grad()
    alpha_loss.backward()
    alpha_opt.step()

    # ---- (e) ターゲットネットワークをゆっくり追従:  φ' ← τφ + (1-τ)φ' ----
    with torch.no_grad():
        for net, target in ((q1, q1_target), (q2, q2_target)):
            for p, p_t in zip(net.parameters(), target.parameters()):
                p_t.mul_(1 - TAU).add_(TAU * p)

    if step % 1000 == 0:
        last10 = returns[-10:]
        print(f"step {step:6d} | episodes {len(returns):3d} | "
              f"avg return (last 10) {sum(last10) / max(len(last10), 1):8.1f} | alpha {alpha.item():.3f}")

plot_returns(returns, "SAC on Pendulum", "returns_sac.png")
