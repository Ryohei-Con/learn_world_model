"""
最小の Actor-Critic (Advantage Actor-Critic, TD(0)) で CartPole を解く。
依存: PyTorch のみ (環境も自前実装)
CartPole と mlp は ppo.py / sac.py からも import して使う。
"""
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.distributions import Categorical


# ============================================================
# 1. 環境: CartPole (OpenAI Gym の CartPole-v1 と同じ物理)
#    状態 s = [カート位置 x, カート速度 x', ポール角度 θ, 角速度 θ']
#    行動 a ∈ {0: 左に押す, 1: 右に押す}
#    報酬 r = 1 (倒れずにいる 1 ステップごと), 最大 500 ステップ
# ============================================================
class CartPole:
    def __init__(self, max_steps=500):
        self.gravity, self.m_cart, self.m_pole, self.length = 9.8, 1.0, 0.1, 0.5
        self.force_mag, self.dt = 10.0, 0.02
        self.max_steps = max_steps

    def reset(self):
        self.state = torch.empty(4).uniform_(-0.05, 0.05)
        self.t = 0
        return self.state.clone()

    def force(self, action):
        # 行動 → カートに加える力. 離散行動 {0, 1} → ±10N
        return self.force_mag if action == 1 else -self.force_mag

    def step(self, action):
        """
        input:
            action
        output:
            state(x, dot(x), theta, dot(theta)), reward, terminated, truncated
        """
        x, x_dot, th, th_dot = self.state.tolist()
        force = self.force(action)
        cos, sin = math.cos(th), math.sin(th)
        total_m = self.m_cart + self.m_pole
        pml = self.m_pole * self.length

        # 運動方程式 (オイラー法で積分)
        tmp = (force + pml * th_dot**2 * sin) / total_m
        th_acc = (self.gravity * sin - cos * tmp) / (
            self.length * (4.0 / 3.0 - self.m_pole * cos**2 / total_m))
        x_acc = tmp - pml * th_acc * cos / total_m
        x, x_dot = x + self.dt * x_dot, x_dot + self.dt * x_acc
        th, th_dot = th + self.dt * th_dot, th_dot + self.dt * th_acc

        self.state = torch.tensor([x, x_dot, th, th_dot])
        self.t += 1
        terminated = abs(x) > 2.4 or abs(th) > 12 * math.pi / 180  # 倒れた / はみ出した (失敗)
        truncated = self.t >= self.max_steps                        # 時間切れ (失敗ではない)
        return self.state.clone(), 1.0, terminated, truncated


# ============================================================
# 2. ネットワーク
#    Actor : π_θ(a|s) … 状態 → 行動の確率分布 (logits)
#    Critic: V_φ(s)   … 状態 → 状態価値 (スカラー)
# ============================================================
def mlp(in_dim, out_dim, hidden=64):
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, out_dim),
    )


# ============================================================
# 学習曲線の描画: エピソードごとの収益 (薄い線) と移動平均 (濃い線)
# ============================================================
def plot_returns(returns, title, filename, window=10):
    returns = np.asarray(returns, dtype=float)
    plt.figure(figsize=(8, 4))
    plt.plot(returns, color="#2a78d6", alpha=0.3, linewidth=1, label="return (per episode)")
    if len(returns) >= window:
        moving_avg = np.convolve(returns, np.ones(window) / window, mode="valid")
        plt.plot(np.arange(window - 1, len(returns)), moving_avg,
                 color="#2a78d6", linewidth=2, label=f"moving average ({window} episodes)")
    plt.xlabel("episode")
    plt.ylabel("return")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.gca().spines[["top", "right"]].set_visible(False)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    print(f"saved: {filename}")
    plt.close()


# ============================================================
# 3. 学習ループ: 「N ステップ集める → 1 回更新」を繰り返す
# ============================================================
def main():
    actor = mlp(4, 2)
    critic = mlp(4, 1)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)

    GAMMA = 0.99           # 割引率 γ
    N_STEPS = 16           # 何ステップ集めるごとに 1 回更新するか
    TOTAL_STEPS = 100_000  # 環境と相互作用する総ステップ数

    env = CartPole()
    s = env.reset()
    ep_return, returns = 0.0, []

    for update in range(TOTAL_STEPS // N_STEPS):
        # ---- (a) 現在の方策 π_θ で N ステップ分の経験を集める ----
        states, actions, rewards, next_states, dones = [], [], [], [], []
        for _ in range(N_STEPS):
            with torch.no_grad():
                # サンプリング
                a = Categorical(logits=actor(s)).sample().item()  # a ~ π_θ(·|s)
            s_next, r, terminated, truncated = env.step(a)

            states.append(s)
            actions.append(a)
            rewards.append(r)
            next_states.append(s_next)
            dones.append(float(terminated))  # 時間切れは「終端」扱いしない

            ep_return += r
            s = s_next
            if terminated or truncated:  # エピソードが終わったらリセットして続行
                returns.append(ep_return)
                ep_return = 0.0
                s = env.reset()

        S = torch.stack(states)            # (N, 4)
        A = torch.tensor(actions)          # (N,)
        R = torch.tensor(rewards)          # (N,)
        S_next = torch.stack(next_states)  # (N, 4)
        D = torch.tensor(dones)            # (N,)

        # ---- (b) Critic: TD ターゲットと TD 誤差 δ (= アドバンテージの推定) ----
        V = critic(S).squeeze(-1)                                   # V_φ(s_t)
        with torch.no_grad():
            td_target = R + GAMMA * (1.0 - D) * critic(S_next).squeeze(-1)  # r_t + γ V_φ(s_{t+1})
        advantage = (td_target - V).detach()                        # δ_t ≈ A(s_t, a_t)

        critic_loss = ((td_target - V) ** 2).mean()                 # (δ_t)^2 を小さくする
        critic_opt.zero_grad()
        critic_loss.backward()
        critic_opt.step()

        # ---- (c) Actor: 方策勾配  ∇_θ J ≈ E[ ∇_θ log π_θ(a_t|s_t) · δ_t ] ----
        log_prob = Categorical(logits=actor(S)).log_prob(A)         # log π_θ(a_t|s_t)
        actor_loss = -(log_prob * advantage).mean()                 # J を最大化 = -J を最小化
        actor_opt.zero_grad()
        actor_loss.backward()
        actor_opt.step()

        # ---- ログ ----
        if (update + 1) % 300 == 0:
            last10 = returns[-10:]
            print(f"step {(update + 1) * N_STEPS:6d} | episodes {len(returns):4d} | "
                  f"avg return (last 10) {sum(last10) / max(len(last10), 1):6.1f}")

    plot_returns(returns, "Actor-Critic on CartPole", "returns_actor_critic.png")


if __name__ == "__main__":
    main()
