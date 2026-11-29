"""
最小の PPO (Proximal Policy Optimization, clip 版) で CartPole を解く。
main.py (Actor-Critic) との違いは 3 か所だけ:
  1. アドバンテージを GAE で推定する
  2. 集めたデータで「複数エポック × ミニバッチ」更新する
  3. Actor の損失を「重要度比をクリップした代理目的関数」にする
環境 (CartPole) とネットワーク (mlp) は main.py のものを使う。
"""
import torch
from torch.distributions import Categorical

from RL.main import CartPole, mlp, plot_returns

actor = mlp(4, 2)   # π_θ(a|s)
critic = mlp(4, 1)  # V_φ(s)
actor_opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)

GAMMA = 0.99           # 割引率 γ
LAMBDA = 0.95          # GAE の λ
CLIP_EPS = 0.2         # クリップ幅 ε
N_STEPS = 2048         # 1 回の収集で集めるステップ数
N_EPOCHS = 10          # 同じデータを何周使うか
BATCH_SIZE = 64        # ミニバッチサイズ
TOTAL_STEPS = 100_000

env = CartPole()
s = env.reset()
ep_return, returns = 0.0, []

for update in range(TOTAL_STEPS // N_STEPS):
    # ---- (a) 現在の方策 π_θ_old で N ステップ分の経験を集める (main.py と同じ) ----
    states, actions, rewards, next_states, dones, ends, old_log_probs = [], [], [], [], [], [], []
    for _ in range(N_STEPS):
        with torch.no_grad():
            dist = Categorical(logits=actor(s))
            a = dist.sample()
        s_next, r, terminated, truncated = env.step(a.item())

        states.append(s)
        actions.append(a.item())
        rewards.append(r)
        next_states.append(s_next)
        dones.append(float(terminated))              # ブートストラップを止める (失敗のみ)
        ends.append(float(terminated or truncated))  # GAE の累積を止める (エピソードの切れ目)
        old_log_probs.append(dist.log_prob(a))       # log π_θ_old(a_t|s_t) を覚えておく  [PPO]

        ep_return += r
        s = s_next
        if terminated or truncated:
            returns.append(ep_return)
            ep_return = 0.0
            s = env.reset()

    S = torch.stack(states)
    A = torch.tensor(actions)
    R = torch.tensor(rewards)
    S_next = torch.stack(next_states)
    D = torch.tensor(dones)
    E = torch.tensor(ends)
    old_log_prob = torch.stack(old_log_probs)

    # ---- (b) GAE:  Â_t = δ_t + γλ Â_{t+1}  (後ろから計算)  [PPO] ----
    with torch.no_grad():
        V = critic(S).squeeze(-1)
        V_next = critic(S_next).squeeze(-1)
        delta = R + GAMMA * (1.0 - D) * V_next - V   # δ_t (main.py の advantage と同じ)
        adv = torch.zeros(N_STEPS)
        gae = 0.0
        for t in reversed(range(N_STEPS)):
            gae = delta[t] + GAMMA * LAMBDA * (1.0 - E[t]) * gae
            adv[t] = gae
        v_target = adv + V                           # Critic の目標値 (λ-return)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # アドバンテージの正規化 (実装上の定番)

    # ---- (c) 同じデータで N_EPOCHS 周、ミニバッチ更新  [PPO] ----
    for epoch in range(N_EPOCHS):
        for idx in torch.randperm(N_STEPS).split(BATCH_SIZE):
            # Critic: (V_φ(s) - V_target)^2
            critic_loss = ((critic(S[idx]).squeeze(-1) - v_target[idx]) ** 2).mean()
            critic_opt.zero_grad()
            critic_loss.backward()
            critic_opt.step()

            # Actor: クリップ付き代理目的関数
            #   ρ_t = π_θ(a|s) / π_θ_old(a|s)
            #   L = -E[ min(ρ_t Â_t, clip(ρ_t, 1-ε, 1+ε) Â_t) ]
            log_prob = Categorical(logits=actor(S[idx])).log_prob(A[idx])
            ratio = torch.exp(log_prob - old_log_prob[idx])
            surr1 = ratio * adv[idx]
            surr2 = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * adv[idx]
            actor_loss = -torch.min(surr1, surr2).mean()
            actor_opt.zero_grad()
            actor_loss.backward()
            actor_opt.step()

    last10 = returns[-10:]
    print(f"step {(update + 1) * N_STEPS:6d} | episodes {len(returns):4d} | "
          f"avg return (last 10) {sum(last10) / max(len(last10), 1):6.1f}")

plot_returns(returns, "PPO on CartPole", "returns_ppo.png")
