# 最小 PPO で CartPole を解く

`ppo.py` は **PPO（Proximal Policy Optimization, clip 版）** の最小実装です（Schulman et al., 2017）。
環境 `CartPole` とネットワーク `mlp` は `main.py` のものを import して使います。

```bash
python ppo.py
```

先に [README.md](README.md)（Actor-Critic）を読んでいる前提で、**main.py との差分** だけを説明します。

| | Actor-Critic (`main.py`) | PPO (`ppo.py`) |
|---|---|---|
| 1 回の収集 | 16 ステップ | 2048 ステップ |
| アドバンテージ | TD 誤差 $\delta_t$ | GAE $\hat A_t$ |
| データの使い方 | 1 回勾配を取ったら捨てる | 10 エポック × ミニバッチで使い回す |
| Actor の損失 | $-\log\pi_\theta(a_t\mid s_t)\,\delta_t$ | $-\min\big(\rho_t \hat A_t,\ \mathrm{clip}(\rho_t,1\pm\epsilon)\hat A_t\big)$ |

コード中、PPO で新しく増えた箇所には `[PPO]` と書いてあります。

---

## 1. 動機：Actor-Critic はデータを 1 回しか使えない

方策勾配定理は「**今の** 方策 $\pi_\theta$ についての期待値」でした。

$$
\nabla_\theta J = \mathbb{E}_{\pi_\theta}\big[\nabla_\theta\log\pi_\theta(a\mid s)\,A(s,a)\big]
$$

1 回更新して $\theta$ が変わると、手元のデータは「古い方策 $\pi_{\theta_\text{old}}$」で集めたものになり、この式がそのままでは使えなくなります。
そのため `main.py` では、毎回データを捨てて集め直していました。サンプル効率が悪いやり方です。

かといって学習率を上げて 1 回で大きく動かすと、方策が壊れて二度と良いデータが集まらなくなる、ということが起こります。

PPO はこの問題に対して、**古いデータを重要度比で補正して何度も使い、その代わり方策が動きすぎないようにクリップする** という方法をとります。

---

## 2. 重要度サンプリングによる代理目的関数

古い方策 $\pi_{\theta_\text{old}}$ で集めたデータを使って、新しい方策 $\pi_\theta$ の良さを測りたい、という状況です。
重要度比を次のように定義します。

$$
\rho_t(\theta) = \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_\text{old}}(a_t\mid s_t)}
$$

これを使い、次の **代理目的関数（surrogate objective）** を考えます。

$$
L^{\text{CPI}}(\theta) = \mathbb{E}_{\pi_{\theta_\text{old}}}\big[\rho_t(\theta)\,\hat A_t\big]
$$

$\theta = \theta_\text{old}$ でこれを微分すると、$\nabla\rho_t = \rho_t\nabla\log\pi_\theta$ であり、$\rho_t(\theta_\text{old}) = 1$ なので、

$$
\nabla_\theta L^{\text{CPI}}\Big|_{\theta=\theta_\text{old}} = \mathbb{E}_{\pi_{\theta_\text{old}}}\big[\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,\hat A_t\big]
$$

となり、**方策勾配と一致** します。
つまり $L^{\text{CPI}}$ は「$\theta_\text{old}$ の近くでは $J$ と同じ方向に増える関数」です。
`main.py` の Actor 損失 $-\log\pi_\theta\cdot\delta$ は、これを 1 回だけ微分して使っていたことに相当します。

ただし $\theta$ が $\theta_\text{old}$ から離れると、この近似は信用できなくなります。
$L^{\text{CPI}}$ を何度も最大化すると $\rho_t$ がいくらでも大きくなり、方策が壊れます。

---

## 3. クリップ：方策を動かしすぎない

PPO の目的関数は次のとおりです。

$$
L^{\text{CLIP}}(\theta) = \mathbb{E}\Big[\min\big(\rho_t(\theta)\hat A_t,\ \mathrm{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon)\,\hat A_t\big)\Big], \qquad \epsilon = 0.2
$$

場合分けすると意味が分かります。

- **$\hat A_t > 0$（良い行動）**：その行動の確率を上げたい（$\rho_t$ を大きくしたい）。
  しかし $\rho_t > 1+\epsilon$ になると目的関数は $(1+\epsilon)\hat A_t$ で頭打ちになり、勾配が 0 になります。これ以上は確率を上げません。
- **$\hat A_t < 0$（悪い行動）**：その行動の確率を下げたい（$\rho_t$ を小さくしたい）。
  しかし $\rho_t < 1-\epsilon$ になると頭打ちになり、これ以上は確率を下げません。

$\min$ を取っているので、「改善しすぎ」は無視されます。一方で「悪化」（例えば $\hat A_t>0$ なのに $\rho_t$ が小さくなった場合）は、クリップされずにそのまま罰として残ります。
その結果、$L^{\text{CLIP}}$ は $L^{\text{CPI}}$ の悲観的な下界になります。

```python
ratio = torch.exp(log_prob - old_log_prob[idx])          # ρ_t (log の差で計算すると数値的に安定)
surr1 = ratio * adv[idx]
surr2 = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * adv[idx]
actor_loss = -torch.min(surr1, surr2).mean()            # 最大化したいのでマイナス
```

`old_log_prob` はデータ収集時に記録しておき、更新中は固定します。収集時は `no_grad` の中で計算しているので、定数として扱われます。

---

## 4. GAE（Generalized Advantage Estimation）

`main.py` ではアドバンテージを 1 ステップの TD 誤差 $\delta_t$ で推定しました。
$\delta_t$ は分散が小さい反面、Critic の誤差がそのまま乗るのでバイアスが大きいという欠点があります。
逆に、モンテカルロ収益 $G_t - V(s_t)$ はバイアスがない代わりに分散が大きくなります。

GAE は、その間を $\lambda\in[0,1]$ で補間します（Schulman et al., 2016）。

$$
\hat A_t = \sum_{l=0}^{\infty}(\gamma\lambda)^l\,\delta_{t+l}, \qquad \delta_t = r_t + \gamma(1-d_t)V_\phi(s_{t+1}) - V_\phi(s_t)
$$

- $\lambda = 0$：$\hat A_t = \delta_t$（`main.py` と同じ）
- $\lambda = 1$：$\hat A_t = \sum_l \gamma^l r_{t+l} - V(s_t)$（モンテカルロ）
- `ppo.py` では $\lambda = 0.95$ を使っています。

無限和は、後ろから漸化式で計算します。

$$
\hat A_t = \delta_t + \gamma\lambda\,(1 - e_t)\,\hat A_{t+1}
$$

```python
for t in reversed(range(N_STEPS)):
    gae = delta[t] + GAMMA * LAMBDA * (1.0 - E[t]) * gae
    adv[t] = gae
```

**2 種類の終了フラグ**：

- $d_t$（`dones`）：失敗（terminated）したときだけ 1。$\delta_t$ の中でブートストラップを止めます（`main.py` と同じ）。
- $e_t$（`ends`）：terminated または truncated で 1。**エピソードの切れ目を越えて** 次のエピソードの $\delta$ を足し込まないようにします。

時間切れでは $d_t = 0, e_t = 1$ になります。「$V(s_{t+1})$ でブートストラップはするが、次のエピソードの $\delta$ は足さない」という扱いです。

---

## 5. Critic の目標値

Critic の目標値には $\hat A_t + V_{\phi_\text{old}}(s_t)$ を使います。これは TD($\lambda$) の $\lambda$-収益に相当します。

$$
L_{\text{critic}}(\phi) = \mathbb{E}\big[(V_\phi(s_t) - V^{\text{target}}_t)^2\big], \qquad V^{\text{target}}_t = \hat A_t + V_{\phi_\text{old}}(s_t)
$$

$V^{\text{target}}_t$ も収集直後に計算して固定します。

---

## 6. アドバンテージの正規化

```python
adv = (adv - adv.mean()) / (adv.std() + 1e-8)
```

論文の式にはありませんが、ほぼすべての PPO 実装に入っている定番の処理です。
アドバンテージのスケールが報酬の大きさや学習の進み具合に左右されなくなり、学習率を選びやすくなります。
平均を引くことは、方策勾配定理の Step 6 と同じく、ベースラインを引くことに相当します。

---

## 7. アルゴリズムまとめ

```
繰り返し:
    (a) π_θ_old で N=2048 ステップ動き、(s, a, r, s', d, e, log π_old(a|s)) を集める
    (b) δ_t と GAE Â_t を計算し、V_target = Â + V とする。Â を正規化する
    (c) K=10 エポック繰り返す:
          データをシャッフルし、64 個ずつのミニバッチで
            Critic: (V_φ(s) - V_target)^2 を最小化
            Actor : -L^CLIP を最小化
```

| ハイパーパラメータ | 値 |
|---|---|
| `GAMMA` $\gamma$ | 0.99 |
| `LAMBDA` $\lambda$ | 0.95 |
| `CLIP_EPS` $\epsilon$ | 0.2 |
| `N_STEPS` | 2048 |
| `N_EPOCHS` | 10 |
| `BATCH_SIZE` | 64 |
| 学習率 (Actor / Critic) | 3e-4 / 1e-3 |

**省略したもの**（論文や Stable-Baselines3 などにはあるもの）：

- エントロピーボーナス $c_2 H[\pi_\theta]$
- 価値関数損失のクリップ
- 並列環境
- 学習率のアニーリング
- 勾配クリッピング

CartPole 程度なら、これらがなくても解けます。
