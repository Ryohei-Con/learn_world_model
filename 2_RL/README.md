# 最小 Actor-Critic で CartPole を解く

`main.py`（約 150 行、PyTorch のみ）は **Advantage Actor-Critic（1 ステップ TD 版）** の最小実装です。
環境の CartPole も自前で実装しているので gym は不要です。

```bash
python main.py
```

数分で `avg return (last 10)` が 500（上限）に届けば学習成功です。
乱数シードを固定していないので、実行するたびに学習曲線は変わります。成功したときのログの例:

```
step  20000 | ... avg return (last 10)   75.3
step  40000 | ... avg return (last 10)  117.9
step  55000 | ... avg return (last 10)  500.0
```

---

## 0. コードの全体像

| `main.py` の部分 | 中身 | 対応する数式 |
|---|---|---|
| 1. `CartPole` | 環境 | MDP $(\mathcal{S}, \mathcal{A}, P, r, \gamma)$ |
| 2. `actor`, `critic` | 2 つの NN | $\pi_\theta(a\mid s)$, $V_\phi(s)$ |
| 3-(a) | 経験を集める | $a_t \sim \pi_\theta(\cdot\mid s_t)$ |
| 3-(b) | Critic の更新 | $\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$, 損失 $\delta_t^2$ |
| 3-(c) | Actor の更新 | $\nabla_\theta J \approx \mathbb{E}[\nabla_\theta \log\pi_\theta(a_t\mid s_t)\,\delta_t]$ |

---

## 1. 問題設定（強化学習の目的）

エージェントは各時刻 $t$ に状態 $s_t$ を見て行動 $a_t$ を選び、報酬 $r_t$ を受け取って次の状態 $s_{t+1}$ に移ります。

**CartPole** では

- 状態 $s = (x, \dot x, \theta, \dot\theta)$：カートの位置・速度、ポールの角度・角速度
- 行動 $a \in \{0, 1\}$：左に押す / 右に押す
- 報酬 $r_t = 1$：倒れずにいる 1 ステップごとにもらえる
- 終了：$|x| > 2.4$ または $|\theta| > 12^\circ$ で失敗（**terminated**）、500 ステップで時間切れ（**truncated**）

目的は、確率的な方策 $\pi_\theta(a\mid s)$ のもとで **割引累積報酬の期待値** を最大化することです。

$$
J(\theta) = \mathbb{E}_{\pi_\theta}\left[\sum_{t=0}^{\infty} \gamma^t r_t\right], \qquad \gamma = 0.99 \;(\texttt{GAMMA})
$$

---

## 2. 価値関数

方策 $\pi$ のもとで、状態 $s$ から先に得られる割引累積報酬の期待値を **状態価値** と呼びます。

$$
V^\pi(s) = \mathbb{E}_\pi\left[\sum_{k=0}^{\infty}\gamma^k r_{t+k} \,\middle|\, s_t = s\right]
$$

状態 $s$ で行動 $a$ を取り、その後は $\pi$ に従った場合の期待値が **行動価値** です。

$$
Q^\pi(s,a) = \mathbb{E}_\pi\left[\sum_{k=0}^{\infty}\gamma^k r_{t+k} \,\middle|\, s_t = s, a_t = a\right]
$$

両者の差が **アドバンテージ** で、「行動 $a$ が平均的な行動と比べてどれだけ良いか」を表します。

$$
A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s)
$$

$V$ には次の再帰式（**ベルマン方程式**）が成り立ちます。

$$
V^\pi(s_t) = \mathbb{E}_\pi\left[r_t + \gamma V^\pi(s_{t+1})\right]
$$

---

## 3. 方策勾配定理（Actor が依拠する式）

$J(\theta)$ の勾配は次のように書けます（方策勾配定理）。

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}\left[\nabla_\theta \log \pi_\theta(a_t\mid s_t)\; A^{\pi}(s_t, a_t)\right]
$$

直感的には次のとおりです。

- $\nabla_\theta \log \pi_\theta(a\mid s)$ は「行動 $a$ の確率を上げる方向」
- その方向に $A(s,a)$ で重みを付ける：平均より良い行動（$A>0$）は確率を上げ、悪い行動（$A<0$）は確率を下げる

$A$ の代わりに収益 $G_t = \sum_k \gamma^k r_{t+k}$ を使うと REINFORCE になりますが、$G_t$ は分散が非常に大きいという欠点があります。
ベースライン $V(s)$ を引いた $A = Q - V$ を使うと、期待値を変えずに分散を下げられます。

---

## 4. TD 誤差でアドバンテージを推定する（Critic の役割）

真の $A^\pi$ は分からないので、学習中の Critic $V_\phi(s)$ を使って推定します。
ベルマン方程式から $Q^\pi(s_t,a_t) = \mathbb{E}[r_t + \gamma V^\pi(s_{t+1})]$ なので、

$$
A^\pi(s_t,a_t) = Q^\pi(s_t,a_t) - V^\pi(s_t) \;\approx\; \underbrace{r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)}_{\textbf{TD 誤差 } \delta_t}
$$

となります。$V_\phi = V^\pi$ であれば $\mathbb{E}[\delta_t \mid s_t, a_t] = A^\pi(s_t,a_t)$ が厳密に成り立ちます。

このように **自分自身の予測 $V_\phi(s_{t+1})$ を使って目標を作る**（ブートストラップする）点が、REINFORCE とベースラインの組み合わせと Actor-Critic を分けるポイントです。

### エピソード終端の扱い

失敗して終わった（terminated）$s_{t+1}$ からは、もう報酬がもらえないので $V(s_{t+1}) = 0$ とします。終了フラグ $d_t \in \{0,1\}$ を使うと TD ターゲット $y_t$ は次のようになります。

$$
y_t = r_t + \gamma (1 - d_t)\, V_\phi(s_{t+1})
$$

一方、**時間切れ（truncated）は失敗ではありません**。まだ先がある状態なので $d_t = 0$ のままブートストラップします。
コードでは `dones.append(float(terminated))` として truncated を含めていません。

```python
V = critic(S).squeeze(-1)                                   # V_φ(s_t)
with torch.no_grad():
    td_target = R + GAMMA * (1.0 - D) * critic(S_next).squeeze(-1)  # y_t
advantage = (td_target - V).detach()                        # δ_t
```

---

## 5. Critic の更新

Critic は $V_\phi(s_t)$ を TD ターゲット $y_t$ に近づけるように、二乗誤差を最小化します。

$$
L_{\text{critic}}(\phi) = \frac{1}{N}\sum_{t} \left( y_t - V_\phi(s_t) \right)^2 = \frac{1}{N}\sum_t \delta_t^2
$$

ポイントは **$y_t$ を定数として扱う**（`torch.no_grad()` で計算する）ことです。
$y_t$ にも $\phi$ が含まれていますが、そこからは勾配を流しません（semi-gradient TD）。
目標まで一緒に動いてしまうと学習が不安定になるためです。

```python
critic_loss = ((td_target - V) ** 2).mean()
```

---

## 6. Actor の更新

方策勾配定理の $A$ を $\delta_t$ に置き換え、$N$ 個のサンプルで期待値を近似します。

$$
\nabla_\theta J(\theta) \approx \frac{1}{N}\sum_t \nabla_\theta \log\pi_\theta(a_t\mid s_t)\; \delta_t
$$

PyTorch は「損失を最小化する」ので、勾配が上の式の符号反転になる損失を作ります。

$$
L_{\text{actor}}(\theta) = -\frac{1}{N}\sum_t \log\pi_\theta(a_t\mid s_t)\; \delta_t
$$

ここで **$\delta_t$ は `.detach()` して定数扱い** にします。
$\delta_t$ はあくまで「どれだけ確率を上げ下げするか」の重みであり、Actor の損失を通じて Critic を動かしてはいけません。

```python
log_prob = Categorical(logits=actor(S)).log_prob(A)   # log π_θ(a_t|s_t)
actor_loss = -(log_prob * advantage).mean()
```

`Categorical(logits=...)` は、出力 $z$ をソフトマックス $\pi_\theta(a\mid s) = \dfrac{e^{z_a}}{\sum_{a'} e^{z_{a'}}}$ に通した離散分布です。
`.sample()` で行動をサンプリングし、`.log_prob(a)` で $\log\pi_\theta(a\mid s)$ を計算します。

---

## 7. アルゴリズムまとめ

```
θ (Actor), φ (Critic) を初期化
繰り返し:
    (a) 現在の π_θ で N ステップ動き、(s_t, a_t, r_t, s_{t+1}, d_t) を集める
    (b) δ_t = r_t + γ(1 - d_t) V_φ(s_{t+1}) - V_φ(s_t)
        φ ← φ - α_φ ∇_φ (1/N) Σ δ_t²                   # Critic
    (c) θ ← θ + α_θ (1/N) Σ ∇_θ log π_θ(a_t|s_t) δ_t    # Actor
```

| ハイパーパラメータ | 値 | 意味 |
|---|---|---|
| `GAMMA` | 0.99 | 割引率 $\gamma$ |
| `N_STEPS` | 16 | 何ステップごとに更新するか（$N$） |
| `TOTAL_STEPS` | 100,000 | 総ステップ数 |
| `lr` | 1e-3 | Actor と Critic の学習率（Adam） |

**補足（`N_STEPS` について）**: 実装の途中で「1 エピソードごとに 1 回更新」も試しましたが、更新回数が少なく、学習が遅く不安定でした。
16 ステップごとに更新するほうが安定します（32 でも学習しますが、ふらつきが大きくなります）。

**on-policy であること**: 集めたデータは「今の $\pi_\theta$」で得たものなので、1 回の更新に使ったら捨てます（毎回 `states = []` から集め直す）。
方策勾配定理の期待値は $\pi_\theta$ についての期待値なので、古い方策のデータは（そのままでは）使えません。

---

## 8. PPO への橋渡し

このコードの構造（**N ステップ集める → アドバンテージを計算 → 更新**）は、PPO とほぼ同じです。PPO で変わるのは主に次の 3 点です。

1. **アドバンテージ推定**: 1 ステップの $\delta_t$ の代わりに、$\delta_t$ を指数平均する GAE を使います。
   $\hat A_t = \sum_{l\ge0} (\gamma\lambda)^l \delta_{t+l}$
2. **同じデータを何回も使う**: 上で述べたとおり、Actor-Critic では「データは 1 回使ったら捨てる」必要がありました。
   PPO は重要度比 $\rho_t(\theta) = \dfrac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_\text{old}}(a_t\mid s_t)}$ で補正し、同じデータで複数エポック更新します。
3. **更新幅の制限（クリップ）**: 方策が一度に変わりすぎないように、$\rho_t$ を $[1-\epsilon, 1+\epsilon]$ にクリップした目的関数を使います。
   $L^{\text{CLIP}} = \mathbb{E}\left[\min\left(\rho_t \hat A_t,\; \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,\hat A_t\right)\right]$

本コードの Actor 損失 $-\log\pi_\theta \cdot \delta$ は、$\rho_t$ の勾配が $\theta = \theta_\text{old}$ で $\nabla\log\pi_\theta$ に一致することから、PPO の目的関数の「1 エポック・クリップなし」版とみなせます。
そのため、`main.py` の (b)(c) を書き換えるだけで PPO に拡張できます。
