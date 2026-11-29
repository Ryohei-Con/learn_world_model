# 最小 SAC で Pendulum を解く

`sac.py` は **SAC（Soft Actor-Critic）** の最小実装です（Haarnoja et al., 2018。温度 $\alpha$ の自動調整を含む版）。
ネットワーク `mlp` は `main.py` のものを import して使います。

```bash
python sac.py
```

## 環境：Pendulum（振り子の振り上げ）

SAC は **連続行動** のためのアルゴリズムなので、連続行動の代表的な小問題である Pendulum（Gym の Pendulum-v1 と同じ物理）を使います。

- 状態 $s = (\cos\theta, \sin\theta, \dot\theta)$：$\theta = 0$ が真上です。
- 行動 $a\in[-1,1]$：トルク $u = 2a$ に変換します。トルクが弱いので、一度で振り上げることはできません。左右に振って勢いをつける必要があります。
- 報酬 $r = -(\theta^2 + 0.1\dot\theta^2 + 0.001u^2)$：真上で静止していれば 0、それ以外は負です。
- 終端はなく、200 ステップで時間切れになります。
- 1 エピソードの収益は、ランダムな方策で約 $-1200$、ほぼ解けている状態で $-200$ 前後です。0 にはなりません（初期状態が真下付近だと、振り上げるまでの罰が避けられないため）。

**なぜ連続行動版 CartPole ではないのか**：最初は CartPole の行動を連続（力 $10a$）にして試しました。
しかし SAC は「ポールは立てたまま、カートがゆっくり一方向に流れて場外に出る」方策に収束してしまい、リターンは 100〜400 程度で頭打ちになりました。
場外に出るのは流れ始めてから 250 ステップ以上あとなので、$\gamma = 0.99$ だと失敗の情報が $\gamma^{250}\approx 0.08$ 倍に薄まってしまいます。
報酬が「毎ステップ 1」しかない CartPole では、この長期の信用割り当てが難しいのです。
Pendulum は毎ステップ報酬に姿勢の良し悪しが表れる（密な報酬）ので、この問題が起きません。

---

## Actor-Critic / PPO / SAC の比較

| | Actor-Critic | PPO | SAC |
|---|---|---|---|
| 環境 | CartPole | CartPole | Pendulum |
| 方策 | 離散（Categorical） | 離散（Categorical） | 連続（tanh ガウス） |
| Critic | $V(s)$ | $V(s)$ | $Q_1(s,a), Q_2(s,a)$ + ターゲット |
| データ | on-policy、1 回で捨てる | on-policy、数エポック使い回す | **off-policy**、リプレイバッファ |
| Actor の勾配 | log-derivative（$\nabla\log\pi\cdot A$） | 同左（重要度比 + クリップ） | **再パラメータ化**（$Q$ を $a$ で微分） |
| 目的関数 | $\sum\gamma^t r_t$ | 同左 | $\sum\gamma^t\big(r_t + \alpha\mathcal{H}(\pi(\cdot\mid s_t))\big)$ |

---

## 1. 最大エントロピー強化学習

SAC は、報酬に加えて **方策のエントロピー**（行動のランダムさ）も最大化します。

$$
J(\pi) = \mathbb{E}_\pi\left[\sum_t \gamma^t\Big(r_t + \alpha\,\mathcal{H}\big(\pi(\cdot\mid s_t)\big)\Big)\right],
\qquad \mathcal{H}(\pi(\cdot\mid s)) = \mathbb{E}_{a\sim\pi}[-\log\pi(a\mid s)]
$$

温度 $\alpha > 0$ は、報酬とランダムさのどちらを重視するかを決めます。エントロピー項を入れる理由は次の 2 つです。

- **探索**：同じくらい良い行動が複数あれば、それらを均等に試し続けます。
- **頑健さ**：1 つの行動に早々と決め打ちしないので、Q の推定誤差に引きずられにくくなります。

---

## 2. ソフト価値関数とソフトベルマン方程式

エントロピー込みの価値関数（ソフト価値関数）は、次の再帰式を満たします。

$$
Q(s,a) = r + \gamma\,\mathbb{E}_{s'}\big[V(s')\big], \qquad
V(s) = \mathbb{E}_{a\sim\pi}\big[Q(s,a) - \alpha\log\pi(a\mid s)\big]
$$

$V$ の式の $-\alpha\log\pi$ が、エントロピーのボーナスにあたります。
SAC では $V$ を別のネットワークにせず、$Q$ と $\pi$ から計算します。

---

## 3. Critic の更新（Twin Q + ターゲットネットワーク）

上の式に $V(s')$ を代入すると、TD ターゲットが得られます。

$$
y = r + \gamma(1-d)\Big(\min_{i=1,2} Q_{\bar\phi_i}(s', a') - \alpha\log\pi_\theta(a'\mid s')\Big), \qquad a'\sim\pi_\theta(\cdot\mid s')
$$

$$
L_Q(\phi_i) = \mathbb{E}_{(s,a,r,s',d)\sim\mathcal{D}}\big[(Q_{\phi_i}(s,a) - y)^2\big], \quad i = 1, 2
$$

`main.py` の TD 学習との違いは 3 点です。

- **$Q$ を 2 つ学習して小さい方を使う（clipped double Q）**：$Q$ の最大化方向に方策を動かすと、$Q$ の推定誤差のうち大きく出た部分が選ばれ、過大評価が起きます。2 つの推定の $\min$ を取ることで、これを抑えます（TD3 由来の工夫です）。
- **ターゲットネットワーク $Q_{\bar\phi}$**：目標値の計算には、ゆっくり追従するコピー $\bar\phi \leftarrow \tau\phi + (1-\tau)\bar\phi$（$\tau = 0.005$）を使います。目標値が毎ステップ揺れないので、学習が安定します。
- **$a'$ は今の方策からサンプルする**：バッファに入っているのは $(s,a,r,s')$ だけで、$a'$ はその場で今の $\pi_\theta$ から引きます。これにより、どの方策で集めたデータでも今の方策の $Q$ を学習できます（off-policy）。

---

## 4. Actor の更新（再パラメータ化トリック）

方策は、$Q$ から作ったボルツマン分布 $\exp(Q(s,\cdot)/\alpha)/Z(s)$ に、KL ダイバージェンスの意味で近づけます。
$Z(s)$ は $\theta$ に依存しないので、KL を最小化することは次の損失を最小化することと同じです。

$$
L_\pi(\theta) = \mathbb{E}_{s\sim\mathcal{D},\ a\sim\pi_\theta}\big[\alpha\log\pi_\theta(a\mid s) - \min_i Q_{\phi_i}(s,a)\big]
$$

「$Q$ が大きい行動を選びつつ、エントロピーも保つ」という意味です。

ここで、$a$ のサンプリングを **再パラメータ化** します。

$$
a = \tanh\big(\mu_\theta(s) + \sigma_\theta(s)\,\varepsilon\big), \qquad \varepsilon\sim\mathcal{N}(0,1)
$$

こうすると、$\varepsilon$ の分布は $\theta$ に依存せず、$\theta$ は $a$ の計算式（被積分関数）の中だけに現れます。
そのため $\nabla_\theta L_\pi$ は、$Q$ を $a$ で微分し、それを連鎖律で $\theta$ まで流して計算できます。

$$
\nabla_\theta\,\mathbb{E}_\varepsilon\big[\cdots - Q(s, a_\theta(\varepsilon))\big] = \mathbb{E}_\varepsilon\big[\cdots - \nabla_a Q(s,a)\,\nabla_\theta a_\theta(\varepsilon)\big]
$$

方策勾配定理の質問のときに出てきた 2 つの書き方がここで使い分けられています。

- **Actor-Critic / PPO**：$\theta$ への依存を分布 $p_\theta$ 側に置く書き方（log-derivative trick）。環境は微分できないので、こちらしか使えません。
- **SAC の Actor**：$\theta$ への依存を被積分関数側に置く書き方（再パラメータ化）。微分可能な $Q_\phi$ があるので使えます。一般に分散が小さくなります。

```python
u = dist.rsample()   # rsample = 再パラメータ化サンプル (勾配が μ, σ に流れる)。sample() だと流れない
a = torch.tanh(u)
```

### tanh による変数変換の補正

$u\sim\mathcal{N}(\mu,\sigma^2)$ を $a = \tanh(u)$ で $[-1,1]$ に押し込むと、確率密度が変わります。変数変換の公式から、

$$
\log\pi(a\mid s) = \log\mathcal{N}(u;\mu,\sigma^2) - \log\left|\frac{da}{du}\right| = \log\mathcal{N}(u;\mu,\sigma^2) - \log\big(1-\tanh^2 u\big)
$$

となります（行動が多次元なら各次元の和を取ります）。

```python
log_prob = (dist.log_prob(u) - torch.log(1 - a**2 + 1e-6)).sum(-1)
```

---

## 5. 温度 $\alpha$ の自動調整

$\alpha$ を手で決めるのは難しいので、**「エントロピーが目標値 $\bar{\mathcal{H}}$ 以上」という制約付き問題** に置き換え、その双対変数として $\alpha$ を学習します。

$$
L(\alpha) = \mathbb{E}_{a\sim\pi}\big[-\alpha\big(\log\pi(a\mid s) + \bar{\mathcal{H}}\big)\big], \qquad \bar{\mathcal{H}} = -\dim(\mathcal{A}) = -1
$$

- エントロピー $-\log\pi$ が目標より小さい（$\log\pi + \bar{\mathcal H} > 0$）と、$L$ を下げる方向は $\alpha$ を **上げる** 方向です。その結果、ランダムさが増します。
- 逆にエントロピーが目標より大きいと、$\alpha$ は下がります。

$\alpha > 0$ を保つため、$\log\alpha$ をパラメータとして学習します。

```python
alpha_loss = -(log_alpha * (log_prob.detach() + TARGET_ENTROPY)).mean()
```

---

## 6. off-policy とリプレイバッファ

Actor-Critic と PPO では、データは「今の方策で集めたもの」でなければなりませんでした（期待値が $\pi_\theta$ についてのものだったため）。

SAC では、

- Critic の目標 $y$ の中の $a'$ は、今の $\pi_\theta$ から引き直します（3 節）。
- Actor の損失の中の $a$ も、今の $\pi_\theta$ から引き直します（4 節）。

バッファから使うのは $(s, a, r, s')$ という **環境の遷移の事実** だけです。これはどの方策で集めても成り立つので、過去のデータを何度でも使えます。
その結果、サンプル効率が大きく上がります（`sac.py` は 1.5 万ステップで学習を終えます）。
その代わり、1 ステップごとに勾配更新をするので、1 ステップあたりの計算時間は長くなります。

---

## 7. アルゴリズムまとめ

```
繰り返し (1 環境ステップごとに):
    (a) a ~ π_θ(·|s) で 1 ステップ動き、(s, a, r, s', d) をバッファに保存
        (最初の 1000 ステップは一様ランダムな行動)
    (b) バッファから 256 個サンプルし、
        Critic: y = r + γ(1-d)(min Q_target(s',a') - α log π(a'|s'))
                (Q_i(s,a) - y)^2 を最小化 (i = 1, 2)
    (c) Actor : α log π(a|s) - min Q(s,a) を最小化 (a は再パラメータ化)
    (d) 温度  : -log α · (log π + H_target) を最小化
    (e) ターゲット: φ' ← τφ + (1-τ)φ'
```

| ハイパーパラメータ | 値 |
|---|---|
| `GAMMA` $\gamma$ | 0.99 |
| `TAU` $\tau$ | 0.005 |
| `BATCH_SIZE` | 256 |
| `TARGET_ENTROPY` $\bar{\mathcal H}$ | -1 |
| `WARMUP_STEPS` | 1000 |
| `TOTAL_STEPS` | 15,000 |
| 学習率（全部） | 3e-4 |
| 隠れ層 | 256 × 2 |
