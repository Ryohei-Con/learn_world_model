# 最小 RSSM で「行動で動かせる Moving MNIST」の世界モデルを学習する

`rssm.py` は **RSSM（Recurrent State-Space Model）** の最小実装です（Hafner et al., 2019 "Learning Latent Dynamics for Planning from Pixels" = **PlaNet**。Dreamer シリーズの世界モデルもこれです）。
画像と行動の系列だけから、「今の状態」と「行動したら次にどうなるか」を学習し、**観測なしで未来を想像（imagine）** できるようにします。
依存するのは PyTorch（+ MNIST 読み込み用の torchvision）と matplotlib だけです。

```bash
python rssm.py
```

MNIST は `../1_VAE/data/` のもの（VAE のときにダウンロード済み）を使います。なければ自動でダウンロードします。
CPU だけで 2000 イテレーション 6 分程度です。学習が終わると、結果の図を `rssm_result.png` に保存して表示します。

```
iter   100 | recon  129.96 | KL  0.31
iter   200 | recon   84.19 | KL  7.11
...
iter  1000 | recon   65.68 | KL  5.30
...
iter  2000 | recon   54.07 | KL  2.78
```

1_VAE の `README.md`（VAE と ELBO）を読んでいる前提で書いています。RSSM は「**時系列の VAE**」と思うと理解しやすいです。
「時系列の VAE」としては、RSSM より前に **DMM（Deep Markov Model）** があります。まず DMM を説明し、RSSM がそこから何を変えたのかを見ておくと、RSSM の設計の意図が分かりやすくなります。

---

## 前置き：DMM（Deep Markov Model）と RSSM の違い

### DMM とは

DMM（Krishnan, Shalit & Sontag, 2017 "Structured Inference Networks for Nonlinear State Space Models"）は、古典的な **状態空間モデル**（カルマンフィルタが扱う線形ガウスモデル）の遷移と観測を **ニューラルネットに置き換えて**、VAE と同じように ELBO で学習するモデルです。
前身の Deep Kalman Filter（Krishnan et al., 2015）には行動（介入）$u_t$ も入っていましたが、DMM 論文では行動なしの系列（音楽、医療データなど）を扱っています。

#### 生成モデル

潜在変数は **確率的な $z_t$ だけ** で、$z_t$ 自身がマルコフ連鎖をなします。

$$
\begin{aligned}
\text{遷移}\quad & z_t \sim p_\theta(z_t \mid z_{t-1}) = \mathcal N\big(z_t;\ \mu_\theta(z_{t-1}),\ \mathrm{diag}(\sigma_\theta(z_{t-1})^2)\big) \\
\text{観測}\quad & o_t \sim p_\theta(o_t \mid z_t)
\end{aligned}
$$

```
z_1 ──► z_2 ──► z_3 ──► ... ──► z_T        （矢印はすべて「サンプリング」）
 │       │       │               │
 ▼       ▼       ▼               ▼
o_1     o_2     o_3             o_T
```

カルマンフィルタとの違いは、$\mu_\theta, \sigma_\theta$ や観測モデルが線形ではなく、MLP（論文では「gated transition function」）になっている点だけです。

#### 推論ネットワーク：未来の観測も使う

DMM の論文の中心は推論ネットワーク $q_\phi$ の設計です。**真の事後分布** がどう分解されるかを考えます。確率の連鎖律から

$$
p(z_{1:T} \mid o_{1:T}) = \prod_{t=1}^T p(z_t \mid z_{1:t-1}, o_{1:T})
$$

上のグラフでは、$z_{t-1}$ が与えられると、過去の $z_{1:t-2}$ と過去の観測 $o_{1:t-1}$ は $z_t$ と独立になります（$z_t$ へは $z_{t-1}$ を通らないとたどり着けない＝d 分離）。したがって

$$
p(z_{1:T} \mid o_{1:T}) = \prod_{t=1}^T p(z_t \mid z_{t-1},\ o_{t:T})
$$

つまり **$z_t$ の真の事後分布は、直前の $z_{t-1}$ と、現在から未来までの観測 $o_{t:T}$ に依存** します。DMM はこの構造をそのまま推論ネットワークにします。

$$
q_\phi(z_{1:T} \mid o_{1:T}) = \prod_{t=1}^T q_\phi(z_t \mid z_{t-1},\ o_{t:T})
$$

実装では、観測列を **後ろから前へ** RNN で読んで $o_{t:T}$ の要約 $g_t$ を作り、それと $z_{t-1}$ を組み合わせて（combiner function）$q$ の平均・分散を出します。

```
o_T ─► o_{T-1} ─► ... ─► o_t      （後ろ向き RNN）→ g_t = summary(o_{t:T})
                                           │
                     z_{t-1} ──────────► combiner ─► q(z_t | z_{t-1}, o_{t:T}) ─► z_t をサンプル
```

未来の観測まで使って現在の状態を推定するので、これは **平滑化（smoothing）** です。

#### 損失関数

ELBO の導出は第 5 節の RSSM とまったく同じ手順で、結果も同じ形になります。

$$
\mathcal L_{\text{DMM}} = \sum_{t=1}^T \Big(
\mathbb E_q\big[\log p_\theta(o_t \mid z_t)\big]
- \mathbb E_q\big[\mathrm{KL}\big(q_\phi(z_t \mid z_{t-1}, o_{t:T})\ \|\ p_\theta(z_t \mid z_{t-1})\big)\big]
\Big)
$$

各時刻の「再構築 − KL」を足したもので、KL の相手が $\mathcal N(0, I)$ ではなく **学習される遷移 $p_\theta(z_t \mid z_{t-1})$** である点が VAE との違いです。ここまでの考え方は RSSM にそのまま引き継がれています。

### RSSM は DMM と何が違うか

| | DMM | RSSM |
|---|---|---|
| 状態 | $z_t$（確率的）だけ | $(h_t, z_t)$：決定的 + 確率的 |
| 遷移 | $z_t \sim p(z_t \mid z_{t-1})$ | $h_t = f(h_{t-1}, z_{t-1}, a_{t-1})$、$z_t \sim p(z_t \mid h_t)$ |
| 推論ネットワーク | $q(z_t \mid z_{t-1}, o_{t:T})$：**未来も見る**（平滑化） | $q(z_t \mid h_t, o_t)$：**過去と現在だけ**（フィルタリング） |
| 推論と生成の関係 | 別々のネットワーク（推論側に専用の後ろ向き RNN） | **$h_t$ を共有**。事後分布は事前分布に $o_t$ の情報を足すだけ |
| 行動 | なし | $a_{t-1}$ で条件付け |
| 主な目的 | 系列データの密度推定（尤度を上げる） | 計画・強化学習のための **長期予測（想像）** |
| 損失 | 時系列 ELBO | 同じ形の時系列 ELBO（+ free nats） |

違いはすべて、**「エージェントが行動を決めるために、オンラインで状態を推定し、未来を何ステップも想像したい」** という RSSM の目的から来ています。

#### 違い 1：決定的な経路 $h_t$ を加えた

DMM では、過去の情報はすべて $z_{t-1} \to z_t$ の **サンプリング** を通して運ばれます。毎ステップ $z_t = \mu + \sigma \odot \varepsilon$ でノイズが入るので、

- 「どの数字だったか」のような **長期の情報を何ステップも壊さずに運ぶ** のが難しい
- $z_t$ は低次元のガウス分布 1 つで、「過去のすべてについての十分統計量」（マルコフ状態）を兼ねなければならない

RSSM は、ノイズの入らない GRU の隠れ状態 $h_t$ を経路として加えました。情報は $h$ を通って確実に運ばれ、$z$ は「その時刻の不確実性」を表すことに専念できます。マルコフ状態は $(h_t, z_t)$ 全体で、$h_t$ は 200 次元と大きく取れます。
PlaNet の論文では、確率的な経路だけのモデル（DMM と同じ構造）、決定的な経路だけのモデル（ただの RNN）、RSSM を比べて、RSSM が最も良い計画性能を出すことを示しています（第 3 節も参照）。

#### 違い 2：平滑化ではなくフィルタリング

DMM は、手元にある系列データ全体の尤度をできるだけ上げることが目的なので、真の事後分布の構造どおりに **未来の観測 $o_{t:T}$ も使って** $z_t$ を推論します（ELBO がきつくなる）。

一方、強化学習のエージェントは時刻 $t$ で行動を決めなければならず、そのときには **まだ未来の観測がありません**。使えるのは $o_{\leq t}$ と $a_{<t}$ だけです。そこで RSSM の推論は

$$
q_\phi(z_t \mid h_t, o_t), \qquad h_t = f(h_{t-1}, z_{t-1}, a_{t-1})
$$

と、過去と現在だけを使うフィルタリングにしています（$h_t$ が過去の $z_{<t}, a_{<t}$ の要約なので、実質的には $q(z_t \mid z_{<t}, a_{<t}, o_t)$）。
これは真の事後分布 $p(z_t \mid z_{t-1}, o_{t:T})$ とは構造が違うので、ELBO は DMM より緩くなりえます。それでも ELBO は任意の $q$ について下界なので、学習の理屈は崩れません。この環境のように現在の画像 $o_t$ から状態がほぼ分かる場合は、未来を見なくても失うものはほとんどありません。

#### 違い 3：事前分布と事後分布が $h_t$ を共有する

DMM では、遷移 $p(z_t \mid z_{t-1})$ と推論 $q(z_t \mid z_{t-1}, o_{t:T})$ は別々のネットワークです。
RSSM では、`obs_step` が内部で `img_step` を呼び、**同じ $h_t$** から事前分布と事後分布の両方を出します。

```python
def obs_step(self, h, z, a, e):
    h, prior_mean, prior_std = self.img_step(h, z, a)                          # 予測
    post_mean, post_std = self.gaussian(self.post_net(torch.cat([h, e], -1)))  # 観測で修正
```

これはカルマンフィルタの **予測ステップ（predict）→ 更新ステップ（update）** と同じ構造です。

- 予測：行動から次の状態を予想する $p(z_t \mid h_t)$（`img_step`）
- 更新：観測を見てその予想を修正する $q(z_t \mid h_t, o_t)$（`obs_step`）

こうしておくと、観測があるときは `obs_step`、ないときは `img_step` と、**同じモデルのまま推論と想像を切り替えられます**（第 6 節）。

#### 違い 4：行動で条件付けする

DMM の遷移は $p(z_t \mid z_{t-1})$ で、系列が「勝手に」進むモデルです。RSSM は $h_t = f(h_{t-1}, z_{t-1}, a_{t-1})$ と **行動を入力に取る** ので、「この行動を取ったらどうなるか」を想像できます。可視化の下段（同じ文脈から行動だけを変えて想像する）は、DMM ではできない使い方です。

> **練習**：`rssm.py` を DMM に書き換えてみると、違いがよく分かります。`self.gru` と `h` を消して `prior_net` の入力を $z_{t-1}$（と $a_{t-1}$）にし、`post_net` の入力を「$z_{t-1}$ と、`embeds` を後ろから読んだ RNN の出力」にします。

---

## 0. 全体像

```
時刻 t-1                                時刻 t
                     a_{t-1}
                        │
 h_{t-1} ──────────►  [GRU] ──────────────► h_t ─────────────────► (次の時刻へ)
 z_{t-1} ──────────►    f                     │
                                              ├─► prior_net ─► p(z_t | h_t)         「予測」(観測を見ない)
                                              │
            o_t ─► Encoder ─► e_t ────────────┴─► post_net  ─► q(z_t | h_t, e_t)    「推論」(観測を見る)
                                                                    │
                                                                 z_t をサンプル
                                                                    │
                                         (h_t, z_t) ─► Decoder ─► ô_t  (o_t の再構築)
```

| 記号 | 意味 | コード | 次元 |
|---|---|---|---|
| $o_t$ | 観測（画像） | `obs[:, t]` | 1×32×32 |
| $a_{t-1}$ | $o_t$ の直前に取った行動（one-hot） | `actions[:, t]` | 5 |
| $e_t$ | 画像の特徴 | `Encoder` の出力 | 1024 |
| $h_t$ | **決定的**状態（GRU の隠れ状態） | `h` | 200 |
| $z_t$ | **確率的**状態 | `z` | 16 |
| $s_t = (h_t, z_t)$ | モデルの状態 | | 216 |

学習時の流れはこうです。

1. 環境でランダムな行動を取って、画像と行動の系列 $(o_{1:T}, a_{0:T-1})$ を集める
2. 系列を先頭から順に RSSM に通して、各時刻の状態 $(h_t, z_t)$ を推論する（`observe`）
3. 状態から画像を再構築し、**再構築誤差 + KL** を最小化する

学習後は、最初の数フレームだけ観測して状態を作り、そこから先は **行動だけを与えて** 未来の画像を想像できます（`imagine`）。

---

## 1. 環境：行動で動かせる Moving MNIST

```python
class ActionMovingMNIST:
    def reset(self, batch):     # ランダムな数字を、ランダムな位置に置く
    def step(self, action):     # 行動で位置を動かして画像を返す
    def render(self):           # 位置 (y, x) に 16x16 の数字を描いた 32x32 の画像
    def rollout(self, actions): # 行動列を実行して画像列を返す
```

- 32×32 のキャンバスに、16×16 に縮小した MNIST の数字が 1 つ
- 行動 $a \in \{\text{stay}, \text{up}, \text{down}, \text{left}, \text{right}\}$ で、2 ピクセルずつ動く
- 壁にぶつかると、その方向にはそれ以上動かない

環境の **真の状態** は「どの数字か」と「位置 $(y, x)$」ですが、モデルにはそれが与えられません。モデルが受け取るのは **画像 $o_t$ と行動 $a_t$ だけ** です。
つまりこれは部分観測マルコフ決定過程（POMDP）で、モデルは画像から「状態」を自分で作らなければなりません。それが RSSM の仕事です。

### 時刻の並べ方

```python
def rollout(self, actions):
    """obs[:, t] は actions[:, t] を実行した直後の画像"""
```

データは Dreamer と同じく、**`actions[:, t]` = $o_t$ の直前に取った行動 $a_{t-1}$** になるよう並べています。

```
actions:  a_{-1}=stay   a_0    a_1    a_2   ...
obs:         o_0        o_1    o_2    o_3   ...
```

こうすると、RSSM のループで `obs[:, t]` と `actions[:, t]` を同じ添字 `t` で取り出せて、ずらす処理が要りません。$o_0$ の前には行動がないので、`actions[:, 0]` は stay にしています。

行動は確率 0.8 で直前と同じ行動を続けるランダム方策（`random_actions`）で生成します。毎ステップ一様ランダムだと、数字がその場で震えるだけであまり動かないからです。

---

## 2. 状態空間モデル：VAE を時系列に拡張する

VAE は 1 枚の画像 $x$ を「潜在変数 $z$ から生成された」とモデル化しました。

$$
z \sim p(z) = \mathcal N(0, I), \qquad x \sim p(x \mid z)
$$

**状態空間モデル（State-Space Model, SSM）** は、これを時系列に拡張します。各時刻に潜在状態 $s_t$ があり、行動に応じてマルコフ的に遷移し、そこから画像が生成されると考えます。

$$
\begin{aligned}
\text{遷移モデル}\quad & s_t \sim p(s_t \mid s_{t-1}, a_{t-1}) \\
\text{観測モデル}\quad & o_t \sim p(o_t \mid s_t)
\end{aligned}
$$

```
     a_0          a_1          a_2
      │            │            │
s_0 ──┴──► s_1 ────┴───► s_2 ───┴───► s_3 ...
 │          │             │            │
 ▼          ▼             ▼            ▼
o_0        o_1           o_2          o_3
```

VAE との対応はこうです。

| | VAE | 状態空間モデル |
|---|---|---|
| 潜在変数 | $z$（1 個） | $s_1, s_2, \dots, s_T$（時刻ごと） |
| 事前分布 | 固定の $\mathcal N(0, I)$ | **前の状態と行動から予測** $p(s_t \mid s_{t-1}, a_{t-1})$（学習する） |
| 近似事後分布 | $q(z \mid x)$ | $q(s_t \mid s_{t-1}, a_{t-1}, o_t)$ |

一番大事な違いは、**事前分布が学習される** ことです。この事前分布こそが「行動したら次にどうなるか」を表す **ダイナミクス（世界モデル）** です。

---

## 3. なぜ「決定的 + 確率的」に分けるのか

状態 $s_t$ をどう作るかで、3 通りの選択肢があります（PlaNet 論文の Figure 2）。

**(a) 決定的なモデル（ただの RNN）**：$h_t = f(h_{t-1}, a_{t-1})$

- 長い系列の情報を覚えておくのは得意（GRU / LSTM）
- しかし **不確実性を表現できない**。「左に行くか右に行くか分からない」ような未来を 1 本の軌道でしか表せない。想像を長く続けると、誤差が積み重なってぼやける

**(b) 確率的なモデル（純粋な SSM。前置きの DMM に行動を加えたもの）**：$s_t \sim p(s_t \mid s_{t-1}, a_{t-1})$

- 不確実性を表現できる
- しかし毎ステップ **ノイズを入れてサンプル** するので、情報を何ステップも正確に運ぶのが難しい。「どの数字だったか」を 20 ステップ覚えておくには、毎回のサンプルでその情報が壊れないようにしなければならない

**(c) RSSM**：両方を持つ

$$
s_t = (h_t, z_t)
$$

- $h_t$：**決定的** な経路。情報を長く確実に運ぶ（記憶）
- $z_t$：**確率的** な経路。各時刻の不確実性を表す

```python
class RSSM(nn.Module):
    def __init__(self):
        self.inp = nn.Linear(STOCH + ACTION_DIM, HIDDEN)
        self.gru = nn.GRUCell(HIDDEN, DETER)            # f
        self.prior_net = mlp(DETER, 2 * STOCH)          # p(z_t | h_t)
        self.post_net = mlp(DETER + EMBED, 2 * STOCH)   # q(z_t | h_t, e_t)
```

---

## 4. RSSM の生成モデル

RSSM は次の 4 つの部品でできています。

$$
\begin{aligned}
\text{決定的遷移}\quad & h_t = f_\theta(h_{t-1}, z_{t-1}, a_{t-1}) \\
\text{事前分布（遷移）}\quad & z_t \sim p_\theta(z_t \mid h_t) \\
\text{観測モデル}\quad & o_t \sim p_\theta(o_t \mid h_t, z_t) \\
\text{事後分布（推論）}\quad & z_t \sim q_\phi(z_t \mid h_t, o_t)
\end{aligned}
$$

上 3 つが **生成モデル**（世界がどう動いて、どう見えるか）、最後が **推論モデル**（観測から状態を推定する）で、VAE のデコーダとエンコーダに対応します。

### 4.1 決定的遷移 $h_t = f(h_{t-1}, z_{t-1}, a_{t-1})$

```python
def img_step(self, h, z, a):
    x = F.elu(self.inp(torch.cat([z, a], dim=-1)))
    h = self.gru(x, h)                                    # h_t = f(h_{t-1}, z_{t-1}, a_{t-1})
    prior_mean, prior_std = self.gaussian(self.prior_net(h))
    return h, prior_mean, prior_std
```

前の確率的状態 $z_{t-1}$ と行動 $a_{t-1}$ を全結合層で混ぜてから GRU に入れ、隠れ状態 $h_{t-1}$ を $h_t$ に更新します。
$h$ は GRU の隠れ状態なので、$h_{t-1}$ を通じて過去のすべての $z_{<t}, a_{<t}$ の情報を持てます。

### 4.2 事前分布 $p(z_t \mid h_t)$

$$
p_\theta(z_t \mid h_t) = \mathcal N\big(z_t;\ \mu^{\text{prior}}(h_t),\ \mathrm{diag}(\sigma^{\text{prior}}(h_t)^2)\big)
$$

$h_t$ だけから、**観測を見ずに** $z_t$ を予測します。これが「想像」で使う遷移です。
$h_t$ は $a_{t-1}$ を受け取って作られているので、事前分布は「この行動を取ったら次の状態はこうなるはず」という予測になっています。

### 4.3 事後分布 $q(z_t \mid h_t, o_t)$

```python
def obs_step(self, h, z, a, e):
    h, prior_mean, prior_std = self.img_step(h, z, a)
    post_mean, post_std = self.gaussian(self.post_net(torch.cat([h, e], dim=-1)))
    z = post_mean + post_std * torch.randn_like(post_std)   # 再パラメータ化トリック
    return h, z, (prior_mean, prior_std), (post_mean, post_std)
```

$$
q_\phi(z_t \mid h_t, o_t) = \mathcal N\big(z_t;\ \mu^{\text{post}}(h_t, e_t),\ \mathrm{diag}(\sigma^{\text{post}}(h_t, e_t)^2)\big), \qquad e_t = \mathrm{Enc}(o_t)
$$

事前分布と同じ $h_t$ に、さらに **今の観測の特徴 $e_t$** を加えて $z_t$ を推論します。
`obs_step` が `img_step` を内部で呼んでいることに注目してください。**$h_t$ の計算は事前分布と事後分布で共通**で、違うのは $z_t$ を出すネットワークだけです。

サンプルは VAE と同じ再パラメータ化トリック $z = \mu + \sigma \odot \varepsilon,\ \varepsilon \sim \mathcal N(0, I)$ で行うので、勾配が $\mu, \sigma$ に流れます。

#### 標準偏差の出し方

```python
@staticmethod
def gaussian(x):
    mean, std = x.chunk(2, dim=-1)
    return mean, F.softplus(std) + MIN_STD
```

ネットワークは $2 \times$ `STOCH` 次元を出力し、前半を平均、後半を標準偏差にします。VAE では $\log \sigma^2$ を出力しましたが、RSSM（Dreamer）では $\sigma = \mathrm{softplus}(x) + \sigma_{\min}$ とするのが定番です。
下限 $\sigma_{\min} = 0.1$ を入れるのは、KL の式に $\log \sigma$ や $1/\sigma^2$ があり、$\sigma \to 0$ になると数値的に不安定になるからです。

### 4.4 観測モデル $p(o_t \mid h_t, z_t)$

```python
class Decoder(nn.Module):
    def forward(self, h, z):
        x = torch.cat([h, z], dim=-1).flatten(0, 1)
        return self.net(x).view(B, T, 1, CANVAS, CANVAS)
```

VAE と同じく、各画素が独立なベルヌーイ分布だとして、そのロジットを出力します。

$$
p_\theta(o_t \mid h_t, z_t) = \prod_{i} \mathrm{Bernoulli}\big(o_t^{(i)};\ \mathrm{sigmoid}(\ell^{(i)}(h_t, z_t))\big)
$$

入力が $z_t$ だけでなく **$(h_t, z_t)$ の両方** であることが大事です。

### 4.5 観測の情報は $z$ を通ってしか $h$ に入らない

式をよく見ると、$o_t$（の特徴 $e_t$）が直接使われるのは **事後分布 $q(z_t \mid h_t, o_t)$ だけ** です。$h_{t+1} = f(h_t, z_t, a_t)$ なので、観測の情報は **$z_t$ を経由してしか** 決定的状態 $h$ に入りません。

```
o_t ─► e_t ─► q(z_t|h_t,e_t) ─► z_t ─► f ─► h_{t+1} ─► h_{t+2} ─► ...（GRU が記憶する）
```

この環境で言うと、

- **$t = 0$**：$h_0$ は何も知らない（数字も位置も分からない）。事前分布は「何でもあり」の広い分布になるしかない。観測 $o_0$ を見た事後分布は数字と位置を知っているので、**KL が大きい**
- **$t \geq 1$**：$z_0$ を通じて数字と位置の情報が $h_1$ に入り、GRU がそれを覚えている。行動 $a_{t-1}$ も知っているので、**次の画像は完全に予測できる**（この環境は決定的）。理想的には事前分布と事後分布が一致して、**KL は 0 に近づく**

この様子は、可視化の右上「各時刻の KL」で確認できます。デフォルト設定（2000 イテレーション）での実際の結果では、KL は $t=0$ が約 11 nats、$t=1$ が約 3.3 nats で、$t \geq 2$ は約 2.2 nats で横ばいになりました。0 まで下がらないのは、学習が短くて事前分布の予測がまだ完璧でないためです（KL は学習の後半にも下がり続けていました）。$t=0$ が突出しているのは理論どおりです。

---

## 5. 損失関数：時系列の ELBO

VAE と同じく、データの対数尤度の下界（ELBO）を最大化します。系列全体では

$$
\log p_\theta(o_{1:T} \mid a_{1:T}) = \log \int \prod_{t=1}^T p_\theta(o_t \mid h_t, z_t)\, p_\theta(z_t \mid h_t)\ dz_{1:T}
$$

ここで $h_t$ は $z_{<t}, a_{<t}$ の決定的な関数なので、積分変数は $z_{1:T}$ だけです。

近似事後分布を、各時刻の事後分布の積にします（$h_t$ は直前までにサンプルした $z_{<t}$ から決まる）。

$$
q(z_{1:T} \mid o_{1:T}, a_{1:T}) = \prod_{t=1}^T q_\phi(z_t \mid h_t, o_t)
$$

これは `observe` のループで $z_1, z_2, \dots$ を順にサンプルしていく手続きそのものです。

VAE のときと同じように $q$ を掛けて割り、Jensen の不等式（$\log \mathbb E[X] \geq \mathbb E[\log X]$）を使います。

$$
\begin{aligned}
\log p_\theta(o_{1:T} \mid a_{1:T})
&= \log \mathbb E_{q}\left[\prod_{t=1}^T \frac{p_\theta(o_t \mid h_t, z_t)\, p_\theta(z_t \mid h_t)}{q_\phi(z_t \mid h_t, o_t)}\right] \\
&\geq \mathbb E_{q}\left[\sum_{t=1}^T \Big(\log p_\theta(o_t \mid h_t, z_t) + \log p_\theta(z_t \mid h_t) - \log q_\phi(z_t \mid h_t, o_t)\Big)\right] \\
&= \sum_{t=1}^T \Big(
\underbrace{\mathbb E_{q}\big[\log p_\theta(o_t \mid h_t, z_t)\big]}_{\text{再構築}}
- \underbrace{\mathbb E_{q}\big[\mathrm{KL}\big(q_\phi(z_t \mid h_t, o_t)\ \|\ p_\theta(z_t \mid h_t)\big)\big]}_{\text{KL}}
\Big)
\end{aligned}
$$

最後の行では、各時刻の $z_t$ についての期待値を、$\log p(z_t \mid h_t) - \log q(z_t \mid h_t, o_t)$ の期待値 $= -\mathrm{KL}$ として閉じた形で計算しています（$h_t$ や $z_{<t}$ についての期待値は残るので、それはサンプル 1 本で近似します）。

**これは各時刻の VAE の損失を足しただけの形** です。ただし事前分布が $\mathcal N(0, I)$ ではなく、$p_\theta(z_t \mid h_t)$ になっています。

```python
def loss(self, obs, actions):
    e = self.encoder(obs)
    h, z, prior, post = self.rssm.observe(e, actions)
    logits = self.decoder(h, z)
    recon = F.binary_cross_entropy_with_logits(logits, obs, reduction="none").sum((2, 3, 4))  # (B, T)
    kl = kl_gauss(*post, *prior).sum(-1)                                                       # (B, T)
    recon, kl = recon.mean(), kl.mean()
    loss = recon + torch.clamp(kl, min=FREE_NATS)
    return loss, recon, kl
```

損失の値は、時刻とバッチについて平均した「1 フレームあたり」の値にしています（$\sum_t$ を $T$ で割っただけで、最適解は変わりません）。

### 5.1 KL 項は何をしているか

VAE の KL 項は「エンコーダの出力を $\mathcal N(0, I)$ に近づける」正則化でした。RSSM の KL 項は **両方向に** 働きます。

$$
\mathrm{KL}\big(\underbrace{q_\phi(z_t \mid h_t, o_t)}_{\text{観測を見た推論}}\ \|\ \underbrace{p_\theta(z_t \mid h_t)}_{\text{観測を見ない予測}}\big)
$$

- **事前分布（予測）を事後分布に近づける** → 観測を見なくても、正しく次の状態を予測できるように **ダイナミクスを学習** する
- **事後分布を事前分布に近づける** → 予測できないような余計な情報を $z_t$ に入れないようにする（情報のボトルネック）

つまり KL 項が、RSSM が「世界モデル」になる理由です。再構築誤差だけを最小化すると、事後分布は観測をそのままコピーするだけで、事前分布は何も学びません。

### 5.2 ガウス分布同士の KL

```python
def kl_gauss(mq, sq, mp, sp):
    """KL( N(mq, sq^2) || N(mp, sp^2) )（次元ごと）"""
    return torch.log(sp / sq) + (sq ** 2 + (mq - mp) ** 2) / (2 * sp ** 2) - 0.5
```

1 次元のガウス分布 $q = \mathcal N(\mu_q, \sigma_q^2)$、$p = \mathcal N(\mu_p, \sigma_p^2)$ の KL は

$$
\mathrm{KL}(q \,\|\, p) = \mathbb E_q\left[\log \frac{q(z)}{p(z)}\right]
= \log \frac{\sigma_p}{\sigma_q} + \frac{\sigma_q^2 + (\mu_q - \mu_p)^2}{2 \sigma_p^2} - \frac12
$$

です。（導出：$\log q(z) - \log p(z) = \log\frac{\sigma_p}{\sigma_q} - \frac{(z-\mu_q)^2}{2\sigma_q^2} + \frac{(z-\mu_p)^2}{2\sigma_p^2}$ の $q$ での期待値を取り、$\mathbb E_q[(z-\mu_q)^2] = \sigma_q^2$、$\mathbb E_q[(z-\mu_p)^2] = \sigma_q^2 + (\mu_q-\mu_p)^2$ を使う。）
対角ガウスなので、次元ごとの KL を足し合わせます（`.sum(-1)`）。

$\mu_p = 0, \sigma_p = 1$ とおくと、VAE で使った $-\frac12(1 + \log\sigma_q^2 - \mu_q^2 - \sigma_q^2)$ に一致します。

### 5.3 Free nats

```python
loss = recon + torch.clamp(kl, min=FREE_NATS)
```

$$
\mathcal L = \text{recon} + \max(\text{KL},\ \text{free nats})
$$

KL が `FREE_NATS`（= 1 nat）より小さいときは、損失の値が定数になるので **KL の勾配は 0** になります。
学習の初期に KL 項が強すぎると、事後分布が事前分布にべったり張り付いて、$z$ が観測の情報を運ばなくなる（**事後分布の崩壊, posterior collapse**）ことがあります。「1 フレームあたり 1 nat くらいの情報は $z$ に入れてもいい」と許すことで、これを防ぎます。PlaNet / Dreamer で使われている工夫です。

---

## 6. 推論（observe）と想像（imagine）

RSSM には 2 つの使い方があります。違いは **$z_t$ を事後分布と事前分布のどちらからサンプルするか** だけです。

### 6.1 observe：観測を見ながら状態を推論する（フィルタリング）

```python
def observe(self, embeds, actions):
    h, z = self.init_state(embeds.size(0))       # h_{-1} = 0, z_{-1} = 0
    outs = []
    for t in range(embeds.size(1)):
        h, z, prior, post = self.obs_step(h, z, actions[:, t], embeds[:, t])
        outs.append((h, z, *prior, *post))
    ...
```

$$
h_t = f(h_{t-1}, z_{t-1}, a_{t-1}), \qquad z_t \sim q_\phi(z_t \mid h_t, o_t)
$$

学習ではこちらを使います。損失の計算に事前分布も必要なので、各時刻の事前分布・事後分布を両方返します。
RNN なので時刻方向のループは並列化できません。1 ステップずつ回します。

### 6.2 imagine：観測なしに行動だけで未来を想像する

```python
def imagine(self, h, z, actions):
    for t in range(actions.size(1)):
        h, mean, std = self.img_step(h, z, actions[:, t])
        z = mean + std * torch.randn_like(std)      # z_t ~ p(z_t | h_t)
```

$$
h_t = f(h_{t-1}, z_{t-1}, a_{t-1}), \qquad z_t \sim p_\theta(z_t \mid h_t)
$$

エンコーダを一切使わず、**行動を与えるだけ** で状態が進みます。状態 $(h_t, z_t)$ をデコーダに通せば、想像した未来の画像が見られます。

### 6.3 open-loop 予測

```python
def predict(model, obs, actions, context):
    h, z, _, _ = model.rssm.observe(model.encoder(obs[:, :context]), actions[:, :context])
    h_img, z_img = model.rssm.imagine(h[:, -1], z[:, -1], actions[:, context:])
    return torch.sigmoid(model.decoder(torch.cat([h, h_img], 1), torch.cat([z, z_img], 1)))
```

最初の `CONTEXT`（= 5）フレームは `observe` で状態を推論し、最後の状態 $(h_{C-1}, z_{C-1})$ から先は `imagine` で想像します。

```
t:         0     1     2     3     4  │  5     6     7    ...
入力:      o,a   o,a   o,a   o,a   o,a │  a     a     a    ...   （右側は画像を見ない）
z の出所:  q     q     q     q     q   │  p     p     p    ...
```

学習では常に「1 ステップ先」の予測（事前分布）しか KL で直接は訓練していません。それでも想像を何ステップも続けて正しく画像が出るなら、モデルは環境のダイナミクスをちゃんと学べています。

> PlaNet では、複数ステップ先の予測も直接訓練する **latent overshooting** も提案されています。この最小実装では入れていません。

---

## 7. 学習ループ

```python
for it in range(1, ITERS + 1):
    obs, actions = sample_batch(env, BATCH, SEQ_LEN)   # 毎回新しい系列を環境から生成
    loss, recon, kl = model.loss(obs, actions)
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    opt.step()
```

データセットを事前に作らず、毎イテレーション環境からランダムな系列を生成しています（Dreamer ならリプレイバッファから系列をサンプルするところ）。
RNN は時刻方向に深いネットワークなので、勾配が爆発しないよう勾配クリッピングを入れています（BPTT, Backpropagation Through Time）。

| 定数 | 値 | 意味 |
|---|---|---|
| `DETER` | 200 | 決定的状態 $h_t$ の次元 |
| `STOCH` | 16 | 確率的状態 $z_t$ の次元 |
| `HIDDEN` | 200 | MLP の中間層 |
| `MIN_STD` | 0.1 | $\sigma$ の下限 |
| `BATCH` | 32 | 1 イテレーションの系列数 |
| `SEQ_LEN` | 20 | 系列長 $T$ |
| `ITERS` | 2000 | 学習イテレーション数 |
| `LR` | 6e-4 | Adam の学習率（Dreamer v1 の世界モデルと同じ） |
| `FREE_NATS` | 1.0 | free nats |
| `GRAD_CLIP` | 100 | 勾配ノルムの上限 |

テンソルの形の変化（写経するときに確認すると理解が深まります）：

```
obs        (B, T, 1, 32, 32)  ─Encoder─►  e   (B, T, 1024)
actions    (B, T, 5)
                                observe ─►  h   (B, T, 200)
                                            z   (B, T, 16)
                                            prior / post = (mean, std)  各 (B, T, 16)
(h, z)                         ─Decoder─►  logits (B, T, 1, 32, 32)
recon, kl  (B, T)  ─mean─►  スカラー
```

エンコーダ・デコーダは画像 1 枚ずつしか処理しないので、`flatten(0, 1)` で $(B, T)$ を $(B \cdot T)$ にまとめて一気に通し、`view` で戻しています。RSSM 部分だけが時刻方向のループを持ちます。

---

## 8. 可視化の読み方

`rssm_result.png` には 4 つのパネルがあります。すべて **学習に使っていないテスト用の数字** で評価しています。

1. **左上：学習曲線**。再構築誤差（1 フレームあたりの BCE）と KL。灰色の破線が free nats
2. **右上：各時刻の KL**。$\mathrm{KL}(q(z_t \mid h_t, o_t) \,\|\, p(z_t \mid h_t))$ を時刻ごとに平均したもの。4.5 節で説明したとおり、**$t = 0$ だけ大きく、それ以降は小さい** なら、モデルは「最初の観測で数字と位置を知り、あとは行動から予測できる」ことを学んでいます
3. **中段：再構築と open-loop 予測**。3 つの系列それぞれについて
   - `truth`：正解の画像
   - `recon`：全フレームを観測したときの再構築（事後分布）
   - `predict`：赤線より左（5 フレーム）だけ観測し、右側は正解と同じ行動列を与えて想像したもの（事前分布）
4. **下段：行動を変えたときの想像**。同じ 5 フレームの文脈から、行動ごとに（stay / up / down / left / right をずっと続ける）15 ステップ想像したもの。`truth` はその行動を本当に環境で実行した結果です。想像した数字が行動どおりの方向に動き、壁で止まれば、モデルは **行動の効果** を学べています

デフォルト設定での実際の結果：**位置と行動の効果はよく学べています**。下段では 5 つの行動すべてで、想像した数字が正しい方向に動き、壁で止まりました。中段の 15 ステップ先の予測も、位置は正解とほぼ一致します。一方で **数字の形はぼやけた塊** になっていて、「5」「2」「8」の区別がほとんどつきません。位置（2 次元）に比べて形の情報ははるかに多いので、2000 イテレーションでは学びきれていません。`ITERS` を増やすと改善していくはずです。

---

## 9. この先：Dreamer へ

この最小実装は RSSM の世界モデル部分だけです。ここから強化学習につなげるには：

- **報酬モデル** $p_\theta(r_t \mid h_t, z_t)$ を追加し、報酬も予測させる
- **PlaNet**：想像の中で行動列を最適化する（CEM によるプランニング）
- **Dreamer (v1)**：想像した軌道の上で actor-critic を学習する。`imagine` の `actions` を、方策 $\pi(a_t \mid h_t, z_t)$ からのサンプルに置き換えるだけで、想像の中で方策を動かせる
- **DreamerV2 / V3**：$z_t$ をガウス分布ではなく **カテゴリカル分布**（32 個の 32 クラス変数）にし、KL を事前分布側と事後分布側で重みを変えて最小化する **KL balancing** を導入

$$
\mathcal L_{\text{KL}} = \alpha\, \mathrm{KL}\big(\mathrm{sg}(q) \,\|\, p\big) + (1 - \alpha)\, \mathrm{KL}\big(q \,\|\, \mathrm{sg}(p)\big), \qquad \alpha = 0.8
$$

（$\mathrm{sg}$ は stop-gradient。「予測を観測に近づける」ほうを強く、「観測を予測に近づける」ほうを弱くする。5.1 節の両方向の働きを別々に重み付けしている。）

### 試してみると面白いこと

- `STOCH` を小さく / `FREE_NATS` を 0 にする → $t=0$ で数字の情報を $z$ に入れられなくなり、数字の形がぼやける？
- `CONTEXT = 1` にする → 1 枚だけ見て、どこまで想像できるか
- `MOVE` を大きくする、慣性（速度）を状態に入れる → 1 枚の画像からは速度が分からないので、$h$ が複数フレームから速度を推定する必要がある
- 環境に確率性を入れる（例：確率 0.2 で行動が無視される）→ $t \geq 1$ でも KL が 0 にならず、想像した未来が サンプルごとに分岐するはず
