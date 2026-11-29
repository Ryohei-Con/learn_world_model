# 最小 Plan2Explore（世界モデルは DreamerV3）で点質量の 2D 迷路を探索する

`plan2explore.py` は **Plan2Explore**（Sekar et al., 2020 "Planning to Explore via Self-Supervised World Models"）の最小実装です。世界モデルと actor-critic には **DreamerV3**（Hafner et al., 2023 "Mastering Diverse Domains through World Models"）の仕組みを使っています。

Plan2Explore がやることは次の 2 段階です。

1. **探索フェーズ（報酬なし）**：外から報酬をもらわずに環境を動き回り、データを集めて世界モデルを学習する。どこへ行くかは「**世界モデルがまだよく知らない場所**」を想像の中で探して決める
2. **適応フェーズ（zero-shot）**：あとからタスク（ここでは「このセルに行け」）を与える。**環境で新しくデータを集めずに**、探索で集めたデータと世界モデルだけでタスク方策を学習し、そのまま本番で使う

依存するのは PyTorch、NumPy、matplotlib だけです。迷路の環境も自前で実装しています。

```bash
python plan2explore.py
```

CPU で 25 分程度かかります（探索 15000 ステップに約 19 分 ＋ 3 つのゴールへの適応）。終わると結果の図を `plan2explore_result.png` に保存して表示します。ログはこういう形式です（9 節の `INTR_SCALE = 1` で実行したときの値。`intr` は想像の中の内発的報酬の平均で、`INTR_SCALE` を掛けた後の値です）。

```
steps   1200 | coverage 0.22 | recon 0.076 | KL 0.65 | ens 3.067 | intr 0.0200 | entropy 1.57 | 13s
steps   1400 | coverage 0.28 | recon 0.037 | KL 0.59 | ens 3.256 | intr 0.0018 | entropy 1.57 | 25s
...
steps  14800 | coverage 0.36 | recon 0.006 | KL 0.79 | ens 1.226 | intr 0.0014 | entropy 0.18 | 1117s
goal (5, 3) | zero-shot return 0 | random return 2.7 | visits in exploration data 299
goal (1, 9) | zero-shot return 0 | random return 0.0 | visits in exploration data 0
goal (9, 9) | zero-shot return 0 | random return 0.0 | visits in exploration data 0
```

`README_rssm.md`（RSSM の世界モデル）を読んでいる前提で書いています。RSSM の observe / imagine はここでもそのまま使います。

**アルゴリズムの理解が目的のコードです。** 1 回の実行で学習がうまくいくとは限りません（乱数や設定でかなり変わります）。うまくいかなかったときに「なぜか」を考えるのも、理解の助けになるはずです。

---

## 0. 全体像

### 0.1 Plan2Explore のアイデア

報酬がない環境で「よい探索」をするには、**新しいこと（novelty）が学べる場所** に行けばよい、というのが内発的動機づけ（intrinsic motivation）の基本です。それまでの好奇心ベースの手法（ICM、RND など）は、

> 実際にその状態に行ってみて、予測を外したら「新しかった」と分かる → その遷移に報酬を与える

という **事後的（retrospective）** な novelty を使っていました。これは「行ってみるまで新しいかどうか分からない」ので、探索方策は過去の驚きを後追いすることになり、効率がよくありません。

Plan2Explore は世界モデルを持っているので、

> **行く前に**、世界モデルの中で未来を想像し、「そこに行けば新しいことが学べそうか（期待される novelty）」を評価して、それが大きくなるように方策を学習する

ことができます。これが名前の "Planning to Explore" の意味です。「新しいことが学べそうか」は、**1 ステップ予測器のアンサンブルの意見の食い違い（disagreement）** で測ります。

### 0.2 コードの構成

| `plan2explore.py` の部分 | 中身 | 対応する数式 |
|---|---|---|
| `PointMaze` | 環境（点質量の迷路） | $p_{t+1} = p_t + v_{t+1},\ v_{t+1} = \delta v_t + F(a_t)$ |
| `RSSM`, `WorldModel` | DreamerV3 の世界モデル | $h_t = f(h_{t-1}, z_{t-1}, a_{t-1})$, $p(z_t \mid h_t)$, $q(z_t \mid h_t, e_t)$ |
| `WorldModel.loss` | 世界モデルの損失 | $\beta_{\text{pred}}\mathcal L_{\text{pred}} + \beta_{\text{dyn}}\mathcal L_{\text{dyn}} + \beta_{\text{rep}}\mathcal L_{\text{rep}}$ |
| `Ensemble` | **Plan2Explore の核心** | $\mu_k(s_t, a_t) \approx e_{t+1}$, $\ r^{\text{intr}}_t = \mathrm{Var}_k[\mu_k]$ |
| `ActorCritic.update` | 想像の中で方策を学習（DreamerV3） | $R^\lambda_t$, REINFORCE, twohot critic |
| `train_step`, `explore` | フェーズ 1：探索 | $r^{\text{intr}}$ で探索方策を学習 |
| `adapt` | フェーズ 2：zero-shot 適応 | 報酬予測器 $\hat r(s_t)$ で タスク方策を学習 |
| `visualize` | 探索の広さと zero-shot 性能 | coverage、訪問ヒートマップ、軌道 |

### 0.3 アルゴリズム（擬似コード）

```
ランダム行動で PREFILL ステップ集めて replay に入れる
while 環境ステップ < EXPL_STEPS:                         ← フェーズ 1：探索（外部報酬なし）
    40 回繰り返す:
        replay から部分系列 (o_{1:T}, a_{1:T}) をサンプル
        (1) 世界モデルを学習              → 事後状態 s_t = (h_t, z_t), 埋め込み e_t
        (2) アンサンブルを学習             (s_t, a_t) → e_{t+1} を K 個の MLP で予測
        (3) 探索方策を想像の中で学習       s_t から H ステップ想像、報酬 = アンサンブルの分散
    探索方策で環境を 1 エピソード動かし、replay に追加

for 各ゴール g:                                          ← フェーズ 2：zero-shot 適応（環境は動かさない）
    replay の全データに報酬 r = 1[ゴールのセルにいる] のラベルを付ける
    報酬予測器 r̂(s_t) を学習（世界モデルは固定）
    タスク方策を想像の中で学習、報酬 = r̂
    タスク方策で環境を 1 エピソード動かして評価
```

探索方策もタスク方策も、**同じ `ActorCritic` クラス** です。違うのは想像の中で使う報酬関数だけです（`reward_fn` 引数）。

---

## 1. 環境：点質量の 2D 迷路

### 1.1 ダイナミクス

迷路は 11×11 のセルで、`#` が壁です。点質量の位置 $p_t = (x_t, y_t)$ は連続値で、セル $(c, r)$（列 $c$, 行 $r$）は $x \in [c, c+1),\ y \in [r, r+1)$ の正方形です。$y$ は **下向きが正**（行番号と同じ向き）です。

行動 $a_t \in \{\text{none, up, down, left, right}\}$ は点質量に力を加えます。

$$
\begin{aligned}
v_{t+1} &= \delta\, v_t + F(a_t), \qquad \delta = 0.75,\quad F(\text{up}) = (0, -0.08) \text{ など} \\
p_{t+1} &= p_t + v_{t+1} \qquad \text{（ただし壁に入る軸は動かさず、その軸の速度を 0 にする）}
\end{aligned}
$$

力を加え続けると速度は等比級数の和 $0.08 / (1 - 0.75) = 0.32$ セル/ステップに近づきます（`MAX_SPEED`）。慣性があるので、「右を押すのをやめてもしばらく右に進む」点質量です。$x$ と $y$ を別々に動かして壁を判定しているので、壁に沿って滑ることができます。1 ステップの移動は 1 セル未満なので、壁をすり抜けることはありません。

観測は $o_t = (x, y, v_x, v_y)$ を $[-1, 1]$ 程度に正規化した 4 次元ベクトルです。`README_rssm.md` と違って画像ではありませんが、世界モデルから見れば「観測 → 埋め込み → 状態」という流れは同じです。

各エピソードは **毎回スタート（左上の赤い星）から始まり、200 ステップで打ち切り** です（終端状態はない）。そのため、遠くのセルに行くには「200 ステップの中で、迷路の奥まで一直線に進む」必要があります。ランダムに動くとスタートの近く（せいぜい 7〜8 セル先まで）をうろうろするだけで、奥には届きません（9 節）。

スタートからの最短距離（セル数）は次のとおりです。最も遠いセルは 24 セル先です。

```
#  #  #  #  #  #  #  #  #  #  #
#  0  1  2  #  8  9 10 11 12  #
#  1  #  3  #  7  #  #  # 13  #
#  2  #  4 [5] 6  # 16 15 14  #         [ ] = zero-shot で与えるゴール
#  3  #  #  #  #  # 17  #  #  #               (5,3): 5 セル先
#  4  5  6  # 20 19 18  # 24  #               (1,9): 12 セル先
#  #  #  7  # 21  #  #  # 23  #               (9,9): 24 セル先
# 10  9  8  # 22 21 20 21 22  #
# 11  #  #  #  #  # 19  # 23  #
#[12]13 14 15 16 17 18  #[24] #
#  #  #  #  #  #  #  #  #  #  #
```

### 1.2 タスク報酬（探索中は使わない）

$$
r^{\text{task}}_t = \mathbb 1\big[\,p_t \text{ がゴールのセルの中}\,\big]
$$

（`goal_reward`）。ゴールにいる間、毎ステップ 1 もらえます。**探索フェーズではこの報酬は一切使いません。** replay には真の位置 `pos` も保存していますが、これはエージェントには見せず、適応フェーズでの報酬ラベル付けと可視化にだけ使います。

### 1.3 時刻の並べ方

`README_rssm.md` と同じく、replay には

$$
(o_0, a_{-1}),\ (o_1, a_0),\ (o_2, a_1),\ \dots
$$

の形で、**`act[t]` は `obs[t]` の直前の行動 $a_{t-1}$** を入れます（$a_{-1}$ はゼロベクトル）。`run_episode` で行動を選ぶときも、

```
h_t, z_t = obs_step(h_{t-1}, z_{t-1}, a_{t-1}, e_t)   ← 観測 o_t で状態を更新
a_t ~ π(a_t | h_t, z_t)                                ← 状態から行動を選ぶ
o_{t+1} = env.step(a_t)
```

の順で、世界モデルの事後状態を使って行動を選んでいます（DreamerV3 と同じ。方策は観測ではなく **状態 $s_t = (h_t, z_t)$** を入力にとる）。

---

## 2. 世界モデル：DreamerV3 の RSSM

基本は `rssm.py` と同じ RSSM です。状態は $s_t = (h_t, z_t)$ で、

$$
\begin{aligned}
\text{決定的遷移}\quad & h_t = f_\theta(h_{t-1}, z_{t-1}, a_{t-1}) \\
\text{エンコーダ}\quad & e_t = \mathrm{enc}_\theta(\mathrm{symlog}(o_t)) \\
\text{事後分布}\quad & z_t \sim q_\theta(z_t \mid h_t, e_t) \\
\text{事前分布}\quad & \hat z_t \sim p_\theta(\hat z_t \mid h_t) \\
\text{デコーダ}\quad & \hat o_t = \mathrm{symexp}\big(\mathrm{dec}_\theta(h_t, z_t)\big)
\end{aligned}
$$

DreamerV3 で `rssm.py` から変わったのは、主に次の 4 点です。

### 2.1 確率的状態 $z_t$ がカテゴリカル分布

$z_t$ はガウス分布ではなく、$G$ 個（`GROUPS = 8`）の $C$ クラス（`CLASSES = 8`）のカテゴリカル変数です。各変数は one-hot ベクトルで、それを並べた $G \cdot C = 64$ 次元のベクトルが $z_t$ です（DreamerV3 の論文では $32 \times 32$）。

$$
q(z_t \mid h_t, e_t) = \prod_{g=1}^{G} \mathrm{Cat}\big(z_t^{(g)};\ \pi^{(g)}\big), \qquad \pi^{(g)} = \mathrm{softmax}\big(\text{logits}^{(g)}\big)
$$

**unimix**：確率に 1% の一様分布を混ぜます（`RSSM.probs`）。

$$
\pi^{(g)} \leftarrow 0.99\, \pi^{(g)} + 0.01 \cdot \frac{1}{C}
$$

これで確率がちょうど 0 になることがなく、KL が無限大に発散しません（$\log 0$ を避ける）。

**straight-through 推定**：one-hot のサンプルは微分できないので、順伝播ではサンプル、逆伝播では確率 $\pi$ の勾配をそのまま使います（`RSSM.sample`）。

$$
z = \underbrace{\mathrm{onehot}}_{\text{サンプル}} + \pi - \mathrm{sg}(\pi)
$$

値は $\mathrm{onehot}$ に等しく（$\pi - \mathrm{sg}(\pi) = 0$）、勾配は $\partial z / \partial \pi = I$ です。$\mathrm{sg}$ は stop-gradient（PyTorch の `.detach()`）。

カテゴリカル分布同士の KL は、クラスで和をとり、変数同士は独立なので変数でも和をとります（`kl_cat`）。

$$
\mathrm{KL}(q \,\|\, p) = \sum_{g=1}^{G} \sum_{c=1}^{C} q^{(g)}_c \log \frac{q^{(g)}_c}{p^{(g)}_c}
$$

### 2.2 symlog による観測の予測

観測のスケールが環境ごとにバラバラでも同じハイパーパラメータで学習できるように、DreamerV3 は **symlog** 変換をはさみます。

$$
\mathrm{symlog}(x) = \mathrm{sign}(x)\,\log(1 + |x|), \qquad \mathrm{symexp}(x) = \mathrm{sign}(x)\,\big(\exp(|x|) - 1\big)
$$

symlog は原点付近では恒等写像に近く（$\mathrm{symlog}(x) \approx x$）、大きな値は対数的に圧縮します。符号も保つので負の値もそのまま扱えます。デコーダは symlog 空間で観測を予測し、その二乗誤差を損失にします。

$$
\mathcal L_{\text{recon}} = \tfrac12 \big\| \mathrm{dec}_\theta(h_t, z_t) - \mathrm{symlog}(o_t) \big\|^2
$$

この迷路では観測を $[-1, 1]$ 程度に正規化しているので symlog はほぼ恒等写像で、ありがたみは小さいです（観測の正規化を外して位置を 0〜11 のまま入れても学習できる、というのが symlog の売りです）。

### 2.3 KL balancing と free bits

世界モデルの損失は（`WorldModel.loss`）

$$
\mathcal L(\theta) = \mathbb E\Big[\sum_t \big( \beta_{\text{pred}} \mathcal L_{\text{pred}} + \beta_{\text{dyn}} \mathcal L_{\text{dyn}} + \beta_{\text{rep}} \mathcal L_{\text{rep}} \big)\Big], \qquad \beta_{\text{pred}} = 1,\ \beta_{\text{dyn}} = 0.5,\ \beta_{\text{rep}} = 0.1
$$

$$
\begin{aligned}
\mathcal L_{\text{pred}} &= \mathcal L_{\text{recon}} \quad \text{（DreamerV3 では報酬予測・継続予測もここに入る。2.4 節）} \\
\mathcal L_{\text{dyn}} &= \max\Big(1,\ \mathrm{KL}\big(\mathrm{sg}(q(z_t \mid h_t, e_t)) \,\big\|\, p(z_t \mid h_t)\big)\Big) \\
\mathcal L_{\text{rep}} &= \max\Big(1,\ \mathrm{KL}\big(q(z_t \mid h_t, e_t) \,\big\|\, \mathrm{sg}(p(z_t \mid h_t))\big)\Big)
\end{aligned}
$$

`README_rssm.md` の ELBO では KL 項が 1 つでしたが、それを stop-gradient で 2 つに分けています。

- $\mathcal L_{\text{dyn}}$（dynamics loss）：事後分布を固定して、**事前分布（予測）を事後分布（観測を見た推論）に近づける**。これが世界モデルの「予測する能力」を育てる
- $\mathcal L_{\text{rep}}$（representation loss）：事前分布を固定して、**事後分布を予測しやすいものに近づける**。表現を予測可能な方向に寄せる

重みを $0.5$ 対 $0.1$ にして、前者を強くしています（「予測を現実に合わせる」ほうが「現実の解釈を予測に合わせる」より大事）。

$\max(1, \cdot)$ は **free bits** です。KL が 1 nat を下回ると、定数になって勾配が流れません。KL を 0 まで押し下げようとすると、$z_t$ が観測の情報を持たなくなってしまう（posterior collapse）ので、「1 nat までは情報を入れてよい」と許しています。`clamp(min=FREE_BITS)` がこれです。

### 2.4 この実装で省略した DreamerV3 の要素

アルゴリズムの理解に必要ない部分は省いています。

| DreamerV3 | この実装 | 理由 |
|---|---|---|
| 継続予測器 $p(c_t \mid s_t)$（エピソードが続くか） | なし（$\gamma$ は定数） | この迷路には終端状態がない |
| 報酬予測器（世界モデルと同時に学習） | 適応フェーズで別に学習（`adapt`） | 探索中は報酬がない。6 節 |
| block-diagonal GRU、学習可能な初期状態 | 普通の `nn.GRUCell`、初期状態は 0 | 簡単のため |
| CNN エンコーダ・デコーダ | MLP | 観測がベクトル |
| AGC（adaptive gradient clipping）、LaProp | 勾配ノルムのクリップ、Adam | 簡単のため |
| モデルサイズ $32 \times 32$ の潜在変数など | $8 \times 8$、隠れ層 128 | CPU で動かすため |

---

## 3. Plan2Explore の核心：アンサンブルの disagreement

### 3.1 アンサンブル

$K$ 個（`ENSEMBLE = 5`）の MLP $\mu_{\phi_1}, \dots, \mu_{\phi_K}$ を用意し、それぞれ **状態と行動から、次の観測の埋め込み** を予測させます（`Ensemble`）。

$$
\mu_{\phi_k}(s_t, a_t) \approx e_{t+1}, \qquad k = 1, \dots, K
$$

損失は単純な二乗誤差です（各予測器を平均 $\mu_{\phi_k}$、分散 1 のガウス分布とみなしたときの負の対数尤度と同じ）。

$$
\mathcal L(\phi_k) = \big\| \mu_{\phi_k}(s_t, a_t) - e_{t+1} \big\|^2
$$

ポイント：

- **入力も正解も `detach()` している**：アンサンブルは世界モデルの状態 $s_t$ と埋め込み $e_{t+1}$ の上で学習しますが、勾配を世界モデルに流しません。世界モデルの学習は 2 節の損失だけで決まり、アンサンブルは「世界モデルが見ている世界を、横から観察するだけ」です
- **予測先は埋め込み $e_{t+1}$**：論文と同じです。画像や観測そのものを予測するより低次元で、$z_{t+1}$ と違ってサンプリングのノイズを含みません（DreamerV2/V3 の公式実装の Plan2Explore では、$e_{t+1}$ の代わりに $z_{t+1}$ を予測するのがデフォルトです。どちらでも考え方は同じ）
- **時刻のずれ**：replay は `act[:, t]` $= a_{t-1}$ なので、$(s_t, a_t) \to e_{t+1}$ の組は `feat[:, :-1]`, `act[:, 1:]`, `e[:, 1:]` になります（`Ensemble.loss`）
- 5 つの MLP は **同じデータで学習** しています。違うのは初期値（ランダム）だけです

### 3.2 内発的報酬 = 予測の分散

内発的報酬は、$K$ 個の予測の（不偏）分散を、出力の次元で平均したものです（`Ensemble.disagreement`）。実際に方策の学習に使うときは、さらに係数 `INTR_SCALE` を掛けます（理由は 4.4 節と 9 節）。

$$
r^{\text{intr}}(s_t, a_t) = \frac{1}{D}\sum_{d=1}^{D} \frac{1}{K-1}\sum_{k=1}^{K} \Big(\mu_{\phi_k}(s_t, a_t)_d - \bar\mu_d\Big)^2, \qquad \bar\mu = \frac1K \sum_{k=1}^K \mu_{\phi_k}(s_t, a_t)
$$

**なぜ分散が「新しさ」の指標になるのか。** 5 つの MLP は初期値が違うので、学習前はばらばらの予測をします。

- **データが十分ある $(s, a)$** では、全員が同じ正解に向かって学習するので、予測が一致して分散が小さくなる
- **データがない $(s, a)$**（まだ行ったことのない場所、試していない行動）では、各 MLP は学習データから好き勝手に外挿するので、予測が食い違って分散が大きいまま

つまり分散は **「データが足りないことによる不確かさ（epistemic uncertainty、認識論的不確かさ）」** を測っています。

これは「予測誤差」を報酬にする好奇心（ICM など）との大きな違いです。環境に本質的なランダムさ（aleatoric uncertainty、偶然的不確かさ）があると、予測誤差はいくらデータを集めても小さくならず、エージェントはランダムな場所に釘付けになります（noisy TV 問題）。アンサンブルの分散なら、ランダムな遷移でも全員が「同じ平均」を学ぶので、データが増えれば分散は 0 に向かいます。

### 3.3 情報利得との関係

論文では、disagreement を **期待情報利得（expected information gain）** の近似として導いています。アンサンブルの各メンバーを、モデルのパラメータ $w$ の事後分布からのサンプルとみなすと、$(s_t, a_t)$ で次の埋め込みを観測したときに $w$ について得られる情報は

$$
I(e_{t+1};\ w \mid s_t, a_t) = H(e_{t+1} \mid s_t, a_t) - H(e_{t+1} \mid w, s_t, a_t)
$$

右辺第 2 項は「$w$ が分かっていても残る不確かさ」（aleatoric）で、各予測器を分散一定のガウス分布とすれば定数です。第 1 項は「$w$ について平均した予測分布」のエントロピーで、これはアンサンブルの予測のばらつきが大きいほど大きくなります（ガウス近似なら $\tfrac12 \log$ 分散 + 定数）。したがって

$$
I(e_{t+1};\ w \mid s_t, a_t) \ \text{は}\ \mathrm{Var}_k\big[\mu_{\phi_k}(s_t, a_t)\big]\ \text{について単調増加}
$$

で、分散を最大化すると **「その遷移を観測したら、世界モデルについて最も多くを学べる」** 場所へ行くことになります。DreamerV2 の公式実装は分散の代わりに標準偏差の対数を報酬にしています（`disag_log`）。この実装は論文どおり分散そのものです。

### 3.4 「想像の中で」新しさを最大化する

ここが Plan2Explore の "plan" の部分です。$r^{\text{intr}}(s_t, a_t)$ は **観測 $o_{t+1}$ を必要としません**。状態と行動さえあれば計算できます。なので、

1. replay の状態 $s_t$ から、世界モデルの中で方策を $H$ ステップ動かして想像の軌道 $s_t, a_t, \hat s_{t+1}, a_{t+1}, \dots$ を作り
2. 想像した各ステップで $r^{\text{intr}}(\hat s_\tau, a_\tau)$ を計算し
3. その割引和が大きくなるように方策を学習する

ことができます（`train_step` の (3)）。すると探索方策は「**まだ行ったことのない場所の手前まで行き、そこで未知の行動を試す**」ように学習されます。実際に行ってみるのはそのあとです。

```
replay の状態 s_t ──想像──► ŝ_{t+1} ──想像──► ŝ_{t+2} ── ... ──► ŝ_{t+H}
                │                  │                  │
           r^intr(s_t,a_t)   r^intr(ŝ_{t+1},a_{t+1})  ...       ← アンサンブルの分散
```

想像の中の状態 $\hat s$ は、世界モデルが外挿して作った「行ったことのない場所」の状態でもかまいません。そういう状態ではアンサンブルの予測が食い違うので、報酬が大きくなります。

---

## 4. Actor-Critic：想像の中で方策を学習する（DreamerV3）

`ActorCritic.update(wm, start, reward_fn)` は、報酬関数を引数で受け取る **汎用の想像学習** です。探索フェーズでは `reward_fn` = アンサンブルの分散、適応フェーズでは `reward_fn` = 報酬予測器、を渡します。

### 4.1 想像（imagination）

replay からサンプルした $B \times T = 16 \times 32 = 512$ 個の事後状態すべてを出発点にして、$H = 15$ ステップ想像します。

$$
a_\tau \sim \pi_\psi(a_\tau \mid \hat s_\tau), \qquad \hat h_{\tau+1} = f(\hat h_\tau, \hat z_\tau, a_\tau), \qquad \hat z_{\tau+1} \sim p(\hat z_{\tau+1} \mid \hat h_{\tau+1})
$$

想像は `torch.no_grad()` の中で行います。DreamerV3 の離散行動では、方策の勾配を REINFORCE（4.4 節）で求めるので、想像の軌道を通して勾配を流す必要がありません。

報酬は遷移 $(\hat s_\tau, a_\tau, \hat s_{\tau+1})$ ごとに `reward_fn` で計算します。

$$
r_\tau = \begin{cases} r^{\text{intr}}(\hat s_\tau, a_\tau) & \text{探索フェーズ（3 節）} \\ \hat r(\hat s_{\tau+1}) & \text{適応フェーズ（6 節）：着いた状態の報酬} \end{cases}
$$

### 4.2 λ-return

想像は $H$ ステップで打ち切るので、その先は critic $v_\xi(s)$ で見積もります。DreamerV3 は TD(λ) 型の **λ-return** を使います。

$$
R^\lambda_\tau = r_\tau + \gamma\Big( (1 - \lambda)\, v_\xi(\hat s_{\tau+1}) + \lambda\, R^\lambda_{\tau+1} \Big), \qquad R^\lambda_H = v_\xi(\hat s_H)
$$

$\lambda = 0$ なら 1 ステップ TD のターゲット $r_\tau + \gamma v(\hat s_{\tau+1})$、$\lambda = 1$ なら $H$ ステップの割引和 + 最後に $v$ でブートストラップ、です。その間をとって、バイアス（critic の誤差）と分散（長い和のばらつき）のバランスをとります。コードでは後ろから再帰的に計算しています。

### 4.3 Critic：twohot 分布で回帰する

DreamerV3 の critic は、価値をスカラーで出力するのではなく、**ビン上の分布** を出力します。ビンは symlog 空間で等間隔の 255 個 $b_1, \dots, b_{255} \in [-20, 20]$ です。予測値は

$$
v_\xi(s) = \mathrm{symexp}\Big( \sum_i \mathrm{softmax}(\ell_\xi(s))_i\, b_i \Big)
$$

（`twohot_mean`）。学習のターゲット $y$ は、$\mathrm{symlog}(y)$ を両隣の 2 つのビンに **距離に応じて重みを分けた「twohot」ベクトル** にします（`twohot`）。$b_j \le \mathrm{symlog}(y) < b_{j+1}$ のとき

$$
\mathrm{twohot}(y)_i = \begin{cases} \dfrac{b_{j+1} - \mathrm{symlog}(y)}{b_{j+1} - b_j} & i = j \\[2mm] \dfrac{\mathrm{symlog}(y) - b_j}{b_{j+1} - b_j} & i = j+1 \\[1mm] 0 & \text{それ以外} \end{cases}
$$

この 2 つの重みの $b$ による期待値はちょうど $\mathrm{symlog}(y)$ になります。損失はクロスエントロピーです（`twohot_loss`）。

$$
\mathcal L_{\text{twohot}}(\xi;\, y) = -\sum_i \mathrm{twohot}(y)_i \log \mathrm{softmax}(\ell_\xi(s))_i
$$

二乗誤差と違って、**勾配の大きさがターゲットのスケールに依存しません**（クロスエントロピーの勾配は確率の差で、高々 1）。リターンが 0.01 の環境でも 1000 の環境でも同じ学習率で学習できる、というのが DreamerV3 の狙いです。報酬予測器（6 節）も同じ twohot 分布を使います。critic と報酬予測器の出力層は 0 で初期化します（`zero_init=True`）。最初は一様分布なので予測値は $\mathrm{symexp}(0) = 0$ です。

critic の損失は、λ-return への回帰に、**slow critic**（critic のパラメータの指数移動平均 $\bar\xi$）の出力に近づける正則化を加えたものです。

$$
\mathcal L(\xi) = \sum_\tau \Big[ \mathcal L_{\text{twohot}}\big(\xi;\ \mathrm{sg}(R^\lambda_\tau)\big) + \mathcal L_{\text{twohot}}\big(\xi;\ \mathrm{sg}(v_{\bar\xi}(\hat s_\tau))\big) \Big], \qquad \bar\xi \leftarrow 0.98\, \bar\xi + 0.02\, \xi
$$

ターゲットの λ-return は critic 自身の予測から作っているので、critic が急に変わるとターゲットも動いて不安定になります。slow critic への正則化は、DQN のターゲットネットワークのように、critic の変化をゆっくりにします。

### 4.4 Actor：REINFORCE とリターンの正規化

方策の損失は、advantage で重み付けした REINFORCE ＋ エントロピー正則化です。

$$
\mathcal L(\psi) = -\sum_\tau \Big[ \mathrm{sg}\Big( \frac{R^\lambda_\tau - v_\xi(\hat s_\tau)}{\max(1, S)} \Big) \log \pi_\psi(a_\tau \mid \hat s_\tau) + \eta\, \mathrm H\big[\pi_\psi(\cdot \mid \hat s_\tau)\big] \Big], \qquad \eta = 3 \times 10^{-4}
$$

$S$ はリターンのスケールで、λ-return の 5% 分位点と 95% 分位点の差の指数移動平均です。

$$
S \leftarrow 0.99\, S + 0.01\, \big(\mathrm{Per}(R^\lambda, 95) - \mathrm{Per}(R^\lambda, 5)\big)
$$

advantage を $\max(1, S)$ で割ることで、

- リターンのスケールが大きい環境では、advantage を $[-1, 1]$ 程度に縮め、エントロピー正則化 $\eta$ と釣り合うようにする
- リターンが小さい（報酬が疎でほとんど 0）ときは、**拡大はしない**（$\max(1, \cdot)$）。ノイズを増幅しないため

という意図です。分位点を使うのは、まれな外れ値のリターンにスケールを引っ張られないためです。

**探索フェーズでの注意**：アンサンブルの分散は $10^{-3}$ 程度と小さいので、そのままだと $S < 1$ となり advantage は正規化されません（小さいまま）。actor と critic のパラメータは別々なので、勾配の全体的なスケールは Adam が吸収します。しかし **actor の損失の中での「advantage の項」と「エントロピー項」の釣り合い** は報酬のスケールで決まります。報酬が小さすぎると、エントロピー項が勝って方策はほぼランダムになります。実際にこれが起きたので（9 節）、内発的報酬に `INTR_SCALE = 100` を掛けて、リターンが $S > 1$ の領域に入るようにしています。DreamerV2 の Plan2Explore 実装が分散の代わりに $\log(\text{標準偏差})$ を報酬にしているのも、スケールの問題への別の対処です。

方策の確率にも、潜在変数と同じく 1% の一様分布を混ぜています（`ActorCritic.policy`）。どの行動も最低 0.2% の確率で選ばれるので、方策が完全に決定的になって探索をやめることがありません。

---

## 5. フェーズ 1：探索ループ

`train_step` は 1 回の学習で 3 つのものを順に更新します。

```
obs, act ~ replay                                       (B, T, 4), (B, T, 5)
(1) 世界モデル     loss = β_pred L_recon + β_dyn L_dyn + β_rep L_rep
                   → 事後状態 h (B,T,128), z (B,T,64), 埋め込み e (B,T,64)
(2) アンサンブル   feat = cat(h, z).detach()                     (B, T, 192)
                   (feat[:, :-1], act[:, 1:]) → e[:, 1:].detach()  を K 個の MLP で回帰
(3) 探索方策       feat.flatten(0, 1) の 512 個の状態から H=15 ステップ想像
                   報酬 r_τ = INTR_SCALE * ens.disagreement(ŝ_τ, a_τ)   → actor と critic を更新
```

`explore` は「40 回学習 → 探索方策で 1 エピソード（200 ステップ）集める」を繰り返します（`TRAIN_EVERY = 5` で、環境 5 ステップあたり 1 回の学習）。

探索が進むと、こういうサイクルが回るはずです。

1. 行ったことのある場所では、アンサンブルの予測が一致して内発的報酬が小さくなる
2. 想像の中で「まだ知らない場所」へ向かう軌道の報酬が大きくなり、探索方策はそちらへ向かうように学習される
3. 実際にその場所へ行ってデータを集めると、世界モデルとアンサンブルがそこを学び、報酬が下がる
4. 報酬の高い場所（未知の場所）は、さらに奥へと移っていく

探索が進めば新しいデータが減っていくので、アンサンブルの損失 `ens` と内発的報酬 `intr` は長期的には小さくなっていきます（新しい場所に入った直後は一時的に上がります）。

---

## 6. フェーズ 2：zero-shot 適応

探索が終わったら、ゴール $g$ を与えます（`adapt`）。

1. **報酬ラベルを付ける**：replay の全データの真の位置から、$r_t = \mathbb 1[p_t \in g]$ を計算する。ここで初めてタスク報酬が出てくる
2. **報酬予測器を学習する**：世界モデルは固定したまま、事後状態から報酬を予測する $\hat r_\omega(s_t)$ を twohot 分布で学習する

$$
\mathcal L(\omega) = \mathcal L_{\text{twohot}}\big(\omega;\ r_t\big), \qquad s_t = (h_t, z_t) \text{ は観測からフィルタリングした事後状態}
$$

3. **タスク方策を想像の中で学習する**：新しい `ActorCritic` に、報酬関数 $\hat r_\omega(\hat s_{\tau+1})$ を渡して 4 節と同じ学習をする（報酬予測器の学習と同時に進める）
4. **評価**：タスク方策（greedy：確率最大の行動）で環境を 1 エピソード動かし、ゴールにいたステップ数（リターン）を測る

ステップ 1〜3 の間、**環境は 1 ステップも動かしていません**。探索で集めたデータと、そこから学んだ世界モデルの「想像」だけでタスクを解いています。これが zero-shot です（論文では、さらに少しだけ環境とやりとりしてデータを足す few-shot の設定も評価しています）。

### なぜ探索の質が zero-shot 性能を決めるのか

- 報酬予測器は、**ゴールのセルを訪れたデータがなければ、ゴールで報酬がもらえることを学べません**。replay に一度もゴールの位置がなければ、$\hat r \equiv 0$ で、タスク方策は何も学べない（ログの `visits in exploration data` がこれ）
- 世界モデルも、**行ったことのない通路のダイナミクスは知りません**。スタートからゴールまでの道のりを想像の中でたどるには、その道のりのデータが必要

つまり、「どんなタスクが来ても解けるように、あらゆる場所を訪れ、あらゆるダイナミクスを学んでおく」のが、タスクを知らない探索の目標です。Plan2Explore の内発的報酬（世界モデルの情報利得）は、まさにこの「世界モデルをできるだけ良くする」ことを目指しています。

ランダムに動いた場合のリターン（`random return`）も比較のために表示します。ランダムな行動でも 5 セル先のゴール (5, 3) にはときどき入りますが（10 エピソード平均で 200 ステップ中 2.7 ステップ）、12 セル先・24 セル先のゴールには届きません。

---

## 7. テンソルの形

```
replay.sample   → obs (B, T, 4), act (B, T, 5), pos (B, T, 2)         B=16, T=32
wm.embed        → e (B, T, 64)
rssm.observe    → h (B, T, 128), z (B, T, 64), prior/post (B, T, 8, 8)
feat = cat(h,z) → (B, T, 192) ─flatten(0,1)─► start (512, 192)

ActorCritic.update:
    想像         feats (H+1, 512, 192), acts (H, 512)                  H=15
    reward_fn   → rewards (H, 512)
    critic      → logits (H+1, 512, 255) ─twohot_mean─► values (H+1, 512)
    λ-return    → ret (H, 512)

Ensemble:
    forward     (..., 192) + (..., 5) → (K, ..., 64)                   K=5
    disagreement → (...)
```

---

## 8. 可視化の読み方

`plan2explore_result.png` には 6 つのパネルがあります。

1. **左上：Plan2Explore の訪問ヒートマップ**。探索フェーズで集めた全データ（最初のランダム行動の 1000 ステップを含む）の位置。色は訪問回数（対数スケール）。赤い星がスタート
2. **中上：ランダム行動の訪問ヒートマップ**。同じステップ数だけランダムに動いた場合
3. **右上：coverage の推移**。「1 回でも訪れた自由セルの数 / 全自由セル数（50）」。灰色の破線より左は、両方ともランダム行動（prefill）
4. **左下：集めたデータ上の内発的報酬**。探索の終わりの世界モデルとアンサンブルで、replay の状態 $s_t$ と実際の行動 $a_t$ の disagreement を計算し、その位置に点を打ったもの。**よく訪れた場所ほど暗く（報酬が小さく）、探索の最前線ほど明るい** はずです
5. **中下：学習曲線**。世界モデルの再構築誤差・KL、アンサンブルの損失、想像の中の内発的報酬の平均
6. **右下：zero-shot の軌道**。3 つのゴール（色付きのセル）それぞれについて、適応後のタスク方策で 1 エピソード動かした軌道。凡例にリターン（ゴールにいたステップ数、最大 200）と、ランダム行動のリターン（10 エピソード平均）

---

## 9. 実際の結果：内発的報酬のスケールが小さすぎた（`INTR_SCALE = 1`）

最初は内発的報酬に係数を掛けずに（今の `INTR_SCALE = 1` に相当）、それ以外はデフォルトの設定で実行しました。冒頭のログがそのときのものです。**この実行では Plan2Explore はうまく働きませんでした。**

| | Plan2Explore | ランダム行動 |
|---|---|---|
| coverage（15000 ステップ後） | 36%（18 / 50 セル） | 32%（16 / 50 セル） |
| ゴール (5, 3)（5 セル先）のリターン | 0（探索データ中の訪問 299 ステップ） | 2.7 |
| ゴール (1, 9)（12 セル先）のリターン | 0（訪問 0） | 0 |
| ゴール (9, 9)（24 セル先）のリターン | 0（訪問 0） | 0 |

**うまくいったところ**

- 世界モデルはよく学べていました。再構築誤差は 0.08 → 0.006 と下がり続け、KL は free bits（1 nat）より少し小さい 0.6〜0.8 nat で安定しました
- 内発的報酬のマップ（左下のパネル）は期待どおりでした。何度も通ったスタート付近の通路は暗く（分散が $2 \times 10^{-4}$ 程度）、データの少ない探索の最前線（左下に伸びる通路の先端など）は明るく（$10^{-3}$ 以上）なりました。**アンサンブルの disagreement は「どこが未知か」を正しく測れていた** ことになります

**うまくいかなかったところと、その理由**

- coverage はランダム行動とほとんど変わりませんでした。訪問ヒートマップを見ても、Plan2Explore とランダム行動はどちらもスタートの周り 7〜8 セルにとどまっています
- 原因は 4.4 節に書いた **報酬のスケール** です。想像の中の内発的報酬は、最初の 0.02 から、すぐに $10^{-3}$ 以下まで下がりました。すると
  - λ-return の幅 $S$ は 1 よりずっと小さいので、advantage は拡大されず、$10^{-3}$〜$10^{-2}$ 程度のまま
  - actor の損失の中で、advantage の項の勾配がエントロピー項（$\eta = 3 \times 10^{-4}$）の勾配と同じくらいか、それより小さくなる
  - 方策は「未知の場所へ向かう」ことより「エントロピーを高く保つ」ことを優先し、ほぼランダムに動く。ログの `entropy` が、探索の大部分で 5 行動の一様分布の最大値 $\log 5 = 1.61$ に近い 1.2〜1.5 に張り付いているのがその証拠です（ときどき一時的に下がりますが、coverage は増えていません）
- 「最前線が明るい」と分かっていても、そこへ向かう力（advantage）が弱すぎて、方策が動かなかった、ということです。DreamerV3 のリターン正規化は「大きな報酬を縮める」ことはしても「小さな報酬を拡大する」ことはしない（$\max(1, S)$）設計なので、**報酬のスケールを自分で合わせる必要がある** 場面です
- zero-shot は 3 つとも失敗しました。遠い 2 つのゴールは、探索データに一度も入っていないので、報酬予測器が「そこで報酬がもらえる」ことを学びようがありません（6 節）。近いゴール (5, 3) はデータ中に 299 ステップ分あったのに失敗しました。タスク方策の軌道は、スタートから右に押し続けて最初の壁で止まっています。ゴールへは「右 → 下 → 右」と曲がる必要があり、500 回の適応では価値が十分に伝わらなかったのかもしれません（`ADAPT_ITERS` を増やす、`HORIZON` を長くする、などで変わるか試す価値があります）

**対処**：内発的報酬に `INTR_SCALE = 100` を掛けるようにしました（今のデフォルト）。報酬は 1 ステップあたり 0.05〜2 程度になり、リターンの幅 $S$ が 1 を超えて、DreamerV3 の正規化が効く範囲に入るはずです。**ただし、この設定で最後まで実行した結果はまだ確認していません。** 実行したら、`entropy` が $\log 5$ から下がっていくか、coverage がランダム行動を上回るかを見てください。

---

## 10. 試してみると面白いこと

- **内発的報酬を 0 にする**（`intrinsic` が `torch.zeros_like(...)` を返すようにする）→ 方策はエントロピー正則化だけで動く「ほぼランダム」な方策になるはず。coverage を Plan2Explore と比べると、内発的報酬の効果が分かる
- **内発的報酬を予測誤差に変える**：`disagreement` の代わりに「アンサンブルの平均と実際の $e_{t+1}$ の誤差」を使うと、想像の中では $e_{t+1}$ がないので計算できない。Plan2Explore が「観測なしで計算できる」disagreement を使う理由が分かる
- **環境に確率性を入れる**（例：確率 0.3 で行動がランダムに置き換わる）→ 3.2 節の noisy TV の議論。disagreement は確率的な遷移に惑わされないか
- **`ENSEMBLE = 2` や `10`**：アンサンブルの大きさと、内発的報酬のノイズの関係
- **報酬のスケールを変える**：`INTR_SCALE` を 1、10、100、1000 と変える、または対数をとる（DreamerV2 の実装）。4.4 節のリターン正規化 $\max(1, S)$ により、advantage とエントロピー正則化の釣り合いが変わる。`INTR_SCALE = 1` では 9 節のとおり、ほぼランダム行動になった
- **`GAMMA` や `HORIZON` を大きくする**：遠くの未知の場所まで「計画」して向かえるようになるか
- **ランダム探索のデータで適応する**：`explore` の中で探索方策の代わりにランダム行動でデータを集め（`run_episode(env)`）、同じ `adapt` をすると、zero-shot 性能が探索データの質にどれだけ依存するかが分かる
- **ゴール報酬を「ゴールまでの距離」に変える**：密な報酬なら、ゴールを訪れていなくても報酬予測器が外挿できるかもしれない。疎な報酬との違いは？
