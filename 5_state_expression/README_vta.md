# 最小 VTA で「壁に当たると色が変わるボール」の場面の区切りを学習する

`vta.py` は **VTA（Variational Temporal Abstraction）** の最小実装です（Kim, Ahn & Bengio, 2019 "Variational Temporal Abstraction", NeurIPS）。
RSSM（`3_state_space/README_rssm.md`）は「毎フレーム 1 つの状態を更新する」モデルでした。VTA はこれを **2 階層** にして、

- 下の階層（観測レベル）：毎フレーム更新される細かい状態（ボールの位置・速度）
- 上の階層（抽象レベル）：**場面（セグメント）が変わったときだけ** 更新される粗い状態（ボールの色）

に分けます。しかも「どこで場面が変わったか」（境界）も **教師なしで** 潜在変数として推論します。
論文ではこのモデルを **HRSSM（Hierarchical Recurrent State Space Model）** と呼んでいます。

```bash
python vta.py          # 学習 → vta.pt に保存 → 結果を可視化
python vta.py --vis    # 保存済みの vta.pt を読んで可視化だけ
```

依存するのは numpy, PyTorch, matplotlib だけです（データは numpy で毎回生成するのでダウンロード不要）。
`ITERS = 100_000`（バッチ 64）で、RTX 5090 なら 1 時間前後の見込みです（**実際には回していません**。遅ければ `ITERS` を減らしてください）。
5000 イテレーションごとに `vta.pt` を上書き保存するので、途中で止めても `--vis` で途中経過を見られます。

RSSM の README（ELBO、事後分布と事前分布、KL の意味）を読んでいる前提で書いています。

---

## 1. 題材：色が変わるバウンドボール

32×32 のキャンバスを半径 3 のボールが等速直線運動し、壁で跳ね返ります。**跳ね返るたびにボールの色が 6 色のどれか（今と違う色）に変わります**。

```
フレーム:  1   2   3   4   5 | 6   7   8 | 9  10  ...
色:        赤  赤  赤  赤  赤 | 緑  緑  緑 | 青  青  ...
                         ↑壁        ↑壁
```

この動画には自然な「場面」の構造があります。

- 同じ色の区間の中では、色は変わらない（1 回覚えればいい）。位置は毎フレーム滑らかに変わる。
- 区切りの瞬間だけ、色が予測不能にジャンプする。

VTA にとって理想的な学習結果は、

- 境界 $m_t$ が「色が変わる直前のフレーム」で 1 になる
- 抽象状態 $z$ が「色」を表し、観測状態 $s$ が「位置・速度」を表す

ことです。データ生成関数 `sample_batch` は答え合わせ用に真の境界 `bounce` も返しますが、**学習には使いません**。

速さは x, y それぞれ 1.5〜3.5 px/フレーム、可動範囲が 25 px なので、1 セグメントの長さは平均で 5 フレーム前後、系列長 $T=20$ に 3〜5 個のセグメントが入ります。

---

## 2. なぜ時間的な抽象化か

RSSM は 1 ステップずつ未来を予測するので、

- 長い未来を想像するには何百ステップも RNN を回す必要があり、誤差がたまる
- 「色」のように場面の間ずっと一定の情報も、毎フレームの状態に持ち続けて毎フレーム KL を払う

という問題があります。人間は「赤いボールが右に飛ぶ → 壁に当たって緑になる → ...」と **出来事の単位** で考えます。
VTA は出来事の単位（セグメント）を自分で見つけ、その単位で進む上位の遷移 $z_1 \to z_2 \to \cdots$ を学習します。これにより「**ジャンプする想像**（jumpy imagination）」、つまりセグメント単位で未来を飛ばし読みすることが可能になります。

---

## 3. 変数

| 記号 | コード | 意味 | 更新タイミング |
|---|---|---|---|
| $x_t$ | `x[:, t]` | 観測（画像） | — |
| $m_t \in \{0,1\}$ | `m[:, t]` | **境界**。1 なら「$x_t$ がセグメントの最後」 | 毎フレーム |
| $c_t$ | `c` | 抽象レベルの決定的状態（GRU） | $m_{t-1}=1$ のときだけ |
| $z_t$ | `z` | 抽象レベルの確率的状態 | $m_{t-1}=1$ のときだけ |
| $h_t$ | `h` | 観測レベルの決定的状態（GRU） | 毎フレーム |
| $s_t$ | `s` | 観測レベルの確率的状態 | 毎フレーム |

$m_t$ は「$t$ の **次** から新しいセグメント」という意味なので、時刻 $t$ の遷移を決めるのは 1 つ前の $m_{t-1}$ です（コードの `mp`）。$t=1$ では $m_0 = 1$（最初は必ず新しいセグメント）とします。

---

## 4. 生成モデル（事前分布）

同時分布は次のように分解されます。

$$
p(x_{1:T}, z_{1:T}, s_{1:T}, m_{1:T})
= \prod_{t=1}^{T}
\underbrace{p(x_t \mid s_t)}_{\text{デコーダ}}\;
\underbrace{p(m_t \mid s_t)}_{\text{境界の事前}}\;
\underbrace{p(s_t \mid s_{<t}, z_t, m_{t-1})}_{\text{観測レベルの遷移}}\;
\underbrace{p(z_t \mid z_{<t}, m_{t-1})}_{\text{抽象レベルの遷移}}
$$

ここで「$s_t$」と書いているものは、実装上は決定的状態と合わせた $(h_t, s_t)$ です（RSSM と同じ慣習）。

### 4.1 抽象レベル：COPY か UPDATE

$$
(c_t, z_t) =
\begin{cases}
(c_{t-1},\ z_{t-1}) & m_{t-1} = 0 \quad \text{(COPY)}\\[4pt]
c_t = \mathrm{GRU}_z(z_{t-1}, c_{t-1}),\quad z_t \sim \mathcal N\big(\mu_z(c_t), \sigma_z(c_t)^2\big) & m_{t-1} = 1 \quad \text{(UPDATE)}
\end{cases}
$$

セグメントの途中では $z$ は **一切変わりません**。新しいセグメントが始まるときだけ、1 ステップ進みます。
つまり上位の RNN $\mathrm{GRU}_z$ は「セグメント → 次のセグメント」の遷移を学ぶ RNN です。

### 4.2 観測レベル：INIT か UPDATE

$$
h_t =
\begin{cases}
\mathrm{GRU}_s([s_{t-1}, z_t],\ h_{t-1}) & m_{t-1} = 0 \quad \text{(UPDATE)}\\[4pt]
f_{\text{init}}(z_t) & m_{t-1} = 1 \quad \text{(INIT)}
\end{cases}
\qquad
s_t \sim \mathcal N\big(\mu_s(h_t), \sigma_s(h_t)^2\big)
$$

新しいセグメントが始まると、下位の RNN は **前のセグメントの記憶を捨てて**、$z_t$ だけから初期化されます。
こうすると、セグメントをまたいで情報を運べるのは $z$ だけになります（情報のボトルネック）。ボールの位置もセグメントをまたいで引き継ぐ必要があるので、$z$ には「色」だけでなく「境界時点の位置・速度」も入ることになります。

### 4.3 境界と観測

$$
p(m_t \mid s_t) = \mathrm{Bern}\big(\sigma(g(h_t, s_t))\big), \qquad
p(x_t \mid s_t) = \prod_{\text{pixel}, \text{ch}} \mathrm{Bern}\big(\sigma(\mathrm{Dec}(h_t, s_t))\big)
$$

画像は各チャネルが 0/1 なので、尤度は Bernoulli（= `binary_cross_entropy_with_logits`）です。
境界の事前分布 $p(m_t \mid s_t)$ は「今の状態を見て、そろそろ場面が終わるか」を予測します。ボールが壁に近づいて向かっていれば 1 に近づくはずです。

### 4.4 コードとの対応

`VTA.observe` の (3) のループの中身が、そのまま上の式です。分岐は `torch.where` ではなく $m$ を掛け算で使って書いています。

```python
c_new = self.abs_rnn(z, c)
z = mp * qz.rsample() + (1 - mp) * z          # m=1: 新しい z,  m=0: COPY
c = mp * c_new + (1 - mp) * c
h = mp * self.init_h(z) + (1 - mp) * self.obs_rnn(torch.cat([s, z], -1), h)   # m=1: INIT, m=0: UPDATE
```

掛け算で書くのは、後述の straight-through 推定で $m$ に勾配を流すためです。

---

## 5. 推論モデル（事後分布）

事後分布を「境界 → 抽象 → 観測」の順に分解します。

$$
q(m_{1:T}, z_{1:T}, s_{1:T} \mid x_{1:T}) = q(m_{1:T} \mid x_{1:T})\; q(z_{1:T} \mid m_{1:T}, x_{1:T})\; q(s_{1:T} \mid z_{1:T}, m_{1:T}, x_{1:T})
$$

### 5.1 境界 $q(m_t \mid x_{1:T})$

$$
q(m_t \mid x_{1:T}) = \mathrm{Bern}\big(\sigma(\ell_t)\big), \qquad \ell_{1:T} = \mathrm{Conv1d}(e_{1:T}),\quad e_t = \mathrm{Enc}(x_t)
$$

時間方向の 1D 畳み込み（カーネル 3 を 2 層 → 前後 2 フレームずつ見る）で各時刻の logit を出します（`post_m`）。
色の変化は「$x_t$ と $x_{t+1}$ を比べる」と分かるので、**未来のフレームを見られる** ことが重要です。

#### サンプリング：Gumbel-Sigmoid + straight-through

$m_t$ は離散なので、そのままでは再パラメータ化できません。binary concrete（Gumbel-Sigmoid）分布で緩和します。

$$
u \sim \mathcal U(0,1), \qquad
\tilde m_t = \sigma\!\left(\frac{\ell_t + \log u - \log(1-u)}{\tau}\right), \qquad
m_t = \mathbb 1[\tilde m_t > 0.5]
$$

$\ell_t + \log u - \log(1-u) > 0$ となる確率がちょうど $\sigma(\ell_t)$ なので、$m_t$ は正しく $\mathrm{Bern}(\sigma(\ell_t))$ に従います。
**straight-through** では、前向きには 0/1 の $m_t$ を使い、逆向きには $\partial m_t / \partial \ell_t := \partial \tilde m_t / \partial \ell_t$ とみなします。コードでは

```python
return hard + soft - soft.detach()     # 値は hard、勾配は soft
```

の 1 行です（`sample_boundary`）。これで「境界の位置を変えると再構成や KL がどう変わるか」の勾配が `post_m` に届きます。

#### 制約：自明な解を防ぐ

境界を教師なしで学ぶと、次の 2 つの自明な解に落ちがちです。

- 一度も区切らない（全部 1 セグメント） → 階層が RSSM に退化
- 毎フレーム区切る → 下位の RNN が意味を失い、上位が RSSM になる

論文に従い、サンプリング時に logit を書き換えて制約を課します（`constrain`）。

$$
\ell_t \leftarrow
\begin{cases}
-\infty & \text{セグメント数が } N_{\max} \text{ に達した（もう区切れない）}\\
+\infty & \text{今のセグメントの長さが } L_{\max} \text{ に達した（必ず区切る）}\\
\ell_t & \text{それ以外}
\end{cases}
$$

コードでは $\pm\infty$ の代わりに $\pm 20$ です。$N_{\max}=6$, $L_{\max}=10$ なので、$T=20$ では 2〜6 セグメントになります。
制約は「それまでに何回区切ったか」に依存するので、境界だけは 1 ステップずつループでサンプルします（`infer_boundaries`）。

### 5.2 抽象状態 $q(z_t \mid m, x)$

$z$ も COPY / UPDATE の構造を事前分布と共有します。新しいセグメントが始まるとき（$m_{t-1}=1$）だけ

$$
z_t \sim q(z_t \mid \psi^{\text{fwd}}_{t-1}, \psi^{\text{bwd}}_t)
$$

からサンプルし、それ以外は $z_t = z_{t-1}$ です。2 つの RNN の役割は

- $\psi^{\text{fwd}}_{t-1} = \mathrm{GRU}_{\text{fwd}}(e_{1:t-1})$：これまでのフレームの要約（文脈）
- $\psi^{\text{bwd}}_t = \mathrm{GRU}_{\text{bwd}}(e_{t:\,\text{セグメントの最後}})$：**今のセグメントだけ** を後ろから読んだ要約

$\psi^{\text{bwd}}$ は後ろから読みながら、$m_t = 1$（$x_t$ がセグメントの最後）のところで隠れ状態を 0 にリセットします。

```python
for t in reversed(range(T)):
    hb = hb * (1 - m[:, t:t + 1])     # x_t がセグメントの最後なら、未来のセグメントの記憶を消す
    hb = self.bwd_rnn(e[:, t], hb)
```

こうすると、新しいセグメントの先頭 $t$ での $\psi^{\text{bwd}}_t$ は「このセグメントに属するフレーム全部」の要約になります。$z$ は「このセグメント全体を説明する変数」なので、セグメント全体を見て推論するのが自然です。

### 5.3 観測状態 $q(s_t \mid z, m, x)$

$$
s_t \sim q(s_t \mid h_t, x_t) = \mathcal N\big(\mu_q([h_t, e_t]),\ \sigma_q([h_t, e_t])^2\big)
$$

$h_t$ は事前分布と同じ式（4.2）で、事後サンプルの $s_{t-1}, z_t$ から計算します。RSSM の posterior と同じ形です。

---

## 6. ELBO

対数尤度の下界は、RSSM と同じく「再構成 − KL」の和で、KL が 3 種類になります。

$$
\log p(x_{1:T}) \ge
\mathbb E_q\!\left[\sum_{t=1}^T \Big(
\log p(x_t \mid s_t)
- \mathrm{KL}\big(q(m_t \mid x)\,\|\,p(m_t \mid s_t)\big)
- m_{t-1}\,\mathrm{KL}\big(q(z_t \mid \cdot)\,\|\,p(z_t \mid c_t)\big)
- \mathrm{KL}\big(q(s_t \mid \cdot)\,\|\,p(s_t \mid h_t)\big)
\Big)\right]
$$

導出のポイント：

- $z$ の項に $m_{t-1}$ が掛かる：COPY のときは事前も事後も $\delta(z_t - z_{t-1})$ で同じなので、KL は 0。**$z$ を新しく引いたときだけ KL を払う**。
- 境界の KL はベルヌーイ同士なので閉じた式

$$
\mathrm{KL}(\mathrm{Bern}(q)\,\|\,\mathrm{Bern}(p)) = q \log\frac{q}{p} + (1-q)\log\frac{1-q}{1-p}
$$

で計算できます（`kl_bernoulli`、数値安定のため `logsigmoid` で書いています）。$m$ についての期待値は、サンプルした 1 本の $m_{1:T}$ で近似しています。

コードの `loss` は、系列あたりの $-\mathrm{ELBO}$ をバッチ平均したものです。

```python
loss = recon + kl_z + kl_s + kl_m
```

### なぜこれで「色」が $z$ に入るのか

色の情報を $s$ に持たせると、$p(s_t \mid h_t)$ が色を予測できない限り **毎フレーム** KL を払うことになります。
一方 $z$ に持たせれば、KL を払うのは **セグメントの先頭の 1 回だけ** で、あとは $h_t$ 経由で $p(s_t\mid h_t)$ も色を予測できます。
さらに、境界を色の変わり目に置けば、「色が予測不能に変わる瞬間」がちょうど $z$ を引き直す瞬間と一致し、KL が最小になります。
**ELBO を大きくする圧力そのものが、境界を意味のある場所に動かす** ── これが VTA の仕組みの核心です。

---

## 7. 想像（生成）

### 7.1 通常の想像 `imagine`

最初の `CONTEXT = 8` フレームを事後分布で読み、その最後の状態から事前分布だけで残り 12 フレームを生成します。
境界も $m_t \sim p(m_t \mid s_t)$ で自分で決め、$m_t = 1$ なら次のフレームで $z$ を事前分布 $p(z \mid c)$ から引き直します（色が変わるはず）。

### 7.2 ジャンプする想像 `imagine_jumpy`

下位の RNN を回さず、抽象レベルだけを進めます。

$$
c_{k+1} = \mathrm{GRU}_z(z_k, c_k),\quad z_{k+1} \sim p(z \mid c_{k+1}),\quad h = f_{\text{init}}(z_{k+1}),\quad \hat x = \mathrm{Dec}(h, \mathbb E[s \mid h])
$$

1 ステップ = 1 セグメントなので、10 ステップで「10 回壁に当たった先」までを飛ばして描けます。各セグメントの最初のフレームだけが出てくる、コマ送りの動画になります。
うまく学習できていれば、色が毎回変わり、位置は壁の近くに飛び飛びに移動するはずです。

---

## 8. 可視化の読み方

学習後に保存される図：

**`vta_result.png`**（3 系列ぶん、各 4 行）

1. **正解**：赤枠は真の境界（色が変わる直前のフレーム）
2. **再構成**：赤枠は VTA が推論した境界 $m_t = 1$。1 と 2 の赤枠が揃っていれば、境界を教師なしで発見できている
3. **想像**：黒線の左が文脈（事後分布の再構成）、右が事前分布だけでの生成。赤枠は $p(m_t \mid s_t)$ が出した境界
4. **ジャンプする想像**：抽象レベルだけを 10 ステップ進めた結果

**`vta_loss.png`**：`recon`, `kl_z`, `kl_s`, `kl_m` と、1 系列あたりのセグメント数 `n_seg` の推移。

ターミナルには境界の precision / recall（±1 フレームのずれは許容）も表示されます。

- precision：推論した境界のうち、近くに真の境界があったものの割合
- recall：真の境界のうち、近くで推論できたものの割合

---

## 9. ハイパーパラメータと、うまくいかないとき

| 名前 | 値 | 意味 |
|---|---|---|
| `Z_DIM`, `S_DIM` | 16, 16 | 確率的状態の次元 |
| `C_DIM`, `H_DIM` | 128, 128 | GRU の隠れ状態の次元 |
| `MAX_SEG_LEN` | 10 | $L_{\max}$ |
| `MAX_SEG_NUM` | 6 | $N_{\max}$ |
| `TAU` | 0.5 | Gumbel-Sigmoid の温度（小さいほど 0/1 に近いが勾配が荒れる） |
| `ITERS`, `BATCH` | 100000, 64 | |

よく起きること：

- **`n_seg` が $N_{\max}$ か $\lceil T/L_{\max}\rceil$ に張り付く**：境界が制約で決まっているだけで、意味のある位置を学べていない。`TAU` を変える、KL の重みを調整する、などで変わることがあります。
- **$z$ が使われない（`kl_z` が 0 付近）**：$s$ の事後分布は $x_t$ を直接見られるので、全部 $s$ で済ませてしまう「posterior collapse」。RSSM でも出てきた free nats を入れたり、$q(s_t)$ の容量を絞ったりするのが対策です。
- **境界が 1 フレームずれる**：$m_t$ の定義（「$x_t$ が最後」か「$x_t$ が最初」か）を取り違えても学習は回るので、ずれていたら定義を見直すとよい練習になります。

---

## 10. 論文の実装との違い（簡略化した点）

- 論文の公式実装は、観測レベルの事後分布にもセグメント内でリセットされる前向き RNN を使っています。ここでは RSSM と同じ $q(s_t \mid h_t, x_t)$ にしました。
- 論文では制約で境界を強制した時刻の扱い（KL を計算するか）などに細かい工夫がありますが、ここでは強制後の logit で素直に KL を計算しています（結果として事前 $p(m_t\mid s_t)$ も $L_{\max}$ の強制を覚えようとします）。
- 温度のアニーリング、学習率スケジュールなどはしていません。
- 論文の実験は 3D 迷路（行動あり）やバウンドボールです。ここでは行動なし、2D の 1 ボールにしています。行動を入れる場合は、RSSM と同様に $\mathrm{GRU}_s$ の入力に $a_{t-1}$ を加えます。

---

## 11. 写経の順番のおすすめ

1. `sample_batch`：データを作って、`bounce` と色の変化の関係を確認
2. `Encoder` / `Decoder` / `gaussian` / `kl_bernoulli`：RSSM と同じ部品
3. `sample_boundary` / `constrain` / `infer_boundaries`：**境界の推論**（VTA の新しい部分 その 1）
4. `observe`：(2) の $\psi^{\text{bwd}}$ のリセットと、(3) の COPY / UPDATE / INIT（その 2）
5. `loss`：ELBO の 4 項
6. `imagine` / `imagine_jumpy`：事前分布だけでの生成
