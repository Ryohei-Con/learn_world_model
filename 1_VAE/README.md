# 最小 VAE で MNIST を圧縮・再構築する

`vae.py` は **VAE（Variational Autoencoder, 変分オートエンコーダ）** の最小実装です（Kingma & Welling, 2013 "Auto-Encoding Variational Bayes"）。
MNIST の 28×28 = 784 次元の画像を、たった **2 次元** の潜在変数 $z$ に圧縮し、$z$ から画像を再構築します。
依存するのは PyTorch（+ データ読み込み用の torchvision）と matplotlib だけです。

```bash
python vae.py
```

初回は MNIST を `data/` にダウンロードします。小さな MLP なので CPU だけで学習できます。
学習が終わると、結果の図を `vae_result.png` に保存して表示します。

```
epoch  1 | train  187.33 | test  168.95 (recon  163.83 + KL  5.12)
epoch  2 | train  165.81 | test  163.48 (recon  158.31 + KL  5.17)
...
```

---

## 0. 全体像

```
エンコーダ q_φ(z|x)
  x (784) ─► Linear(784→400) ─ReLU─┬─► Linear(400→2) ─► μ       (2)
                                   └─► Linear(400→2) ─► log σ²  (2)

再パラメータ化
  z = μ + σ ⊙ ε,   ε ~ N(0, I)                                   (2)

デコーダ p_θ(x|z)
  z (2) ─► Linear(2→400) ─ReLU─► Linear(400→784) ─sigmoid─► x̂ (784, 各画素が 1 になる確率)
```

普通のオートエンコーダ（AE）は「$x \to z \to \hat x$」と **決定的に** 圧縮・復元するだけです。
VAE はこれを **確率モデル** として捉え直します。違いは 2 つです。

| | オートエンコーダ | VAE |
|---|---|---|
| エンコーダの出力 | 1 点 $z$ | 分布 $q_\phi(z\mid x) = \mathcal N(\mu, \sigma^2)$ |
| 損失 | 再構築誤差だけ | 再構築誤差 **+ KL 正則化** |
| 新しい画像の生成 | できない（$z$ の空間がスカスカ） | $z\sim\mathcal N(0,I)$ をデコードすればできる |

---

## 1. 生成モデルとしての設定

VAE は、画像 $x$ が次の手順で生成されたと仮定します。

1. 潜在変数をサンプルする：$z \sim p(z) = \mathcal N(0, I)$（**事前分布**）
2. $z$ から画像をサンプルする：$x \sim p_\theta(x\mid z)$（**デコーダ**。ニューラルネットでパラメータ $\theta$）

学習の目標は、データの **対数尤度（周辺尤度）** を最大化することです。

$$
\log p_\theta(x) = \log \int p_\theta(x\mid z)\,p(z)\,dz
$$

しかしこの積分は、$z$ のあらゆる値についてデコーダを評価しないと計算できないので、扱えません。
同じ理由で、**事後分布** $p_\theta(z\mid x) = p_\theta(x\mid z)p(z)/p_\theta(x)$（「この画像 $x$ はどんな $z$ から生まれたか」）も計算できません。

そこで、事後分布を近似する別のネットワーク **エンコーダ** $q_\phi(z\mid x)$ を導入します。これが「変分（variational）」の意味です。

$$
q_\phi(z\mid x) = \mathcal N\big(z;\ \mu_\phi(x),\ \mathrm{diag}(\sigma_\phi^2(x))\big)
$$

```python
self.enc = nn.Linear(x_dim, h_dim)
self.enc_mu = nn.Linear(h_dim, z_dim)
self.enc_logvar = nn.Linear(h_dim, z_dim)   # log σ² を出力
```

エンコーダが $\sigma$ ではなく $\log\sigma^2$ を出力するのは、$\sigma > 0$ の制約を気にせず、ネットワークの出力を実数全体で自由に動かせるからです。$\sigma = \exp(\tfrac12\log\sigma^2)$ で戻します。

---

## 2. ELBO（証拠下界）の導出

$\log p_\theta(x)$ は $z$ に依存しないので、任意の分布 $q_\phi(z\mid x)$ で期待値を取っても値は変わりません。これを変形します。

$$
\begin{aligned}
\log p_\theta(x)
&= \mathbb E_{q_\phi(z\mid x)}\big[\log p_\theta(x)\big]
 = \mathbb E_{q_\phi}\left[\log \frac{p_\theta(x, z)}{p_\theta(z\mid x)}\right] \\
&= \mathbb E_{q_\phi}\left[\log \frac{p_\theta(x, z)}{q_\phi(z\mid x)}\right]
 + \mathbb E_{q_\phi}\left[\log \frac{q_\phi(z\mid x)}{p_\theta(z\mid x)}\right] \\
&= \underbrace{\mathcal L(\theta, \phi; x)}_{\text{ELBO}}
 + \underbrace{\mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\big)}_{\ge 0}
\end{aligned}
$$

KL ダイバージェンスは常に 0 以上なので、$\mathcal L \le \log p_\theta(x)$ です。$\mathcal L$ を **ELBO（Evidence Lower BOund）** と呼びます。

- $\mathcal L$ を $\theta$ について最大化すると、対数尤度（の下界）が上がる → 良い生成モデルになる
- $\mathcal L$ を $\phi$ について最大化すると、$\log p_\theta(x)$ は $\phi$ に依存しないので、第 2 項の KL が小さくなる → $q_\phi$ が真の事後分布に近づく

つまり **ELBO を最大化するだけで、デコーダとエンコーダを同時に学習できます**。

ELBO は $p_\theta(x,z) = p_\theta(x\mid z)\,p(z)$ を使うと、計算しやすい 2 項に分かれます。

$$
\mathcal L(\theta, \phi; x)
= \underbrace{\mathbb E_{q_\phi(z\mid x)}\big[\log p_\theta(x\mid z)\big]}_{\text{再構築項}}
- \underbrace{\mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p(z)\big)}_{\text{正則化項}}
$$

- **再構築項**：$x$ をエンコードして得た $z$ から、元の $x$ をどれだけうまく復元できるか。
- **正則化項**：各 $x$ の $q_\phi(z\mid x)$ を事前分布 $\mathcal N(0, I)$ に近づける。これにより潜在空間が原点まわりに **隙間なく詰まり**、$z\sim\mathcal N(0,I)$ をデコードしても意味のある画像が出るようになります。

損失はこれを符号反転した **負の ELBO** で、バッチ平均を取ります。

$$
\text{loss} = \frac{1}{B}\sum_{n=1}^{B}\Big( -\mathbb E_{q_\phi(z\mid x_n)}\big[\log p_\theta(x_n\mid z)\big] + \mathrm{KL}\big(q_\phi(z\mid x_n)\,\|\,p(z)\big) \Big)
$$

```python
def loss_fn(x_hat, x, mu, logvar):
    recon = F.binary_cross_entropy(x_hat, x, reduction="sum")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    n = x.size(0)
    return (recon + kl) / n, recon / n, kl / n
```

以下、2 つの項を順に見ます。

---

## 3. 再構築項：ベルヌーイ分布と BCE

デコーダは、784 個の画素それぞれが独立な **ベルヌーイ分布** に従うとモデル化します。
デコーダの出力 $\hat x = p_\theta(z) \in (0,1)^{784}$ は「各画素が 1（白）になる確率」です（最後の `sigmoid` で $(0,1)$ に収めています）。

$$
p_\theta(x\mid z) = \prod_{i=1}^{784} \hat x_i^{\,x_i}\,(1 - \hat x_i)^{1 - x_i}
$$

対数を取って符号を反転すると、ちょうど **バイナリ交差エントロピー（BCE）** になります。

$$
-\log p_\theta(x\mid z) = -\sum_{i=1}^{784}\Big( x_i\log\hat x_i + (1 - x_i)\log(1 - \hat x_i) \Big) = \mathrm{BCE}(\hat x, x)
$$

期待値 $\mathbb E_{q_\phi(z\mid x)}[\cdot]$ は、$z$ を **1 個だけ** サンプルして近似します（モンテカルロ近似）。1 個でも、ミニバッチで多数の $x$ について平均するので十分に学習できます。

```python
def decode(self, z):
    h = F.relu(self.dec(z))
    return torch.sigmoid(self.dec_out(h))       # x̂ = 各画素が 1 である確率

recon = F.binary_cross_entropy(x_hat, x, reduction="sum")
```

補足：`transforms.ToTensor()` で読み込んだ MNIST の画素は 0/1 ではなく $[0,1]$ の連続値です。厳密にはベルヌーイ分布の仮定と合いませんが、BCE は $x_i\in[0,1]$ でもそのまま計算でき、実用上よく使われる簡略化です。
画素値を実数として扱いたいなら、$p_\theta(x\mid z)$ をガウス分布にすると再構築項は二乗誤差 $\tfrac{1}{2s^2}\|x-\hat x\|^2$（$s$ は固定の分散）になります。

### `reduction="sum"` が大事な理由

BCE は **画素について和** を取ります（`reduction="mean"` で画素平均にしてはいけません）。
ELBO の再構築項は 784 画素の対数尤度の和なので、平均にすると再構築項が 1/784 に縮み、相対的に KL 項が 784 倍強くなります。
すると「$q_\phi(z\mid x)$ を全部 $\mathcal N(0,I)$ にしてしまう（$z$ に情報を載せない）」ほうが得になりやすく、そうなるとどの入力にも同じぼやけた平均画像を出力してしまいます（**posterior collapse**）。
バッチ方向だけ平均を取るのは、学習率がバッチサイズに依存しないようにするためで、ELBO の意味は変わりません。

---

## 4. 正則化項：ガウス分布同士の KL は閉じた形で書ける

$q_\phi(z\mid x) = \mathcal N(\mu, \mathrm{diag}(\sigma^2))$ と $p(z) = \mathcal N(0, I)$ はどちらも対角ガウスなので、KL は次元ごとの和になり、サンプリングなしで正確に計算できます。
1 次元分を計算します（$z\sim\mathcal N(\mu,\sigma^2)$ について $\mathbb E[(z-\mu)^2] = \sigma^2$、$\mathbb E[z^2] = \mu^2 + \sigma^2$ を使う）。

$$
\begin{aligned}
\mathrm{KL}\big(\mathcal N(\mu,\sigma^2)\,\|\,\mathcal N(0,1)\big)
&= \mathbb E_q\big[\log q(z) - \log p(z)\big] \\
&= \mathbb E_q\left[ -\tfrac12\log(2\pi\sigma^2) - \frac{(z-\mu)^2}{2\sigma^2} + \tfrac12\log(2\pi) + \frac{z^2}{2} \right] \\
&= -\tfrac12\log\sigma^2 - \tfrac12 + \tfrac12(\mu^2 + \sigma^2) \\
&= -\tfrac12\big(1 + \log\sigma^2 - \mu^2 - \sigma^2\big)
\end{aligned}
$$

潜在変数の全次元 $j = 1,\dots,d$ について足すと、

$$
\mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p(z)\big) = -\frac12\sum_{j=1}^{d}\big(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\big)
$$

```python
kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
```

この項は $\mu_j = 0,\ \sigma_j = 1$ のとき最小値 0 を取ります。
$\mu^2$ の項は「潜在表現を原点から遠ざけすぎるな」、$\sigma^2 - \log\sigma^2$ の項は「分散を 0 に潰すな（点にするな）」と働きます。
後者のおかげで、各 $x$ は潜在空間で **ある程度の広がりを持った領域** を占め、近くの $z$ をデコードしても似た画像になります（滑らかな潜在空間）。

---

## 5. 再パラメータ化トリック

再構築項 $\mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]$ を **$\phi$（エンコーダ）で微分** したいのですが、$z$ を $q_\phi$ から直接サンプルすると、「サンプリング」という操作を勾配が通り抜けられません。

そこで、乱数を $\phi$ に依存しない部分に追い出します。

$$
z = \mu_\phi(x) + \sigma_\phi(x)\odot\varepsilon, \qquad \varepsilon\sim\mathcal N(0, I)
$$

こう書いても $z \sim \mathcal N(\mu, \sigma^2)$ であることは変わりませんが、期待値が $\phi$ に依存しない分布 $\mathcal N(0,I)$ についての期待値になるので、微分と期待値を入れ替えられます。

$$
\nabla_\phi\,\mathbb E_{q_\phi(z\mid x)}\big[f(z)\big]
= \nabla_\phi\,\mathbb E_{\varepsilon\sim\mathcal N(0,I)}\big[f(\mu_\phi + \sigma_\phi\odot\varepsilon)\big]
= \mathbb E_{\varepsilon}\big[\nabla_\phi f(\mu_\phi + \sigma_\phi\odot\varepsilon)\big]
$$

$z$ は $\mu, \sigma$ の単なる足し算・掛け算なので、誤差逆伝播で勾配がデコーダ → $z$ → $\mu, \sigma$ → エンコーダと流れます。

```python
def reparameterize(self, mu, logvar):
    std = torch.exp(0.5 * logvar)     # σ = exp(½ log σ²)
    eps = torch.randn_like(std)       # ε ~ N(0, I)：ここだけが乱数で、勾配は不要
    return mu + std * eps
```

（SAC の Actor 更新で使った「再パラメータ化」と同じアイデアです。）

---

## 6. 学習ループ

```python
for x, _ in train_loader:                 # ラベルは使わない（教師なし学習）
    x = x.view(-1, 784).to(device)        # (B, 1, 28, 28) -> (B, 784)
    x_hat, mu, logvar = model(x)          # エンコード → サンプル → デコード
    loss, _, _ = loss_fn(x_hat, x, mu, logvar)
    opt.zero_grad()
    loss.backward()                       # θ と φ の両方に勾配が流れる
    opt.step()
```

1 つの損失（負の ELBO）を 1 つの optimizer で最小化するだけで、エンコーダ $\phi$ とデコーダ $\theta$ が同時に学習されます。

---

## 7. コードと数式の対応

| 数式 | コード |
|---|---|
| $p(z) = \mathcal N(0, I)$ | `torch.randn(100, LATENT_DIM)`（生成時） |
| $q_\phi(z\mid x)$ の平均 $\mu_\phi(x)$、$\log\sigma_\phi^2(x)$ | `VAE.encode` → `mu, logvar` |
| $z = \mu + \sigma\odot\varepsilon$ | `VAE.reparameterize` |
| $p_\theta(x\mid z)$ のパラメータ $\hat x$ | `VAE.decode`（sigmoid の出力） |
| $-\log p_\theta(x\mid z)$ | `F.binary_cross_entropy(..., reduction="sum")` |
| $\mathrm{KL}(q_\phi(z\mid x)\ \Vert\ p(z))$ | `-0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())` |
| $-\mathcal L$（バッチ平均） | `loss_fn` の戻り値 1 つ目 |

---

## 8. 可視化の読み方（`vae_result.png`）

| 位置 | 内容 | 見どころ |
|---|---|---|
| 左上 | 負の ELBO（train / test） | 下がっていれば学習できている。$-\mathcal L \ge -\log p(x)$ なので、これは負の対数尤度の **上界** |
| 中上 | テストでの再構築誤差と KL | KL は数 nats 程度。KL が 0 に張り付いたら posterior collapse |
| 右上 | 上段が入力、下段が再構築 | 784 次元 → 2 次元 → 784 次元。ぼやけるのは 2 次元に情報を詰め込んでいるから |
| 左下 | テスト画像の $\mu_\phi(x)$ を数字ラベルで色分け | **ラベルを一切使っていないのに** 数字ごとにまとまる。KL 項のせいで原点まわり（ほぼ $[-3,3]^2$）に集まる |
| 中下 | $z\sim\mathcal N(0,I)$ をデコードした画像 | 学習データにない新しい画像を **生成** できる（AE にはできない） |
| 右下 | 潜在空間の格子点 $z\in[-3,3]^2$ をデコード | 隣り合う $z$ が似た画像になり、数字が連続的に変形していく（滑らかな潜在空間） |

再構築・生成・格子のどれも、画像として描くときは $\hat x$（確率）をそのまま濃淡として表示しています。また再構築には、サンプルした $z$ ではなく平均 $\mu_\phi(x)$ を使っています。

---

## 9. 試してみるとよいこと

- **`LATENT_DIM` を 16 などに増やす**：再構築はかなりシャープになります（左下と右下の図は 2 次元専用なので、左下は最初の 2 次元だけを描き、右下は空白になります）。
- **KL 項に重み $\beta$ を掛ける**（`recon + beta * kl`）：$\beta > 1$ にすると潜在空間がより $\mathcal N(0,I)$ に寄って整理されますが、再構築はぼやけます。これが **β-VAE**（Higgins et al., 2017）で、潜在変数の各次元が独立な意味を持つ（disentangle される）ことを狙ったものです。
- **`reduction="mean"` に変えてみる**：KL 項が相対的に 784 倍強くなるので、3 節で説明した posterior collapse が起きるか（KL が 0 近くに落ち、再構築がどれも同じような画像になるか）を確かめられます。

## 10. この先の派生

| 手法 | VAE からの変更点 |
|---|---|
| β-VAE | 損失を $-\mathbb E_q[\log p(x\mid z)] + \beta\,\mathrm{KL}$ にする（上記） |
| Conditional VAE (CVAE) | エンコーダとデコーダの両方にラベル $y$ を入力し、$p_\theta(x\mid z, y)$ を学習する。「数字 3 を書け」のように条件付き生成ができる |
| VQ-VAE | 潜在変数を連続のガウス分布ではなく、**離散のコードブック**（$K$ 個のベクトル）から最も近いものを選ぶ形にする。KL 項は定数になって消え、代わりにコードブック損失とコミットメント損失が入る。サンプリングの代わりに straight-through 推定で勾配を流す |
| 畳み込み VAE | `nn.Linear` を `nn.Conv2d` / `nn.ConvTranspose2d` に置き換える。数式は全く同じ |

World Models（Ha & Schmidhuber, 2018）の "V" モデルは、まさにこの VAE（畳み込み版）で、ゲーム画面を低次元の $z$ に圧縮する役割を担っています。
