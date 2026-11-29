# 最小 VQ-VAE で MNIST を離散コードに圧縮・再構築する

`vq-vae.py` は **VQ-VAE（Vector Quantised-Variational AutoEncoder）** の最小実装です（van den Oord et al., 2017 "Neural Discrete Representation Learning"）。
MNIST の 28×28 画像を、**7×7 = 49 個の整数**（各整数は 0〜63 のどれか）に圧縮し、その整数列から画像を再構築します。
VAE（`vae.py`, `README.md`）では潜在変数 $z$ が **連続** のガウス分布でしたが、VQ-VAE では $z$ が **離散**（カテゴリ変数）になります。

```bash
python vq-vae.py
```

小さな CNN なので CPU でも 1 エポック 30 秒程度で学習できます。学習が終わると、結果の図を `vqvae_result.png` に保存して表示します。

```
epoch  1 | train  489.31 | test  156.60 (recon  75.24 + (1+0.25)*||z_e-z_q||^2 65.08) | perplexity  10.7/64
epoch  2 | train  100.96 | test   82.41 (recon  62.54 + (1+0.25)*||z_e-z_q||^2 15.89) | perplexity  22.7/64
...
```

---

## 0. 全体像

```
エンコーダ（決定的）
  x (1, 28, 28) ─Conv 4×4 s2─ReLU─► (64, 14, 14) ─Conv 4×4 s2─ReLU─► (64, 7, 7) ─Conv 1×1─► z_e (16, 7, 7)

ベクトル量子化（7×7 の各位置で独立に）
  z_e[:, i, j] (16 次元)  ─最も近いコードを探す─►  k_ij = argmin_k ||z_e[:, i, j] − e_k||   ∈ {0, …, 63}
                          ─コードブックを引く──►  z_q[:, i, j] = e_{k_ij}

  コードブック  e_0, e_1, …, e_63  (各 16 次元、学習するパラメータ)

デコーダ
  z_q (16, 7, 7) ─Conv 3×3─ReLU─► (64, 7, 7) ─ConvT s2─ReLU─► (64, 14, 14) ─ConvT s2─sigmoid─► x̂ (1, 28, 28)
```

画像は最終的に **7×7 個の整数 $k_{ij}$** だけで表されます（「この 4×4 画素あたりの見た目は、64 種類あるパターンのうち 23 番」）。
連続ベクトル $z_e$ や $z_q$ は途中の計算に出てくるだけで、圧縮結果として保存すべきものは整数の格子だけです。

| | VAE | VQ-VAE |
|---|---|---|
| 潜在変数 | 連続 $z\in\mathbb R^d$ | 離散 $k\in\{1,\dots,K\}^{7\times 7}$ |
| エンコーダの出力 | 分布 $\mathcal N(\mu, \sigma^2)$ | 1 点 $z_e$ → 最近傍コードを **決定的に** 選ぶ |
| 事前分布 $p(z)$ | $\mathcal N(0, I)$ | 一様なカテゴリ分布（学習中）→ 学習後に PixelCNN などで学習し直す |
| KL 項 | 閉じた形で計算して最小化する | **定数** になるので消える |
| 勾配の通し方 | 再パラメータ化トリック | **straight-through 推定** |
| 追加の損失 | なし | コードブック損失 + コミットメント損失 |
| 再構築の質 | ぼやけやすい | シャープ（KL で $z$ が押しつぶされない） |

---

## 1. 生成モデルとしての設定

VQ-VAE の生成モデルは VAE と同じ形をしていますが、潜在変数が離散です。

1. 7×7 の各位置について、コード番号をサンプルする：$k_{ij} \sim p(k)$（**事前分布**）
2. コード番号をベクトルに置き換える：$z_q[:, i, j] = e_{k_{ij}}$
3. 画像をサンプルする：$x \sim p_\theta(x\mid z_q)$（**デコーダ**）

エンコーダ（近似事後分布）は確率的ではなく、**最も近いコードに確率 1 を置く one-hot 分布** です。

$$
q(k_{ij} = k\mid x) =
\begin{cases}
1 & k = \operatorname*{argmin}_j \big\| z_e(x)_{ij} - e_j \big\|_2 \\
0 & \text{それ以外}
\end{cases}
$$

```python
dist = torch.cdist(flat, self.codebook.weight)    # (B*H*W, K) 各位置と各コードのユークリッド距離
idx = dist.argmin(dim=1)                          # 最も近いコードの番号
z_q = self.codebook(idx)                          # 番号 -> ベクトル e_k
```

`nn.Embedding(K, D)` は「$K\times D$ の行列を持ち、番号 $k$ を渡すと $k$ 行目を返す」だけの層なので、コードブック $\{e_k\}$ をそのまま表せます。

---

## 2. ELBO を書くと KL 項が定数になる

VAE と同じく ELBO から出発します（導出は `README.md` の 2 節）。

$$
\log p(x) \ \ge\ \mathbb E_{q(k\mid x)}\big[\log p_\theta(x\mid z_q)\big] - \mathrm{KL}\big(q(k\mid x)\,\|\,p(k)\big)
$$

学習中の事前分布を **一様分布** $p(k) = 1/K$ にとると、$q$ が one-hot なので KL は 1 位置あたり

$$
\mathrm{KL}\big(q\,\|\,p\big) = \sum_{k} q(k)\log\frac{q(k)}{p(k)} = 1\cdot\log\frac{1}{1/K} = \log K
$$

となり、7×7 位置で合計 $49\log K$。**パラメータに依存しない定数** なので、学習では無視できます。

> この $49\log K$ は「画像 1 枚を表すのに必要な情報量（nats）」そのものです。
> $\log_2 K = \log_2 64 = 6$ bit が 49 個で 294 bit。元画像は 784 画素 × 8 bit = 6272 bit なので、約 21 分の 1 に圧縮しています。

$q$ が決定的なので、期待値 $\mathbb E_q[\cdot]$ も 1 点で正確に評価できます。結局、ELBO の最大化は **再構築誤差の最小化** だけになります。

$$
\mathcal L_{\text{recon}} = -\log p_\theta(x\mid z_q(x))
$$

デコーダは VAE と同じく各画素のベルヌーイ分布を出力するので、これは BCE です（`README.md` の 3 節）。

```python
recon = F.binary_cross_entropy(x_hat, x, reduction="sum") / n
```

ただしこのままでは 2 つの問題があります。

1. `argmin` は微分できないので、**エンコーダに勾配が届かない**（→ 3 節）
2. 再構築誤差は **コードブック $e_k$ に勾配を与えない**（→ 4 節）

---

## 3. straight-through 推定：argmin を飛び越えて勾配を流す

$z_q = e_{k(z_e)}$ は $z_e$ の関数として **区分的に定数** です（$z_e$ を少し動かしても、最も近いコードが変わらない限り $z_q$ は変わらない）。
したがって $\partial z_q/\partial z_e = 0$（ほとんど至るところ）で、再構築誤差の勾配はエンコーダに一切届きません。

そこで、**逆伝播のときだけ量子化を恒等写像とみなす** という近似をします。

$$
\frac{\partial \mathcal L}{\partial z_e} \ :=\ \frac{\partial \mathcal L}{\partial z_q}
$$

デコーダが「$z_q$ をこっちに動かせば再構築が良くなる」と言っている方向に、そのまま $z_e$ を動かすわけです。
$z_e$ と $z_q$ が十分近ければ（4 節のコミットメント損失がそれを保証します）、これは良い近似になります。

PyTorch では `detach()`（勾配を止める）を使って 1 行で書けます。

```python
z_st = z_e + (z_q - z_e).detach()
```

- **順伝播**：$z_e + (z_q - z_e) = z_q$。デコーダには量子化後の値が入る。
- **逆伝播**：`detach()` された部分は定数扱いなので $\partial z_{st}/\partial z_e = I$。勾配がそのまま $z_e$ にコピーされる。

> VAE の再パラメータ化トリックは「正確な勾配を得るための書き換え」でしたが、straight-through は **バイアスのある近似** です。
> それでも実用上うまく動くので、離散潜在変数の学習で広く使われています（DreamerV2 のカテゴリ潜在変数も同じ手法です）。

---

## 4. コードブック損失とコミットメント損失

straight-through のおかげでエンコーダとデコーダは学習できますが、コードブック $e_k$ には再構築誤差から勾配が来ません（順伝播で $z_q$ を使っていても、逆伝播では $z_e$ にすり替わっているため）。
そこで、$z_e$ と $e_k$ を近づける損失を **2 つに分けて** 加えます。$\mathrm{sg}[\cdot]$ は stop-gradient（`detach()`）です。

$$
\mathcal L = \underbrace{-\log p_\theta(x\mid z_q)}_{\text{再構築}}
+ \underbrace{\big\|\mathrm{sg}[z_e] - e\big\|_2^2}_{\text{コードブック損失}}
+ \beta\,\underbrace{\big\|z_e - \mathrm{sg}[e]\big\|_2^2}_{\text{コミットメント損失}}
$$

（$\|\cdot\|^2$ は 7×7 位置と 16 次元すべての和。$e$ は各位置で選ばれたコード $e_{k_{ij}}$。）

```python
codebook = F.mse_loss(z_q, z_e.detach(), reduction="sum") / n   # ||sg[z_e] - e||^2
commit   = F.mse_loss(z_e, z_q.detach(), reduction="sum") / n   # ||z_e - sg[e]||^2
loss = recon + codebook + BETA * commit
```

2 つの項は **値は全く同じ** $\|z_e - z_q\|^2$ ですが、勾配が流れる先が違います。

| 損失 | エンコーダ | コードブック | デコーダ |
|---|:---:|:---:|:---:|
| 再構築 $-\log p(x\mid z_q)$ | ✓（straight-through 経由） | ✗ | ✓ |
| コードブック $\|\mathrm{sg}[z_e] - e\|^2$ | ✗ | ✓ | ✗ |
| コミットメント $\beta\|z_e - \mathrm{sg}[e]\|^2$ | ✓ | ✗ | ✗ |

- **コードブック損失**：選ばれたコード $e_k$ を、それに割り当てられた $z_e$ たちの方へ引き寄せる。
  これを最小化する $e_k$ は「$e_k$ に割り当てられた $z_e$ の平均」なので、**k-means のセントロイド更新** と同じことを勾配法でやっています。
- **コミットメント損失**：逆に $z_e$ を選ばれたコードの方へ引き寄せ、エンコーダに「出力をコードの近くに留める（コードに commit する）」よう促す。
  これがないと、$z_e$ のスケールがどんどん大きくなってコードブックが追いつけなくなったり、$z_e$ がコード間をふらふら移動して割り当てが安定しなくなったりします。
  また 3 節の straight-through 近似の精度も、$z_e \approx z_q$ であることに依存しています。

$\beta$ は論文の推奨値 0.25 を使っています（0.1〜2.0 程度で結果はあまり変わらないと報告されています）。
コードブックを動かすほうを強く、エンコーダを縛るほうを弱くするイメージです。

学習ログで `(1+0.25)*||z_e-z_q||^2` と表示しているのは、2 項の値が同じなので $1\cdot\|\cdot\|^2 + \beta\|\cdot\|^2$ をまとめて書いたものです。
1 エポック目の損失が大きい（train 489）のは、コードブックを $[-1/K, 1/K]$ という小さな範囲で初期化しているのに対して $z_e$ はもっと大きな値から始まるため、最初は量子化誤差が大きいからです。

---

## 5. コードブックの使われ方と perplexity

VQ-VAE でよく起きる問題が **コードブック崩壊（dead codes）** です。
最初にたまたま $z_e$ から遠い位置にあったコードは一度も選ばれず、コードブック損失の勾配も来ないので（選ばれたコードにしか勾配は流れない）、永遠に使われないままになります。

どれだけのコードが実際に使われているかを測るのが **perplexity** です。テストデータでのコードの使用頻度を $p_k$ として、

$$
\mathrm{perplexity} = \exp\Big(-\sum_{k=1}^{K} p_k\log p_k\Big)
$$

全コードが均等に使われれば $K$、1 種類しか使われなければ 1 です。「実質的に何種類のコードを使っているか」と読めます。

```python
p = torch.bincount(idx.flatten(), minlength=NUM_CODES).float()
p = p / p.sum()
return torch.exp(-(p * torch.log(p + 1e-10)).sum()).item()
```

MNIST は背景（黒）が大半なので、背景用のいくつかのコードが極端に多く使われ、perplexity は $K$ よりかなり小さくなります（2 エポックで 22.7/64 程度）。
dead codes を減らす工夫としては次のものがよく使われます（このコードでは最小化のため入れていません）。

- **EMA 更新**：コードブック損失の代わりに、各コードを割り当てられた $z_e$ の指数移動平均で更新する（論文の付録、VQ-VAE-2 で採用）
- **dead code の再初期化**：しばらく使われていないコードを、ランダムに選んだ $z_e$ の位置に置き直す
- **k-means 初期化**：最初のバッチの $z_e$ に k-means をかけてコードブックを初期化する
- **低次元・正規化したコード**：$z_e$ と $e_k$ を L2 正規化してから比較する（ViT-VQGAN など）

---

## 6. 学習ループ

```python
for x, _ in train_loader:                 # ラベルは使わない（教師なし学習）
    x = x.to(device)                      # (B, 1, 28, 28) のまま畳み込みに入れる
    x_hat, z_e, z_q, _ = model(x)         # エンコード → 量子化 → (straight-through) → デコード
    loss, _, _, _ = loss_fn(x_hat, x, z_e, z_q)
    opt.zero_grad()
    loss.backward()                       # エンコーダ・コードブック・デコーダに 4 節の表のとおり勾配が流れる
    opt.step()
```

VAE と同じく、1 つの損失・1 つの optimizer で全パラメータを同時に学習します。

なお VAE と違って **畳み込み** を使っているのは、VQ-VAE の要点が「画像を **空間的な格子** の離散コードで表す」ことにあるからです。
全結合で画像全体を 1 個のコードにすると、64 種類の画像しか表せなくなります。7×7 の格子にすると表せるパターンは $64^{49}$ 通りになります。

---

## 7. 生成には別途「事前分布」の学習が必要

VAE では $z\sim\mathcal N(0,I)$ をデコードすれば新しい画像を生成できました。
VQ-VAE で同じように一様分布からコードをサンプルしても、数字にはなりません（可視化の右下）。
学習中に仮定した「各位置のコードが独立に一様分布に従う」という事前分布は、実際のコードの分布とは全く違うからです（例えば「上の位置が縦線のコードなら、下の位置も縦線のコードが来やすい」という依存関係がある）。

そこで論文では、学習済みの VQ-VAE でデータをコード列 $k$ に変換し、その上で **自己回帰モデル** を事前分布として学習します。

$$
p(k) = \prod_{i,j} p\big(k_{ij}\mid k_{<ij}\big)
$$

論文では PixelCNN を使っています。$k$ をサンプルしたら `decode_indices` で画像に戻すだけです。

```python
def decode_indices(self, idx):            # idx: (B, 7, 7) のコード番号
    z_q = self.vq.codebook(idx).permute(0, 3, 1, 2)
    return self.decoder(z_q)
```

この「画像を離散トークン列に変換し、その上で自己回帰モデル（Transformer など）を学習する」という 2 段構成は、VQGAN + Transformer、DALL·E（初代）、そして **IRIS**（Micheli et al., 2023, 離散オートエンコーダ + Transformer の世界モデル）などに受け継がれています。

---

## 8. コードと数式の対応

| 数式 | コード |
|---|---|
| コードブック $\{e_k\}_{k=1}^K$ | `VectorQuantizer.codebook`（`nn.Embedding(NUM_CODES, CODE_DIM)`） |
| $z_e(x)$ | `VQVAE.encoder(x)` |
| $k = \operatorname{argmin}_j \|z_e - e_j\|$ | `torch.cdist(...).argmin(dim=1)` |
| $z_q = e_k$ | `self.codebook(idx)` |
| straight-through $\partial\mathcal L/\partial z_e := \partial\mathcal L/\partial z_q$ | `z_e + (z_q - z_e).detach()` |
| $p_\theta(x\mid z_q)$ のパラメータ $\hat x$ | `VQVAE.decoder`（sigmoid の出力） |
| $-\log p_\theta(x\mid z_q)$ | `F.binary_cross_entropy(..., reduction="sum")` |
| $\|\mathrm{sg}[z_e] - e\|^2$ | `F.mse_loss(z_q, z_e.detach(), reduction="sum")` |
| $\beta\|z_e - \mathrm{sg}[e]\|^2$ | `BETA * F.mse_loss(z_e, z_q.detach(), reduction="sum")` |
| $\exp(-\sum_k p_k\log p_k)$ | `perplexity` |

---

## 9. 可視化の読み方（`vqvae_result.png`）

| 位置 | 内容 | 見どころ |
|---|---|---|
| 左上 | 損失の合計（train / test） | 1 エポック目の train が大きいのは、初期の量子化誤差が大きいから（4 節の最後） |
| 中上 | テストでの再構築誤差と量子化誤差 $\|z_e - z_q\|^2$ | 量子化誤差が下がる＝$z_e$ とコードブックが互いに寄っていく |
| 右上 | 上段が入力、下段が再構築 | 294 bit しかないのに VAE（LATENT_DIM=2）よりはるかにシャープ |
| 左下 | 1 枚の画像と、その 7×7 個のコード番号 | 画像が整数の格子になっている。背景（黒）でも位置によって番号が違うことがある：エンコーダの受容野は 4×4 画素より広く、周囲の筆跡や画像の端（padding）も見ているため |
| 中下 | テストでの各コードの使用頻度 | 背景用のコードに偏る。一度も使われないコード（dead codes）があることも確認できる |
| 右下 | 各位置のコードを使用頻度から **独立に** サンプルして復号 | 筆跡の断片がばらばらに散らばるだけで数字にならない → 位置間の依存関係を表す事前分布（PixelCNN など）が必要（7 節） |

---

## 10. 試してみるとよいこと

- **`NUM_CODES` を 8 や 512 にする**：小さいと再構築が粗くなり、大きいと dead codes が増えて perplexity が $K$ よりずっと小さくなります。
- **`BETA = 0` にする**（コミットメント損失なし）：量子化誤差がなかなか下がらなかったり、$z_e$ のスケールが大きくなったりするかを見てみましょう。
- **コードブック損失を外す**：コードブックが初期値から動かなくなり、ほとんどのコードが使われなくなるはずです。
- **straight-through をやめる**（`z_st = z_q` にする）：エンコーダに勾配が届かなくなり、エンコーダは初期値のまま固まります（コミットメント損失からの勾配だけになる）。
- **7×7 のコード列に小さな自己回帰モデルを学習する**：例えば各位置の番号をラスタ順に並べた 49 トークンの列として、小さな Transformer や LSTM で $p(k_{ij}\mid k_{<ij})$ を学習し、サンプルして `decode_indices` に渡すと、新しい数字を生成できます。
