# 最小 Slot Attention で「画像を物体ごとに分解する」

`slot_attention.py` は **Slot Attention** の最小実装です（Locatello et al., 2020 "Object-Centric Learning with Slot Attention", NeurIPS）。

RSSM や VTA は、観測全体を **1 つのベクトル**（状態）にまとめていました。しかし世界は「物体の集まり」でできています。
Slot Attention は、画像を **K 個のベクトル（スロット）の集合** にまとめ、しかも各スロットが **1 つの物体** を担当するように、教師なしで学習します。
世界モデルでは、こうした「物体中心（object-centric）の状態表現」が、物体ごとのダイナミクスや組み合わせ的な汎化の土台になります。

```bash
python slot_attention.py          # 学習 → slot_attention.pt に保存 → 結果を可視化
python slot_attention.py --vis    # 保存済みの slot_attention.pt を読んで可視化だけ
```

依存するのは numpy, PyTorch, matplotlib だけです（データは numpy で毎回生成するのでダウンロード不要）。
**実際には学習を回していません**。うまく分解できなくても、アルゴリズムを読む目的には十分です。重ければ `TRAIN_STEPS` を減らしてください。

---

## 1. 題材：色付き図形

32×32 の黒いキャンバスに、色付きの **円 / 正方形** を 1〜4 個置きます（`sample_batch`）。後に置いた物体が前の物体を隠します。

モデルが受け取るのは画像だけで、「どの画素がどの物体か」というラベルは与えません。
それでも、理想的な学習結果では

- スロット 0 … 背景
- スロット 1 … 赤い円
- スロット 2 … 青い正方形
- ...

のように、**各スロットが 1 つの物体（または背景）を担当** します。スロット数は $K = \text{物体の最大数} + 1 = 5$ です。

---

## 2. 全体像

```
画像 x (3, 32, 32)
  │ CNN（解像度そのまま） + 位置埋め込み + LayerNorm + MLP
  ▼
入力トークン  inputs ∈ R^{N×D}     (N = 32·32 = 1024, D = 64)
  │ Slot Attention（T = 3 回反復）
  ▼
スロット      slots  ∈ R^{K×D}     (K = 5)
  │ 各スロットを独立にデコード（Spatial Broadcast Decoder）
  ▼
スロットごとの RGB  c_k ∈ R^{3×H×W}、マスク logit  α_k ∈ R^{H×W}
  │ マスクを K 方向に softmax して混ぜる
  ▼
再構成画像 x̂ = Σ_k m_k ⊙ c_k   →  損失 ‖x̂ − x‖²
```

学習信号は **再構成誤差だけ** です。それでも物体ごとに分かれるのは、

1. **Slot Attention の「スロット方向の softmax」** でスロットどうしが入力を奪い合う（§4）
2. **デコーダが各スロットを独立に、1 本のベクトルから画像にする** ので、1 つのスロットに複数物体を詰め込むより、1 物体ずつ担当するほうが楽

という 2 つの帰納バイアスのおかげです。

---

## 3. エンコーダと位置埋め込み

### 3.1 CNN

`SlotAutoEncoder.encoder` は 5×5 の畳み込みを 4 層（stride 1、64 チャネル）重ねたものです。解像度を落とさないので、出力は $(D, H, W) = (64, 32, 32)$ です。

### 3.2 Soft Position Embedding

CNN の出力を $N = HW$ 個のトークンに並べ替えると、「どこの画素だったか」が分からなくなります（Slot Attention は入力の **順序に依存しない** 演算なので）。
そこで各画素の座標を特徴に足します（`build_grid`, `SoftPositionEmbed`）。

$$
\mathbf{g}_{ij} = \left(x_j,\; y_i,\; 1-x_j,\; 1-y_i\right) \in [0,1]^4,
\qquad
\mathbf{f}_{ij} \leftarrow \mathbf{f}_{ij} + W_{\text{pos}}\,\mathbf{g}_{ij} + \mathbf{b}_{\text{pos}}
$$

$W_{\text{pos}} \in \mathbb{R}^{D \times 4}$ は学習パラメータです。4 方向（左・上・右・下の端からの距離）を入れるのは、線形写像だけで任意の向きの位置情報を作れるようにするためです。

### 3.3 トークン化

$$
\text{inputs} = \mathrm{MLP}\big(\mathrm{LayerNorm}(\mathbf{f})\big) \in \mathbb{R}^{N \times D}
$$

コードでは `x.flatten(1, 2)` で $(B, H, W, D) \to (B, N, D)$ にしています。

---

## 4. Slot Attention（本体）

`SlotAttention.forward` が論文の Algorithm 1 そのものです。

### 4.1 スロットの初期化

$$
\text{slots}^{(0)}_k \sim \mathcal{N}\!\left(\boldsymbol{\mu},\; \mathrm{diag}(\boldsymbol{\sigma}^2)\right), \qquad k = 1, \dots, K
$$

```python
slots = self.mu + self.log_sigma.exp() * torch.randn(B, self.K, D)
```

ポイントは、**$\boldsymbol\mu, \boldsymbol\sigma$ が全スロットで共通** だということです。

- どのスロットも最初は「同じ分布からのサンプル」なので、スロットに順番や役割の区別はない（**交換可能 / permutation symmetric**）。
- ノイズによって初期値がわずかに違うことが「対称性の破れ」になり、反復の中で各スロットが別々の物体に引き寄せられていく。
- そのため、テスト時に $K$ を学習時と変えることもできる。

### 4.2 キー・バリューとクエリ

入力は反復の外で 1 回だけ正規化・射影します。

$$
\tilde{\text{inputs}} = \mathrm{LayerNorm}(\text{inputs}),\qquad
\mathbf{k} = \tilde{\text{inputs}}\, W_k,\qquad
\mathbf{v} = \tilde{\text{inputs}}\, W_v \qquad (\in \mathbb{R}^{N \times D})
$$

反復 $t$ ではスロットからクエリを作ります。

$$
\mathbf{q} = \mathrm{LayerNorm}(\text{slots}^{(t)})\, W_q \in \mathbb{R}^{K \times D}
$$

### 4.3 注意：スロット方向の softmax（← ここが肝）

$$
A_{n,k} = \frac{\exp\!\big(M_{n,k}\big)}{\sum_{l=1}^{K} \exp\!\big(M_{n,l}\big)},
\qquad
M = \frac{1}{\sqrt{D}}\, \mathbf{k}\, \mathbf{q}^{\top} \in \mathbb{R}^{N \times K}
$$

```python
logits = torch.einsum("bnd,bkd->bnk", k, q) / D ** 0.5   # (B, N, K)
attn = logits.softmax(dim=-1) + EPS                      # dim=-1 は K（スロット）方向
```

普通の Transformer の注意は **入力方向**（$n$ 方向）に softmax します。つまり「各クエリが、どの入力を見るか」を決めます。
Slot Attention は逆に **スロット方向**（$k$ 方向）に softmax します。

$$
\sum_{k=1}^{K} A_{n,k} = 1 \quad (\text{各入力 } n \text{ について})
$$

これは「各画素（入力トークン）が、自分を **どのスロットに配分するか**」を決めていることになります。
ある画素をスロット 1 が強く取れば、他のスロットの取り分は減ります。この **競合（competition）** によって、スロットどうしが同じ物体を説明し合うことが抑えられ、画素が物体ごとに分割されていきます。

### 4.4 重み付き平均

$A$ を今度は **入力方向** に正規化し、バリューを集めます。

$$
W_{n,k} = \frac{A_{n,k}}{\sum_{m=1}^{N} A_{m,k}},
\qquad
\text{updates}_k = \sum_{n=1}^{N} W_{n,k}\, \mathbf{v}_n \in \mathbb{R}^{D}
$$

```python
w = attn / attn.sum(dim=1, keepdim=True)          # dim=1 は N（入力）方向
updates = torch.einsum("bnk,bnd->bkd", w, v)
```

重み付き「和」ではなく「平均」にするのは、物体の大きさ（担当する画素数）によって `updates` のスケールが変わらないようにするためです。
`EPS` を足しているのは、どの画素からも選ばれなかったスロットで 0 除算が起きないようにするためです。

### 4.5 スロットの更新

$$
\text{slots}^{(t+1)} = \mathrm{GRU}\!\left(\text{input} = \text{updates},\; \text{hidden} = \text{slots}^{(t)}\right)
$$
$$
\text{slots}^{(t+1)} \leftarrow \text{slots}^{(t+1)} + \mathrm{MLP}\!\left(\mathrm{LayerNorm}(\text{slots}^{(t+1)})\right)
$$

GRU は「前のスロット」と「今回集めた情報」をどれだけ混ぜるかをゲートで学習します。重み（$W_q, W_k, W_v$, GRU, MLP）は **全スロット・全反復で共有** です。

### 4.6 反復の意味：ソフトなクラスタリング

4.3〜4.5 を $T=3$ 回くり返します。これは **ソフト k-means** によく似ています。

| ソフト k-means | Slot Attention |
|---|---|
| クラスタ中心 $\boldsymbol\mu_k$ | スロット $\text{slots}_k$ |
| 各点の所属確率 $r_{n,k} = \mathrm{softmax}_k(-\lVert \mathbf{x}_n - \boldsymbol\mu_k \rVert^2)$ | $A_{n,k} = \mathrm{softmax}_k(\mathbf{k}_n \cdot \mathbf{q}_k / \sqrt{D})$ |
| 中心の更新 $\boldsymbol\mu_k = \sum_n r_{n,k}\mathbf{x}_n / \sum_n r_{n,k}$ | $\text{updates}_k = \sum_n W_{n,k}\mathbf{v}_n$ |
| 中心をそのまま置き換える | GRU + MLP で学習された更新 |

違いは、距離（内積）を測る空間 $W_k, W_q$、集める値 $W_v$、更新則（GRU）が **学習される** ことです。
`slot_attention_iters.png` では、反復ごとに注意マップ $A_{:,k}$ が物体にくっきり分かれていく様子を見られます（学習がうまくいっていれば）。

---

## 5. デコーダ：Spatial Broadcast Decoder

各スロット $\text{slots}_k \in \mathbb{R}^D$ を **独立に** 画像にします。

1. **Broadcast**：ベクトルを $8 \times 8$ の全位置にコピーする → $(D, 8, 8)$
2. **位置埋め込み**：§3.2 と同じく座標を足す（これがないと全位置が同じ値になり、形を描けない）
3. **転置畳み込み** で $8 \to 16 \to 32$ に拡大し、4 チャネル $(c_k^{R}, c_k^{G}, c_k^{B}, \alpha_k)$ を出す

```python
z = slots.reshape(B * K, 1, 1, -1).expand(-1, DEC_INIT, DEC_INIT, -1)
z = self.dec_pos(z).permute(0, 3, 1, 2)
out = self.decoder(z).reshape(B, K, 4, SIZE, SIZE)
```

### 5.1 マスクによる合成

$$
m_k(i,j) = \frac{\exp \alpha_k(i,j)}{\sum_{l=1}^{K} \exp \alpha_l(i,j)},
\qquad
\hat{x}(i,j) = \sum_{k=1}^{K} m_k(i,j)\, c_k(i,j)
$$

```python
masks = alpha.softmax(dim=1)        # dim=1 は K 方向：各画素で Σ_k m_k = 1
recon = (rgb * masks).sum(dim=1)
```

ここでも **スロット方向の softmax** で、各画素をどのスロットが描くかを競合させています。
$m_k$ は「スロット $k$ が担当する領域」、つまり教師なしで得られた **セグメンテーション** です。

---

## 6. 損失と学習

$$
\mathcal{L} = \frac{1}{3HW}\sum_{i,j,c} \big(\hat{x}_c(i,j) - x_c(i,j)\big)^2
$$

確率モデル（VAE）ではないので KL 項はなく、**ただの再構成誤差** です。
物体への分解は損失には書かれておらず、§2 で述べたアーキテクチャの帰納バイアスから「勝手に」出てきます。

学習率は論文と同様に、線形 warmup と指数減衰を使います（`lr_at`）。

$$
\eta(s) = \eta_0 \cdot \min\!\left(1, \frac{s}{s_{\text{warm}}}\right) \cdot 0.5^{\,s / s_{\text{decay}}}
$$

warmup がないと、学習初期に注意が 1 つのスロットに偏ったまま固まりやすいと報告されています。

---

## 7. 可視化の読み方

| ファイル | 内容 |
|---|---|
| `slot_attention_result.png` | 各行が 1 枚の画像。左から 入力 / 再構成 / スロットごとの $m_k \odot c_k$（白背景）/ マスク $m_k$ |
| `slot_attention_iters.png` | 1 枚目の画像について、反復 $t = 1, 2, 3$ ごとの注意 $A_{:,k}$（スロット方向 softmax）を $32 \times 32$ に並べ直したもの |
| `slot_attention_loss.png` | 再構成 MSE の推移（100 ステップ移動平均） |

うまく学習できていれば、`mask k` の各列がそれぞれ 1 つの物体か背景だけを白く映します。
うまくいかない典型例は、

- **1 つのスロットが全部を描き、他は空**：まだ学習が足りないか、warmup が短い
- **物体ではなく画面の領域（上半分・下半分など）で分かれる**：位置埋め込みに頼りすぎた解。物体が多く色が多様なほど起きにくい

です。

---

## 8. コードと数式の対応表

| 数式 | コード |
|---|---|
| $\mathbf{g}_{ij}$ | `build_grid` |
| $\mathbf{f} + W_{\text{pos}}\mathbf{g}$ | `SoftPositionEmbed.forward` |
| $\text{slots}^{(0)} \sim \mathcal{N}(\boldsymbol\mu, \boldsymbol\sigma^2)$ | `self.mu + self.log_sigma.exp() * torch.randn(...)` |
| $\mathbf{k}, \mathbf{v}$ | `self.to_k(inputs)`, `self.to_v(inputs)` |
| $\mathbf{q}$ | `self.to_q(self.norm_slots(slots))` |
| $A = \mathrm{softmax}_k(\mathbf{k}\mathbf{q}^\top/\sqrt D)$ | `logits.softmax(dim=-1)` |
| $W = A / \sum_n A$ | `attn / attn.sum(dim=1, keepdim=True)` |
| $\text{updates} = W^\top \mathbf{v}$ | `torch.einsum("bnk,bnd->bkd", w, v)` |
| GRU + 残差 MLP | `self.gru(...)`, `slots + self.mlp(self.norm_mlp(slots))` |
| $m_k = \mathrm{softmax}_k(\alpha_k)$ | `alpha.softmax(dim=1)` |
| $\hat x = \sum_k m_k c_k$ | `(rgb * masks).sum(dim=1)` |
| $\mathcal{L}$ | `F.mse_loss(recon, img)` |
