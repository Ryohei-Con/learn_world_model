"""最小 Slot Attention：色付きの図形が散らばった画像を、教師なしで「物体ごと」に分解する。

    python slot_attention.py          # 学習して、結果を保存・表示する
    python slot_attention.py --vis    # 学習済みの slot_attention.pt を読み込んで、可視化だけする

データ：32x32 の黒いキャンバスに、色付きの円・正方形を 1〜4 個ランダムに置く（重なりあり）。
       「どの画素がどの物体か」は教えずに、画像だけを見せる。
モデル：Slot Attention（Locatello et al., 2020）の Object Discovery 用オートエンコーダ。
       ・エンコーダ        ：CNN + 位置埋め込みで、画像を N = H*W 個の特徴ベクトル（入力トークン）にする
       ・Slot Attention   ：K 個のスロットが、入力トークンを「奪い合う」注意を T 回くり返して、物体ごとの表現になる
       ・デコーダ          ：各スロットを別々に画像（RGB + マスク）に戻し、マスクの softmax で混ぜて再構成する
学習後、結果を slot_attention_result.png / slot_attention_iters.png / slot_attention_loss.png に保存して表示する。
数式による解説は README_slot_attn.md を参照。
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ---- データ（色付き図形）
SIZE = 32               # キャンバスの一辺（ピクセル）
MIN_OBJ, MAX_OBJ = 1, 4  # 1 枚に置く物体の数の範囲
RADIUS = (3.0, 6.0)     # 物体の大きさ（円の半径 / 正方形の半辺）の範囲
COLORS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0],
                   [1, 0, 1], [0, 1, 1], [1, .5, 0]], dtype=np.float32)

# ---- モデル
NUM_SLOTS = MAX_OBJ + 1  # K：物体の最大数 + 背景 1 つ
SLOT_DIM = 64            # D：スロット・入力トークンの次元
ITERS_SA = 3             # T：Slot Attention の反復回数
MLP_HIDDEN = 128         # スロット更新の MLP の中間層
DEC_INIT = 8             # デコーダで最初にスロットを広げる（broadcast する）解像度
EPS = 1e-8

# ---- 学習
BATCH = 64
TRAIN_STEPS = 30_000
LR = 4e-4
WARMUP = 5_000           # 学習率を 0 → LR に線形に上げるステップ数
DECAY = 50_000           # このステップ数ごとに学習率が半分になる（指数減衰）

DIR = Path(__file__).parent
CKPT = DIR / "slot_attention.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"


# ================================================================ データ

def sample_batch(batch, rng=np.random):
    """色付きの円・正方形を 1〜4 個置いた画像を作る。後に置いた物体が前の物体を隠す。

    返り値 imgs : (B, 3, SIZE, SIZE)  0〜1 の画像（背景は黒）
    """
    imgs = np.zeros((batch, 3, SIZE, SIZE), dtype=np.float32)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    for b in range(batch):
        for _ in range(rng.randint(MIN_OBJ, MAX_OBJ + 1)):
            r = rng.uniform(*RADIUS)
            cx, cy = rng.uniform(r, SIZE - 1 - r, 2)
            if rng.rand() < 0.5:
                mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2           # 円
            else:
                mask = (np.abs(xx - cx) <= r) & (np.abs(yy - cy) <= r)    # 正方形
            imgs[b][:, mask] = COLORS[rng.randint(len(COLORS))][:, None]
    return torch.from_numpy(imgs)


# ================================================================ モデル

def build_grid(res):
    """各画素の座標 (x, y, 1-x, 1-y) を並べたグリッド。 返り値 (1, res, res, 4)"""
    lin = torch.linspace(0, 1, res)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    grid = torch.stack([xx, yy], dim=-1)
    return torch.cat([grid, 1 - grid], dim=-1)[None]


class SoftPositionEmbed(nn.Module):
    """座標グリッドを線形写像して特徴に足す（位置埋め込み）。 x: (B, H, W, D) → (B, H, W, D)"""

    def __init__(self, dim, res):
        super().__init__()
        self.proj = nn.Linear(4, dim)
        self.register_buffer("grid", build_grid(res))

    def forward(self, x):
        return x + self.proj(self.grid)


class SlotAttention(nn.Module):
    """Slot Attention 本体。入力トークン (B, N, D) → スロット (B, K, D)。"""

    def __init__(self, num_slots=NUM_SLOTS, dim=SLOT_DIM, iters=ITERS_SA, hidden=MLP_HIDDEN):
        super().__init__()
        self.K, self.D, self.iters = num_slots, dim, iters

        # スロットの初期値は N(μ, diag σ^2) からサンプル。μ, σ は全スロット共通の学習パラメータ
        self.mu = nn.Parameter(torch.empty(1, 1, dim))
        self.log_sigma = nn.Parameter(torch.empty(1, 1, dim))
        nn.init.xavier_uniform_(self.mu)
        nn.init.xavier_uniform_(self.log_sigma)

        self.norm_inputs = nn.LayerNorm(dim)
        self.norm_slots = nn.LayerNorm(dim)
        self.norm_mlp = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.gru = nn.GRUCell(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim))

    def forward(self, inputs):
        B, N, D = inputs.shape
        inputs = self.norm_inputs(inputs)
        k = self.to_k(inputs)                               # (B, N, D)  反復の外で 1 回だけ計算
        v = self.to_v(inputs)                               # (B, N, D)

        slots = self.mu + self.log_sigma.exp() * torch.randn(B, self.K, D, device=inputs.device)  # (B, K, D)

        attns = []                                          # 可視化用に各反復の注意を保存
        for _ in range(self.iters):
            slots_prev = slots
            q = self.to_q(self.norm_slots(slots))           # (B, K, D)

            # (1) 注意：内積 / √D を「スロット方向」に softmax → 入力トークンをスロット同士で奪い合う
            logits = torch.einsum("bnd,bkd->bnk", k, q) / D ** 0.5   # (B, N, K)
            attn = logits.softmax(dim=-1) + EPS             # 各入力 n について Σ_k attn[n, k] = 1
            attns.append(attn)

            # (2) 重み付き平均：attn を「入力方向」に正規化して v を集める
            w = attn / attn.sum(dim=1, keepdim=True)        # 各スロット k について Σ_n w[n, k] = 1
            updates = torch.einsum("bnk,bnd->bkd", w, v)    # (B, K, D)

            # (3) スロット更新：GRU（前のスロットを隠れ状態として）＋ 残差 MLP
            slots = self.gru(updates.reshape(-1, D), slots_prev.reshape(-1, D)).reshape(B, self.K, D)
            slots = slots + self.mlp(self.norm_mlp(slots))

        return slots, attns


class SlotAutoEncoder(nn.Module):
    """画像 → (CNN) → 入力トークン → (Slot Attention) → スロット → (Spatial Broadcast Decoder) → 画像"""

    def __init__(self):
        super().__init__()
        C = SLOT_DIM
        # エンコーダ：解像度を落とさない CNN（N = 32*32 = 1024 個のトークンになる）
        self.encoder = nn.Sequential(
            nn.Conv2d(3, C, 5, padding=2), nn.ReLU(),
            nn.Conv2d(C, C, 5, padding=2), nn.ReLU(),
            nn.Conv2d(C, C, 5, padding=2), nn.ReLU(),
            nn.Conv2d(C, C, 5, padding=2), nn.ReLU(),
        )
        self.enc_pos = SoftPositionEmbed(C, SIZE)
        self.enc_norm = nn.LayerNorm(C)
        self.enc_mlp = nn.Sequential(nn.Linear(C, C), nn.ReLU(), nn.Linear(C, C))

        self.slot_attn = SlotAttention()

        # デコーダ：8x8 に広げたスロットを 32x32 まで拡大し、RGB(3) + マスクの logit(1) を出す
        self.dec_pos = SoftPositionEmbed(C, DEC_INIT)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(C, C, 5, stride=2, padding=2, output_padding=1), nn.ReLU(),  # 8 → 16
            nn.ConvTranspose2d(C, C, 5, stride=2, padding=2, output_padding=1), nn.ReLU(),  # 16 → 32
            nn.ConvTranspose2d(C, C, 5, stride=1, padding=2), nn.ReLU(),
            nn.ConvTranspose2d(C, 4, 3, stride=1, padding=1),
        )

    def forward(self, img):
        B, K = img.shape[0], NUM_SLOTS
        # ---- エンコード：(B, 3, H, W) → (B, N, D)
        x = self.encoder(img).permute(0, 2, 3, 1)           # (B, H, W, D)
        x = self.enc_pos(x).flatten(1, 2)                   # (B, N, D)
        x = self.enc_mlp(self.enc_norm(x))

        # ---- Slot Attention：(B, N, D) → (B, K, D)
        slots, attns = self.slot_attn(x)

        # ---- デコード：各スロットを独立に画像にする（Spatial Broadcast）
        z = slots.reshape(B * K, 1, 1, -1).expand(-1, DEC_INIT, DEC_INIT, -1)   # (B*K, 8, 8, D)
        z = self.dec_pos(z).permute(0, 3, 1, 2)             # (B*K, D, 8, 8)
        out = self.decoder(z).reshape(B, K, 4, SIZE, SIZE)
        rgb, alpha = out[:, :, :3], out[:, :, 3:]           # (B, K, 3, H, W), (B, K, 1, H, W)
        masks = alpha.softmax(dim=1)                        # 各画素で Σ_k mask_k = 1
        recon = (rgb * masks).sum(dim=1)                    # (B, 3, H, W)
        return recon, rgb, masks, attns


# ================================================================ 学習

def lr_at(step):
    warm = min(1.0, step / WARMUP)
    return LR * warm * 0.5 ** (step / DECAY)


def train():
    model = SlotAutoEncoder().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    losses = []
    for step in range(1, TRAIN_STEPS + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        img = sample_batch(BATCH).to(device)
        recon, _, _, _ = model(img)
        loss = F.mse_loss(recon, img)

        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

        if step % 500 == 0:
            print(f"step {step:6d}  loss {np.mean(losses[-500:]):.5f}  lr {lr_at(step):.2e}")
        if step % 5000 == 0 or step == TRAIN_STEPS:
            torch.save({"model": model.state_dict(), "losses": losses}, CKPT)
    return model, losses


# ================================================================ 可視化

@torch.no_grad()
def visualize(model, losses, n_show=5):
    model.eval()
    torch.manual_seed(0)
    img = sample_batch(n_show, rng=np.random.RandomState(0)).to(device)
    recon, rgb, masks, attns = model(img)
    to_np = lambda t: t.clamp(0, 1).permute(1, 2, 0).cpu().numpy()   # (3, H, W) → (H, W, 3)
    K = NUM_SLOTS

    # (1) 入力 | 再構成 | スロットごとの (rgb * mask) | スロットごとのマスク
    fig, axes = plt.subplots(n_show, 2 + 2 * K, figsize=(1.5 * (2 + 2 * K), 1.6 * n_show))
    for i in range(n_show):
        row = axes[i]
        row[0].imshow(to_np(img[i])); row[1].imshow(to_np(recon[i]))
        for k in range(K):
            row[2 + k].imshow(to_np(rgb[i, k] * masks[i, k] + (1 - masks[i, k])))   # 白背景に描く
            row[2 + K + k].imshow(masks[i, k, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        if i == 0:
            row[0].set_title("input"); row[1].set_title("recon")
            for k in range(K):
                row[2 + k].set_title(f"slot {k}"); row[2 + K + k].set_title(f"mask {k}")
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(DIR / "slot_attention_result.png", dpi=120)

    # (2) 1 枚目の画像について、反復ごとの注意 attn[n, k]（スロット方向 softmax）
    T = len(attns)
    fig, axes = plt.subplots(T, K + 1, figsize=(1.6 * (K + 1), 1.7 * T))
    for t in range(T):
        a = attns[t][0].reshape(SIZE, SIZE, K).cpu().numpy()
        axes[t, 0].imshow(to_np(img[0])); axes[t, 0].set_ylabel(f"iter {t + 1}")
        for k in range(K):
            axes[t, k + 1].imshow(a[:, :, k], cmap="viridis", vmin=0, vmax=1)
            if t == 0:
                axes[t, k + 1].set_title(f"slot {k}")
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("attention over iterations (softmax over slots)")
    fig.tight_layout()
    fig.savefig(DIR / "slot_attention_iters.png", dpi=120)

    # (3) 損失曲線
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(np.convolve(losses, np.ones(100) / 100, mode="valid"))
    ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("MSE (moving avg 100)")
    fig.tight_layout()
    fig.savefig(DIR / "slot_attention_loss.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    if "--vis" in sys.argv:
        ckpt = torch.load(CKPT, map_location=device)
        model = SlotAutoEncoder().to(device)
        model.load_state_dict(ckpt["model"])
        visualize(model, ckpt["losses"])
    else:
        model, losses = train()
        visualize(model, losses)
