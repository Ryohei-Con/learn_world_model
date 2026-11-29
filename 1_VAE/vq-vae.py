"""最小 VQ-VAE：MNIST (28x28) を 7x7 = 49 個の離散コード（整数）に圧縮し、そこから画像を再構築する。

    python vq-vae.py

学習後、結果を vqvae_result.png に保存して表示する。数式による解説は README_vq.md を参照。
"""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

NUM_CODES = 64      # コードブックの大きさ K（離散コードの種類数）
CODE_DIM = 16       # 各コードベクトル e_k の次元 D
BETA = 0.25         # コミットメント損失の重み β（論文の値）
HIDDEN = 64         # 畳み込みのチャンネル数
BATCH_SIZE = 128
EPOCHS = 10
LR = 1e-3
DIR = Path(__file__).parent
device = "cuda" if torch.cuda.is_available() else "cpu"


class VectorQuantizer(nn.Module):
    """z_e の各位置の D 次元ベクトルを、コードブック中で最も近いベクトル e_k に置き換える"""

    def __init__(self, num_codes=NUM_CODES, code_dim=CODE_DIM):
        super().__init__()
        self.codebook = nn.Embedding(num_codes, code_dim)               # e_1, ..., e_K（学習するパラメータ）
        self.codebook.weight.data.uniform_(-1 / num_codes, 1 / num_codes)

    def forward(self, z_e):
        B, D, H, W = z_e.shape
        flat = z_e.permute(0, 2, 3, 1).reshape(-1, D)                   # (B, D, H, W) -> (B*H*W, D)
        dist = torch.cdist(flat, self.codebook.weight)                  # (B*H*W, K) 各位置と各コードの距離
        idx = dist.argmin(dim=1)                                        # k = argmin_j ||z_e - e_j||
        z_q = self.codebook(idx).view(B, H, W, D).permute(0, 3, 1, 2)   # (B, D, H, W) に戻す
        return z_q, idx.view(B, H, W)


class VQVAE(nn.Module):
    def __init__(self):
        super().__init__()
        # エンコーダ：画像 (1, 28, 28) -> 連続の特徴マップ z_e (D, 7, 7)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, HIDDEN, 4, stride=2, padding=1), nn.ReLU(),        # 28 -> 14
            nn.Conv2d(HIDDEN, HIDDEN, 4, stride=2, padding=1), nn.ReLU(),   # 14 -> 7
            nn.Conv2d(HIDDEN, CODE_DIM, 1),                                 # 各位置を D 次元に
        )
        self.vq = VectorQuantizer()
        # デコーダ：z_q (D, 7, 7) -> 各ピクセルが 1 である確率 (1, 28, 28)
        self.decoder = nn.Sequential(
            nn.Conv2d(CODE_DIM, HIDDEN, 3, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(HIDDEN, HIDDEN, 4, stride=2, padding=1), nn.ReLU(),  # 7 -> 14
            nn.ConvTranspose2d(HIDDEN, 1, 4, stride=2, padding=1), nn.Sigmoid(),    # 14 -> 28
        )

    def forward(self, x):
        z_e = self.encoder(x)
        z_q, idx = self.vq(z_e)
        # straight-through：順伝播の値は z_q、逆伝播では z_q -> z_e へ勾配をそのままコピー
        z_st = z_e + (z_q - z_e).detach()
        return self.decoder(z_st), z_e, z_q, idx

    def decode_indices(self, idx):
        """コード番号 (B, 7, 7) から画像を復元する"""
        z_q = self.vq.codebook(idx).permute(0, 3, 1, 2)
        return self.decoder(z_q)


def loss_fn(x_hat, x, z_e, z_q):
    """VQ-VAE の損失（バッチ平均）= 再構築誤差 + コードブック損失 + β * コミットメント損失"""
    n = x.size(0)
    recon = F.binary_cross_entropy(x_hat, x, reduction="sum") / n         # -log p(x | z_q)
    codebook = F.mse_loss(z_q, z_e.detach(), reduction="sum") / n         # ||sg[z_e] - e||^2：コードを z_e に寄せる
    commit = F.mse_loss(z_e, z_q.detach(), reduction="sum") / n           # ||z_e - sg[e]||^2：z_e をコードに寄せる
    return recon + codebook + BETA * commit, recon, codebook, commit


def perplexity(idx):
    """コードの使われ方の多様さ exp(H(p))。全コードが均等に使われると K、1 種類だけだと 1"""
    p = torch.bincount(idx.flatten(), minlength=NUM_CODES).float()
    p = p / p.sum()
    return torch.exp(-(p * torch.log(p + 1e-10)).sum()).item()


def evaluate(model, loader):
    """テストデータでの (loss, recon, 量子化誤差) の平均と perplexity"""
    model.eval()
    total, all_idx = torch.zeros(3), []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            x_hat, z_e, z_q, idx = model(x)
            loss, recon, codebook, _ = loss_fn(x_hat, x, z_e, z_q)
            # codebook と commit は勾配の流れ先が違うだけで、値はどちらも ||z_e - z_q||^2
            total += torch.tensor([loss.item(), recon.item(), codebook.item()]) * x.size(0)
            all_idx.append(idx)
    return (total / len(loader.dataset)).tolist() + [perplexity(torch.cat(all_idx))]


def train():
    torch.manual_seed(0)
    tf = transforms.ToTensor()                       # 画素値を [0, 1] に
    train_set = datasets.MNIST(DIR / "data", train=True, download=True, transform=tf)
    test_set = datasets.MNIST(DIR / "data", train=False, download=True, transform=tf)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=1000)

    model = VQVAE().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    history = {k: [] for k in ["train", "test", "recon", "quant", "perplexity"]}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for x, _ in train_loader:                    # ラベルは使わない（教師なし学習）
            x = x.to(device)                         # (B, 1, 28, 28) のまま畳み込みに入れる
            x_hat, z_e, z_q, _ = model(x)
            loss, _, _, _ = loss_fn(x_hat, x, z_e, z_q)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * x.size(0)

        test_loss, recon, quant, ppl = evaluate(model, test_loader)
        for k, v in zip(history, [total / len(train_set), test_loss, recon, quant, ppl]):
            history[k].append(v)
        print(f"epoch {epoch:2d} | train {history['train'][-1]:7.2f} | test {test_loss:7.2f} "
              f"(recon {recon:6.2f} + (1+{BETA})*||z_e-z_q||^2 {quant:5.2f}) "
              f"| perplexity {ppl:5.1f}/{NUM_CODES}")

    return model, test_set, history


# ---------------------------------------------------------------- 可視化

def tile(imgs, nrow):
    """(N, 1, 28, 28) の画像を nrow 行に並べた 1 枚の画像 (nrow*28, ncol*28) にする"""
    ncol = imgs.size(0) // nrow
    imgs = imgs.view(nrow, ncol, 28, 28).permute(0, 2, 1, 3)
    return imgs.reshape(nrow * 28, ncol * 28).cpu()


def visualize(model, test_set, history):
    model.eval()
    x, _ = next(iter(DataLoader(test_set, batch_size=len(test_set))))
    x = x.to(device)
    with torch.no_grad():
        x_hat, _, _, idx = model(x)
        # 各位置のコードを「テストでの使用頻度」から独立にサンプルして復号（事前分布を学習していない場合）
        freq = torch.bincount(idx.flatten(), minlength=NUM_CODES).float()
        rand_idx = torch.multinomial(freq, 100 * 7 * 7, replacement=True).view(100, 7, 7)
        samples = model.decode_indices(rand_idx)

    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    epochs = range(1, len(history["train"]) + 1)

    # (1) 損失の合計
    ax[0, 0].plot(epochs, history["train"], label="train")
    ax[0, 0].plot(epochs, history["test"], label="test")
    ax[0, 0].set(title="loss = recon + codebook + β·commit (per image)", xlabel="epoch")
    ax[0, 0].legend()

    # (2) 損失の内訳
    ax[0, 1].plot(epochs, history["recon"], label="reconstruction (BCE)")
    ax[0, 1].plot(epochs, history["quant"],
                  label="quantization error ||z_e - z_q||²\n(codebook & commitment have this same value)")
    ax[0, 1].set(title="test loss breakdown", xlabel="epoch", yscale="log")
    ax[0, 1].legend()

    # (3) 元画像（上）と再構築画像（下）
    bits = 7 * 7 * torch.log2(torch.tensor(float(NUM_CODES))).item()
    ax[0, 2].imshow(tile(torch.cat([x[:10], x_hat[:10]]), nrow=2), cmap="gray")
    ax[0, 2].set(title=f"top: input x / bottom: reconstruction\n"
                       f"6272 bit (784 px × 8 bit) → {bits:.0f} bit (49 codes × {bits / 49:.0f} bit)")
    ax[0, 2].axis("off")

    # (4) 1 枚の画像が 7x7 個の整数（コード番号）で表されている様子
    ax[1, 0].imshow(x[0, 0].cpu(), cmap="gray", extent=[0, 7, 7, 0])
    for i in range(7):
        for j in range(7):
            ax[1, 0].text(j + 0.5, i + 0.5, idx[0, i, j].item(), ha="center", va="center",
                          color="tab:red", fontsize=9)
    ax[1, 0].set(title="code indices of x (each cell = 4×4 px)",
                 xticks=range(8), yticks=range(8))
    ax[1, 0].grid(color="tab:blue", alpha=0.4)

    # (5) コードの使用頻度
    ax[1, 1].bar(range(NUM_CODES), (freq / freq.sum()).cpu())
    ax[1, 1].set(title=f"code usage on test set (perplexity = {history['perplexity'][-1]:.1f} / {NUM_CODES})",
                 xlabel="code index k", ylabel="frequency")

    # (6) コードを位置ごとに独立にサンプルして復号した画像
    ax[1, 2].imshow(tile(samples, nrow=10), cmap="gray")
    ax[1, 2].set(title="decode(codes sampled independently per position)\n"
                       "→ not digits: needs a prior over codes (PixelCNN)")
    ax[1, 2].axis("off")

    fig.tight_layout()
    fig.savefig(DIR / "vqvae_result.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    model, test_set, history = train()
    visualize(model, test_set, history)
