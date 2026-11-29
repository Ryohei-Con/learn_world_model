from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

LATENT_DIM = 16      # 潜在変数 z の次元。2 にすると潜在空間をそのまま平面に描ける
HIDDEN_DIM = 400
BATCH_SIZE = 128
EPOCHS = 10
LR = 1e-3
DIR = Path(__file__).parent
device = "cuda" if torch.cuda.is_available() else "cpu"


class VAE(nn.Module):
    def __init__(self, in_dim=784, hid_dim=HIDDEN_DIM, lat_dim=LATENT_DIM):
        super().__init__()
        self.emb = nn.Embedding(10, lat_dim)
        self.enc = nn.Linear(in_dim + lat_dim, hid_dim)
        self.enc_mu = nn.Linear(hid_dim, lat_dim)
        self.enc_logvar = nn.Linear(hid_dim, lat_dim)

        self.dec = nn.Sequential(
            nn.Linear(lat_dim + lat_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, in_dim),
            nn.Sigmoid()
        )

    def encoder(self, x, y):
        emb = self.emb(y)
        x = F.relu(self.enc(torch.cat((x, emb), dim=1)))
        return self.enc_mu(x), self.enc_logvar(x)

    def decoder(self, z, y):
        emb = self.emb(y)
        return self.dec(torch.cat((z, emb), dim=1))

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, y):
        mu, logvar = self.encoder(x, y)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z, y), mu, logvar


def loss_fn(x_hat, x, mu, logvar):
    recon = F.binary_cross_entropy(x_hat, x, reduction="sum")
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum()
    n = x.size(0)
    return (recon + kl) / n, recon / n, kl / n


def evaluate(model, loader):
    """テストデータでの (loss, recon, kl) の平均"""
    model.eval()
    total = torch.zeros(3)
    with torch.no_grad():
        for x, y in loader:
            x, y = x.view(-1, 784).to(device), y.to(device)
            x_hat, mu, logvar = model(x, y)
            losses = loss_fn(x_hat, x, mu, logvar)
            total += torch.tensor([l.item() for l in losses]) * x.size(0)
    return (total / len(loader.dataset)).tolist()


def train():
    torch.manual_seed(0)
    tf = transforms.ToTensor()                       # 画素値を [0, 1] に
    train_set = datasets.MNIST(DIR / "data", train=True, download=True, transform=tf)
    test_set = datasets.MNIST(DIR / "data", train=False, download=True, transform=tf)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=1000)

    model = VAE().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    history = {"train": [], "test": [], "recon": [], "kl": []}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for x, y in train_loader:
            x = x.view(-1, 784).to(device)           # (B, 1, 28, 28) -> (B, 784)
            y = y.to(device)
            x_hat, mu, logvar = model(x, y)
            loss, _, _ = loss_fn(x_hat, x, mu, logvar)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * x.size(0)

        test_loss, test_recon, test_kl = evaluate(model, test_loader)
        history["train"].append(total / len(train_set))
        history["test"].append(test_loss)
        history["recon"].append(test_recon)
        history["kl"].append(test_kl)
        print(f"epoch {epoch:2d} | train {history['train'][-1]:7.2f} | "
                f"test {test_loss:7.2f} (recon {test_recon:7.2f} + KL {test_kl:5.2f})")

    return model, test_set, history


# ---------------------------------------------------------------- 可視化

def tile(imgs, nrow):
    """(N, 784) の画像を nrow 行に並べた 1 枚の画像 (nrow*28, ncol*28) にする"""
    ncol = imgs.size(0) // nrow
    imgs = imgs.view(nrow, ncol, 28, 28).permute(0, 2, 1, 3)
    return imgs.reshape(nrow * 28, ncol * 28).cpu()


def visualize(model, test_set, history, digits=range(10), n_samples=10, n_sources=8):
    """
    digits    : 条件として与える数字のリスト（例: [3, 7]）
    n_samples : 各数字について生成するサンプル数
    n_sources : スタイル転写に使うテスト画像の枚数
    """
    model.eval()
    digits = list(digits)
    d = torch.tensor(digits, device=device)
    x, y = next(iter(DataLoader(test_set, batch_size=len(test_set))))
    x, y = x.view(-1, 784).to(device), y.to(device)
    with torch.no_grad():
        mu, _ = model.encoder(x, y)
        recon = model.decoder(mu[:10], y[:10])                           # 再構築は平均 mu と正解ラベルを使う

        # 条件付き生成：列ごとに同じ z を共有し、行ごとに条件 y を変える
        z = torch.randn(n_samples, LATENT_DIM, device=device)
        zz = z.repeat(len(digits), 1)                                    # (len(digits)*n_samples, lat)
        yy = d.repeat_interleave(n_samples)                              # 行 i はすべて digits[i]
        samples = model.decoder(zz, yy)

        # スタイル転写：テスト画像の mu(x, y) を固定し、条件 y だけ差し替えて復号
        src_mu = mu[:n_sources].repeat_interleave(len(digits), dim=0)
        src_y = d.repeat(n_sources)
        transfer = model.decoder(src_mu, src_y).view(n_sources, len(digits), 784)
        transfer = torch.cat([x[:n_sources].unsqueeze(1), transfer], dim=1)  # 先頭列に元画像
        transfer = transfer.view(-1, 784)

    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    epochs = range(1, len(history["train"]) + 1)

    # (1) 損失（負の ELBO）
    ax[0, 0].plot(epochs, history["train"], label="train")
    ax[0, 0].plot(epochs, history["test"], label="test")
    ax[0, 0].set(title="loss = -ELBO (per image)", xlabel="epoch")
    ax[0, 0].legend()

    # (2) 損失の内訳：再構築誤差と KL
    ax[0, 1].plot(epochs, history["recon"], label="reconstruction (BCE)")
    ax[0, 1].plot(epochs, history["kl"], label="KL(q(z|x) || p(z))")
    ax[0, 1].set(title="test loss breakdown", xlabel="epoch", yscale="log")
    ax[0, 1].legend()

    # (3) 元画像（上）と再構築画像（下）
    ax[0, 2].imshow(tile(torch.cat([x[:10], recon]), nrow=2), cmap="gray")
    ax[0, 2].set(title="top: input x / bottom: reconstruction")
    ax[0, 2].axis("off")

    # (4) 条件付き生成：行 = 条件の数字, 列 = 共通の z ~ N(0, I)
    ax[1, 0].imshow(tile(samples, nrow=len(digits)), cmap="gray")
    ax[1, 0].set(title="conditional samples: decode(z, y), z ~ N(0, I)\n"
                       "(rows: y, columns: shared z)",
                 xticks=[], yticks=[(i + 0.5) * 28 for i in range(len(digits))])
    ax[1, 0].set_yticklabels([f"y={k}" for k in digits])

    # (5) スタイル転写：元画像の z を固定して条件 y を差し替え
    ax[1, 1].imshow(tile(transfer, nrow=n_sources), cmap="gray")
    ax[1, 1].set(title="style transfer: decode(mu(x, y_true), y)\n(first column: input x)",
                 yticks=[], xticks=[(j + 0.5) * 28 for j in range(len(digits) + 1)])
    ax[1, 1].set_xticklabels(["x"] + [str(k) for k in digits])

    # (6) z が 2 次元なら digits[0] で条件付けた格子点の復号、それ以外は mu(x) の散布図
    if LATENT_DIM == 2:
        g = torch.linspace(-3, 3, 15)
        z2, z1 = torch.meshgrid(g.flip(0), g, indexing="ij")         # 行: z2 (上ほど大), 列: z1
        z = torch.stack([z1.flatten(), z2.flatten()], dim=1).to(device)
        with torch.no_grad():
            grid = model.decoder(z, torch.full((z.size(0),), digits[0], device=device))
        ax[1, 2].imshow(tile(grid, nrow=15), cmap="gray", extent=[-3, 3, -3, 3])
        ax[1, 2].set(title=f"decoded latent grid (y={digits[0]})", xlabel="z1", ylabel="z2")
    else:
        # CVAE ではラベル情報が y 側に行くので、z は数字ごとに分離しにくくなる
        mu = mu.cpu()
        sc = ax[1, 2].scatter(mu[:, 0], mu[:, 1], c=y.cpu(), cmap="tab10", s=2)
        fig.colorbar(sc, ax=ax[1, 2], ticks=range(10))
        ax[1, 2].set(title="latent space: mu(x, y) of test images (dims 1, 2)",
                     xlabel="z1", ylabel="z2")

    fig.tight_layout()
    fig.savefig(DIR / "cvae_result.png", dpi=120)


if __name__ == "__main__":
    model, test_set, history = train()
    visualize(model, test_set, history)
