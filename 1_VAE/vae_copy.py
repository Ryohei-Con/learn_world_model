from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

LATENT_DIM = 2      # 潜在変数 z の次元。2 にすると潜在空間をそのまま平面に描ける
HIDDEN_DIM = 400
BATCH_SIZE = 128
EPOCHS = 10
LR = 1e-3
DIGITS = [1, 2, 3]   # 学習・評価に使う数字
DIR = Path(__file__).parent
device = "cuda" if torch.cuda.is_available() else "cpu"


class VAE(nn.Module):
    def __init__(self, in_dim=784, hid_dim=HIDDEN_DIM, lat_dim=LATENT_DIM):
        super().__init__()
        self.enc = nn.Linear(in_dim, hid_dim)
        self.enc_mu = nn.Linear(hid_dim, lat_dim)
        self.enc_logvar = nn.Linear(hid_dim, lat_dim)

        self.decoder = nn.Sequential(
            nn.Linear(lat_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, in_dim),
            nn.Sigmoid()
        )

    def encoder(self, x):
        x = F.relu(self.enc(x))
        return self.enc_mu(x), self.enc_logvar(x)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar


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
        for x, _ in loader:
            x = x.view(-1, 784).to(device)
            x_hat, mu, logvar = model(x)
            losses = loss_fn(x_hat, x, mu, logvar)
            total += torch.tensor([l.item() for l in losses]) * x.size(0)
    return (total / len(loader.dataset)).tolist()


def train():
    torch.manual_seed(0)
    tf = transforms.ToTensor()                       # 画素値を [0, 1] に
    train_set = datasets.MNIST(DIR / "data", train=True, download=True, transform=tf)
    test_set = datasets.MNIST(DIR / "data", train=False, download=True, transform=tf)
    for ds in (train_set, test_set):                 # DIGITS のラベルだけ残す
        keep = torch.isin(ds.targets, torch.tensor(DIGITS))
        ds.data, ds.targets = ds.data[keep], ds.targets[keep]
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=1000)

    model = VAE().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    history = {"train": [], "test": [], "recon": [], "kl": []}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for x, _ in train_loader:
            x = x.view(-1, 784).to(device)           # (B, 1, 28, 28) -> (B, 784)
            x_hat, mu, logvar = model(x)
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


def visualize(model, test_set, history):
    model.eval()
    x, y = next(iter(DataLoader(test_set, batch_size=len(test_set))))
    x = x.view(-1, 784).to(device)
    with torch.no_grad():
        mu, _ = model.encoder(x)
        recon = model.decoder(mu[:10])                                   # 再構築は平均 mu を使う
        samples = model.decoder(torch.randn(100, LATENT_DIM, device=device))  # 事前分布 N(0, I) から生成

    fig, ax = plt.subplots(2, 3, figsize=(15, 9.5))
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

    # (4) テスト画像の潜在表現 mu(x)（ラベルで色分け）
    mu = mu.cpu()
    sc = ax[1, 0].scatter(mu[:, 0], mu[:, 1], c=y, cmap="tab10", s=2, vmin=-0.5, vmax=9.5)
    fig.colorbar(sc, ax=ax[1, 0], ticks=DIGITS)
    ax[1, 0].set(title="latent space: mu(x) of test images", xlabel="z1", ylabel="z2")

    # (5) 事前分布から z をサンプルして生成した画像
    ax[1, 1].imshow(tile(samples, nrow=10), cmap="gray")
    ax[1, 1].set(title="samples: x = decode(z), z ~ N(0, I)")
    ax[1, 1].axis("off")

    # (6) 潜在空間の格子点をデコード（z が 2 次元のときだけ）
    if LATENT_DIM == 2:
        g = torch.linspace(-3, 3, 15)
        z2, z1 = torch.meshgrid(g.flip(0), g, indexing="ij")         # 行: z2 (上ほど大), 列: z1
        z = torch.stack([z1.flatten(), z2.flatten()], dim=1).to(device)
        with torch.no_grad():
            grid = model.decoder(z)
        ax[1, 2].imshow(tile(grid, nrow=15), cmap="gray", extent=[-3, 3, -3, 3])
        ax[1, 2].set(title="decoded latent grid", xlabel="z1", ylabel="z2")
    else:
        ax[1, 2].axis("off")

    fig.tight_layout()
    fig.savefig(DIR / "vae_result_only123.png", dpi=120)


if __name__ == "__main__":
    model, test_set, history = train()
    visualize(model, test_set, history)
