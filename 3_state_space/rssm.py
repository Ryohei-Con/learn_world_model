"""最小 RSSM：行動で動かせる Moving MNIST の世界モデルを学習する。

    python rssm.py

環境：32x32 のキャンバスに MNIST の数字が 1 つあり、行動 {stay, up, down, left, right} で動かせる。
モデル：RSSM（Recurrent State-Space Model, PlaNet / Dreamer の世界モデル）。
学習後、結果を rssm_result.png に保存して表示する。数式による解説は README_rssm.md を参照。
"""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets
import matplotlib.pyplot as plt

# ---- 環境
CANVAS = 32         # キャンバスの一辺（ピクセル）
DIGIT = 16          # 数字の一辺（28x28 を 16x16 に縮小して使う）
MOVE = 2            # 1 ステップで動くピクセル数
ACTIONS = ["stay", "up", "down", "left", "right"]
ACTION_DIM = len(ACTIONS)
DELTA = torch.tensor([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]]) * MOVE   # 各行動の (dy, dx)

# ---- モデル
DETER = 200         # 決定的状態 h_t の次元（GRU の隠れ状態）
STOCH = 16          # 確率的状態 z_t の次元
HIDDEN = 200        # MLP の中間層
EMBED = 64 * 4 * 4  # エンコーダ出力 e_t の次元
MIN_STD = 0.1       # z の標準偏差の下限（分散が 0 に潰れるのを防ぐ）

# ---- 学習
BATCH = 32
SEQ_LEN = 20        # 系列長 T
ITERS = 10000
LR = 6e-4
FREE_NATS = 1.0     # KL がこの値を下回ったら KL の勾配を止める
GRAD_CLIP = 100.0
CONTEXT = 5         # 可視化：最初の何フレームを観測してから想像を始めるか

DIR = Path(__file__).parent
DATA_DIR = DIR.parent / "1_VAE" / "data"   # 1_VAE でダウンロード済みの MNIST を再利用
device = "cuda" if torch.cuda.is_available() else "cpu"


# ================================================================ 環境

class ActionMovingMNIST:
    """数字を 1 つ、行動で上下左右に動かせる Moving MNIST（壁にぶつかるとそれ以上は動かない）。

    環境の真の状態 = (どの数字か, 位置 (y, x))。モデルはこれを画像からしか知ることができない。
    """

    def __init__(self, train=True):
        mnist = datasets.MNIST(DATA_DIR, train=train, download=True)
        x = mnist.data[:, None].float() / 255                                     # (N, 1, 28, 28)
        self.digits = F.interpolate(x, size=DIGIT, mode="bilinear", antialias=True)[:, 0]  # (N, 16, 16)

    def reset(self, batch):
        self.digit = self.digits[torch.randint(len(self.digits), (batch,))]        # (B, 16, 16)
        self.pos = torch.randint(0, CANVAS - DIGIT + 1, (batch, 2))                # (B, 2) 左上の (y, x)

    def step(self, action):
        """action: (B,) 行動の番号。位置を動かして新しい画像を返す"""
        self.pos = (self.pos + DELTA[action]).clamp(0, CANVAS - DIGIT)
        return self.render()

    def render(self):
        img = torch.zeros(len(self.pos), 1, CANVAS, CANVAS)
        for i, (y, x) in enumerate(self.pos.tolist()):
            img[i, 0, y:y + DIGIT, x:x + DIGIT] = self.digit[i]
        return img

    def rollout(self, actions):
        """actions: (B, T) → obs: (B, T, 1, H, W)。obs[:, t] は actions[:, t] を実行した直後の画像。

        つまり actions[:, t] は「o_t の 1 つ前の行動 a_{t-1}」（Dreamer と同じ並べ方）。
        """
        return torch.stack([self.step(actions[:, t]) for t in range(actions.size(1))], dim=1)


def random_actions(batch, T, p_keep=0.8):
    """
    ランダムな行動列。確率 p_keep で直前と同じ行動を続ける（そのほうが大きく動く）

    return:
        action_list(batch, T): 実行する行動列
    """
    a = torch.randint(ACTION_DIM, (batch, T))
    for t in range(1, T):
        keep = torch.rand(batch) < p_keep
        a[:, t] = torch.where(keep, a[:, t - 1], a[:, t])
    a[:, 0] = 0      # o_0 の前には行動がないので stay にしておく
    return a


def sample_batch(env, batch, T):
    """
    return:
        obs(B, T, 1, H, W): 観測結果
        action(B, T, action_dim): 実行した行動列
    """
    actions = random_actions(batch, T)
    env.reset(batch)
    obs = env.rollout(actions)
    return obs.to(device), F.one_hot(actions, ACTION_DIM).float().to(device)


# ================================================================ モデル

class Encoder(nn.Module):
    """画像 o_t → 特徴 e_t"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 4, 2, 1), nn.ELU(),     # 32 -> 16
            nn.Conv2d(16, 32, 4, 2, 1), nn.ELU(),    # 16 -> 8
            nn.Conv2d(32, 64, 4, 2, 1), nn.ELU(),    # 8 -> 4
            nn.Flatten())

    def forward(self, obs):                          # (B, T, 1, H, W) -> (B, T, EMBED)
        B, T = obs.shape[:2]
        return self.net(obs.flatten(0, 1)).view(B, T, -1)


class Decoder(nn.Module):
    """観測モデル p(o_t | h_t, z_t)：各画素が独立なベルヌーイ分布。そのロジットを出力する"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(DETER + STOCH, 64 * 4 * 4), nn.ELU(),
            nn.Unflatten(1, (64, 4, 4)),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ELU(),    # 4 -> 8
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ELU(),    # 8 -> 16
            nn.ConvTranspose2d(16, 1, 4, 2, 1))               # 16 -> 32

    def forward(self, h, z):                         # (B, T, DETER), (B, T, STOCH) -> (B, T, 1, H, W)
        B, T = h.shape[:2]
        x = torch.cat([h, z], dim=-1).flatten(0, 1)
        return self.net(x).view(B, T, 1, CANVAS, CANVAS)


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, HIDDEN), nn.ELU(), nn.Linear(HIDDEN, o))


class RSSM(nn.Module):
    """状態 s_t = (h_t, z_t)

        決定的遷移   h_t = f(h_{t-1}, z_{t-1}, a_{t-1})        （GRU）
        事前分布     p(z_t | h_t)          = N(mu, std^2)       観測を見ない「予測」
        事後分布     q(z_t | h_t, e_t)     = N(mu, std^2)       観測を見た「推論」
    """

    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(STOCH + ACTION_DIM, HIDDEN)
        self.gru = nn.GRUCell(HIDDEN, DETER)
        self.prior_net = mlp(DETER, 2 * STOCH)
        self.post_net = mlp(DETER + EMBED, 2 * STOCH)

    def init_state(self, batch):
        return torch.zeros(batch, DETER, device=device), torch.zeros(batch, STOCH, device=device)

    @staticmethod
    def gaussian(x):
        """ネットワークの出力を (平均, 標準偏差) に分ける。std > MIN_STD になるよう softplus で変換"""
        mean, std = x.chunk(2, dim=-1)
        return mean, F.softplus(std) + MIN_STD

    def img_step(self, h, z, a):
        """観測を見ずに 1 ステップ進む："想像" (imagine) のステップ。h_t と prior p(z_t|h_t) を返す"""
        x = F.elu(self.inp(torch.cat([z, a], dim=-1)))
        h = self.gru(x, h)                                    # h_t = f(h_{t-1}, z_{t-1}, a_{t-1})
        prior_mean, prior_std = self.gaussian(self.prior_net(h))
        return h, prior_mean, prior_std

    def obs_step(self, h, z, a, e):
        """観測 e_t を見ながら 1 ステップ進む："推論" (observe) のステップ"""
        h, prior_mean, prior_std = self.img_step(h, z, a)
        post_mean, post_std = self.gaussian(self.post_net(torch.cat([h, e], dim=-1)))
        z = post_mean + post_std * torch.randn_like(post_std)   # 再パラメータ化トリックで z_t ~ q
        return h, z, (prior_mean, prior_std), (post_mean, post_std)

    def observe(self, embeds, actions):
        """観測列から状態列を推論する（フィルタリング）。embeds: (B, T, EMBED), actions: (B, T, A)"""
        h, z = self.init_state(embeds.size(0))
        outs = []
        for t in range(embeds.size(1)):
            h, z, prior, post = self.obs_step(h, z, actions[:, t], embeds[:, t])
            outs.append((h, z, *prior, *post))
        h, z, prior_mean, prior_std, post_mean, post_std = (torch.stack(x, dim=1) for x in zip(*outs))
        return h, z, (prior_mean, prior_std), (post_mean, post_std)

    def imagine(self, h, z, actions):
        """状態 (h, z) から、観測なしに行動だけで未来を想像する。z は prior からサンプル"""
        hs, zs = [], []
        for t in range(actions.size(1)):
            h, mean, std = self.img_step(h, z, actions[:, t])
            z = mean + std * torch.randn_like(std)
            hs.append(h)
            zs.append(z)
        return torch.stack(hs, dim=1), torch.stack(zs, dim=1)


def kl_gauss(mq, sq, mp, sp):
    """KL( N(mq, sq^2) || N(mp, sp^2) )（次元ごと）"""
    return torch.log(sp / sq) + (sq ** 2 + (mq - mp) ** 2) / (2 * sp ** 2) - 0.5


class WorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.rssm = RSSM()
        self.decoder = Decoder()

    def loss(self, obs, actions):
        """負の ELBO = Σ_t [ 再構築誤差 + KL(q(z_t|h_t,o_t) || p(z_t|h_t)) ]（系列ごとの値をバッチ平均）"""
        e = self.encoder(obs)
        h, z, prior, post = self.rssm.observe(e, actions)
        logits = self.decoder(h, z)
        recon = F.binary_cross_entropy_with_logits(logits, obs, reduction="none").sum((2, 3, 4))  # (B, T)
        kl = kl_gauss(*post, *prior).sum(-1)                                                       # (B, T)
        recon, kl = recon.mean(), kl.mean()          # 1 ステップあたりの平均
        loss = recon + torch.clamp(kl, min=FREE_NATS)   # free nats：KL が小さいうちは KL を最小化しない
        return loss, recon, kl


# ================================================================ 学習

def train():
    torch.manual_seed(0)
    env = ActionMovingMNIST(train=True)
    model = WorldModel().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    history = {"recon": [], "kl": []}

    for it in range(1, ITERS + 1):
        obs, actions = sample_batch(env, BATCH, SEQ_LEN)
        loss, recon, kl = model.loss(obs, actions)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()

        history["recon"].append(recon.item())
        history["kl"].append(kl.item())
        if it % 100 == 0:
            print(f"iter {it:5d} | recon {recon.item():7.2f} | KL {kl.item():5.2f}")

    return model, history


# ================================================================ 可視化

@torch.no_grad()
def predict(model, obs, actions, context):
    """最初の context フレームだけ観測して状態を推論し、残りは行動だけから想像する（open-loop 予測）。

    obs: (B, >=context, 1, H, W), actions: (B, T, A) → 画像 (B, T, 1, H, W)
    """
    h, z, _, _ = model.rssm.observe(model.encoder(obs[:, :context]), actions[:, :context])
    h_img, z_img = model.rssm.imagine(h[:, -1], z[:, -1], actions[:, context:])
    return torch.sigmoid(model.decoder(torch.cat([h, h_img], 1), torch.cat([z, z_img], 1)))


def tile(imgs, pad=1):
    """(R, T, 1, H, W) の画像を R 行 T 列に並べた 1 枚の画像にする（間に灰色の線）"""
    R, T = imgs.shape[:2]
    x = F.pad(imgs[:, :, 0].cpu(), (0, pad, 0, pad), value=0.5)
    return x.permute(0, 2, 1, 3).reshape(R * (CANVAS + pad), T * (CANVAS + pad))


def show_tile(ax, imgs, labels, title, context):
    ax.imshow(tile(imgs), cmap="gray", vmin=0, vmax=1)
    size = CANVAS + 1
    ax.set_yticks([(r + 0.5) * size for r in range(len(labels))], labels)
    ax.set_xticks([(t + 0.5) * size for t in range(imgs.size(1))], range(imgs.size(1)))
    ax.axvline(context * size - 0.5, color="red", lw=2)          # ここより右は観測を使わない想像
    ax.set(title=title, xlabel="t   (red line: observation ends / imagination begins)")


@torch.no_grad()
def visualize(model, history):
    model.eval()
    torch.manual_seed(1)
    env = ActionMovingMNIST(train=False)      # 学習に使っていない数字
    T, C = SEQ_LEN, CONTEXT

    # (2) 時刻ごとの KL：観測がどれだけ「予想外」だったか
    obs, actions = sample_batch(env, 200, T)
    _, _, prior, post = model.rssm.observe(model.encoder(obs), actions)
    kl_t = kl_gauss(*post, *prior).sum(-1).mean(0).cpu()       # (T,)

    # (3) 再構築と open-loop 予測：同じ行動列を与えて、正解と比べる
    obs, actions = sample_batch(env, 3, T)
    h, z, _, _ = model.rssm.observe(model.encoder(obs), actions)
    recon = torch.sigmoid(model.decoder(h, z))                 # 全フレーム観測（事後分布）
    pred = predict(model, obs, actions, C)                     # 最初の C フレームだけ観測
    rows2 = torch.stack([obs, recon, pred], dim=1).flatten(0, 1)
    labels2 = [f"{name} #{i}" for i in range(3) for name in ["truth", "recon", "predict"]]

    # (4) 行動を変えたら想像も変わるか：同じ文脈から、行動ごとに K ステップ想像する
    K = T - C
    env.reset(1)
    ctx_actions = random_actions(1, C)
    ctx_obs = env.rollout(ctx_actions)                         # (1, C, 1, H, W)
    cf_actions = torch.arange(ACTION_DIM)[:, None].repeat(1, K)  # (5, K)：行ごとに 1 つの行動を K 回
    env.digit, env.pos = env.digit.repeat(ACTION_DIM, 1, 1), env.pos.repeat(ACTION_DIM, 1)
    truth = torch.cat([ctx_obs.repeat(ACTION_DIM, 1, 1, 1, 1), env.rollout(cf_actions)], dim=1)
    acts = F.one_hot(torch.cat([ctx_actions.repeat(ACTION_DIM, 1), cf_actions], 1), ACTION_DIM).float()
    imagined = predict(model, truth.to(device), acts.to(device), C)
    rows3 = torch.stack([truth, imagined.cpu()], dim=1).flatten(0, 1)
    labels3 = [f"{name} [{a}]" for a in ACTIONS for name in ["truth", "imagine"]]

    fig, ax = plt.subplot_mosaic([["loss", "kl_t"], ["pred", "pred"], ["cf", "cf"]],
                                 figsize=(11, 18), height_ratios=[1, 2, 2.2])

    # (1) 損失
    ax["loss"].plot(history["recon"], label="reconstruction (BCE per frame)")
    ax["loss"].plot(history["kl"], label="KL(q || p) per frame")
    ax["loss"].axhline(FREE_NATS, color="gray", ls="--", label="free nats")
    ax["loss"].set(title="training loss", xlabel="iteration", yscale="log")
    ax["loss"].legend()

    # (2) 時刻ごとの KL
    ax["kl_t"].bar(range(T), kl_t)
    ax["kl_t"].set(title="KL(q(z_t|h_t,o_t) || p(z_t|h_t)) at each t (test)", xlabel="t", xticks=range(T))

    show_tile(ax["pred"], rows2, labels2,
              "recon: observe all frames / predict: observe first frames, then imagine with true actions", C)
    show_tile(ax["cf"], rows3, labels3,
              "same context, different action repeated: does imagination follow the action?", C)

    fig.tight_layout()
    fig.savefig(DIR / "rssm_result_2.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    model, history = train()
    visualize(model, history)
