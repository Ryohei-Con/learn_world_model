"""最小 VTA（Variational Temporal Abstraction）：壁に当たると色が変わるボールの動画から「場面の区切り」を学習する。

    python vta.py          # 学習して、結果を保存・表示する
    python vta.py --vis    # 学習済みの vta.pt を読み込んで、可視化だけする

データ：32x32 のキャンバスをボールが等速で動き、壁で跳ね返る。跳ね返るたびにボールの色が変わる。
       「同じ色の間」が 1 つの場面（セグメント）。VTA にはこの区切りを教えずに、動画だけを見せる。
モデル：VTA（Kim, Ahn & Bengio, 2019）の HRSSM（Hierarchical Recurrent State Space Model）。
       ・境界 m_t        ：フレーム t がセグメントの最後かどうか（0/1）
       ・抽象状態 z_t, c_t：セグメントごとに 1 回だけ更新される「場面」の状態（ここでは色を覚えてほしい）
       ・観測状態 s_t, h_t：毎フレーム更新される状態（ボールの位置・速度）
学習後、結果を vta_result.png / vta_loss.png に保存して表示する。数式による解説は README_vta.md を参照。
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence
import matplotlib.pyplot as plt

# ---- データ（色が変わるバウンドボール）
SIZE = 32           # キャンバスの一辺（ピクセル）
RADIUS = 3          # ボールの半径
SPEED = (1.5, 3.5)  # x, y それぞれの速さ（ピクセル/フレーム）の範囲
COLORS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1],
                   [1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=np.float32)   # 6 色。各チャネル 0/1 なので Bernoulli 尤度がそのまま使える

# ---- モデル
EMBED = 128         # エンコーダ出力 e_t の次元
HIDDEN = 128        # MLP の中間層、ψ^fwd / ψ^bwd（事後分布用の RNN）の次元
C_DIM = 128         # 抽象レベルの決定的状態 c_t（GRU の隠れ状態）
Z_DIM = 16          # 抽象レベルの確率的状態 z_t
H_DIM = 128         # 観測レベルの決定的状態 h_t（GRU の隠れ状態）
S_DIM = 16          # 観測レベルの確率的状態 s_t
FEAT = H_DIM + S_DIM  # デコーダと境界 prior に渡す特徴 (h_t, s_t)
MIN_STD = 0.1       # ガウス分布の標準偏差の下限

# ---- 境界の制約（自明な解 = 「区切りなし」「毎フレーム区切り」を防ぐ）
MAX_SEG_LEN = 10    # 1 セグメントの最大長 L_max。超えそうなら m_t = 1 を強制
MAX_SEG_NUM = 6     # 1 系列のセグメント数の上限 N_max。達したら m_t = 0 を強制
BIG = 20.0          # 強制するときに logit を ±BIG に置き換える
TAU = 0.5           # Gumbel-Sigmoid（binary concrete）の温度

# ---- 学習
BATCH = 64
SEQ_LEN = 20        # 系列長 T
ITERS = 100_000     # RTX 5090 で 1 時間前後の想定
LR = 5e-4
GRAD_CLIP = 100.0
CONTEXT = 8         # 可視化：最初の何フレームを観測してから想像を始めるか

DIR = Path(__file__).parent
device = "cuda" if torch.cuda.is_available() else "cpu"


# ================================================================ データ

def sample_batch(batch, T=SEQ_LEN, rng=np.random):
    """色が変わるバウンドボールの動画を作る。

    返り値
      frames : (B, T, 3, SIZE, SIZE)  0/1 の画像
      bounce : (B, T)                 1 = フレーム t が今の色の最後（= 真の境界。学習には使わない、答え合わせ用）
    """
    lo, hi = RADIUS, SIZE - 1 - RADIUS
    pos = rng.uniform(lo, hi, (batch, 2))
    vel = rng.uniform(*SPEED, (batch, 2)) * rng.choice([-1, 1], (batch, 2))
    col = rng.randint(len(COLORS), size=batch)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]

    frames = np.zeros((batch, T, 3, SIZE, SIZE), dtype=np.float32)
    bounce = np.zeros((batch, T), dtype=np.float32)
    for t in range(T):
        disk = (xx - pos[:, 0, None, None]) ** 2 + (yy - pos[:, 1, None, None]) ** 2 <= RADIUS ** 2   # (B, H, W)
        frames[:, t] = disk[:, None] * COLORS[col][:, :, None, None]

        pos = pos + vel
        hit = np.zeros(batch, dtype=bool)
        for d in range(2):                               # 壁で鏡のように折り返す
            out_lo, out_hi = pos[:, d] < lo, pos[:, d] > hi
            pos[:, d] = np.where(out_lo, 2 * lo - pos[:, d], np.where(out_hi, 2 * hi - pos[:, d], pos[:, d]))
            vel[:, d] = np.where(out_lo | out_hi, -vel[:, d], vel[:, d])
            hit |= out_lo | out_hi
        new_col = (col + rng.randint(1, len(COLORS), size=batch)) % len(COLORS)   # 今と違う色
        col = np.where(hit, new_col, col)
        bounce[:, t] = hit
    return torch.from_numpy(frames), bounce


# ================================================================ ネットワークの部品

class Encoder(nn.Module):
    """x_t -> e_t。(..., 3, 32, 32) -> (..., EMBED)"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ELU(),         # 16x16
            nn.Conv2d(32, 64, 4, 2, 1), nn.ELU(),        # 8x8
            nn.Conv2d(64, 128, 4, 2, 1), nn.ELU(),       # 4x4
            nn.Flatten(), nn.Linear(128 * 4 * 4, EMBED))

    def forward(self, x):
        lead = x.shape[:-3]
        return self.net(x.reshape(-1, 3, SIZE, SIZE)).reshape(*lead, EMBED)


class Decoder(nn.Module):
    """(h_t, s_t) -> p(x_t | s_t) の logit。(..., FEAT) -> (..., 3, 32, 32)"""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(FEAT, 128 * 4 * 4)
        self.net = nn.Sequential(
            nn.ELU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ELU(),   # 8x8
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ELU(),    # 16x16
            nn.ConvTranspose2d(32, 3, 4, 2, 1))               # 32x32

    def forward(self, f):
        lead = f.shape[:-1]
        x = self.net(self.fc(f.reshape(-1, FEAT)).reshape(-1, 128, 4, 4))
        return x.reshape(*lead, 3, SIZE, SIZE)


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, HIDDEN), nn.ELU(), nn.Linear(HIDDEN, o))


def gaussian(x):
    """MLP の出力 (..., 2D) を平均と標準偏差に分けて、対角ガウス分布にする"""
    mean, std = x.chunk(2, -1)
    return Normal(mean, F.softplus(std) + MIN_STD)


def kl_bernoulli(logit_q, logit_p):
    """KL( Bern(sigmoid(logit_q)) || Bern(sigmoid(logit_p)) )"""
    q = torch.sigmoid(logit_q)
    return (q * (F.logsigmoid(logit_q) - F.logsigmoid(logit_p))
            + (1 - q) * (F.logsigmoid(-logit_q) - F.logsigmoid(-logit_p)))


def constrain(logit, seg_len, seg_num=None):
    """境界の制約。今のセグメントが L_max に達したら m=1 を、セグメント数が N_max に達したら m=0 を強制する。"""
    logit = torch.where(seg_len >= MAX_SEG_LEN, torch.full_like(logit, BIG), logit)
    if seg_num is not None:                              # N_max を優先（両方に当てはまるときは区切らない）
        logit = torch.where(seg_num >= MAX_SEG_NUM, torch.full_like(logit, -BIG), logit)
    return logit


def sample_boundary(logit):
    """Gumbel-Sigmoid + straight-through。前向きは 0/1、逆向きは連続緩和の勾配を流す。"""
    u = torch.rand_like(logit).clamp(1e-6, 1 - 1e-6)
    soft = torch.sigmoid((logit + torch.log(u) - torch.log(1 - u)) / TAU)
    hard = (soft > 0.5).float()
    return hard + soft - soft.detach()


# ================================================================ VTA（HRSSM）

class VTA(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.dec = Decoder()
        # 境界: 事後 q(m_t | x_{1:T}) は時間方向の 1D 畳み込み（前後のフレームを見る）、事前 p(m_t | s_t) は MLP
        self.post_m = nn.Sequential(
            nn.Conv1d(EMBED, HIDDEN, 3, padding=1), nn.ELU(),
            nn.Conv1d(HIDDEN, HIDDEN, 3, padding=1), nn.ELU(),
            nn.Conv1d(HIDDEN, 1, 1))
        self.prior_m = mlp(FEAT, 1)
        # 抽象レベル: c_t = GRU(z_{t-1}, c_{t-1}),  p(z_t | c_t),  q(z_t | ψ^fwd_{t-1}, ψ^bwd_t)
        self.abs_rnn = nn.GRUCell(Z_DIM, C_DIM)
        self.prior_z = mlp(C_DIM, 2 * Z_DIM)
        self.fwd_rnn = nn.GRUCell(EMBED, HIDDEN)         # ψ^fwd: これまでの全フレームの要約
        self.bwd_rnn = nn.GRUCell(EMBED, HIDDEN)         # ψ^bwd: 今のセグメントの（今以降の）フレームの要約
        self.post_z = mlp(2 * HIDDEN, 2 * Z_DIM)
        # 観測レベル: h_t = GRU([s_{t-1}, z_t], h_{t-1}) または init(z_t),  p(s_t | h_t),  q(s_t | h_t, x_t)
        self.obs_rnn = nn.GRUCell(S_DIM + Z_DIM, H_DIM)
        self.init_h = nn.Sequential(nn.Linear(Z_DIM, H_DIM), nn.Tanh())
        self.prior_s = mlp(H_DIM, 2 * S_DIM)
        self.post_s = mlp(H_DIM + EMBED, 2 * S_DIM)

    def infer_boundaries(self, e):
        """q(m_{1:T} | x_{1:T}) から境界をサンプルする。制約があるので 1 ステップずつ。"""
        B, T, _ = e.shape
        logits_all = self.post_m(e.transpose(1, 2)).squeeze(1)   # (B, T)
        seg_len = torch.zeros(B, device=e.device)        # 今のセグメントの長さ
        seg_num = torch.ones(B, device=e.device)         # 今のセグメントが何番目か
        ms, logits = [], []
        for t in range(T):
            seg_len = seg_len + 1
            logit = constrain(logits_all[:, t], seg_len, seg_num)
            m = sample_boundary(logit)
            ms.append(m)
            logits.append(logit)
            seg_len = seg_len * (1 - m.detach())         # 区切ったら長さをリセット
            seg_num = seg_num + m.detach()
        return torch.stack(ms, 1), torch.stack(logits, 1), seg_len

    def observe(self, x):
        """動画 x (B, T, 3, H, W) を事後分布で読む。ELBO の各項と、最後の状態を返す。"""
        B, T = x.shape[:2]
        e = self.enc(x)                                  # (B, T, EMBED)

        # (1) 境界 m_{1:T} を先に全部決める
        m, logit_qm, seg_len = self.infer_boundaries(e)

        # (2) z の事後分布に使う 2 つの RNN
        #     ψ^bwd_t: 後ろから読み、x_t がセグメントの最後 (m_t = 1) ならそこで記憶を消す
        #              -> 「今のセグメントの x_t 以降」だけの要約になる
        bwd = [None] * T
        hb = e.new_zeros(B, HIDDEN)
        for t in reversed(range(T)):
            hb = hb * (1 - m[:, t:t + 1])
            hb = self.bwd_rnn(e[:, t], hb)
            bwd[t] = hb
        #     ψ^fwd_{t-1}: x_{<t} の要約（これまでのセグメントの文脈）
        fwd = []
        hf = e.new_zeros(B, HIDDEN)
        for t in range(T):
            fwd.append(hf)
            hf = self.fwd_rnn(e[:, t], hf)

        # (3) 状態を前から順に作る
        z, c = e.new_zeros(B, Z_DIM), e.new_zeros(B, C_DIM)
        s, h = e.new_zeros(B, S_DIM), e.new_zeros(B, H_DIM)
        feats, kl_z, kl_s = [], 0, 0
        for t in range(T):
            mp = e.new_ones(B, 1) if t == 0 else m[:, t - 1:t]   # m_{t-1}: 1 なら t から新しいセグメント

            # 抽象レベル: m_{t-1}=1 なら UPDATE（新しい z を引く）、0 なら COPY（z をそのまま使う）
            c_new = self.abs_rnn(z, c)
            pz = gaussian(self.prior_z(c_new))
            qz = gaussian(self.post_z(torch.cat([fwd[t], bwd[t]], -1)))
            z = mp * qz.rsample() + (1 - mp) * z
            c = mp * c_new + (1 - mp) * c
            kl_z = kl_z + mp.squeeze(1) * kl_divergence(qz, pz).sum(-1)   # z を引いたときだけ KL を払う

            # 観測レベル: m_{t-1}=1 なら INIT（z から h を作り直す）、0 なら UPDATE（RNN で 1 ステップ進める）
            h = mp * self.init_h(z) + (1 - mp) * self.obs_rnn(torch.cat([s, z], -1), h)
            ps = gaussian(self.prior_s(h))
            qs = gaussian(self.post_s(torch.cat([h, e[:, t]], -1)))
            s = qs.rsample()
            kl_s = kl_s + kl_divergence(qs, ps).sum(-1)

            feats.append(torch.cat([h, s], -1))
        feats = torch.stack(feats, 1)                    # (B, T, FEAT)

        logit_pm = self.prior_m(feats).squeeze(-1)       # p(m_t | s_t)
        kl_m = kl_bernoulli(logit_qm, logit_pm).sum(1)
        state = dict(z=z, c=c, s=s, h=h, m=m[:, -1:], seg_len=seg_len)
        return dict(feats=feats, m=m, kl_z=kl_z, kl_s=kl_s, kl_m=kl_m, state=state)

    def loss(self, x):
        out = self.observe(x)
        recon = F.binary_cross_entropy_with_logits(self.dec(out["feats"]), x, reduction="none")
        recon = recon.sum([2, 3, 4]).sum(1)              # -log p(x_{1:T} | s_{1:T})
        elbo_terms = dict(recon=recon.mean(), kl_z=out["kl_z"].mean(),
                          kl_s=out["kl_s"].mean(), kl_m=out["kl_m"].mean())
        loss = sum(elbo_terms.values())                  # = -ELBO（系列あたり）
        elbo_terms["n_seg"] = 1 + out["m"][:, :-1].detach().sum(1).mean()
        return loss, elbo_terms

    @torch.no_grad()
    def imagine(self, state, horizon):
        """事前分布だけで未来を生成する（境界 m も p(m_t | s_t) から自分で決める）。"""
        z, c, s, h, mp, seg_len = (state[k] for k in ("z", "c", "s", "h", "m", "seg_len"))
        feats, ms = [], []
        for _ in range(horizon):
            c_new = self.abs_rnn(z, c)
            z = mp * gaussian(self.prior_z(c_new)).sample() + (1 - mp) * z
            c = mp * c_new + (1 - mp) * c
            h = mp * self.init_h(z) + (1 - mp) * self.obs_rnn(torch.cat([s, z], -1), h)
            s = gaussian(self.prior_s(h)).sample()
            f = torch.cat([h, s], -1)

            seg_len = seg_len + 1
            logit = constrain(self.prior_m(f).squeeze(-1), seg_len)
            m = torch.bernoulli(torch.sigmoid(logit))
            seg_len = seg_len * (1 - m)
            mp = m[:, None]
            feats.append(f)
            ms.append(m)
        return torch.sigmoid(self.dec(torch.stack(feats, 1))), torch.stack(ms, 1)

    @torch.no_grad()
    def imagine_jumpy(self, state, n_segments):
        """抽象レベルだけを進める「ジャンプする想像」。1 ステップ = 1 セグメント。各セグメントの最初のフレームだけ描く。"""
        z, c = state["z"], state["c"]
        frames = []
        for _ in range(n_segments):
            c = self.abs_rnn(z, c)
            z = gaussian(self.prior_z(c)).sample()
            h = self.init_h(z)
            s = gaussian(self.prior_s(h)).mean
            frames.append(torch.sigmoid(self.dec(torch.cat([h, s], -1))))
        return torch.stack(frames, 1)


# ================================================================ 学習

def train():
    torch.manual_seed(0)
    np.random.seed(0)
    model = VTA().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    history = {k: [] for k in ("recon", "kl_z", "kl_s", "kl_m", "n_seg")}

    for it in range(1, ITERS + 1):
        x, _ = sample_batch(BATCH)
        loss, terms = model.loss(x.to(device))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()

        for k, v in terms.items():
            history[k].append(v.item())
        if it % 100 == 0:
            print(f"iter {it:6d} | " + " | ".join(f"{k} {np.mean(history[k][-100:]):7.2f}" for k in history))
        if it % 5000 == 0:
            torch.save({"model": model.state_dict(), "history": history}, DIR / "vta.pt")
    return model, history


# ================================================================ 可視化

def strip(frames, marks=None, pad=2):
    """(T, 3, H, W) を横に並べた 1 枚の画像にする。marks[t] = 1 のフレームは赤枠（= セグメントの最後）。"""
    T = len(frames)
    out = np.ones((SIZE + 2 * pad, T * (SIZE + 2 * pad), 3))
    for t in range(T):
        x0 = t * (SIZE + 2 * pad)
        if marks is not None and marks[t] > 0.5:
            out[:, x0:x0 + SIZE + 2 * pad] = (1, 0, 0)
        out[pad:pad + SIZE, x0 + pad:x0 + pad + SIZE] = frames[t].transpose(1, 2, 0)
    return out


def boundary_scores(m, gt, tol=1):
    """推論した境界と真の境界の precision / recall（±tol フレームのずれは許す）"""
    def dilate(a):
        out = a.copy()
        for k in range(1, tol + 1):
            out[:, k:] |= a[:, :-k]
            out[:, :-k] |= a[:, k:]
        return out
    m, gt = m[:, :-1].astype(bool), gt[:, :-1].astype(bool)    # 最後のフレームの境界は意味がないので除く
    precision = (m & dilate(gt)).sum() / max(m.sum(), 1)
    recall = (gt & dilate(m)).sum() / max(gt.sum(), 1)
    return precision, recall


@torch.no_grad()
def visualize(model, history, n_show=3):
    model.eval()
    rng = np.random.RandomState(1)

    # (a) 境界の推論の精度
    x, gt = sample_batch(256, rng=rng)
    out = model.observe(x.to(device))
    m = out["m"].cpu().numpy()
    p, r = boundary_scores(m, gt)
    print(f"境界の推論: precision {p:.2f} | recall {r:.2f}（±1 フレームまで許容）")

    # (b) 再構成、(c) 事前分布による未来の予測、(d) ジャンプする想像
    recon = torch.sigmoid(model.dec(out["feats"][:n_show])).cpu().numpy()
    ctx = model.observe(x[:n_show, :CONTEXT].to(device))
    pred, pred_m = model.imagine(ctx["state"], SEQ_LEN - CONTEXT)
    ctx_recon = torch.sigmoid(model.dec(ctx["feats"])).cpu().numpy()
    pred = np.concatenate([ctx_recon, pred.cpu().numpy()], 1)
    pred_m = np.concatenate([ctx["m"].cpu().numpy(), pred_m.cpu().numpy()], 1)
    jumpy = model.imagine_jumpy(ctx["state"], 10).cpu().numpy()

    x = x.numpy()
    rows = []
    for i in range(n_show):
        rows += [(strip(x[i], gt[i]), f"#{i} 正解（赤枠 = 色が変わる直前 = 真の境界）"),
                 (strip(recon[i], m[i]), f"#{i} 再構成（赤枠 = VTA が推論した境界 m_t = 1）"),
                 (strip(pred[i], pred_m[i]), f"#{i} 最初の {CONTEXT} フレームだけ見て、残りを事前分布で想像"),
                 (strip(jumpy[i]), f"#{i} ジャンプする想像（抽象状態 z だけを 10 セグメント分進める）")]
    plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "Hiragino Sans", "DejaVu Sans"]
    fig, axes = plt.subplots(len(rows), 1, figsize=(14, 1.25 * len(rows)))
    for ax, (img, title) in zip(axes, rows):
        ax.imshow(img)
        ax.set_title(title, fontsize=9, loc="left")
        ax.axis("off")
    for i in range(n_show):                              # 想像の行に、文脈と想像の境目の線を引く
        axes[4 * i + 2].axvline(CONTEXT * (SIZE + 4) - 0.5, color="k", lw=2)
    fig.tight_layout()
    fig.savefig(DIR / "vta_result.png", dpi=120)

    # (e) 学習曲線
    fig, axes = plt.subplots(1, 5, figsize=(18, 3))
    for ax, k in zip(axes, history):
        v = np.array(history[k])
        w = min(200, len(v))
        ax.plot(np.convolve(v, np.ones(w) / w, mode="valid"))
        ax.set_title(k)
        ax.set_xlabel("iter")
    fig.tight_layout()
    fig.savefig(DIR / "vta_loss.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    if "--vis" in sys.argv:
        ckpt = torch.load(DIR / "vta.pt", map_location=device)
        model = VTA().to(device)
        model.load_state_dict(ckpt["model"])
        history = ckpt["history"]
    else:
        model, history = train()
    visualize(model, history)
