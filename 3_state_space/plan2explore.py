"""最小 Plan2Explore（世界モデルは DreamerV3）：点質量の 2D 迷路を報酬なしで探索し、あとから与えたゴールへ zero-shot で向かう。

    python plan2explore.py

環境：連続座標の 2D 迷路。点質量に 5 種類の力 {none, up, down, left, right} を加えて動かす。観測は (x, y, vx, vy)。
フェーズ 1（探索）：外部報酬なし。世界モデルと「1 ステップ予測器のアンサンブル」を学習し、
                    アンサンブルの意見の食い違い（disagreement）を内発的報酬にして、想像の中で探索方策を学習する。
フェーズ 2（適応）：ゴールを与え、集めたデータに報酬ラベルを付けて報酬予測器を学習し、想像の中でタスク方策を学習する。
                    環境での追加のデータ収集なし（zero-shot）でタスク方策を評価する。
結果は plan2explore_result.png に保存して表示する。数式による解説は README_p2e.md を参照。
"""
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# ---- 環境
MAZE = [            # '#' = 壁, 'S' = スタート。1 文字 = 1 セル（一辺 1 の正方形）
    "###########",
    "#S..#.....#",
    "#.#.#.###.#",
    "#.#...#...#",
    "#.#####.###",
    "#...#...#.#",
    "###.#.###.#",
    "#...#.....#",
    "#.#####.#.#",
    "#.......#.#",
    "###########",
]
ACTIONS = ["none", "up", "down", "left", "right"]
ACTION_DIM = len(ACTIONS)
ACCEL = 0.08        # 1 ステップに加わる速度の変化
DAMPING = 0.75      # 速度の減衰（摩擦）。最高速度は ACCEL / (1 - DAMPING) = 0.32 セル/ステップ
FORCE = np.array([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]]) * ACCEL   # 各行動の (dvx, dvy)。y は下向きが正（行番号）
MAX_SPEED = ACCEL / (1 - DAMPING)
EP_LEN = 200        # 1 エピソードのステップ数（毎回スタートに戻る。終端はない）
OBS_DIM = 4         # (x, y, vx, vy)
GOALS = [(5, 3), (1, 9), (9, 9)]   # zero-shot で与えるゴールのセル (列, 行)。スタートから最短 5, 12, 24 セル

# ---- 世界モデル（DreamerV3）
DETER = 128         # 決定的状態 h_t の次元
GROUPS = 8          # 確率的状態 z_t = GROUPS 個のカテゴリカル変数（DreamerV3 は 32）
CLASSES = 8         # 各カテゴリカル変数のクラス数（DreamerV3 は 32）
STOCH = GROUPS * CLASSES
FEAT = DETER + STOCH            # 状態 s_t = (h_t, z_t) を並べたベクトルの次元
HIDDEN = 128
EMBED = 64          # エンコーダ出力 e_t の次元
UNIMIX = 0.01       # カテゴリカル分布に 1% の一様分布を混ぜる（確率 0 を防ぐ）
FREE_BITS = 1.0     # KL がこの値を下回ったら KL の勾配を止める
BETA_PRED, BETA_DYN, BETA_REP = 1.0, 0.5, 0.1   # 予測損失、dynamics 損失、representation 損失の重み
NUM_BINS = 255      # twohot 分布のビンの数

# ---- Plan2Explore
ENSEMBLE = 5        # 1 ステップ予測器の数 K
INTR_SCALE = 100.0  # 内発的報酬の係数（分散は 1e-3 程度と小さく、そのままではエントロピー正則化に負ける。README 9 節）

# ---- Actor-Critic（DreamerV3）
HORIZON = 15        # 想像する長さ H
GAMMA = 0.99
LAMBDA = 0.95       # λ-return
ENTROPY = 3e-4      # エントロピー正則化の係数 η
SLOW_DECAY = 0.98   # slow critic（critic の指数移動平均）の減衰率
SLOW_REG = 1.0      # critic を slow critic に近づける正則化の重み
RET_DECAY = 0.99    # リターンのスケール S の指数移動平均の減衰率

# ---- 学習
BATCH = 16
SEQ_LEN = 32
LR_WM, LR_ENS, LR_AC = 6e-4, 6e-4, 2e-4
GRAD_CLIP = 100.0
PREFILL = 1000      # 最初にランダム行動で集めるステップ数
EXPL_STEPS = 15000  # 探索フェーズで環境を動かす総ステップ数（PREFILL を含む）
TRAIN_EVERY = 5     # 環境 TRAIN_EVERY ステップごとに 1 回学習する
ADAPT_ITERS = 500   # 適応フェーズの学習回数（ゴール 1 つあたり）

DIR = Path(__file__).parent
device = "cuda" if torch.cuda.is_available() else "cpu"
BINS = torch.linspace(-20, 20, NUM_BINS, device=device)   # twohot のビン（symlog 空間で等間隔）
torch.distributions.Distribution.set_default_validate_args(False)   # 引数チェックを省いて少し速くする


# ================================================================ 環境

class PointMaze:
    """2D 迷路の中の点質量。行動で力を加え、速度と位置が変わる。壁にぶつかるとその軸の速度は 0 になる"""

    def __init__(self):
        self.wall = np.array([[ch == "#" for ch in row] for row in MAZE])
        self.H, self.W = self.wall.shape
        r, c = [(r, c) for r, row in enumerate(MAZE) for c, ch in enumerate(row) if ch == "S"][0]
        self.start = np.array([c + 0.5, r + 0.5])          # セルの中心
        self.n_free = int((~self.wall).sum())

    def reset(self):
        self.pos, self.vel = self.start.copy(), np.zeros(2)
        return self.obs()

    def step(self, action):
        self.vel = DAMPING * self.vel + FORCE[action]
        for i in range(2):                  # x と y を別々に動かし、壁に入るならその軸は動かさない
            new = self.pos.copy()
            new[i] += self.vel[i]
            if self.wall[int(new[1]), int(new[0])]:
                self.vel[i] = 0.0
            else:
                self.pos = new
        return self.obs()

    def obs(self):
        """観測 = (位置, 速度) を [-1, 1] 程度に正規化したもの"""
        size = np.array([self.W, self.H])
        return np.concatenate([self.pos / size * 2 - 1, self.vel / MAX_SPEED]).astype(np.float32)


def goal_reward(pos, goal):
    """ゴールのセルにいれば 1、いなければ 0（タスク報酬。探索中は使わない）。pos: (..., 2) の (x, y)"""
    pos = torch.as_tensor(pos)
    return ((pos[..., 0].floor() == goal[0]) & (pos[..., 1].floor() == goal[1])).float()


def coverage(env, pos):
    """訪れた自由セルの割合（探索の広さ）"""
    return len(set(map(tuple, np.floor(pos).astype(int)))) / env.n_free


class Replay:
    """エピソードを丸ごと保存し、長さ T の部分系列をランダムに切り出す"""

    def __init__(self):
        self.episodes = []                  # (obs (EP_LEN, 4), act (EP_LEN, A), pos (EP_LEN, 2)) のリスト

    def add(self, episode):
        self.episodes.append(episode)

    def sample(self, batch, T):
        out = []
        for _ in range(batch):
            ep = self.episodes[np.random.randint(len(self.episodes))]
            t = np.random.randint(EP_LEN - T + 1)
            out.append([x[t:t + T] for x in ep])
        return [torch.as_tensor(np.stack(x), device=device) for x in zip(*out)]   # obs, act, pos

    def positions(self):
        return np.concatenate([ep[2] for ep in self.episodes])


# ================================================================ DreamerV3 の部品

def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


def twohot(y):
    """スカラー y（symlog 空間）を、両隣の 2 つのビンに重みを分けた分布 (..., NUM_BINS) にする"""
    y = y.clamp(BINS[0], BINS[-1])
    hi = torch.searchsorted(BINS, y.contiguous(), right=True).clamp(1, NUM_BINS - 1)   # BINS[hi-1] <= y < BINS[hi]
    lo = hi - 1
    w_hi = (y - BINS[lo]) / (BINS[hi] - BINS[lo])
    return F.one_hot(lo, NUM_BINS) * (1 - w_hi)[..., None] + F.one_hot(hi, NUM_BINS) * w_hi[..., None]


def twohot_loss(logits, target):
    """負の対数尤度 -Σ_i twohot(symlog(y))_i log softmax(logits)_i"""
    return -(twohot(symlog(target)) * F.log_softmax(logits, -1)).sum(-1)


def twohot_mean(logits):
    """予測値 ŷ = symexp(Σ_i softmax(logits)_i b_i)"""
    return symexp((F.softmax(logits, -1) * BINS).sum(-1))


def mlp(i, o, layers=2, zero_init=False):
    """Linear → LayerNorm → SiLU を layers 回、最後に Linear（DreamerV3 の MLP）"""
    net = []
    for _ in range(layers):
        net += [nn.Linear(i, HIDDEN), nn.LayerNorm(HIDDEN), nn.SiLU()]
        i = HIDDEN
    net.append(nn.Linear(i, o))
    if zero_init:                         # 報酬と critic の出力層は 0 初期化（最初の予測を 0 にする）
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
    return nn.Sequential(*net)


def update(opt, loss):
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], GRAD_CLIP)
    opt.step()


# ================================================================ 世界モデル

class RSSM(nn.Module):
    """状態 s_t = (h_t, z_t)。z_t は GROUPS 個の CLASSES クラスのカテゴリカル変数（one-hot を並べたもの）

        決定的遷移   h_t = f(h_{t-1}, z_{t-1}, a_{t-1})        （GRU）
        事前分布     p(z_t | h_t)                                観測を見ない「予測」
        事後分布     q(z_t | h_t, e_t)                           観測を見た「推論」
    """

    def __init__(self):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(STOCH + ACTION_DIM, HIDDEN), nn.LayerNorm(HIDDEN), nn.SiLU())
        self.gru = nn.GRUCell(HIDDEN, DETER)
        self.prior_net = mlp(DETER, STOCH, layers=1)
        self.post_net = mlp(DETER + EMBED, STOCH, layers=1)

    def init_state(self, batch):
        return torch.zeros(batch, DETER, device=device), torch.zeros(batch, STOCH, device=device)

    @staticmethod
    def probs(logits):
        """(..., STOCH) のロジット → (..., GROUPS, CLASSES) の確率。1% の一様分布を混ぜる（unimix）"""
        p = F.softmax(logits.view(*logits.shape[:-1], GROUPS, CLASSES), -1)
        return (1 - UNIMIX) * p + UNIMIX / CLASSES

    @staticmethod
    def sample(probs):
        """one-hot をサンプルし、straight-through 推定で probs に勾配を流す → (..., STOCH)"""
        onehot = torch.distributions.OneHotCategorical(probs=probs).sample()
        return (onehot + probs - probs.detach()).flatten(-2)

    def img_step(self, h, z, a):
        """観測なしで 1 ステップ進む（想像）。h_t と事前分布 p(z_t | h_t) の確率を返す"""
        h = self.gru(self.inp(torch.cat([z, a], -1)), h)
        return h, self.probs(self.prior_net(h))

    def obs_step(self, h, z, a, e):
        """観測 e_t を見て 1 ステップ進む（推論）"""
        h, prior = self.img_step(h, z, a)
        post = self.probs(self.post_net(torch.cat([h, e], -1)))
        return h, self.sample(post), prior, post

    def observe(self, embeds, actions):
        """観測列から状態列を推論する。embeds: (B, T, EMBED), actions: (B, T, A)。actions[:, t] = a_{t-1}"""
        h, z = self.init_state(embeds.size(0))
        outs = []
        for t in range(embeds.size(1)):
            h, z, prior, post = self.obs_step(h, z, actions[:, t], embeds[:, t])
            outs.append((h, z, prior, post))
        return [torch.stack(x, 1) for x in zip(*outs)]          # h, z, prior, post


def kl_cat(p, q):
    """KL(p || q)。(..., GROUPS, CLASSES) → (...)：クラスで和、変数（GROUPS）でも和"""
    return (p * (p.log() - q.log())).sum((-2, -1))


class WorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = mlp(OBS_DIM, EMBED)
        self.rssm = RSSM()
        self.decoder = mlp(FEAT, OBS_DIM)         # symlog(o_t) を予測する

    def embed(self, obs):
        return self.encoder(symlog(obs))

    def loss(self, obs, actions):
        """L = β_pred L_pred + β_dyn L_dyn + β_rep L_rep（探索中は報酬がないので L_pred は観測の再構築だけ）"""
        e = self.embed(obs)
        h, z, prior, post = self.rssm.observe(e, actions)
        recon = 0.5 * ((self.decoder(torch.cat([h, z], -1)) - symlog(obs)) ** 2).sum(-1).mean()
        dyn = kl_cat(post.detach(), prior).clamp(min=FREE_BITS).mean()   # 事前分布を事後分布に近づける
        rep = kl_cat(post, prior.detach()).clamp(min=FREE_BITS).mean()   # 事後分布を事前分布に近づける
        loss = BETA_PRED * recon + BETA_DYN * dyn + BETA_REP * rep
        return loss, (h, z, e), {"recon": recon.item(), "kl": kl_cat(post, prior).mean().item()}


# ================================================================ Plan2Explore：1 ステップ予測器のアンサンブル

class Ensemble(nn.Module):
    """K 個の MLP がそれぞれ (s_t, a_t) から次の埋め込み e_{t+1} を予測する。その分散が内発的報酬"""

    def __init__(self):
        super().__init__()
        self.nets = nn.ModuleList(mlp(FEAT + ACTION_DIM, EMBED) for _ in range(ENSEMBLE))

    def forward(self, feat, a):
        x = torch.cat([feat, a], -1)
        return torch.stack([net(x) for net in self.nets])        # (K, ..., EMBED)

    def loss(self, feat, actions, e):
        """feat[:, t] = s_t, actions[:, t] = a_{t-1}, e[:, t] = e_t なので、(s_t, a_t) → e_{t+1} は 1 つずらして対応させる"""
        pred = self(feat[:, :-1], actions[:, 1:])
        return ((pred - e[:, 1:]) ** 2).sum(-1).mean()

    def disagreement(self, feat, a):
        """内発的報酬 r^intr(s_t, a_t) = アンサンブルの予測の分散（K-1 で割る不偏分散）を出力次元で平均"""
        pred = self(feat, a)                                     # (K, ..., EMBED)
        var = ((pred - pred.mean(0)) ** 2).sum(0) / (ENSEMBLE - 1)
        return var.mean(-1)


# ================================================================ Actor-Critic（想像の中で学習する）

class ActorCritic(nn.Module):
    """方策 π(a_t | s_t) と価値 v(s_t)。報酬関数 reward_fn を差し替えるだけで、探索用にもタスク用にもなる"""

    def __init__(self):
        super().__init__()
        self.actor = mlp(FEAT, ACTION_DIM)
        self.critic = mlp(FEAT, NUM_BINS, zero_init=True)
        self.slow_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.ret_scale = 0.0                                   # リターンのスケール S（5%〜95% 分位点の幅の移動平均）
        self.opt = torch.optim.Adam([*self.actor.parameters(), *self.critic.parameters()], lr=LR_AC)

    def policy(self, feat):
        p = F.softmax(self.actor(feat), -1)
        return torch.distributions.Categorical(probs=(1 - UNIMIX) * p + UNIMIX / ACTION_DIM)

    def update(self, wm, start, reward_fn):
        """start: (N, FEAT) 想像を始める状態。reward_fn(s_t, a_t, s_{t+1}) → r_t"""
        # (1) 想像：世界モデルの中で方策を H ステップ動かす（世界モデルには勾配を流さない）
        with torch.no_grad():
            h, z = start.split([DETER, STOCH], -1)
            feats, acts = [start], []
            for _ in range(HORIZON):
                a = self.policy(feats[-1]).sample()
                h, prior = wm.rssm.img_step(h, z, F.one_hot(a, ACTION_DIM).float())
                z = wm.rssm.sample(prior)
                feats.append(torch.cat([h, z], -1))
                acts.append(a)
            feats, acts = torch.stack(feats), torch.stack(acts)          # (H+1, N, FEAT), (H, N)
            rewards = reward_fn(feats[:-1], F.one_hot(acts, ACTION_DIM).float(), feats[1:])   # (H, N)

            # (2) λ-return：R_t = r_t + γ((1-λ) v(s_{t+1}) + λ R_{t+1}),  R_H = v(s_H)
            values = twohot_mean(self.critic(feats))                     # (H+1, N)
            ret = [values[-1]]
            for t in reversed(range(HORIZON)):
                ret.append(rewards[t] + GAMMA * ((1 - LAMBDA) * values[t + 1] + LAMBDA * ret[-1]))
            ret = torch.stack(ret[::-1])[:-1]                            # (H, N)

            # (3) リターンの正規化：advantage を max(1, S) で割る
            spread = (torch.quantile(ret, 0.95) - torch.quantile(ret, 0.05)).item()
            self.ret_scale = RET_DECAY * self.ret_scale + (1 - RET_DECAY) * spread
            adv = (ret - values[:-1]) / max(1.0, self.ret_scale)

        # (4) actor：REINFORCE + エントロピー正則化
        pi = self.policy(feats[:-1])
        actor_loss = -(pi.log_prob(acts) * adv).mean() - ENTROPY * pi.entropy().mean()

        # (5) critic：λ-return を twohot で回帰 + slow critic の出力に近づける正則化
        logits = self.critic(feats[:-1])
        with torch.no_grad():
            slow = twohot_mean(self.slow_critic(feats[:-1]))
        critic_loss = (twohot_loss(logits, ret) + SLOW_REG * twohot_loss(logits, slow)).mean()

        update(self.opt, actor_loss + critic_loss)
        for p, sp in zip(self.critic.parameters(), self.slow_critic.parameters()):
            sp.data.lerp_(p.data, 1 - SLOW_DECAY)                        # slow ← 0.98 slow + 0.02 critic
        return {"reward": rewards.mean().item(), "return": ret.mean().item(), "entropy": pi.entropy().mean().item()}


# ================================================================ 環境とのやりとり

@torch.no_grad()
def run_episode(env, wm=None, agent=None, greedy=False):
    """1 エピソード走らせる。agent=None ならランダム行動。

    返り値 (obs, act, pos)：act[t] は obs[t] の直前の行動 a_{t-1}（t=0 はゼロベクトル）。pos は真の位置（可視化と報酬ラベル用）
    """
    obs = env.reset()
    a_prev = torch.zeros(1, ACTION_DIM, device=device)
    if agent is not None:
        h, z = wm.rssm.init_state(1)
    O, A, P = [], [], []
    for _ in range(EP_LEN):
        O.append(obs)
        A.append(a_prev[0].cpu().numpy())
        P.append(env.pos.copy())
        if agent is None:
            a = np.random.randint(ACTION_DIM)
        else:                                       # 観測でフィルタリングした状態 s_t から行動を選ぶ
            e = wm.embed(torch.as_tensor(obs, device=device)[None])
            h, z, _, _ = wm.rssm.obs_step(h, z, a_prev, e)
            pi = agent.policy(torch.cat([h, z], -1))
            a = (pi.probs.argmax(-1) if greedy else pi.sample()).item()
        obs = env.step(a)
        a_prev = F.one_hot(torch.tensor([a], device=device), ACTION_DIM).float()
    return np.array(O), np.array(A, dtype=np.float32), np.array(P, dtype=np.float32)


# ================================================================ フェーズ 1：報酬なしの探索

def train_step(wm, ens, expl, replay, opt_wm, opt_ens):
    obs, act, _ = replay.sample(BATCH, SEQ_LEN)

    # (1) 世界モデル
    loss, (h, z, e), metrics = wm.loss(obs, act)
    update(opt_wm, loss)

    # (2) アンサンブル：世界モデルの状態から次の埋め込みを予測（世界モデルには勾配を流さない）
    feat = torch.cat([h, z], -1).detach()
    ens_loss = ens.loss(feat, act, e.detach())
    update(opt_ens, ens_loss)

    # (3) 探索方策：アンサンブルの disagreement を報酬にして、想像の中で学習
    def intrinsic(f, a, f_next):
        return INTR_SCALE * ens.disagreement(f, a)
    metrics.update(expl.update(wm, feat.flatten(0, 1), intrinsic))
    metrics["ens"] = ens_loss.item()
    return metrics


def explore():
    env = PointMaze()
    wm, ens, expl = WorldModel().to(device), Ensemble().to(device), ActorCritic().to(device)
    opt_wm = torch.optim.Adam(wm.parameters(), lr=LR_WM)
    opt_ens = torch.optim.Adam(ens.parameters(), lr=LR_ENS)
    replay = Replay()
    for _ in range(PREFILL // EP_LEN):
        replay.add(run_episode(env))
    steps = PREFILL
    history = {k: [] for k in ["steps", "coverage", "recon", "kl", "ens", "reward"]}
    start = time.time()

    while steps < EXPL_STEPS:
        ms = [train_step(wm, ens, expl, replay, opt_wm, opt_ens) for _ in range(EP_LEN // TRAIN_EVERY)]
        replay.add(run_episode(env, wm, expl))                   # 探索方策で 1 エピソード集める
        steps += EP_LEN

        history["steps"].append(steps)
        history["coverage"].append(coverage(env, replay.positions()))
        for k in ["recon", "kl", "ens", "reward"]:
            history[k].append(np.mean([m[k] for m in ms]))
        print(f"steps {steps:6d} | coverage {history['coverage'][-1]:.2f} | recon {history['recon'][-1]:.3f} | "
              f"KL {history['kl'][-1]:.2f} | ens {history['ens'][-1]:.3f} | intr {history['reward'][-1]:.4f} | "
              f"entropy {ms[-1]['entropy']:.2f} | {time.time() - start:.0f}s")
    return env, wm, ens, replay, history


# ================================================================ フェーズ 2：zero-shot 適応

def adapt(wm, replay, goal):
    """集めたデータに goal の報酬ラベルを付けて報酬予測器を学習し、想像の中でタスク方策を学習する（環境は動かさない）"""
    reward_head = mlp(FEAT, NUM_BINS, zero_init=True).to(device)
    opt = torch.optim.Adam(reward_head.parameters(), lr=LR_WM)
    task = ActorCritic().to(device)

    def extrinsic(f, a, f_next):                                 # 状態 s_{t+1} に着いたときの報酬
        return twohot_mean(reward_head(f_next))

    for _ in range(ADAPT_ITERS):
        obs, act, pos = replay.sample(BATCH, SEQ_LEN)
        with torch.no_grad():                                    # 世界モデルは固定
            h, z, _, _ = wm.rssm.observe(wm.embed(obs), act)
            feat = torch.cat([h, z], -1)
        update(opt, twohot_loss(reward_head(feat), goal_reward(pos, goal)).mean())
        task.update(wm, feat.flatten(0, 1), extrinsic)
    return task


# ================================================================ 可視化

def draw_maze(ax, env, title):
    ax.imshow(env.wall, cmap="Greys", vmin=0, vmax=1.3, extent=(0, env.W, env.H, 0))
    ax.plot(*env.start, "r*", ms=14)
    ax.set(title=title, xticks=[], yticks=[])


def draw_visits(ax, env, pos, title):
    """訪問回数のヒートマップ（1 セルを 4x4 に分割、対数スケール）"""
    draw_maze(ax, env, title)
    hist, _, _ = np.histogram2d(pos[:, 1], pos[:, 0], bins=(env.H * 4, env.W * 4), range=((0, env.H), (0, env.W)))
    ax.imshow(np.ma.masked_equal(hist, 0), cmap="viridis", norm=LogNorm(), extent=(0, env.W, env.H, 0),
              interpolation="nearest")


@torch.no_grad()
def disagreement_map(wm, ens, replay, n=128):
    """集めたデータ上の状態で内発的報酬（disagreement）を計算する → (位置, 報酬)"""
    obs, act, pos = replay.sample(n, SEQ_LEN)
    h, z, _, _ = wm.rssm.observe(wm.embed(obs), act)
    r = ens.disagreement(torch.cat([h, z], -1)[:, :-1], act[:, 1:])
    return pos[:, :-1].reshape(-1, 2).cpu().numpy(), r.flatten().cpu().numpy()


def visualize(env, wm, ens, replay, history):
    torch.manual_seed(1)
    np.random.seed(1)

    # ランダム行動で同じステップ数だけ探索した場合（比較用）
    rand_pos, rand_cov = [], []
    for _ in range(EXPL_STEPS // EP_LEN):
        rand_pos.append(run_episode(env)[2])
        rand_cov.append(coverage(env, np.concatenate(rand_pos)))
    rand_pos = np.concatenate(rand_pos)

    # zero-shot：ゴールごとに適応して、環境で 1 エピソード評価（greedy）
    results = []
    for goal in GOALS:
        task = adapt(wm, replay, goal)
        traj = run_episode(env, wm, task, greedy=True)[2]
        ret = goal_reward(traj, goal).sum().item()
        rand_ret = np.mean([goal_reward(run_episode(env)[2], goal).sum().item() for _ in range(10)])
        in_data = goal_reward(replay.positions(), goal).sum().item()
        results.append((goal, traj, ret, rand_ret))
        print(f"goal {goal} | zero-shot return {ret:.0f} | random return {rand_ret:.1f} | "
              f"visits in exploration data {in_data:.0f}")

    fig, ax = plt.subplot_mosaic([["p2e", "rand", "cov"], ["intr", "loss", "zs"]], figsize=(17, 11))

    p2e_pos = replay.positions()
    draw_visits(ax["p2e"], env, p2e_pos, f"Plan2Explore: visits (coverage {coverage(env, p2e_pos):.0%})")
    draw_visits(ax["rand"], env, rand_pos, f"random actions: visits (coverage {coverage(env, rand_pos):.0%})")

    ax["cov"].plot(history["steps"], history["coverage"], label="Plan2Explore")
    ax["cov"].plot(np.arange(1, len(rand_cov) + 1) * EP_LEN, rand_cov, label="random actions")
    ax["cov"].axvline(PREFILL, color="gray", ls="--", label="end of random prefill")
    ax["cov"].set(title="coverage = visited free cells / all free cells", xlabel="env steps", ylim=(0, 1.05))
    ax["cov"].legend()

    pos, r = disagreement_map(wm, ens, replay)
    draw_maze(ax["intr"], env, "intrinsic reward (ensemble disagreement) at visited states")
    sc = ax["intr"].scatter(pos[:, 0], pos[:, 1], c=r, s=4, cmap="magma", norm=LogNorm())
    fig.colorbar(sc, ax=ax["intr"], fraction=0.046)

    for k, label in [("recon", "world model: recon (symlog MSE)"), ("kl", "world model: KL(q || p)"),
                     ("ens", "ensemble: MSE"), ("reward", "mean intrinsic reward in imagination")]:
        ax["loss"].plot(history["steps"], history[k], label=label)
    ax["loss"].set(title="training curves (exploration phase)", xlabel="env steps", yscale="log")
    ax["loss"].legend()

    draw_maze(ax["zs"], env, "zero-shot: task policy after exploration (greedy, 1 episode)")
    for (goal, traj, ret, rand_ret), color in zip(results, ["tab:orange", "tab:cyan", "tab:pink"]):
        ax["zs"].add_patch(plt.Rectangle(goal, 1, 1, color=color, alpha=0.5))
        ax["zs"].plot(traj[:, 0], traj[:, 1], color=color, lw=1.5,
                      label=f"goal {goal}: return {ret:.0f} (random {rand_ret:.1f})")
    ax["zs"].legend(loc="lower left", bbox_to_anchor=(0, -0.22), fontsize=9)

    fig.tight_layout()
    fig.savefig(DIR / "plan2explore_result.png", dpi=110)
    plt.show()


if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)
    env, wm, ens, replay, history = explore()
    visualize(env, wm, ens, replay, history)
