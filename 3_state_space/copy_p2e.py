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
        """
        episode(O, A, P): それぞれnp.array()。Oは(pos, vel), Aはonehotのaction, Pはpos
        """
        self.episodes.append(episode)

    def sample(self, batch, T):
        """
        return:
            obs, act, pos: (batch, T, ...)
        """
        
        out = []
        for _ in range(batch):
            ep = self.episodes[np.random.randint(len(self.episodes))]
            t = np.random.randint(EP_LEN - T + 1)
            out.append([x[t:t + T] for x in ep])  # out(batch, 3, T, ...)
        return [torch.as_tensor(np.stack(x), device=device) for x in zip(*out)]   # obs, act, pos

    def positions(self):
        return np.concatenate([ep[2] for ep in self.episodes])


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


# ================================================================ DreamerV3 の部品

def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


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
        """
        h, zの初期化
        """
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
            outs.append((h, z, prior, post))  # outs: (T, 4, ...)
        return [torch.stack(x, 1) for x in zip(*outs)]


def kl_cat(p, q):
    """KL(p || q)。(..., GROUPS, CLASSES) → (...)：クラスで和、変数（GROUPS）でも和"""
    return (p * (p.log() - q.log())).sum((-2, -1))


class WorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = mlp(OBS_DIM, EMBED)
        self.rssm = RSSM()
        self.decoder = mlp(FEAT, OBS_DIM)

    def embed(self, obs):
        return self.encoder(symlog(obs))

    def loss(self, obs, actions):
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
    pass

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



# ================================================================ 環境とのやりとり

@torch.no_grad()
def run_episode(env, wm=None, agent=None, greedy=False):
    """1 エピソード走らせる。agent=None ならランダム行動。

    返り値 (obs, act, pos)：
    それぞれの長さはサンプル系列長(T)。
    act[t] は obs[t] の直前の行動 a_{t-1}（t=0 はゼロベクトル）。pos は真の位置（可視化と報酬ラベル用）
    """
    obs = env.reset()
    a_prev = torch.zeros(1, ACTION_DIM, device=device)
    if agent is not None:
        h, z = wm.rssm.init_state(1)
    O, A, P = [], [], []
    for _ in range(EP_LEN):
        O.append(obs)  # [-1, 1]に正規化された長さ4のnp.array() [pos, vel]
        A.append(a_prev[0].cpu().numpy())  # 
        P.append(env.pos.copy())  # 長さ2のnp.array()
        if agent is None or wm is None:
            a = np.random.randint(ACTION_DIM)
        else:
            e = wm.embed(torch.as_tensor(obs, device=device)[None])
            h, z, _, _ = wm.rssm.obs_step(h, z, a_prev, e)
            pi = agent.policy(torch.cat([h, z], -1))
            a = (pi.probs.argmax(-1) if greedy else pi.sample()).item()
        obs = env.step(a)
        a_prev = F.one_hot(torch.tensor([a], device=device), ACTION_DIM).float()
    return np.array(O), np.array(A, dtype=np.float32), np.array(P, dtype=np.float32)


# ================================================================ フェーズ 1：報酬なしの探索
def train_step(wm: WorldModel, enx, expl, replay: Replay, opt_wm, opt_ens):
    obs, act, _ = replay.sample(BATCH, SEQ_LEN)

    # (1) 世界モデル
    loss, (h, z, e), metrics = wm.loss(obs, act)
    update(opt_wm, loss)


def explore():
    env = PointMaze()
    wm, ens, expl = WorldModel().to(device), Ensemble().to(device), ActorCritic().to(device)
    opt_wm = torch.optim.Adam()

    replay = Replay()
    # 最初にランダム方策でエピソードを集める
    for _ in range(PREFILL // EP_LEN)
        replay.add(run_episode(env))
    steps = PREFILL
    history = {k: [] for k in ["steps", "coverage", "recon", "kl", "ens", "reward"]}
    start = time.time()

    while steps < EXPL_STEPS:
        # TODO msとは？
        ms = [train_step(wm, ens, expl, replay, opt_wm, opt_ens) for _ in range(EP_LEN // TRAIN_EVERY)]
        replay.add(run_episode(env, wm, expl))
        steps += EP_LEN
        history["steps"].append(steps)
        history["coverage"].append(coverage(env, replay.positions()))
        for k in ["recon", "kl", "ens", "reward"]:
            history[k].append(np.mean([m[k] for m in ms]))
        print(f"steps {steps:6d} | coverage {history['coverage'][-1]:.2f} | recon {history['recon'][-1]:.3f} | "
              f"KL {history['kl'][-1]:.2f} | ens {history['ens'][-1]:.3f} | intr {history['reward'][-1]:.4f} | "
              f"entropy {ms[-1]['entropy']:.2f} | {time.time() - start:.0f}s")


if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)
