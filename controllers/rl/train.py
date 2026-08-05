"""PPO trainer for the residual policy in controllers/rl.py.

Run from the repo root with PYTHONPATH=. (see COMMANDS.md). This is the only file in the
project that needs torch: the master process holds the torch nets and does the update,
while a process pool runs pure-numpy rollouts (rollout.py).

The policy mean head is zero-initialised, so iteration 0 is exactly the UKF controller and
training can only be judged by how far above that baseline it gets.
"""
import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import rollout
from controllers.rl import OBS_DIM, HIDDEN, POLICY_PATH
from tinyphysics import download_dataset

KEYS = ('w0', 'b0', 'w1', 'b1', 'w2', 'b2')


class Net(nn.Module):
  def __init__(self, out_dim=1, zero_last=False):
    super().__init__()
    self.fc = nn.Sequential(
      nn.Linear(OBS_DIM, HIDDEN), nn.Tanh(),
      nn.Linear(HIDDEN, HIDDEN), nn.Tanh(),
      nn.Linear(HIDDEN, out_dim),
    )
    if zero_last:
      nn.init.zeros_(self.fc[-1].weight)
      nn.init.zeros_(self.fc[-1].bias)

  def forward(self, x):
    return self.fc(x)


def to_numpy(net):
  """torch Linear stores (out, in); the numpy forward uses obs @ w, so transpose."""
  p = [t.detach().cpu().numpy() for t in net.parameters()]
  return {'w0': p[0].T.astype(np.float64), 'b0': p[1].astype(np.float64),
          'w1': p[2].T.astype(np.float64), 'b1': p[3].astype(np.float64),
          'w2': p[4].T.astype(np.float64), 'b2': p[5].astype(np.float64)}


def load_into(net, w):
  with torch.no_grad():
    for i, k in enumerate(('w0', 'w1', 'w2')):
      net.fc[i * 2].weight.copy_(torch.tensor(w[k].T, dtype=torch.float32))
    for i, k in enumerate(('b0', 'b1', 'b2')):
      net.fc[i * 2].bias.copy_(torch.tensor(w[k], dtype=torch.float32))


def gae(rews, vals, gamma, lam):
  """Per-episode GAE. Each segment is an independent 400-step episode, terminal at end."""
  adv = np.zeros_like(rews)
  last = 0.0
  for t in range(len(rews) - 1, -1, -1):
    next_v = vals[t + 1] if t + 1 < len(rews) else 0.0
    delta = rews[t] + gamma * next_v - vals[t]
    last = delta + gamma * lam * last
    adv[t] = last
  return adv


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--model_path', default='./models/tinyphysics.onnx')
  ap.add_argument('--data_path', default='./data')
  ap.add_argument('--train_start', type=int, default=5000, help='segments below this are reserved for eval')
  ap.add_argument('--train_end', type=int, default=20000)
  ap.add_argument('--val_start', type=int, default=1000)
  ap.add_argument('--val_segs', type=int, default=40)
  ap.add_argument('--iters', type=int, default=200)
  ap.add_argument('--segs_per_iter', type=int, default=96)
  ap.add_argument('--epochs', type=int, default=10)
  ap.add_argument('--minibatch', type=int, default=4096)
  ap.add_argument('--lr', type=float, default=3e-4)
  ap.add_argument('--clip', type=float, default=0.2)
  ap.add_argument('--gamma', type=float, default=0.99)
  ap.add_argument('--lam', type=float, default=0.95)
  # Exploration is expensive here (see RES_ALPHA note in controllers/rl.py): even with the
  # residual low-pass, sigma=0.08 costs ~1.57x baseline in rollout. So no entropy bonus --
  # let PPO shrink log_std freely rather than paying to keep noise alive.
  ap.add_argument('--ent_coef', type=float, default=0.0)
  ap.add_argument('--init_log_std', type=float, default=-2.5)
  ap.add_argument('--eval_every', type=int, default=10)
  ap.add_argument('--workers', type=int, default=max(1, mp.cpu_count() - 1))
  ap.add_argument('--seed', type=int, default=0)
  ap.add_argument('--out', default=POLICY_PATH)
  ap.add_argument('--resume', default=None)
  args = ap.parse_args()

  torch.manual_seed(args.seed)
  torch.set_num_threads(1)  # workers own the cores
  rng = np.random.RandomState(args.seed)

  # tinyphysics.py only auto-downloads from its __main__ block, so a fresh checkout
  # (e.g. a Colab session) would otherwise die on iterdir() below.
  if not Path(args.data_path).exists():
    download_dataset()

  files = sorted(Path(args.data_path).iterdir())
  train_files = files[args.train_start:args.train_end]
  val_files = files[args.val_start:args.val_start + args.val_segs]
  print(f'train segs: {len(train_files)}  val segs: {len(val_files)}')

  policy, value = Net(zero_last=True), Net()
  if args.resume:
    with np.load(args.resume) as z:
      load_into(policy, {k: z[k] for k in KEYS})
    print(f'resumed from {args.resume}')
  log_std = torch.nn.Parameter(torch.tensor(float(args.init_log_std)))
  opt = torch.optim.Adam(list(policy.parameters()) + list(value.parameters()) + [log_std], lr=args.lr)

  ctx = mp.get_context('fork')
  best = (np.inf, to_numpy(policy))
  with ctx.Pool(args.workers, initializer=rollout.init, initargs=(args.model_path,)) as pool:
    def evaluate(w):
      return float(np.mean(pool.map(rollout.evaluate, [(s, w) for s in val_files])))

    base = evaluate(to_numpy(policy))
    best = (base, to_numpy(policy))
    print(f'iter   0  val={base:8.2f}  (== ukf baseline, mean head is zero)')

    for it in range(1, args.iters + 1):
      t0 = time.time()
      w = to_numpy(policy)
      ls = float(log_std.detach())
      segs = rng.choice(len(train_files), args.segs_per_iter, replace=False)
      jobs = [(train_files[i], w, ls, int(rng.randint(1 << 30))) for i in segs]
      results = pool.map(rollout.collect, jobs)

      obs_l, act_l, logp_l, adv_l, ret_l, costs = [], [], [], [], [], []
      with torch.no_grad():
        for ob, ac, lp, rw, cost in results:
          if len(ob) == 0:
            continue
          v = value(torch.tensor(ob, dtype=torch.float32)).squeeze(-1).numpy()
          a = gae(rw, v, args.gamma, args.lam)
          obs_l.append(ob); act_l.append(ac); logp_l.append(lp)
          adv_l.append(a); ret_l.append(a + v); costs.append(cost)

      obs = torch.tensor(np.concatenate(obs_l), dtype=torch.float32)
      act = torch.tensor(np.concatenate(act_l), dtype=torch.float32)
      old_logp = torch.tensor(np.concatenate(logp_l), dtype=torch.float32)
      adv = torch.tensor(np.concatenate(adv_l), dtype=torch.float32)
      ret = torch.tensor(np.concatenate(ret_l), dtype=torch.float32)
      adv = (adv - adv.mean()) / (adv.std() + 1e-8)

      n = len(obs)
      for _ in range(args.epochs):
        for idx in torch.randperm(n).split(args.minibatch):
          mu = policy(obs[idx]).squeeze(-1)
          std = log_std.exp()
          logp = -0.5 * ((act[idx] - mu) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)
          ratio = (logp - old_logp[idx]).exp()
          a = adv[idx]
          pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
          vl = ((value(obs[idx]).squeeze(-1) - ret[idx]) ** 2).mean()
          ent = (0.5 * np.log(2 * np.pi * np.e) + log_std)
          loss = pg + 0.5 * vl - args.ent_coef * ent
          opt.zero_grad()
          loss.backward()
          nn.utils.clip_grad_norm_(list(policy.parameters()) + list(value.parameters()), 0.5)
          opt.step()

      msg = (f'iter {it:3d}  train_cost={np.mean(costs):8.2f}  steps={n:6d}  '
             f'log_std={log_std.item():6.3f}  {time.time() - t0:5.1f}s')
      if it % args.eval_every == 0:
        val = evaluate(to_numpy(policy))
        star = ''
        if val < best[0]:
          best = (val, to_numpy(policy))
          np.savez(args.out, log_std=np.array(log_std.item()), **best[1])
          star = ' *saved'
        msg += f'  val={val:8.2f}  best={best[0]:8.2f}{star}'
      print(msg, flush=True)

  print(f'\nbest val={best[0]:.2f} (baseline {base:.2f})')
  print(f'wrote {args.out}' if best[0] < base else 'no improvement over baseline; nothing saved')


if __name__ == '__main__':
  main()
