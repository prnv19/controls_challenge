"""Parameter search for controllers/ukf.py.

The simulator seeds numpy from md5(data_path) in reset(), so the cost of a given
(params, segment-list) pair is deterministic. That means the objective is noise-free and
plain local search actually converges -- no averaging over seeds is needed.

Trials are evaluated by a process pool over segments; each worker loads the ONNX model
once and constructs Controller(**params) directly, bypassing run_rollout's zero-arg path.
"""
import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from controllers.ukf import DEFAULTS, PARAMS_PATH
from tinyphysics import TinyPhysicsModel, TinyPhysicsSimulator

# (low, high, log_scale) -- the search box for the coarse random phase.
SEARCH_SPACE = {
  'p':     (0.0, 0.6, False),
  'i':     (0.0, 0.15, False),
  'd':     (0.0, 0.2, False),
  'ff':    (0.5, 1.5, False),
  'r':     (1e-3, 2e1, True),
  'q_a':   (1e-8, 1e-1, True),
  'q_w':   (1e-4, 5e0, True),
  'q_k':   (1e-9, 1e-1, True),
  'q_b':   (1e-5, 2e0, True),
  'wn':    (1.5, 8.0, False),
  'zeta':  (0.4, 1.6, False),
  'k0':    (0.8, 2.5, False),
  'i_max': (0.5, 10.0, False),
}

_MODEL = None
_MODEL_PATH = None


def _init(model_path):
  global _MODEL_PATH
  _MODEL_PATH = model_path


def _model():
  global _MODEL
  if _MODEL is None:
    _MODEL = TinyPhysicsModel(_MODEL_PATH, debug=False)
  return _MODEL


def _rollout(job):
  seg, params = job
  from controllers.ukf import Controller
  sim = TinyPhysicsSimulator(_model(), str(seg), Controller(**params), debug=False)
  return sim.rollout()['total_cost']


def _rollout_named(job):
  """Baseline rollout for a zero-arg controller module, e.g. 'pid'."""
  import importlib
  seg, name = job
  ctrl = importlib.import_module(f'controllers.{name}').Controller()
  return TinyPhysicsSimulator(_model(), str(seg), ctrl, debug=False).rollout()['total_cost']


def make_objective(pool, segs):
  def evaluate(params):
    costs = pool.map(_rollout, [(s, params) for s in segs], chunksize=4)
    return float(np.mean(costs))
  return evaluate


def sample(rng):
  out = {}
  for k, (lo, hi, log) in SEARCH_SPACE.items():
    out[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) if log else float(rng.uniform(lo, hi))
  return out


def to_vector(params):
  return np.array([np.log(params[k]) if log else params[k]
                   for k, (_, _, log) in SEARCH_SPACE.items()])


def from_vector(vec, base):
  out = dict(base)
  for (k, (lo, hi, log)), v in zip(SEARCH_SPACE.items(), vec):
    out[k] = float(np.clip(np.exp(v) if log else v, lo, hi))
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--model_path', default='./models/tinyphysics.onnx')
  ap.add_argument('--data_path', default='./data')
  ap.add_argument('--num_segs', type=int, default=40, help='segments in the tuning set')
  ap.add_argument('--holdout_segs', type=int, default=40)
  ap.add_argument('--holdout_start', type=int, default=500)
  ap.add_argument('--random_iters', type=int, default=60)
  ap.add_argument('--nm_iters', type=int, default=150)
  ap.add_argument('--n_delay', type=int, nargs='+', default=[1],
                  help='integer knob, swept as an outer grid rather than inside Nelder-Mead')
  ap.add_argument('--workers', type=int, default=mp.cpu_count())
  ap.add_argument('--seed', type=int, default=0)
  ap.add_argument('--out', default=PARAMS_PATH)
  args = ap.parse_args()

  files = sorted(Path(args.data_path).iterdir())
  tune_segs = files[:args.num_segs]
  hold_segs = files[args.holdout_start:args.holdout_start + args.holdout_segs]
  rng = np.random.RandomState(args.seed)

  from scipy.optimize import minimize

  ctx = mp.get_context('fork')
  with ctx.Pool(args.workers, initializer=_init, initargs=(args.model_path,)) as pool:
    tune_obj = make_objective(pool, tune_segs)
    hold_obj = make_objective(pool, hold_segs)

    # Segment difficulty varies a lot, so raw tune-vs-holdout numbers are not comparable.
    # Report the pid baseline on both sets and judge overfit by the *ratio* to it.
    pid_tune = float(np.mean(pool.map(_rollout_named, [(s, 'pid') for s in tune_segs])))
    pid_hold = float(np.mean(pool.map(_rollout_named, [(s, 'pid') for s in hold_segs])))
    print(f'pid baseline: tune={pid_tune:.2f}  holdout={pid_hold:.2f}')

    t0 = time.time()
    base = dict(DEFAULTS)
    print(f'defaults: tune={tune_obj(base):.2f}  ({time.time() - t0:.1f}s/trial)')

    best_overall = None
    for nd in args.n_delay:
      print(f'\n=== n_delay = {nd} ===')
      base_nd = dict(base, n_delay=nd)
      best = (tune_obj(base_nd), base_nd)

      for it in range(args.random_iters):
        cand = dict(base_nd, **sample(rng))
        c = tune_obj(cand)
        if c < best[0]:
          best = (c, cand)
          print(f'  random {it:3d}: {c:8.2f} *')

      print(f'  random phase best: {best[0]:.2f} -> Nelder-Mead')
      res = minimize(lambda v: tune_obj(from_vector(v, best[1])), to_vector(best[1]),
                     method='Nelder-Mead',
                     options={'maxfev': args.nm_iters, 'xatol': 1e-3, 'fatol': 1e-3})
      cand = from_vector(res.x, best[1])
      cost = tune_obj(cand)
      if cost < best[0]:
        best = (cost, cand)
      print(f'  n_delay={nd} final: tune={best[0]:.2f}')
      if best_overall is None or best[0] < best_overall[0]:
        best_overall = best

    cost, params = best_overall
    hold = hold_obj(params)
    print(f'\nbest tune={cost:.2f} ({cost / pid_tune:.3f} x pid)  '
          f'holdout={hold:.2f} ({hold / pid_hold:.3f} x pid)')
    print('  a much worse holdout ratio than tune ratio means overfit -> widen the tuning set')
    print(json.dumps(params, indent=2, sort_keys=True))
    Path(args.out).write_text(json.dumps(params, indent=2, sort_keys=True), encoding='utf-8')
    print(f'wrote {args.out}')


if __name__ == '__main__':
  main()
