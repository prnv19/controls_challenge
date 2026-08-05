"""Trajectory collection workers for PPO training.

Run as pool workers, so these stay pure numpy -- torch lives only in train.py. Each worker
loads the ONNX plant once (same lazy-global pattern as controllers/ukf/tune.py) and drives
TinyPhysicsSimulator unmodified via a shim controller.

There is no vectorised env here on purpose: the plant is compute-bound, so batching ONNX
calls measured at only 1.14x per-sample (466us -> 409us from batch 1 to 64). All the
parallelism worth having is at the process/segment level.
"""
import numpy as np

from controllers.rl import RLCore, A_SCALE
from tinyphysics import (TinyPhysicsModel, TinyPhysicsSimulator, CONTROL_START_IDX,
                         COST_END_IDX, DEL_T, LAT_ACCEL_COST_MULTIPLIER)

HORIZON = COST_END_IDX - CONTROL_START_IDX  # 400 scored steps
REW_SCALE = 50.0  # keeps episode returns ~O(1) instead of ~O(-70)

_MODEL = None
_MODEL_PATH = None


def init(model_path):
  global _MODEL_PATH
  _MODEL_PATH = model_path


def _model():
  global _MODEL
  if _MODEL is None:
    _MODEL = TinyPhysicsModel(_MODEL_PATH, debug=False)
  return _MODEL


class _ShimController:
  """Drives RLCore, sampling a Gaussian residual and recording what PPO needs."""

  def __init__(self, weights, log_std, rng, sample):
    self.core = RLCore(weights=weights)
    self.log_std, self.rng, self.sample = log_std, rng, sample
    self.sigma = float(np.exp(log_std))
    self.obs, self.acts, self.logps = [], [], []
    self.n = 0

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    from controllers.rl import mlp_forward
    step_idx = 20 + self.n
    self.n += 1
    scored = CONTROL_START_IDX <= step_idx < COST_END_IDX

    def residual(obs):
      mu = mlp_forward(self.core.w, obs)
      if not (self.sample and scored):
        if scored:
          self.obs.append(obs)
          self.acts.append(mu)
          self.logps.append(0.0)
        return mu
      a = mu + self.sigma * self.rng.randn()
      self.obs.append(obs)
      self.acts.append(a)
      self.logps.append(-0.5 * ((a - mu) / self.sigma) ** 2 - self.log_std
                        - 0.5 * np.log(2 * np.pi))
      return a

    u, _, _ = self.core.step(target_lataccel, current_lataccel, state, future_plan,
                             residual=residual if self.core.w is not None else 0.0)
    return u


def _rewards(sim):
  """Per-step decomposition of compute_cost(), attributed to the action at that step."""
  tgt = np.asarray(sim.target_lataccel_history)
  prd = np.asarray(sim.current_lataccel_history)
  t = np.arange(CONTROL_START_IDX, COST_END_IDX)
  lat = 100.0 * (tgt[t] - prd[t]) ** 2
  jerk = 100.0 * ((prd[t] - prd[t - 1]) / DEL_T) ** 2
  return -(LAT_ACCEL_COST_MULTIPLIER * lat + jerk) / HORIZON / REW_SCALE


def collect(job):
  """Sampled rollout for training. Re-seeds the plant so noise is fresh each visit."""
  seg, weights, log_std, seed = job
  rng = np.random.RandomState(seed)
  ctrl = _ShimController(weights, log_std, rng, sample=True)
  sim = TinyPhysicsSimulator(_model(), str(seg), ctrl, debug=False)
  # TinyPhysicsSimulator.reset() seeds numpy from md5(path), which freezes the softmax
  # sample sequence per segment. Override it during training so the policy cannot
  # memorise one fixed noise realisation.
  np.random.seed(seed)
  cost = sim.rollout()
  return (np.asarray(ctrl.obs), np.asarray(ctrl.acts), np.asarray(ctrl.logps),
          _rewards(sim), cost['total_cost'])


def evaluate(job):
  """Deterministic rollout (mean action, stock md5 seed) -- comparable to the benchmarks."""
  seg, weights = job
  ctrl = _ShimController(weights, -np.inf, None, sample=False)
  sim = TinyPhysicsSimulator(_model(), str(seg), ctrl, debug=False)
  return sim.rollout()['total_cost']
