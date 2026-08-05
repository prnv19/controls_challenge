"""PPO residual policy layered on top of the UKF controller.

The UKF (controllers/ukf.py) is myopic: its model-inverse feedforward targets the
*current* setpoint and ignores `future_plan` entirely. This controller keeps that UKF
running unchanged and adds a learned correction on top:

    u = clip(u_ff + A_SCALE * a,  *STEER_RANGE)

where `a` comes from a small MLP that *does* see the upcoming plan. With zero weights the
correction vanishes and this controller is bit-for-bit the UKF, which is both the training
initialisation and a useful regression check.

Everything needed at inference time is pure numpy -- torch is only a training-time
dependency of controllers/rl/train.py. `build_obs` and `mlp_forward` live here rather
than in controllers/rl/ because that directory is a bare namespace dir shadowed by this
module (see PARAMS/POLICY path notes in controllers/ukf.py), so it is not importable as a
package. Training imports them from here, which also guarantees the observation can never
drift between collection and inference.
"""
import os

import numpy as np

from . import BaseController
from .ukf import UKF, load_params

DT = 0.1
STEER_RANGE = (-2.0, 2.0)
CONTROL_START_IDX = 100
CONTEXT_LENGTH = 20

# controllers/rl/ must stay a bare directory (no __init__.py): FileFinder resolves a
# regular package before a same-named module file, so an __init__.py there would shadow
# this module and break `--controller rl`.
POLICY_PATH = os.path.join(os.path.dirname(__file__), 'rl', 'policy.npz')

# The residual is deliberately small relative to STEER_RANGE: the UKF feedforward is
# already a good answer, and this bounds how far a mis-trained policy can wander.
A_SCALE = 0.5

# The applied residual is a first-order low-pass of the policy output. This matters a lot:
# the cost's jerk term punishes i.i.d. action noise viciously, so raw Gaussian exploration
# costs 1.66x baseline at sigma=0.018 and 5.2x at sigma=0.22 -- swamping the ~20 points of
# signal we are chasing. Filtering moves the smoothing into the *environment*, so PPO still
# samples plain i.i.d. Gaussians (its likelihood stays correct) while the plant only ever
# sees a smooth action. tau = 1/RES_ALPHA ~ 3 steps ~ 0.3s, comparable to the plant lag.
RES_ALPHA = 0.3

# Lookahead indices into future_plan. Dense early (where the plant lag lives, tau ~ 1/wn
# ~ 0.24s = 2.4 steps) and sparse later (coarse shape of the manoeuvre).
LEAD_TARGET = (1, 2, 3, 4, 6, 8, 11, 15, 20, 26, 33, 40)
LEAD_ROLL = (2, 5, 10, 20)

A_SC, V_SC = 1.0 / 3.0, 1.0 / 30.0  # lataccels are +-5; v_ego is ~0-40

OBS_DIM = 6 + 3 + 3 + len(LEAD_TARGET) + len(LEAD_ROLL) + 2  # == 30
HIDDEN = 64


def _pick(seq, idx):
  """future_plan shrinks to empty near the end of a segment; hold the last value."""
  if len(seq) == 0:
    return None
  return seq[min(idx, len(seq) - 1)]


def build_obs(target, state, future_plan, est, u_ff, prev_u, lat_hist, res_state):
  """Assemble the policy observation.

  est       -- (a_hat, w_hat, k_hat, b_hat) from the UKF, delay-compensated
  lat_hist  -- recent current_lataccel values, most recent last (>= 1 element)
  res_state -- the low-pass filter state, i.e. the residual actually being applied.
               Without it the environment is non-Markovian from the policy's view.
  """
  a_hat, w_hat, k_hat, b_hat = est
  o = [
    (target - a_hat) * A_SC,
    target * A_SC,
    a_hat * A_SC,
    w_hat * A_SC * DT,
    k_hat,
    b_hat * A_SC,
    state.roll_lataccel * A_SC,
    state.v_ego * V_SC,
    state.a_ego,
    prev_u,
    u_ff,
    res_state,
  ]

  fp_lat, fp_roll = future_plan.lataccel, future_plan.roll_lataccel
  for k in LEAD_TARGET:
    v = _pick(fp_lat, k)
    o.append(0.0 if v is None else (v - target) * A_SC)
  for k in LEAD_ROLL:
    v = _pick(fp_roll, k)
    o.append((state.roll_lataccel if v is None else v) * A_SC)

  # Two most recent realised lataccel deltas -- what the jerk term is actually made of.
  h = lat_hist
  o.append((h[-1] - h[-2]) * A_SC if len(h) >= 2 else 0.0)
  o.append((h[-2] - h[-3]) * A_SC if len(h) >= 3 else 0.0)

  return np.asarray(o, dtype=np.float64)


def mlp_forward(w, obs):
  """tanh MLP: obs -> HIDDEN -> HIDDEN -> 1. Returns the action mean (scalar)."""
  h = np.tanh(obs @ w['w0'] + w['b0'])
  h = np.tanh(h @ w['w1'] + w['b1'])
  return float(h @ w['w2'] + w['b2'])


def zero_weights():
  """Zero final layer => mean action 0 => this controller reduces exactly to the UKF."""
  rng = np.random.RandomState(0)
  scale = 1.0 / np.sqrt(OBS_DIM)
  return {
    'w0': (rng.randn(OBS_DIM, HIDDEN) * scale),
    'b0': np.zeros(HIDDEN),
    'w1': (rng.randn(HIDDEN, HIDDEN) / np.sqrt(HIDDEN)),
    'b1': np.zeros(HIDDEN),
    'w2': np.zeros((HIDDEN, 1)),
    'b2': np.zeros(1),
  }


def load_weights(path=POLICY_PATH):
  if not os.path.exists(path):
    return None
  with np.load(path) as z:
    return {k: z[k] for k in ('w0', 'b0', 'w1', 'b1', 'w2', 'b2')}


class RLCore:
  """UKF + residual policy, factored out so the training workers can drive it directly.

  Mirrors controllers/ukf.py's update() exactly up to the point where the action is
  formed; the only difference is the added residual. Kept in lockstep with that file --
  if the UKF control law changes, change it here too.
  """

  def __init__(self, weights=None, params=None):
    self.pr = params if params is not None else load_params()
    self.ukf = UKF(self.pr)
    self.w = weights
    self.n_calls = 0
    self.prev_u = 0.0
    self.prev_roll = 0.0
    self.prev_target = None
    self.integral = 0.0
    self.started = False
    self.lat_hist = []
    self.res_state = 0.0

  def step(self, target_lataccel, current_lataccel, state, future_plan, residual=None):
    """Returns (u_clipped, obs, u_ff).

    `residual` overrides the policy: pass a float, or a callable obs -> float (used by
    training to sample from the Gaussian and record the log-prob in one pass, so the
    action that feeds anti-windup is the same one that is actually applied).
    """
    pr = self.pr
    step_idx = CONTEXT_LENGTH + self.n_calls
    self.n_calls += 1

    if step_idx == CONTEXT_LENGTH:
      self.ukf.x[0] = current_lataccel
    else:
      self.ukf.predict(self.prev_u, self.prev_roll)
    self.ukf.update(current_lataccel)
    self.lat_hist.append(current_lataccel)

    if not self.started and step_idx >= CONTROL_START_IDX:
      self.integral = 0.0
      self.started = True

    a_hat, w_hat, k_hat, b_hat = self.ukf.peek(self.prev_u, state.roll_lataccel, int(pr['n_delay']))
    k_hat = float(np.clip(k_hat, pr['k_min'], pr['k_max']))

    target_rate = 0.0 if self.prev_target is None else (target_lataccel - self.prev_target) / DT
    self.prev_target = target_lataccel

    error = target_lataccel - a_hat
    u_ff = pr['ff'] * (target_lataccel - pr['c_roll'] * state.roll_lataccel - b_hat) / k_hat
    u_base = (u_ff + pr['p'] * error + pr['i'] * self.integral
              + pr['d'] * (target_rate - w_hat))

    obs = build_obs(target_lataccel, state, future_plan,
                    (a_hat, w_hat, k_hat, b_hat), u_ff, self.prev_u, self.lat_hist,
                    self.res_state)

    if residual is None:
      residual = mlp_forward(self.w, obs) if self.w is not None else 0.0
    elif callable(residual):
      residual = residual(obs)
    # Low-pass the residual so exploration noise never reaches the plant as white noise.
    self.res_state += RES_ALPHA * (float(residual) - self.res_state)
    u = u_base + A_SCALE * self.res_state

    u_clipped = float(np.clip(u, *STEER_RANGE))
    if self.started and abs(u - u_clipped) < 1e-9:
      self.integral = float(np.clip(self.integral + error, -pr['i_max'], pr['i_max']))

    self.prev_u = u_clipped
    self.prev_roll = state.roll_lataccel
    return u_clipped, obs, u_ff


class Controller(BaseController):
  """Zero-arg controller for `--controller rl`. Deterministic: uses the policy mean.

  Falls back to pure-UKF behaviour when controllers/rl/policy.npz is absent.
  """

  def __init__(self):
    self.core = RLCore(weights=load_weights())

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    u, _, _ = self.core.step(target_lataccel, current_lataccel, state, future_plan)
    return u
