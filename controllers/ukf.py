import json
import os

import numpy as np

from . import BaseController

DT = 0.1
STEER_RANGE = (-2.0, 2.0)
CONTROL_START_IDX = 100
CONTEXT_LENGTH = 20

# controllers/ukf/ must stay a bare directory (no __init__.py): FileFinder resolves a
# regular package before a same-named module file, so an __init__.py here would shadow
# controllers/ukf.py and break `--controller ukf`.
PARAMS_PATH = os.path.join(os.path.dirname(__file__), 'ukf', 'ukf_params.json')

# Identified offline against the ONNX plant with a PRBS excitation (see COMMANDS.md).
# ARX fit over 40 segments: na=2 clearly beats na=1 (rms 0.168 vs 0.200), na=3 adds
# nothing -> the plant is second order. Poles 0.679 +/- 0.113j (|z| = 0.688) map to
# wn = 4.09 rad/s, zeta = 0.915. Steer DC gain 1.45, roll DC gain 1.06.
DEFAULTS = dict(
  # plant model
  wn=4.085,        # natural frequency, rad/s
  zeta=0.915,      # damping ratio
  k0=1.45,         # initial steer effectiveness (DC gain, lataccel per unit steer)
  c_roll=1.0,      # roll_lataccel enters at unity gain
  k_min=0.4,       # K is a state; clamp it so the model inverse never blows up
  k_max=4.0,
  # Filter noise. r and q_b sit on a strong diagonal ridge: b acts as a fast integrator,
  # and it is only stable if the measurement is filtered hard enough to feed it. Holding
  # r at its "physically correct" 5e-4 while raising q_b diverges (cost > 5000).
  q_a=1e-5,        # process noise on lataccel
  q_w=2e-1,        # process noise on lataccel rate
  q_k=1e-4,        # how fast the gain estimate adapts
  q_b=1e-2,        # how fast the disturbance estimate adapts
  r=2e-1,          # "measurement" noise -> really the filter bandwidth knob
  # control law
  p=0.1,
  i=0.0,           # b_hat does the integrating; an explicit I term on top only hurts
  d=0.0,           # swept: d > 0 is monotonically harmful, even model-based
  i_max=2.0,
  ff=1.0,          # weight on the steady-state model inverse
  n_delay=1,       # predict steps used to cover the observation delay
)


def load_params():
  params = dict(DEFAULTS)
  if os.path.exists(PARAMS_PATH):
    with open(PARAMS_PATH, encoding='utf-8') as f:
      params.update(json.load(f))
  return params


class UKF:
  """Unscented Kalman filter for a 4-state model: x = [a, w, K, b].

  a - lateral acceleration            w - its rate
  K - steer effectiveness             b - lumped disturbance / model bias

  K and b are random-walk states, which is the whole reason this is unscented rather
  than linear: the process contains the product K*u, so the propagation is nonlinear in
  the state even though the plant is linear in the input. The measurement h(x) = a is
  linear, so that update is done in closed form (exact, and cheaper than resampling).
  """

  # Scaled unscented transform, standard values. Deliberately not tuned.
  ALPHA, BETA, KAPPA = 1.0, 2.0, 0.0

  def __init__(self, params):
    self.pr = params
    self.n = 4
    lam = self.ALPHA ** 2 * (self.n + self.KAPPA) - self.n
    self.gamma = np.sqrt(self.n + lam)
    self.wm = np.full(2 * self.n + 1, 1.0 / (2.0 * (self.n + lam)))
    self.wc = self.wm.copy()
    self.wm[0] = lam / (self.n + lam)
    self.wc[0] = self.wm[0] + (1.0 - self.ALPHA ** 2 + self.BETA)

    self.Q = np.diag([params['q_a'], params['q_w'], params['q_k'], params['q_b']])
    self.r = params['r']

    self.x = np.array([0.0, 0.0, params['k0'], 0.0])
    self.P = np.diag([0.5, 0.5, 0.5, 0.5])

  def _sigma_points(self, x, P):
    P = 0.5 * (P + P.T)
    try:
      S = np.linalg.cholesky(P)
    except np.linalg.LinAlgError:
      S = np.linalg.cholesky(P + 1e-9 * np.eye(self.n))
    pts = np.empty((2 * self.n + 1, self.n))
    pts[0] = x
    off = self.gamma * S.T
    pts[1:self.n + 1] = x + off
    pts[self.n + 1:] = x - off
    return pts

  def _f(self, pts, u, roll):
    """Second-order lag, forward Euler. K and b are held (random walk)."""
    pr = self.pr
    a, w, k, b = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3]
    k = np.clip(k, pr['k_min'], pr['k_max'])
    drive = pr['wn'] ** 2 * (k * u + pr['c_roll'] * roll + b - a) - 2.0 * pr['zeta'] * pr['wn'] * w
    out = np.empty_like(pts)
    out[:, 0] = a + DT * w
    out[:, 1] = w + DT * drive
    out[:, 2] = k
    out[:, 3] = b
    return out

  def predict(self, u, roll):
    pts = self._f(self._sigma_points(self.x, self.P), u, roll)
    x = self.wm @ pts
    dx = pts - x
    self.x = x
    self.P = (dx.T * self.wc) @ dx + self.Q
    self.x[2] = np.clip(self.x[2], self.pr['k_min'], self.pr['k_max'])

  def update(self, z):
    """Linear measurement z = a, so the exact KF update applies."""
    s = self.P[0, 0] + self.r
    kal = self.P[:, 0] / s
    self.x = self.x + kal * (z - self.x[0])
    self.P = self.P - np.outer(kal, self.P[0, :])
    self.P = 0.5 * (self.P + self.P.T)
    self.x[2] = np.clip(self.x[2], self.pr['k_min'], self.pr['k_max'])

  def peek(self, u, roll, steps):
    """Propagate a copy forward `steps` to cover the observation delay."""
    x = self.x
    if steps <= 0:
      return x
    pts = x[None, :]
    for _ in range(steps):
      pts = self._f(pts, u, roll)
    return pts[0]


class Controller(BaseController):
  """Model-inverse feedforward + P, driven by UKF state estimates.

  The plant output the sim reports is not a noisy measurement of a clean state, it IS
  the state (sampled from the model's softmax) and the cost is computed on it directly.
  So no filter can clean what the cost sees; the filter's only job is to stop the
  controller from reacting to that noise and pumping it back in through the action.

  Measured contribution of each piece (60 segs, tuned params, cost 66.81; pid = 78.51):

      remove filtering (r -> 0, q_b and p re-optimised)   105.72   +38.9
      remove feedforward (ff = 0)                         597.26  +530.4
      remove disturbance state (q_b = 0)                  196.55  +129.7
      freeze gain adaptation (q_k = 0)                     67.01    +0.2
      remove delay compensation (n_delay = 0)              66.61    -0.2

  So the win comes from feedforward + the disturbance state + heavy filtering. Two
  caveats worth knowing:

  1. **The unscented part does not earn its keep.** K*u is the only nonlinearity, and
     freezing K costs 0.3%. With q_k = 0 the model is linear and a plain linear KF would
     do the same job more cheaply. K is left adaptive because it is nearly free.
  2. Filtering and the disturbance state are **coupled** - b acts as a fast integrator
     and is only stable if the measurement is filtered hard enough to feed it. r and q_b
     sit on a ridge at roughly r/q_b ~ 10-20; never tune one without the other.

  Against expectation, the gain is in *tracking*, not smoothness: lataccel 1.272 -> 0.940
  while jerk 21.27 -> 24.94 (100 segs). Since the cost weights lataccel 50x, giving up
  jerk to buy tracking is the correct trade and the optimiser found it on its own.
  """

  def __init__(self, **overrides):
    self.pr = load_params()
    self.pr.update(overrides)
    self.ukf = UKF(self.pr)
    self.n_calls = 0
    self.prev_u = 0.0
    self.prev_roll = 0.0
    self.prev_target = None
    self.integral = 0.0
    self.started = False
    self.history = {'a_hat': [], 'k_hat': [], 'b_hat': [], 'w_hat': []}

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    pr = self.pr
    # update() is first called at step CONTEXT_LENGTH; the sim overrides our action and
    # forces current_lataccel to logged truth until CONTROL_START_IDX, so steps 20..99
    # are free clean data for the filter to converge on.
    step_idx = CONTEXT_LENGTH + self.n_calls
    self.n_calls += 1

    if step_idx == CONTEXT_LENGTH:
      self.ukf.x[0] = current_lataccel
    else:
      self.ukf.predict(self.prev_u, self.prev_roll)
    self.ukf.update(current_lataccel)

    if not self.started and step_idx >= CONTROL_START_IDX:
      self.integral = 0.0  # drop whatever accumulated while our action was discarded
      self.started = True

    # Cover the one-step observation delay: we are choosing u[t] having seen y[t-1].
    a_hat, w_hat, k_hat, b_hat = self.ukf.peek(self.prev_u, state.roll_lataccel, int(pr['n_delay']))
    k_hat = float(np.clip(k_hat, pr['k_min'], pr['k_max']))

    target_rate = 0.0 if self.prev_target is None else (target_lataccel - self.prev_target) / DT
    self.prev_target = target_lataccel

    error = target_lataccel - a_hat
    # Steady state of the model is a = K*u + c_roll*roll + b, so invert it for the
    # feedforward. This does the job the old unbounded integrator was doing, with far
    # better phase, and leaves I to mop up residual bias only.
    u_ff = pr['ff'] * (target_lataccel - pr['c_roll'] * state.roll_lataccel - b_hat) / k_hat
    u = u_ff + pr['p'] * error + pr['i'] * self.integral + pr['d'] * (target_rate - w_hat)

    u_clipped = float(np.clip(u, *STEER_RANGE))
    if self.started and abs(u - u_clipped) < 1e-9:  # anti-windup: freeze when saturated
      self.integral = float(np.clip(self.integral + error, -pr['i_max'], pr['i_max']))

    self.prev_u = u_clipped
    self.prev_roll = state.roll_lataccel
    for k, v in zip(('a_hat', 'w_hat', 'k_hat', 'b_hat'), (a_hat, w_hat, k_hat, b_hat)):
      self.history[k].append(float(v))
    return u_clipped
