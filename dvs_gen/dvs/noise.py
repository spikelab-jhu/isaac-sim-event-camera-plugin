"""
noise.py
========

Credits & References
--------------------
The noise model here follows the mechanisms characterised in v2e and ESIM.
--------------------

It hooks the event model in four places:
  1. ``psf_blur()`` — optical PSF on the linear intensity, before the log.
  2. ``bandwidth_filter()`` — intensity-dependent low-pass on the log frame.
  3. ``thresholds()`` — per-pixel ON/OFF thresholds (fixed-pattern mismatch),
     used in place of the scalar threshold when deciding which pixels fire.
  4. ``apply()`` — after the signal masks are computed: inject background/leak/
     shot/hot-pixel events, then enforce the refractory dead time.
"""
from dataclasses import dataclass

import torch


@dataclass
class DVSNoiseCfg:
    """Noise parameters (all per-pixel rates are Hz)."""
    sigma_threshold: float = 0.03      # per-pixel threshold std, log units (fixed-pattern mismatch)
    on_off_ratio: float = 1.0          # mean theta_on / theta_off (ON/OFF asymmetry; 1.0 = symmetric)
    refractory_s: float = 1.0e-3       # dead time after a pixel fires (seconds)
    leak_rate_hz: float = 0.1          # per-pixel steady ON "leak" event rate
    shot_rate_hz: float = 0.1          # per-pixel shot-noise rate at full darkness (scaled down in bright regions)
    hot_pixel_frac: float = 1.0e-4     # fraction of pixels that are "hot" (stuck firing)
    hot_pixel_rate_hz: float = 300.0   # event rate of a hot pixel
    intensity_scale: float = 1.0       # divide intensity by this before the darkness factor (LDR: ~255)
    min_threshold: float = 0.01        # clamp per-pixel thresholds to at least this
    # intensity-dependent photoreceptor bandwidth (v2e-style 1st-order IIR lowpass on
    # the log frame; effective cutoff = cutoff_hz * inten01, so dark pixels respond
    # slower). 0 = OFF (the exact clean signal path).
    cutoff_hz: float = 0.0             # 3 dB cutoff at FULL intensity (inten01 = 1)
    bandwidth_floor: float = 0.02      # min inten01, keeps zero-light pixels from freezing
    psf_sigma: float = 0.0
    seed: int = 0


class DVSNoiseModel:
    """Stateful per-pixel noise model for ONE camera (all envs). Lazily sized on
    the first call so it adapts to the (num_envs, H, W) it actually sees."""

    def __init__(self, cfg: DVSNoiseCfg, threshold: float):
        self.cfg = cfg
        self.threshold = threshold          # nominal (scalar) threshold from the processor
        self.gen = None                     # RNG for the fixed pattern
        self.noise_gen = None               # RNG for leak/shot/hot-pixel events
        self.theta_on = None                # (num_envs, H, W) per-pixel thresholds
        self.theta_off = None
        self.hot_mask = None                # (num_envs, H, W) bool hot-pixel map
        self.last_t = None                  # (num_envs, H, W) last fire time, for refractory
        self.prev_t = None
        self.psf_sigma_rt = None            # runtime PSF sigma (scalar or (N,) tensor); None = cfg.psf_sigma
        self.lp_log = None                  # (num_envs, H, W) lowpassed log frame
        self.prev_t_bw = None
        self._bw_reset_ids = None           # env ids whose lp state re-seeds on the next call

    # ── intensity-dependent photoreceptor bandwidth (hook 2) ─────
    def reset_envs(self, env_ids):
        """Re-seed the bandwidth filter state for reset envs on their next frame."""
        if self.cfg.cutoff_hz > 0.0 and len(env_ids) > 0:
            self._bw_reset_ids = env_ids if self._bw_reset_ids is None else \
                torch.cat([self._bw_reset_ids, env_ids])

    def bandwidth_filter(self, log_frame, intensity, current_time):
        """
        The photoreceptor's bandwidth scales with photocurrent: bright pixels track
        the signal, dark pixels respond slowly. Discrete update (v2e emulator_utils
        ``low_pass_filter``):

            tau  = 1 / (2*pi*cutoff_hz)
            eps  = clamp(inten01 * dt / tau, max=1)
            lp   = (1 - eps) * lp + eps * log_frame
        """
        if self.cfg.cutoff_hz <= 0.0:
            return log_frame
        if self.lp_log is None:                        # first frame seeds the state
            self.lp_log = log_frame.clone()
            self.prev_t_bw = current_time
            return log_frame
        if self._bw_reset_ids is not None:             # reset envs snap to the new frame
            self.lp_log[self._bw_reset_ids] = log_frame[self._bw_reset_ids]
            self._bw_reset_ids = None
        dt = max(0.0, current_time - self.prev_t_bw)
        self.prev_t_bw = current_time
        if dt > 0.0:
            tau = 1.0 / (2.0 * torch.pi * self.cfg.cutoff_hz)
            # normalized intensity, as in v2e on an 8-bit scale: (255 I / scale + 20) / 275
            inten01 = ((255.0 * intensity / self.cfg.intensity_scale + 20.0) / 275.0).clamp(self.cfg.bandwidth_floor, 1.0)
            eps = (inten01 * (dt / tau)).clamp(max=1.0)
            self.lp_log = (1.0 - eps) * self.lp_log + eps * log_frame
        return self.lp_log

    # ── optical PSF: spatial blur (hook 1) ──────────
    def psf_blur(self, intensity):
        """Separable Gaussian blur of the linear intensity. Sigma is ``psf_sigma_rt`` if set
        (scalar or per-env (N,) tensor), else ``cfg.psf_sigma``; 0 = off."""
        import torch.nn.functional as F
        s = self.cfg.psf_sigma if self.psf_sigma_rt is None else self.psf_sigma_rt
        if not torch.is_tensor(s):                       # scalar sigma
            if s <= 0.0:
                return intensity
            k = int(2 * round(3 * s) + 1)                # ~6-sigma odd support
            ax = torch.arange(k, device=intensity.device, dtype=intensity.dtype) - (k - 1) / 2.0
            g = torch.exp(-(ax * ax) / (2.0 * s * s)); g = g / g.sum()
            x = intensity.unsqueeze(1)                   # (N,1,H,W)
            x = F.conv2d(x, g.view(1, 1, 1, k), padding=(0, k // 2))   # horizontal
            x = F.conv2d(x, g.view(1, 1, k, 1), padding=(k // 2, 0))   # vertical
            return x.squeeze(1)
        # per-env sigma (N,): one grouped conv
        N = intensity.shape[0]
        smax = float(s.max())
        if smax <= 0.0:
            return intensity
        k = int(2 * round(3 * smax) + 1)                 # common support from the largest sigma
        ax = torch.arange(k, device=intensity.device, dtype=intensity.dtype) - (k - 1) / 2.0
        sv = s.to(intensity.device, intensity.dtype).clamp_min(1e-6).view(N, 1)          # (N,1)
        g = torch.exp(-(ax[None, :] ** 2) / (2.0 * sv * sv)); g = g / g.sum(1, keepdim=True)  # (N,k)
        x = intensity[None]                              # (1,N,H,W)
        x = F.conv2d(x, g.view(N, 1, 1, k), padding=(0, k // 2), groups=N)   # horizontal, per-env
        x = F.conv2d(x, g.view(N, 1, k, 1), padding=(k // 2, 0), groups=N)   # vertical, per-env
        return x[0]

    # ── fixed-pattern per-pixel thresholds (hook 3) ──────────────
    def thresholds(self, nhw, device):
        """Return (theta_on, theta_off), each (num_envs, H, W), sampled once per env and cached."""
        if self.theta_on is None:
            g = torch.Generator(device=device); g.manual_seed(self.cfg.seed)
            self.gen = g
            b, sig, r = self.threshold, self.cfg.sigma_threshold, self.cfg.on_off_ratio
            self.theta_on = (b * r + sig * torch.randn(nhw, generator=g, device=device)).clamp_min(self.cfg.min_threshold)
            self.theta_off = (b + sig * torch.randn(nhw, generator=g, device=device)).clamp_min(self.cfg.min_threshold)
            self.hot_mask = torch.rand(nhw, generator=g, device=device) < self.cfg.hot_pixel_frac
        return self.theta_on, self.theta_off

    # ── background events + hot pixels + refractory (hook 4) ─────
    def apply(self, pos_mask, neg_mask, intensity, current_time):
        """Take the signal masks, add sensor-noise events, enforce refractory.
        ``intensity`` is (num_envs, H, W) linear luminance; masks are the same shape."""
        device = pos_mask.device
        if self.theta_on is None:                       # ensure fixed pattern exists
            self.thresholds(pos_mask.shape, device)
        if self.last_t is None:
            self.last_t = torch.full(pos_mask.shape, -1e30, device=device)

        dt = 0.0 if self.prev_t is None else max(0.0, current_time - self.prev_t)
        self.prev_t = current_time
        if self.noise_gen is None:
            self.noise_gen = torch.Generator(device=device)
            self.noise_gen.manual_seed(self.cfg.seed + 777)
        g = self.noise_gen

        if dt > 0.0:
            def rand():
                return torch.rand(pos_mask.shape, generator=g, device=device)
            # leak: steady stream of ON events
            leak = rand() < (self.cfg.leak_rate_hz * dt)
            # shot: random ON/OFF, more in the dark (darkness in [0,1])
            dark = (1.0 - (intensity / self.cfg.intensity_scale).clamp(0.0, 1.0))
            shot = rand() < (self.cfg.shot_rate_hz * dt * dark)
            shot_on = shot & (rand() < 0.5)
            # hot pixels: high-rate random ON/OFF at the stuck pixels
            hot = self.hot_mask & (rand() < (self.cfg.hot_pixel_rate_hz * dt))
            hot_on = hot & (rand() < 0.5)
            pos_mask = pos_mask | leak | shot_on | hot_on
            neg_mask = neg_mask | (shot & ~shot_on) | (hot & ~hot_on)

        # one comparator per pixel: it can't fire ON and OFF at once (ON wins)
        neg_mask = neg_mask & ~pos_mask

        # refractory: suppress events within refractory_s of this pixel's last fire
        if self.cfg.refractory_s > 0.0:
            ready = (current_time - self.last_t) >= self.cfg.refractory_s
            pos_mask = pos_mask & ready
            neg_mask = neg_mask & ready
            fired = pos_mask | neg_mask
            self.last_t = torch.where(fired, torch.full_like(self.last_t, float(current_time)), self.last_t)

        return pos_mask, neg_mask
