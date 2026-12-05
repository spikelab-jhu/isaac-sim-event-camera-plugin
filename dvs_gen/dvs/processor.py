"""
processor.py
============
``BatchedMultiCamProcessor`` — converts a batched RGB tensor (all envs of ONE
camera) into DVS events using the standard log-intensity-difference model, and
forwards them to a :class:`~dvs_gen.dvs.recorder.GeneralDVSRecorder`.

Event model: per pixel, ``floor(|ΔL| / threshold)`` events fire when the change in
``log(intensity)`` since the reference crosses ``±threshold``.
"""
import numpy as np
import torch

from .recorder import GeneralDVSRecorder


class BatchedMultiCamProcessor:
    """Processes batched RGB tensors for ONE specific camera across ALL envs."""
    def __init__(self, recorder: GeneralDVSRecorder, camera_name: str, threshold: float = 0.15,
                 noise=None, time_jitter: bool = False, max_events: int = 0):
        self.recorder = recorder
        self.camera_name = camera_name
        self.threshold = threshold
        # optional DVSNoiseModel (dvs_gen.dvs.noise). None = the ideal clean model.
        self.noise = noise
        self.time_jitter = time_jitter      # spread each frame's events uniformly over the frame interval
        self.max_events = max_events        # >0: max events per pixel per frame
        self._prev_t = None
        self._rng = np.random.default_rng()
        self.ref_log_intensity = None
        self.needs_reset_mask = None # Tracks which envs need a new reference frame
        # opt-in: keep this call's (pos_mask, neg_mask) so a caller can render the
        # per-frame event image aligned to the warped RGB frame. Off = zero overhead.
        self.stash_events = False
        self.last_masks = None

    def reset_envs(self, env_ids: torch.Tensor):
        """Flags specific environments to grab a fresh reference frame."""
        if self.needs_reset_mask is not None and len(env_ids) > 0:
            self.needs_reset_mask[env_ids] = True
            if self.noise is not None:
                self.noise.reset_envs(env_ids)         # re-seed the bandwidth filter state

    def __call__(self, rgb_batch: torch.Tensor, current_time: float):
        # rgb_batch: (num_envs, H, W, C)
        num_envs = rgb_batch.shape[0]
        device = rgb_batch.device
        prev_t = self._prev_t                  # previous frame time, for time_jitter
        self._prev_t = current_time
        if self.stash_events:
            self.last_masks = None      # cleared per call; set below once masks exist

        if rgb_batch.shape[-1] == 4:
            rgb_batch = rgb_batch[..., :3]

        intensity = (0.2126 * rgb_batch[..., 0] + 0.7152 * rgb_batch[..., 1] + 0.0722 * rgb_batch[..., 2])
        if self.noise is not None:
            intensity = self.noise.psf_blur(intensity)      # optical PSF before log
        log_intensity = torch.log(intensity + 1e-5)

        # Intensity-dependent photoreceptor bandwidth (noise model hook 2): lowpass
        # the log frame before the reference logic so the whole event model sees the
        # filtered signal. cutoff_hz == 0 (default) returns it untouched.
        if self.noise is not None:
            log_intensity = self.noise.bandwidth_filter(log_intensity, intensity, current_time)

        # Initialization
        if self.ref_log_intensity is None:
            self.ref_log_intensity = log_intensity.clone()
            self.needs_reset_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
            return

        # 1. Update references for environments that just reset
        if self.needs_reset_mask.any():
            self.ref_log_intensity[self.needs_reset_mask] = log_intensity[self.needs_reset_mask]
            self.needs_reset_mask.fill_(False)
            # We don't generate events for the reset frame itself

        # 2. Each pixel fires floor(|diff| / threshold) events
        diff = log_intensity - self.ref_log_intensity
        if self.noise is not None:
            th_on, th_off = self.noise.thresholds(log_intensity.shape, device)   # per-pixel
        else:
            th_on = th_off = self.threshold                                      # scalar
        n_pos = torch.clamp(torch.floor(diff / th_on), min=0.0)     # ON crossings
        n_neg = torch.clamp(torch.floor(-diff / th_off), min=0.0)   # OFF crossings

        # step the reference by the crossed thresholds; noise does not move it
        self.ref_log_intensity = self.ref_log_intensity + n_pos * th_on - n_neg * th_off

        # sensor noise: an added pixel emits one event, a suppressed pixel emits none
        pos_mask = n_pos >= 1
        neg_mask = n_neg >= 1
        if self.noise is not None:
            pos_mask, neg_mask = self.noise.apply(pos_mask, neg_mask, intensity, current_time)
            n_pos = torch.where(pos_mask, torch.clamp(n_pos, min=1.0), torch.zeros_like(n_pos))
            n_neg = torch.where(neg_mask, torch.clamp(n_neg, min=1.0), torch.zeros_like(n_neg))

        if self.stash_events:               # final recorded masks for the event image
            self.last_masks = (n_pos >= 1, n_neg >= 1)

        # cap events per pixel per frame (0 = no cap)
        if self.max_events > 0:
            n_pos = torch.clamp(n_pos, max=float(self.max_events))
            n_neg = torch.clamp(n_neg, max=float(self.max_events))

        # 3. Extract events, one per crossing
        n_pos = n_pos.to(torch.long)
        n_neg = n_neg.to(torch.long)
        if int(n_pos.sum().item()) > 0 or int(n_neg.sum().item()) > 0:
            envs_pos, ys_pos, xs_pos = torch.where(n_pos >= 1)
            envs_neg, ys_neg, xs_neg = torch.where(n_neg >= 1)
            cnt_pos = n_pos[envs_pos, ys_pos, xs_pos]        # events at each ON  pixel
            cnt_neg = n_neg[envs_neg, ys_neg, xs_neg]        # events at each OFF pixel
            envs_pos = envs_pos.repeat_interleave(cnt_pos); ys_pos = ys_pos.repeat_interleave(cnt_pos); xs_pos = xs_pos.repeat_interleave(cnt_pos)
            envs_neg = envs_neg.repeat_interleave(cnt_neg); ys_neg = ys_neg.repeat_interleave(cnt_neg); xs_neg = xs_neg.repeat_interleave(cnt_neg)

            all_envs = torch.cat([envs_pos, envs_neg])
            all_xs = torch.cat([xs_pos, xs_neg])
            all_ys = torch.cat([ys_pos, ys_neg])
            all_ps = torch.cat([
                torch.ones(xs_pos.shape[0], dtype=torch.int8, device=device),
                -torch.ones(xs_neg.shape[0], dtype=torch.int8, device=device)
            ])

            t = current_time
            if self.time_jitter and prev_t is not None:
                dt = current_time - prev_t
                if 0.0 < dt < 1.0:             # skip episode resets
                    t = current_time - self._rng.uniform(0.0, dt, all_xs.shape[0])
            self.recorder.record(self.camera_name, all_envs, all_xs, all_ys, all_ps, t)
