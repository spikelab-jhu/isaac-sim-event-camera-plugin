"""
Run:
    python examples/gendata/gen_data.py --num_envs 4 --episodes 3 \
        --enable_cameras --headless
"""
import argparse
import os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="DVS data-gen: falling, spinning bottle")
parser.add_argument("--num_envs", type=int, default=4, help="parallel drops")
parser.add_argument("--episodes", type=int, default=3, help="drops recorded per env")
parser.add_argument("--render_hz", type=float, default=125, help="keyframe render rate (= sim dt)")
parser.add_argument("--warp", type=int, default=8, help="warp multiplier K (events at render_hz*K)")
parser.add_argument("--dir", default="/tmp/gendata", help="output directory")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

# imports after the app is launched
import h5py
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass

from dvs_gen import DVSEnvCfg              # ready-made scene: stereo cams + bottle + dome
from dvs_gen.sensors import DVSCamera
from dvs_gen.dvs import DVSNoiseCfg

DROP_XY = (0.0, 0.0)   # drop position (world XY) in front of the camera
DROP_H  = 2.5          # release height (m)
ANGVEL  = 8.0          # max |angular velocity| per axis (rad/s)


def spin_drop(env, env_ids):
    """Reset event: place the bottle above each env's camera view with a random spin."""
    n, dev = len(env_ids), env.device
    obj = env.scene["DroppedObject"]

    # per-env pose: env origin + drop offset
    pos = env.scene.env_origins[env_ids].clone()               # (n, 3) per-env origin
    pos[:, 0] += DROP_XY[0]; pos[:, 1] += DROP_XY[1]; pos[:, 2] += DROP_H
    quat = torch.zeros(n, 4, device=dev); quat[:, 0] = 1.0     # identity orientation (w=1)
    obj.write_root_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)

    vel = torch.zeros(n, 6, device=dev)                        # [vx,vy,vz, wx,wy,wz]
    vel[:, 3:6] = (torch.rand(n, 3, device=dev) * 2 - 1) * ANGVEL           # random spin only
    obj.write_root_velocity_to_sim(vel, env_ids=env_ids)


@configclass
class GenDataEnvCfg(DVSEnvCfg):
    """Bundled DVS env with a random-spin drop and sensor noise."""
    def __post_init__(self):
        super().__post_init__()
        self.events.drop_object = EventTerm(func=spin_drop, mode="reset")
        for cam in (self.scene.cam0, self.scene.cam1):
            cam.noise = DVSNoiseCfg()          # default noise rates
        self.episode_length_s = 1.2            # one drop per episode


def stamp_settings(path, e, thr, noise):
    with h5py.File(path, "a") as h:
        h.attrs["contrast_threshold"] = float(thr[e])
        h.attrs["noise_seed"] = int(noise["seed"])
        for k in ("sigma_threshold", "leak_rate_hz", "shot_rate_hz", "hot_pixel_frac"):
            h.attrs[k] = float(noise[k][e])


def main():
    os.makedirs(args.dir, exist_ok=True)
    K = args.warp
    DT_KEY  = 1.0 / args.render_hz
    DT_FINE = 1.0 / (args.render_hz * K)

    # build the parallel env at the keyframe rate
    cfg = GenDataEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.dt = DT_KEY                        # one physics step = one keyframe render
    cfg.sim.render_interval = 1
    thr0 = cfg.scene.cam0.threshold           # nominal threshold
    nz   = cfg.scene.cam0.noise               # nominal noise
    env = ManagerBasedRLEnv(cfg=cfg)
    N, dev = env.num_envs, env.device

    # place the envs in a row along X
    ROW_SPACING = 6.0
    env.scene.env_origins[:, 0] = (torch.arange(N, device=dev) - (N - 1) / 2) * ROW_SPACING
    env.scene.env_origins[:, 1:] = 0.0

    # wrap the cameras -> recorder + per-camera event processors (+ noise)
    dvs = DVSCamera.from_scene(env.scene, ["cam0", "cam1"], out_dir=args.dir)

    ep  = torch.zeros(N, dtype=torch.long)    # per-env episode counter
    rnd = 0                                   # reset counter -> a fresh noise seed per drop

    # Randomize the cam threshold
    thr = (thr0 * (1 + 0.13 * torch.randn(N, 1, 1, device=dev))).clamp_min(0.05)
    # Change the threshold for specific envs for episode 0
    thr[0] = 0.15                             # env0 -> fixed 0.15
    thr[1] = 0.15                             # env1 -> fixed 0.15
    # Randomize sensor noise
    noise = dict(seed=rnd * 1000,
                 sigma_threshold=nz.sigma_threshold * 2 * torch.rand(N, 1, 1, device=dev),
                 leak_rate_hz   =nz.leak_rate_hz    * 2 * torch.rand(N, 1, 1, device=dev),
                 shot_rate_hz   =nz.shot_rate_hz    * 2 * torch.rand(N, 1, 1, device=dev),
                 hot_pixel_frac =nz.hot_pixel_frac  * 2 * torch.rand(N, 1, 1, device=dev))
    dvs.set_threshold(thr)
    dvs.set_noise(**noise)

    env.reset()
    actions = torch.zeros((N, 0), device=dev) # this env takes no actions
    env.step(actions)                         # prime one keyframe
    prev, t_prev = dvs.snapshot(), float(env.sim.current_time)

    # --- main loop: step -> snapshot -> warp the gap into events ------------
    while int(ep.min()) < args.episodes:
        _, _, term, trunc, _ = env.step(actions)     # render next keyframe; auto-resets finished envs
        cur  = dvs.snapshot()
        done = torch.logical_or(term, trunc)

        if not bool(done.any()):  # no env finished: warp
            dvs.warp_and_process(prev, cur, K, t_prev, DT_FINE) 
        else:  # finished envs: save events, save threshold settings.
            ids = torch.nonzero(done).flatten()
            for e in ids.tolist():
                if int(ep[e]) < args.episodes:
                    dvs.flush(e, int(ep[e]))          # -> {dir}/env{e}_ep{ep}.h5
                    stamp_settings(os.path.join(args.dir, f"env{e}_ep{int(ep[e])}.h5"),
                                   e, thr, noise)      
                ep[e] += 1
            dvs.reset(ids)          

            rnd += 1
            thr = (thr0 * (1 + 0.13 * torch.randn(N, 1, 1, device=dev))).clamp_min(0.05)
            thr[0] = 0.15                      # per-env override
            thr[1] = 0.15
            if rnd == 2:                       # per-episode override
                thr[:] = 0.15
            noise = dict(seed=rnd * 1000,
                         sigma_threshold=nz.sigma_threshold * 2 * torch.rand(N, 1, 1, device=dev),
                         leak_rate_hz   =nz.leak_rate_hz    * 2 * torch.rand(N, 1, 1, device=dev),
                         shot_rate_hz   =nz.shot_rate_hz    * 2 * torch.rand(N, 1, 1, device=dev),
                         hot_pixel_frac =nz.hot_pixel_frac  * 2 * torch.rand(N, 1, 1, device=dev))
            dvs.set_threshold(thr)
            dvs.set_noise(**noise)

        prev, t_prev = cur, float(env.sim.current_time)

    print(f"[gendata] wrote {int(ep.sum())} episodes to {args.dir}")
    env.close()
    app.close()


if __name__ == "__main__":
    main()
