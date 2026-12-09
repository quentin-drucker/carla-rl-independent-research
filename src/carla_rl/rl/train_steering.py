"""rl/train_steering.py

Train a SAC steering policy in CarlaAEBEnv's steering mode (Phase 2, Week 5
plan step 5). One run trains ONE commitment version; run it once with
--commit lock_at_onset and once with --commit per_tick to compare them.

Training scenarios (MASTER, "Phase 2 design decisions" 7): the test26
stationary pedestrian (steer_brake_baseline.baseline_scenario_config) with
speed uniform in 30-50 mph and onset TTC uniform in 0.3-1.5 s, sampled per
episode from a seeded generator. Week 7: --walker samples uniformly from
the given pedestrian cases (e.g. the dynamic pair right_cross /
right_turn_back), with --ttc-range, --lock-delay-s and --road-right-limit-m;
the defaults reproduce the Week 5 setup.

The approach to the pedestrian is fast-forwarded: the environment ignores
the policy before onset, so those ticks are stepped inside reset() with a
dummy action until one second before the hazard starts
(steering.policy_should_act). Every transition SAC learns from is then a
decision that can change the outcome. The dummy ticks earn no reward
(comfort is charged only after onset; contact is impossible that far out).

SAC settings are rl/train_braking.py's (v3), unchanged, so the steering result is
not confounded by new hyperparameters.

Long-run pattern (as test27): progress.log with one line per episode,
episodes.csv, checkpoints with the replay buffer, --resume, --relaunch-carla.

Usage (CARLA running, default physics; from the repo root in the venv):
    python -u -X utf8 -m carla_rl.rl.train_steering --commit lock_at_onset --steps 50000
    python -u -X utf8 -m carla_rl.rl.train_steering --resume artifacts/runs/steering_train/<run dir>
    add --relaunch-carla to restart a crashed CARLA server (renderless) and continue

Evidence (git-ignored):
    artifacts/runs/steering_train/<timestamp>_steering_train_<commit>_default/
        manifest.json, progress.log, episodes.csv, checkpoints/, final_model.zip
"""

import argparse
import csv
import dataclasses
import datetime
import glob
import json
import os
import random
import re
import subprocess
import sys
import time

import gymnasium
import numpy as np

from carla_rl.sim.physics_backend import BACKEND_DEFAULT, create_run_dir
from carla_rl.paths import PROJECT_ROOT, RUNS_DIR
from carla_rl.rl.steering import STEER_COMMIT_MODES, SteeringRewardConfig, policy_should_act

REPO_DIR = os.fspath(PROJECT_ROOT)
RUNS_ROOT = os.path.join(RUNS_DIR, "steering_train")
MPH_RANGE = (30.0, 50.0)
TTC_RANGE_S = (0.3, 1.5)
HAND_OVER_LEAD_S = 1.0
CIRCUIT_APPROACH_M = 80.0  # Town05 has few straight runs over ~110 m; episodes start at cruise speed instead
EPISODES_PER_MAP = 20  # several --circuit-map towns: CARLA holds one world, so rotate in blocks (a load takes ~20 s)
SAC_KWARGS = dict(buffer_size=100_000, batch_size=512, learning_rate=3e-4, tau=0.005, ent_coef="auto")  # = train_braking v3
EPISODE_COLUMNS = ["episode", "timesteps", "walker", "mph", "ttc_s", "steps", "reward", "contact", "contact_speed_mps",
                   "min_clearance_m", "went_off_road", "u_applied", "final_lateral_m", "final_speed_mps",
                   "missing_passage_ticks", "wall_s", "map"]


def _git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, timeout=10, cwd=REPO_DIR).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="SAC steering training (see docstring)")
    p.add_argument("--commit", choices=STEER_COMMIT_MODES)
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint-every", type=int, default=5_000)
    p.add_argument("--walker", nargs="+", default=["stationary"],
                   help="pedestrian cases sampled uniformly (steer_brake_baseline WALKER_CASES / DYNAMIC_WALKER_CASES)")
    p.add_argument("--walker-speed", type=float, help="walking speed in m/s (default: the scenario default)")
    p.add_argument("--walker-change-s", type=float, help="change time of a dynamic walker (default: its default)")
    p.add_argument("--ttc-range", type=float, nargs=2, default=list(TTC_RANGE_S), metavar=("LO", "HI"))
    p.add_argument("--lock-delay-s", type=float, default=0.0, help="lock_at_onset locks this long after onset")
    p.add_argument("--road-right-limit-m", type=float, help="cap the passage's right road edge (default: whole road)")
    p.add_argument("--merge-back", action="store_true", help="return to the lane once the hazard is clear behind the car")
    p.add_argument("--u-min", type=float, default=0.0, help="lowest steering u: 0 = right only (default), -1 = both sides")
    p.add_argument("--circuit-map", nargs="+", help="train at random straight spots of these towns' circuit loops "
                   "(scenarios/run_circuit.py), rotating towns every EPISODES_PER_MAP episodes; default: the Town04 test spot")
    p.add_argument("--left-lane-share", type=float, default=0.0,
                   help="with --circuit-map: share of episodes approaching in the same-direction lane left of the "
                   "route's, so the room is on the right (side-balanced training)")
    p.add_argument("--blank-inputs", nargs="+", default=[], metavar="NAME",
                   help="input-ablation: these observation inputs always read 0 for the network (saved in the "
                   "manifest; scenarios/run_circuit.py blanks the same ones for this model)")
    p.add_argument("--raw-inputs", action="store_true",
                   help="input-reduction retrain: the pedestrian's current position instead of the predicted one, "
                   "and road edges without the pedestrian's zone (CarlaAEBEnv raw_inputs; scenarios/run_circuit.py follows "
                   "the manifest)")
    p.add_argument("--steer-rate-limit", type=float, metavar="PER_S",
                   help="realism (Week 11): max change of the applied steer per second (CarlaAEBEnv "
                   "steer_rate_limit_per_s; saved in the manifest, scenarios/run_circuit.py follows it); default: no limit")
    p.add_argument("--max-brake", type=float,
                   help="realism (Week 11): brake cap in hazard mode, e.g. 0.75 (saved in the manifest); default: none")
    p.add_argument("--max-steer-angle", type=float, metavar="DEG",
                   help="realistic car (Week 11): full lock of the front wheels in degrees (CARLA: ~70); saved in "
                   "the manifest; default: CARLA's")
    p.add_argument("--tire-friction", type=float,
                   help="realistic car (Week 11): tire grip of every wheel (CARLA wheel tire_friction); saved in the "
                   "manifest; default: CARLA's")
    p.add_argument("--resume", metavar="RUN_DIR", help="continue a run from its latest checkpoint")
    p.add_argument("--port", type=int, default=2000, help="CARLA RPC port (a second server runs a second job)")
    p.add_argument("--relaunch-carla", action="store_true",
                   help="if CARLA stops answering, restart it renderless (default physics, no --chrono) and continue")
    args = p.parse_args(argv)
    try:
        blank_indices(args.blank_inputs)
    except ValueError as exc:
        p.error(str(exc))
    if args.steer_rate_limit is not None and args.steer_rate_limit <= 0.0:
        p.error("--steer-rate-limit must be positive")
    if args.max_brake is not None and not 0.0 < args.max_brake <= 1.0:
        p.error("--max-brake must be in (0, 1]")
    for name in ("max_steer_angle", "tire_friction"):
        if getattr(args, name) is not None and getattr(args, name) <= 0.0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if not (args.commit or args.resume):
        p.error("give --commit for a new run, or --resume")
    if args.relaunch_carla and args.port != 2000:
        p.error("--relaunch-carla restarts the port-2000 server only (and kills every CARLA process)")
    return args


def observation_names():
    """The observation's input names in order (6 braking-state inputs, then the 8 steering inputs)."""
    from carla_rl.rl.reward_design import STATE_SPEC
    from carla_rl.rl.steering import STEERING_STATE_NAMES
    return [s["name"] for s in STATE_SPEC] + list(STEERING_STATE_NAMES)


def blank_indices(names):
    names, order = list(names or []), observation_names()
    unknown = [n for n in names if n not in order]
    if unknown:
        raise ValueError(f"unknown input(s) {unknown}; known: {order}")
    return [order.index(n) for n in names]


def blank_obs(obs, idx):
    """A copy of obs with the inputs at idx set to 0 (the network then cannot use them)."""
    out = np.array(obs, dtype=np.float32, copy=True)
    out[..., idx] = 0.0
    return out


class BlankInputs(gymnasium.ObservationWrapper):
    """Input ablation during training: the listed inputs always read 0 (no-op for an empty list)."""

    def __init__(self, env, idx):
        super().__init__(env)
        self.idx = list(idx)

    def observation(self, observation):
        return blank_obs(observation, self.idx) if self.idx else observation


class BlankedPolicy:
    """Input ablation at evaluation: the wrapped model sees the same blanked inputs it was trained with.
    Attributes are the wrapped model's; blank() lets the critic recording use the same view."""

    def __init__(self, inner, idx):
        self.inner, self.idx = inner, list(idx)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def blank(self, obs):
        return blank_obs(obs, self.idx)

    def predict(self, obs, deterministic=True):
        return self.inner.predict(self.blank(obs), deterministic=deterministic)


def trained_setting(model_path, key, default):
    """A setting a model was trained with (e.g. "blank_inputs", "raw_inputs"), from the training manifest
    next to it; default if there is no manifest or no such key."""
    manifest = os.path.join(os.path.dirname(os.path.abspath(model_path)), "manifest.json")
    if not os.path.isfile(manifest):
        return default
    with open(manifest) as f:
        return json.load(f).get(key, default)


class SkipApproach(gymnasium.Wrapper):
    """Fast-forwards the approach inside reset() (see the module docstring)
    and samples a fresh training scenario for every episode."""

    def __init__(self, env, rng, scenario=None):
        super().__init__(env)
        self.rng, self.scenario = rng, scenario or {}

    def reset(self, **kwargs):
        self.env.unwrapped.cfg = sample_scenario(self.rng, **self.scenario)
        obs, info = self.env.reset(**kwargs)
        base = self.env.unwrapped
        while not policy_should_act(dist_travelled_m=base._dist_m, encounter_distance_m=base.cfg.encounter_distance_m,
                                    trigger_ttc_s=base.cfg.trigger_ttc_s, speed_mps=info.get("ego_speed_mps", 0.0),
                                    lead_s=HAND_OVER_LEAD_S):
            obs, _, terminated, truncated, info = self.env.step(np.zeros(2, dtype=np.float32))
            if info["triggered"] or terminated or truncated:
                raise RuntimeError(f"approach fast-forward overshot onset: {info}")
        return obs, info

    def step(self, action):
        # The scenario goes into info here: SB3 auto-resets a finished episode
        # before callbacks run, so env.cfg is already the next one by then.
        obs, reward, terminated, truncated, info = self.env.step(action)
        cfg = self.env.unwrapped.cfg
        info.update(scenario_mph=cfg.target_mph, scenario_ttc_s=cfg.trigger_ttc_s, scenario_run_id=cfg.run_id,
                    scenario_map=self.env.unwrapped._map_name)
        return obs, reward, terminated, truncated, info


class RotateMaps(gymnasium.Wrapper):
    """Multi-town training: before every EPISODES_PER_MAP-th episode, load the
    next town (round robin) with its own circuit spot builder."""

    def __init__(self, env, builders, every=EPISODES_PER_MAP):
        super().__init__(env)
        self.builders, self.every, self.episodes = builders, every, 0

    def reset(self, **kwargs):
        if self.episodes % self.every == 0:
            base, names = self.env.unwrapped, list(self.builders)
            name = names[(self.episodes // self.every) % len(names)]
            if name != base._map_name:
                base._cleanup_actors()
                base._map_name, base._route_builder = name, self.builders[name]
                base._connect()
        self.episodes += 1
        return self.env.reset(**kwargs)


def sample_scenario(rng, *, walkers=("stationary",), ttc_range=TTC_RANGE_S, walker_speed_mps=None,
                    walker_change_s=None, encounter_distance_m=None):
    """One training scenario. With the defaults this draws exactly what Week 5 drew
    (mph, then TTC), so old seeds reproduce; a walker is drawn only if there is a choice."""
    from carla_rl.control.steer_brake_baseline import baseline_scenario_config

    mph, ttc = rng.uniform(*MPH_RANGE), rng.uniform(*ttc_range)
    walker = walkers[0] if len(walkers) == 1 else rng.choice(list(walkers))
    tag = "" if walker == "stationary" else f"_{walker}"
    cfg = baseline_scenario_config(mph, ttc, walker=walker, walker_speed_mps=walker_speed_mps,
                                   walker_change_s=walker_change_s, run_id=f"train_{mph:.1f}mph_ttc{ttc:.2f}{tag}")
    if encounter_distance_m is not None:  # circuit training: short city approaches (circuit_spot_builder)
        cfg.encounter_distance_m = encounter_distance_m
    return cfg


def circuit_spot_builder(rng, approach_m=CIRCUIT_APPROACH_M, left_lane_share=0.0):
    """CarlaAEBEnv route_builder for multi-location training: each episode spawns
    the car approach_m before a random training spot of the town's circuit loop
    (circuit.training_spots); the episode starts at cruise speed and its
    encounter distance (CIRCUIT_APPROACH_M) lands on that spot. No spot is held
    out: the circuit planner uses the same few straights, so evaluate held-out
    generalization on another town's circuit.
    left_lane_share: that share of episodes approaches the spot in the same-direction lane to the LEFT of the
    route's (where every waypoint from the start to 40 m past the spot has one), so the room is on the right.
    The loop's route keeps to the rightmost lane, so training almost never had room on the right and half the
    seeds learned "swerve left" instead of reading the passage edges (2026-11-01, Town10HD)."""
    cache = {}

    def build(world):
        import bisect
        from carla_rl.scenarios.circuit import training_spots
        from carla_rl.scenarios.run_circuit import loop_route, route_geometry

        if not cache:
            _, lap = loop_route(world, 1)
            s, _, ok = route_geometry(lap)
            cache.update(lap=lap, s=s, spots=training_spots(s, ok, approach_m=approach_m))
            if not cache["spots"]:
                raise RuntimeError("no training spot on this circuit")
            cache["left_spots"] = [i for i in cache["spots"] if all(
                left_same_direction(lap[k]) for k in range(bisect.bisect_left(s, s[i] - approach_m),
                                                           bisect.bisect_right(s, s[i] + 40.0)))]
        lap, s = cache["lap"], cache["s"]
        left = left_lane_share > 0.0 and bool(cache["left_spots"]) and rng.random() < left_lane_share
        i = rng.choice(cache["left_spots"] if left else cache["spots"])
        i0 = bisect.bisect_left(s, s[i] - approach_m)
        if left:  # the rest of the loop too, where it has such a lane (merge-back returns to the route)
            return _spawn(lap[i0]), [left_same_direction(w) or w for w in lap[i0:]] + lap
        return _spawn(lap[i0]), lap[i0:] + lap  # continue around the loop after the encounter

    def _spawn(waypoint):
        import carla
        wp = waypoint.transform
        return carla.Transform(carla.Location(x=wp.location.x, y=wp.location.y, z=wp.location.z + 0.5), wp.rotation)

    return build


def left_same_direction(waypoint):
    """The driving lane immediately left of this waypoint's, if it runs the same direction; else None."""
    import carla
    left = waypoint.get_left_lane()
    if left is None or left.lane_type != carla.LaneType.Driving or left.lane_id * waypoint.lane_id <= 0:
        return None
    return left


def _make_callbacks(run_dir, log, start_time, checkpoint_every):
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

    class EpisodeLog(BaseCallback):
        """One progress.log line and one episodes.csv row per finished episode."""

        def __init__(self):
            super().__init__()
            self.ep_reward, self.ep_steps, self.recent = 0.0, 0, []
            self.n_episodes = _count_rows(os.path.join(run_dir, "episodes.csv"))

        def _on_step(self):
            self.ep_reward += float(self.locals["rewards"][0])
            self.ep_steps += 1
            if not self.locals["dones"][0]:
                return True
            info = self.locals["infos"][0]
            self.n_episodes += 1
            self.recent = (self.recent + [self.ep_reward])[-20:]
            row = {
                "episode": self.n_episodes, "timesteps": self.num_timesteps,
                "walker": info["scenario_run_id"].split("_", 3)[3] if info["scenario_run_id"].count("_") >= 3 else "stationary",
                "mph": round(info["scenario_mph"], 2),
                "ttc_s": round(info["scenario_ttc_s"], 3), "steps": self.ep_steps, "reward": round(self.ep_reward, 3),
                "contact": info["collision"], "contact_speed_mps": round(info["ego_speed_mps"], 3) if info["collision"] else None,
                "min_clearance_m": info["min_clearance_m"], "went_off_road": info["went_off_road"],
                "u_applied": round(info["u_applied"], 3), "final_lateral_m": round(info["ego_lateral_m"], 3),
                "final_speed_mps": round(info["ego_speed_mps"], 3), "missing_passage_ticks": info["missing_passage_ticks"],
                "wall_s": round(time.time() - start_time, 1), "map": info.get("scenario_map"),
            }
            _append_csv(os.path.join(run_dir, "episodes.csv"), row)
            clr = "-" if row["min_clearance_m"] is None else f"{row['min_clearance_m']:.2f} m"
            result = (f"HIT {row['contact_speed_mps']:.1f} m/s" if row["contact"] else f"clear {clr}") + \
                     (" OFF-ROAD" if row["went_off_road"] else "")
            log(f"[ep {self.n_episodes:4d}] {self.num_timesteps:7d} steps | {row['mph']:4.1f} mph ttc {row['ttc_s']:.2f} | "
                f"u {row['u_applied']:.2f} | {result:22s} | reward {self.ep_reward:8.1f} | "
                f"mean of last {len(self.recent):2d}: {sum(self.recent) / len(self.recent):8.1f} | "
                f"{(time.time() - start_time) / 60:5.1f} min")
            self.ep_reward, self.ep_steps = 0.0, 0
            return True

    return [EpisodeLog(), CheckpointCallback(save_freq=checkpoint_every, save_path=os.path.join(run_dir, "checkpoints"),
                                             name_prefix="steering", save_replay_buffer=True)]


def _count_rows(path):
    if not os.path.isfile(path):
        return 0
    with open(path, newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def _append_csv(path, row):
    new = not os.path.isfile(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=EPISODE_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def _latest_checkpoint(run_dir):
    """(model path, replay buffer path, timesteps) of the newest checkpoint, or None."""
    found = []
    for path in glob.glob(os.path.join(glob.escape(run_dir), "checkpoints", "steering_*_steps.zip")):
        m = re.search(r"steering_(\d+)_steps\.zip$", path)
        buffer = os.path.join(run_dir, "checkpoints", f"steering_replay_buffer_{m.group(1)}_steps.pkl")
        if m and os.path.isfile(buffer):
            found.append((int(m.group(1)), path, buffer))
    if not found:
        return None
    steps, path, buffer = max(found)
    return path, buffer, steps


def main(argv=None):
    args = _parse_args(argv)
    from stable_baselines3 import SAC
    from carla_rl.rl.carla_env import CarlaAEBEnv
    from carla_rl.experiments.exp27_fixed_profile_rescore import _carla_port_open, _relaunch_carla

    if args.resume:
        run_dir = args.resume
        with open(os.path.join(run_dir, "manifest.json")) as f:
            manifest = json.load(f)
    else:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = create_run_dir(runs_root=RUNS_ROOT, timestamp=timestamp,
                                 run_family=f"steering_train_{args.commit}", backend=BACKEND_DEFAULT)
        dirty = _git("status", "--porcelain", "--untracked-files=no")
        manifest = {
            "created_at_iso": datetime.datetime.now().isoformat(), "git_commit": _git("rev-parse", "HEAD"),
            "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"), "git_tracked_changes": dirty,
            "git_dirty": bool(dirty), "physics_backend": BACKEND_DEFAULT, "steer_commit": args.commit,
            "u_bounds": [args.u_min, 1.0], "total_steps": args.steps, "seed": args.seed,
            "checkpoint_every": args.checkpoint_every, "mph_range": MPH_RANGE, "ttc_range_s": list(args.ttc_range),
            "scenario": "steer_brake_baseline.baseline_scenario_config (Town04)", "walkers": args.walker,
            "walker_speed_mps": args.walker_speed, "walker_change_s": args.walker_change_s,
            "lock_delay_s": args.lock_delay_s, "road_right_limit_m": args.road_right_limit_m,
            "merge_back": args.merge_back, "circuit_map": args.circuit_map, "left_lane_share": args.left_lane_share,
            "blank_inputs": args.blank_inputs, "raw_inputs": args.raw_inputs,
            "steer_rate_limit_per_s": args.steer_rate_limit, "max_brake": args.max_brake,
            "max_steer_angle_deg": args.max_steer_angle, "tire_friction": args.tire_friction,
            "hand_over_lead_s": HAND_OVER_LEAD_S, "sac": SAC_KWARGS,
            "reward": dataclasses.asdict(SteeringRewardConfig()),
            "python": sys.version,
        }
        with open(os.path.join(run_dir, "manifest.json"), "x") as f:
            json.dump(manifest, f, indent=2)
    commit, total, seed = manifest["steer_commit"], manifest["total_steps"], manifest["seed"]
    if args.resume and _latest_checkpoint(run_dir) is None:
        raise SystemExit(f"--resume: no checkpoint with a replay buffer in {run_dir}; refusing to start over there")
    if os.path.isfile(os.path.join(run_dir, "final_model.zip")):
        raise SystemExit(f"{run_dir} already has final_model.zip; nothing to do")
    log_path = os.path.join(run_dir, "progress.log")
    start_time = time.time()

    def log(line):
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def make_env(timesteps_done):
        # Reseeding from the step count makes a resumed run deterministic too, though not
        # identical to an uninterrupted one.
        # .get(): Week 5 manifests predate these keys and mean the stationary defaults.
        circuit, maps = {}, manifest.get("circuit_map") or []
        maps = [maps] if isinstance(maps, str) else maps  # Week 8 manifests hold one town as a string
        if maps:
            spot_rng = random.Random(seed * 7919 + timesteps_done)
            builders = {m: circuit_spot_builder(spot_rng, left_lane_share=manifest.get("left_lane_share", 0.0))
                        for m in maps}
            circuit = dict(map_name=maps[0], same_direction_passage=True, start_at_cruise_speed=True,
                           route_builder=builders[maps[0]])
        env = CarlaAEBEnv(steer_commit=commit, lock_delay_s=manifest.get("lock_delay_s", 0.0),
                          road_right_limit_m=manifest.get("road_right_limit_m"),
                          merge_back=manifest.get("merge_back", False), u_bounds=tuple(manifest["u_bounds"]),
                          raw_inputs=manifest.get("raw_inputs", False), port=args.port,
                          steer_rate_limit_per_s=manifest.get("steer_rate_limit_per_s"),
                          max_brake=manifest.get("max_brake"),
                          max_steer_angle_deg=manifest.get("max_steer_angle_deg"),
                          tire_friction=manifest.get("tire_friction"), **circuit)
        scenario = dict(walkers=manifest.get("walkers", ["stationary"]),
                        ttc_range=manifest.get("ttc_range_s", TTC_RANGE_S),
                        walker_speed_mps=manifest.get("walker_speed_mps"),
                        walker_change_s=manifest.get("walker_change_s"),
                        encounter_distance_m=CIRCUIT_APPROACH_M if manifest.get("circuit_map") else None)
        if len(maps) > 1:
            env = RotateMaps(env, builders)
        env = SkipApproach(env, random.Random(seed * 1_000_003 + timesteps_done), scenario)
        return BlankInputs(env, blank_indices(manifest.get("blank_inputs", [])))

    env, model, attempts = None, None, 0
    while True:
        try:
            ckpt = _latest_checkpoint(run_dir)
            env = make_env(0 if ckpt is None else ckpt[2])
            if ckpt is None:
                model = SAC("MlpPolicy", env, verbose=0, seed=seed, **SAC_KWARGS)
                log(f"[train] new run: {commit}, {total} steps, seed {seed} | evidence: {run_dir}")
            else:
                model = SAC.load(ckpt[0], env=env)
                model.load_replay_buffer(ckpt[1])
                log(f"[train] resumed {commit} from {os.path.basename(ckpt[0])} ({model.num_timesteps} steps done)")
            # ponytail: a crash loses the steps since the last checkpoint, and their episodes.csv rows stay
            # (numbering continues). Fine for smoke runs; checkpoint more often for long ones.
            callbacks = _make_callbacks(run_dir, log, start_time, manifest["checkpoint_every"])
            remaining = total - model.num_timesteps
            if remaining > 0:
                model.learn(total_timesteps=remaining, callback=callbacks, reset_num_timesteps=False)
            model.save(os.path.join(run_dir, "final_model"))
            log(f"[train] DONE {model.num_timesteps} steps | final model: {os.path.join(run_dir, 'final_model.zip')}")
            return 0
        except KeyboardInterrupt:
            log(f"[train] interrupted; resume with --resume {run_dir}")
            raise
        except Exception as exc:  # a CARLA crash must not lose the run
            attempts += 1
            log(f"[train] FAILED ({type(exc).__name__}: {exc}); attempt {attempts}")
            if not args.relaunch_carla or attempts >= 3:
                log(f"[train] STOPPING; resume with --resume {run_dir}")
                return 1
            if not _carla_port_open():
                _relaunch_carla(lambda line: log(line.replace("[test27]", "[train]")))
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass
                env = None


if __name__ == "__main__":
    sys.exit(main())
