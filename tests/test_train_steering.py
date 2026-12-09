import random
import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from carla_rl.rl.train_steering import MPH_RANGE, TTC_RANGE_S, sample_scenario  # noqa: E402


class SampleScenarioTests(unittest.TestCase):
    def test_defaults_draw_exactly_what_week5_drew(self):
        a, b = random.Random(7), random.Random(7)
        cfg = sample_scenario(a)
        mph, ttc = b.uniform(*MPH_RANGE), b.uniform(*TTC_RANGE_S)
        self.assertEqual((cfg.target_mph, cfg.trigger_ttc_s, cfg.walker_cross, cfg.walker_script),
                         (mph, ttc, "stationary", None))
        self.assertEqual(cfg.run_id, f"train_{mph:.1f}mph_ttc{ttc:.2f}")

    def test_dynamic_family_samples_both_walkers_in_range(self):
        rng = random.Random(1)
        cfgs = [sample_scenario(rng, walkers=["right_cross", "right_turn_back"], ttc_range=(0.5, 1.6))
                for _ in range(200)]
        self.assertEqual({c.run_id.split("_", 3)[3] for c in cfgs}, {"right_cross", "right_turn_back"})
        self.assertTrue(all(0.5 <= c.trigger_ttc_s <= 1.6 and c.walker_script is not None for c in cfgs))


class ArgsTests(unittest.TestCase):
    def test_right_only_by_default_and_both_sides_on_request(self):
        from carla_rl.rl.train_steering import _parse_args
        self.assertEqual(_parse_args(["--commit", "per_tick"]).u_min, 0.0)
        self.assertEqual(_parse_args(["--commit", "per_tick", "--u-min", "-1"]).u_min, -1.0)
        from carla_rl.rl import eval_encounters as e
        a = e._parse_args(["--suite", "test26", "--steer-commit", "per_tick", "--fixed-u", "-1", "-0.5", "--u-min", "-1"])
        self.assertEqual((a.u_min, a.fixed_u), (-1.0, [-1.0, -0.5]))


class RotateMapsTests(unittest.TestCase):
    def test_loads_the_next_town_every_block_of_episodes(self):
        import gymnasium
        from carla_rl.rl.train_steering import RotateMaps

        class _Env(gymnasium.Env):  # records the town of every episode, like CarlaAEBEnv's _map_name
            observation_space = action_space = gymnasium.spaces.Discrete(1)

            def __init__(self):
                self._map_name, self._route_builder, self.loads, self.episodes = "Town05_Opt", "b05", 0, []

            def _cleanup_actors(self):
                pass

            def _connect(self):
                self.loads += 1

            def reset(self, **kwargs):
                self.episodes.append((self._map_name, self._route_builder))
                return 0, {}

        env = _Env()
        rotating = RotateMaps(env, {"Town05_Opt": "b05", "Town01_Opt": "b01"}, every=2)
        for _ in range(6):
            rotating.reset()
        self.assertEqual([m for m, _ in env.episodes], ["Town05_Opt"] * 2 + ["Town01_Opt"] * 2 + ["Town05_Opt"] * 2)
        self.assertEqual(env.episodes[2], ("Town01_Opt", "b01"))  # each town keeps its own spot builder
        self.assertEqual(env.loads, 2)  # no reload when the first town is already loaded

    def test_several_towns_on_the_command_line(self):
        from carla_rl.rl.train_steering import _parse_args
        a = _parse_args(["--commit", "per_tick", "--circuit-map", "Town05_Opt", "Town01_Opt"])
        self.assertEqual(a.circuit_map, ["Town05_Opt", "Town01_Opt"])


class LeftSameDirectionTests(unittest.TestCase):
    def test_only_a_driving_lane_running_the_same_way(self):
        import carla
        from carla_rl.rl.train_steering import left_same_direction

        class Wp:
            def __init__(self, lane_id, lane_type=carla.LaneType.Driving, left=None):
                self.lane_id, self.lane_type, self._left = lane_id, lane_type, left

            def get_left_lane(self):
                return self._left

        same = Wp(-2)
        self.assertIs(left_same_direction(Wp(-3, left=same)), same)
        self.assertIsNone(left_same_direction(Wp(-1, left=Wp(1))))  # oncoming
        self.assertIsNone(left_same_direction(Wp(-3, left=Wp(-2, carla.LaneType.Parking))))
        self.assertIsNone(left_same_direction(Wp(-1)))


class WalkerSpawnRetryTests(unittest.TestCase):
    """reset() redraws a random training spot whose walker cannot spawn (a Town01 spot stopped two runs)."""

    def _env(self, fails, route_builder=object()):
        from carla_rl.rl.carla_env import CarlaAEBEnv
        env = CarlaAEBEnv.__new__(CarlaAEBEnv)
        env._config_fn, env._route_builder, env.setups = None, route_builder, 0

        def setup():
            env.setups += 1
            if env.setups <= fails:
                raise RuntimeError("[CarlaAEBEnv] Failed to spawn walker.")
        env._cleanup_actors, env._setup_episode, env._get_obs = (lambda: None), setup, (lambda: "obs")
        return env

    def test_blocked_spot_is_redrawn(self):
        env = self._env(fails=2)
        self.assertEqual(env.reset()[0], "obs")
        self.assertEqual(env.setups, 3)

    def test_gives_up_after_the_attempt_limit_or_on_a_fixed_route(self):
        from carla_rl.rl.carla_env import WALKER_SPAWN_ATTEMPTS
        with self.assertRaises(RuntimeError):
            self._env(fails=WALKER_SPAWN_ATTEMPTS).reset()
        env = self._env(fails=1, route_builder=None)
        with self.assertRaises(RuntimeError):
            env.reset()
        self.assertEqual(env.setups, 1)


if __name__ == "__main__":
    unittest.main()


class BlankInputsTests(unittest.TestCase):
    """Input ablation (2026-11-08): blanked inputs read 0 in training and, for that model, in evaluation."""

    def test_wrapper_zeroes_only_the_named_inputs_on_reset_and_step(self):
        import gymnasium
        import numpy as np
        from carla_rl.rl.train_steering import BlankInputs, blank_indices, observation_names

        class Ones(gymnasium.Env):
            observation_space = gymnasium.spaces.Box(-1.0, 1.0, (14,), np.float32)
            action_space = gymnasium.spaces.Box(-1.0, 1.0, (2,), np.float32)

            def reset(self, **kwargs):
                return np.ones(14, np.float32), {}

            def step(self, action):
                return np.ones(14, np.float32), 0.0, False, False, {}

        names = ["hazard_active", "obstacle_proximity_norm", "stopping_feasibility_norm"]
        idx = blank_indices(names)
        self.assertEqual(len(observation_names()), 14)
        env = BlankInputs(Ones(), idx)
        for obs in (env.reset()[0], env.step(np.zeros(2))[0]):
            self.assertEqual(sorted(np.flatnonzero(obs == 0).tolist()), sorted(idx))
            self.assertEqual(int((obs == 1).sum()), 11)
        self.assertTrue((BlankInputs(Ones(), []).reset()[0] == 1).all())  # empty list = unchanged

    def test_unknown_input_name_is_refused(self):
        from carla_rl.rl.train_steering import _parse_args, blank_indices
        with self.assertRaises(ValueError):
            blank_indices(["no_such_input"])
        with self.assertRaises(SystemExit):
            _parse_args(["--commit", "per_tick", "--blank-inputs", "no_such_input"])

    def test_policy_wrapper_feeds_blanked_inputs_and_reads_the_training_manifest(self):
        import json
        import tempfile
        import numpy as np
        from carla_rl.rl.train_steering import BlankedPolicy, blank_indices, trained_setting

        class Echo:
            critic = "inner-critic"

            def predict(self, obs, deterministic=True):
                return obs, None

        idx = blank_indices(["hazard_active"])
        p = BlankedPolicy(Echo(), idx)
        seen, _ = p.predict(np.ones(14, np.float32))
        self.assertEqual(np.flatnonzero(seen == 0).tolist(), idx)
        self.assertEqual(p.critic, "inner-critic")  # attributes pass through (critic recording)
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(trained_setting(f"{d}/final_model.zip", "blank_inputs", []), [])  # no manifest
            with open(f"{d}/manifest.json", "w") as f:
                json.dump({"blank_inputs": ["hazard_active"]}, f)
            self.assertEqual(trained_setting(f"{d}/final_model.zip", "blank_inputs", []), ["hazard_active"])
            self.assertFalse(trained_setting(f"{d}/final_model.zip", "raw_inputs", False))  # older manifest


class RawInputsTests(unittest.TestCase):
    """Input-reduction retrain (Week 10): current pedestrian position, road-only passage."""

    def test_raw_mode_drops_the_prediction_and_the_pedestrian_zone(self):
        from types import SimpleNamespace as NS
        from carla_rl.rl.carla_env import CarlaAEBEnv

        def env(raw):
            e = CarlaAEBEnv.__new__(CarlaAEBEnv)
            e._raw_inputs, e._road_extent = raw, (-7.0, 7.0)  # two lanes each side: room past the pedestrian
            e._frame_origin, e._frame_right = (0.0, 0.0), (0.0, 1.0)  # road runs along +x, right = +y
            e._vehicle = NS(get_transform=lambda: NS(location=NS(x=-20.0, y=0.0), rotation=NS(yaw=0.0)))
            e._walker = NS(get_location=lambda: NS(x=0.0, y=-2.0), get_velocity=lambda: NS(x=0.0, y=1.5))
            return e._steering_measurements(ego_speed_mps=10.0)  # 2 s to the line: predicted at +1.0 m

        cooked_passage, cooked = env(False)
        raw_passage, raw = env(True)
        self.assertAlmostEqual(cooked["pedestrian_lateral_m"], 1.0)
        self.assertAlmostEqual(raw["pedestrian_lateral_m"], -2.0)
        self.assertEqual(raw["pedestrian_lateral_speed_mps"], cooked["pedestrian_lateral_speed_mps"])
        self.assertEqual(len(raw_passage.intervals), 1)   # the whole road, nothing cut out
        self.assertEqual(len(cooked_passage.intervals), 2)  # the predicted pedestrian's zone cut out
        self.assertGreater(raw_passage.right_edge_m - raw_passage.left_edge_m,
                           cooked_passage.right_edge_m - cooked_passage.left_edge_m - 1e-9)

    def test_flag_reaches_the_manifest_parser(self):
        from carla_rl.rl.train_steering import _parse_args
        self.assertTrue(_parse_args(["--commit", "per_tick", "--raw-inputs"]).raw_inputs)
        self.assertFalse(_parse_args(["--commit", "per_tick"]).raw_inputs)
