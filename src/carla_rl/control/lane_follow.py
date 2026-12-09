"""
control/lane_follow.py

Step 8 modularization:
- Extract lane_follow_step() out of the main test2 script.
- Keep behavior identical; only move code into a helper module.
"""

import carla 
# pyright: reportMissingImports=false
import math
from carla_rl.geometry.math_utils import clamp, wrap_to_pi, yaw_deg_to_rad, get_speed_mps
from carla_rl.control.route_lateral_control import offset_point_xy, route_window, signed_lateral_offset_m
from carla_rl.perception.lidar_processing import (
    lidar_min_distance_ahead,
    lidar_min_distance_in_lane_noodle,
    lidar_min_distance_along_route_noodle,
    lidar_min_distances_along_route_corridors,
    lidar_min_distance_along_transition_corridor,
    lidar_min_along_path_distance_in_swept_tube,
)
from carla_rl.sim.map_drivability import check_corridor_drivability
from carla_rl.sim.vehicle_occupancy import check_corridor_occupancy, gather_occupancy_actors
from carla_rl.control.hazard_governance import GOVERNANCE_WIDTH_MARGIN_M
from carla_rl.control.ego_clearance_override import (
    compute_ego_pedestrian_distance_m,
    is_ego_geometrically_clear_of_pedestrian,
    is_pedestrian_behind_ego,
)
from carla_rl.geometry.pedestrian_contact import EGO_HALF_WIDTH_M
from carla_rl.geometry.swept_path_clearance import (
    ActivePathAuthorityDecision,
    DEFAULT_PATH_CLEAR_MARGIN_M,
    PATH_COMMIT_THRESHOLD_M,
    build_ego_rooted_path_xy,
    classify_swept_path_lidar_observation,
    is_active_path_release_blocked,
    pedestrian_clearance_from_swept_path_m,
    should_hold_for_blocked_active_path,
    update_active_path_authority,
    update_swept_path_clearance_decision,
)
# hazard_governance.select_hazard_governing_distance() is intentionally NOT
# wired in here -- see the DISABLED comment below where hazard_governing_*
# is computed for why. The wider corroborating corridor it depends on is
# still computed and exposed in telemetry (observational), matching this
# week's general pattern for not-yet-trusted signals.

# How many consecutive ticks the ego's ACTUAL position must be geometrically
# clear of the pedestrian's ACTUAL position (control/ego_clearance_override.py)
# before original-lane braking is suppressed. Same value/rationale as
# HAZARD_CLEAR_TICKS_REQ below (~0.2s at dt=0.02) -- a single-tick reading
# is not enough to trust given the sparse/false-clear failure modes already
# found in this project's other corridor-based attempts.
GEOMETRIC_CLEAR_TICKS_REQ = 10
# Swept-path clearance already combines positive ground-truth geometry,
# intended-path LiDAR, map drivability, vehicle occupancy, path commitment,
# and actual lateral motion. Five ticks (0.10s at dt=0.02) still rejects a
# one-frame blip without consuming the very small window before a full stop.
SWEPT_PATH_CLEAR_TICKS_REQ = 5
ACTIVE_PATH_COMMIT_TICKS_REQ = 5


# -------------------------------------------------
# Helpers for lane-following control step (called from main loop)
# -------------------------------------------------
def limit_steer_rate(steer_cmd, speed_state, fixed_dt):
    """Week 11 realism (opt-in): the applied steer may change by at most speed_state["steer_rate_limit_per_s"]
    per second (a slow steering rack; Izmirli, Nov 17). Missing/None = no limit (unchanged behavior).
    Remembers the applied steer in speed_state["steer_prev"]; the first tick of an episode is not limited."""
    rate = speed_state.get("steer_rate_limit_per_s")
    prev = speed_state.get("steer_prev")
    if rate is not None and prev is not None:
        steer_cmd = clamp(steer_cmd, prev - rate * fixed_dt, prev + rate * fixed_dt)
    speed_state["steer_prev"] = steer_cmd
    return steer_cmd


def _find_closest_route_index(route_points_world, loc, near_index=None):
    """
    Return the index of the route point closest to the current vehicle location
    (within route_window around near_index, the last match, when given).
    """
    if not route_points_world:
        return None

    best_i = None
    best_d2 = None

    for i in route_window(len(route_points_world), near_index):
        p = route_points_world[i]
        dx = p.x - loc.x
        dy = p.y - loc.y
        dz = p.z - loc.z
        d2 = dx * dx + dy * dy + dz * dz

        if (best_d2 is None) or (d2 < best_d2):
            best_d2 = d2
            best_i = i

    return best_i


def _get_route_target_point(route_points_world, loc, lookahead_m, near_index=None):
    """
    Pick a target point lookahead_m ahead along the planned route polyline.
    """
    if not route_points_world:
        return None, None

    start_i = _find_closest_route_index(route_points_world, loc, near_index)
    if start_i is None:
        return None, None

    traveled = 0.0
    prev = route_points_world[start_i]

    for i in range(start_i + 1, len(route_points_world)):
        curr = route_points_world[i]
        seg = prev.distance(curr)

        if traveled + seg >= lookahead_m:
            return curr, start_i

        traveled += seg
        prev = curr

    return route_points_world[-1], start_i


# -------------------------------------------------
# lane-follow control step
# -------------------------------------------------

def lane_follow_step(world, vehicle, lookahead_m, steer_gain,
                     target_speed_mps, fixed_dt, speed_state,
                     lidar_frame, FIXED_DT,
                     # -------------------------------------------------
                     # LiDAR braking "knobs" (defined in main() and passed in)
                     # -------------------------------------------------
                     base_distance_m,      # meters (minimum clearance even at low speed)
                     headway_seconds,      # seconds of time-gap scaling
                     panic_distance_m=0.0, # meters: inside this, slam full brake immediately (0 disables)
                     ramp_up_per_s=0.5,    # how fast brake increases per second
                     ramp_down_per_s=3.0,  # how fast brake decreases per second
                     brake_profile="proportional_ramp",  # see ScenarioConfig.brake_profile for options
                     rl_brake_override=None,  # float [0,1] set by RL agent; bypasses profile logic when not None
                     lateral_offset_m=0.0,  # signed route-relative target: +right / -left
                      pedestrian_x_m=None,  # ground-truth pedestrian world position (meters); None = feature disabled, zero behavior change
                      pedestrian_y_m=None,
                      use_geometric_clearance_override=False,
                      use_swept_path_clearance_override=False,
                      scripted_hazard_active=None,  # None = LiDAR decides (default); True/False = a script decides
                      scripted_brake_target=1.0,    # brake target while scripted_hazard_active is True
                      ):
    """
    Lane-follow "brain" for one simulation step (meaning one tick).

    What it does each time it gets called:
    1) Figure out which lane waypoint (lane center) the car is currently on.
    2) Pick a target waypoint some distance AHEAD on that lane (param lookahead_m).
       - lookahead makes steering smoother: so vehicle isn't aiming "at its feet", but rather ahead.
    3) Compute the angle from the car -> target point (where we WANT to face from our current position to match lookahead waypoint).
    4) Compare this angle to the car's current yaw (where we ARE facing).
       The difference is a heading/steering error.
    5) Convert that error into a steering command and apply control (so the car steers toward the target point).

    Important note:
    - This is NOT using a camera. It's using CARLA's map waypoints (ground truth lane center).
    - We now use a target-speed controller instead of a fixed throttle, so "10 mph" is easy to set.
    """


    if scripted_hazard_active is not None and (
        use_geometric_clearance_override or use_swept_path_clearance_override
    ):
        raise ValueError("scripted_hazard_active cannot be combined with the clearance overrides")

    carla_map = world.get_map() # used below to query waypoints "under" car

    # current pose of vehicle (position + rotation)
    tf = vehicle.get_transform()
    loc = tf.location # 3D position of car
    yaw_rad = yaw_deg_to_rad(tf.rotation.yaw) # convert yaw to radians (of car's rotation)

    # waypoint "under" the car (lane centerline)
    wp = carla_map.get_waypoint(
        loc,
        project_to_road=True, # if the car is slightly off lane, CARLA snaps the query to nearest road lane.
        lane_type=carla.LaneType.Driving # only consider driving lanes (ignore shoulders, sidewalks, etc.)
    )

    # -------------------------------------------------
    # Route-consistent steering target
    # -------------------------------------------------
    # If main() provided a planned route polyline, use it for steering too.
    # This keeps:
    # - route debug line
    # - pedestrian encounter waypoint
    # - lane-follow target
    # all on the SAME path.
    route_points_world = speed_state.get("route_points_world", None)

    requested_lateral_offset_m = float(lateral_offset_m)
    signed_route_lateral_offset_m = 0.0

    if route_points_world:
        route_center_target_loc, route_closest_i = _get_route_target_point(
            route_points_world, loc, lookahead_m, speed_state.get("route_index")
        )
        speed_state["route_index"] = route_closest_i

        if route_center_target_loc is None:
            vehicle.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0))
            print("lane_follow_step: no valid target point found on planned route!")
            return None

        target_x, target_y = offset_point_xy(
            route_points_world,
            route_center_target_loc,
            requested_lateral_offset_m,
        )
        target_loc = carla.Location(
            x=target_x,
            y=target_y,
            z=route_center_target_loc.z,
        )
        signed_route_lateral_offset_m = signed_lateral_offset_m(
            route_points_world, loc, route_closest_i
        )
    else:
        # fallback: old local lane-follow behavior
        next_list = wp.next(lookahead_m)

        if not next_list:
            vehicle.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0))
            print("lane_follow_step: no next waypoint found ahead!")
            return None

        target_wp = next_list[0]
        target_loc = target_wp.transform.location

        if abs(requested_lateral_offset_m) > 1e-9:
            raise ValueError(
                "lateral_offset_m requires route_points_world in speed_state."
            )

    # -------------------------------------------------
    # METRIC: cross-track error (CTE)
    # -------------------------------------------------
    # CTE = distance from the car's current position to the lane center point (waypoint under the car).
    # This is a direct measure of how well we are staying centered in the lane.
    # Units: meters.
    cte_m = loc.distance(wp.transform.location)

    DEBUG_POINT_Z_OFFSET = 0.5
    draw = speed_state.get("debug_draw", True)  # False: no markers (clean video recordings)
    # Pink dot = target waypoint the car is steering toward.
    # life_time slightly > FIXED_DT so it is refreshed each tick and disappears
    # immediately when the episode ends (no persistent trail).
    if draw:
        world.debug.draw_point(
            target_loc + carla.Location(z=DEBUG_POINT_Z_OFFSET),
            size=0.15,
            color=carla.Color(255,0,255), # pink
            life_time=FIXED_DT * 1.05
        )
    if draw and route_points_world and abs(requested_lateral_offset_m) > 1e-9:
        world.debug.draw_point(
            route_center_target_loc + carla.Location(z=DEBUG_POINT_Z_OFFSET),
            size=0.10,
            color=carla.Color(0, 255, 255),
            life_time=FIXED_DT * 1.05,
        )

    # Compute direction from car -> target point in the ground plane (ignore z).
    # dx, dy are "how far target is from me" in x and y: so like the difference between target and current location.
    dx = target_loc.x - loc.x
    dy = target_loc.y - loc.y

    # atan2(dy, dx) gives the angle (radians) pointing from car to the target in world coordinates.
    # This is the direction we WANT the car to face.
    target_angle = math.atan2(dy, dx)

    # Heading error = desired direction - current direction.
    # wrap_to_pi makes sure the error is the smallest-turn direction (no weird 358° turns and such).
    heading_error = wrap_to_pi(target_angle - yaw_rad)

    # Convert heading error into a steering command.
    # Bigger error => bigger steering magnitude.
    # steer_gain is just "how aggressive the steering corrections should be".
    steer_cmd = clamp(steer_gain * heading_error, -1.0, 1.0)  # CARLA steer must be within range: [-1, 1]
    steer_cmd = limit_steer_rate(steer_cmd, speed_state, fixed_dt)
    # steer_cmd is [-1, +1], so map it to [-MAX_CONE_YAW_DEG, +MAX_CONE_YAW_DEG]
    cone_yaw_deg = steer_cmd * speed_state.get("max_cone_yaw_deg", 25.0) 

    
    # -------------------------------------------------
    # LiDAR hazard check (LANE-NOODLE corridor):
    # -------------------------------------------------
    # NOTE: This defines "ahead" relative to the lane centerline waypoints,
    # so curves don't accidentally include roadside objects inside a straight cone.

    # Keep these defined no matter which hazard method is active,
    # so telemetry/debug return at end never crashes.
    cone_half = speed_state.get("cone_half_angle_deg", 15.0)
    max_lat_m = speed_state.get("cone_max_lateral_m", None)

    NOODLE_ENABLE = speed_state.get("noodle_enable", True)
    NOODLE_STEP_M = speed_state.get("noodle_step_m", 1.25)
    NOODLE_HALF_WIDTH_M = speed_state.get(
        "noodle_half_width_m",
        speed_state.get("cone_max_lateral_m", 2.0)
    )
    NOODLE_MAX_DIST_M = speed_state.get("noodle_max_dist_m", 80.0)
    NOODLE_X_MIN_M = speed_state.get("noodle_x_min_m", 1.0)

    d_min_ahead = None
    noodle_points_world = None

    corridor_distances_m = {}
    corridor_points_world = {}
    d_min_commanded_path_m = None
    d_min_left_candidate_m = None
    d_min_right_candidate_m = None
    d_min_transition_path_m = None
    d_min_transition_path_wide_m = None
    d_min_ego_swept_path_m = None
    transition_corridor_points_world = None
    ego_swept_path_points_xy = None
    commanded_path_drivability = None
    transition_path_drivability = None
    commanded_path_occupancy = None
    transition_path_occupancy = None

    if NOODLE_ENABLE:
        lidar_actor = speed_state.get("lidar_actor", None)
        route_points_world = speed_state.get("route_points_world", None)

        if route_points_world:
            if speed_state.get("monitor_lateral_corridors", False):
                candidate_offset_m = abs(
                    float(speed_state.get("candidate_lateral_offset_m", 1.5))
                )
                monitored_offsets = (
                    0.0,
                    requested_lateral_offset_m,
                    -candidate_offset_m,
                    candidate_offset_m,
                )
                corridor_distances_m, corridor_points_world = (
                    lidar_min_distances_along_route_corridors(
                        lidar_actor,
                        lidar_frame,
                        route_points_world,
                        loc,
                        lateral_offsets_m=monitored_offsets,
                        half_width_m=NOODLE_HALF_WIDTH_M,
                        z_min=-1.0,
                        z_max=2.5,
                        max_dist_m=NOODLE_MAX_DIST_M,
                        x_min_m=NOODLE_X_MIN_M,
                    )
                )
                d_min_ahead = corridor_distances_m.get(0.0)
                noodle_points_world = corridor_points_world.get(0.0)
                d_min_commanded_path_m = corridor_distances_m.get(
                    requested_lateral_offset_m
                )
                d_min_left_candidate_m = corridor_distances_m.get(
                    -candidate_offset_m
                )
                d_min_right_candidate_m = corridor_distances_m.get(
                    candidate_offset_m
                )
                speed_state["commanded_noodle_points_world"] = (
                    corridor_points_world.get(requested_lateral_offset_m)
                )

                transition_blend_distance_m = float(
                    speed_state.get("transition_blend_distance_m", 20.0)
                )
                d_min_transition_path_m, transition_corridor_points_world = (
                    lidar_min_distance_along_transition_corridor(
                        lidar_actor,
                        lidar_frame,
                        route_points_world,
                        loc,
                        start_offset_m=signed_route_lateral_offset_m,
                        target_offset_m=requested_lateral_offset_m,
                        blend_distance_m=transition_blend_distance_m,
                        half_width_m=NOODLE_HALF_WIDTH_M,
                        z_min=-1.0,
                        z_max=2.5,
                        max_dist_m=NOODLE_MAX_DIST_M,
                        x_min_m=NOODLE_X_MIN_M,
                    )
                )

                # One ego-rooted swept path for the opt-in safety experiment.
                # It starts at the exact current ego center, then follows the
                # already-computed intended transition path. Its LiDAR query
                # uses along-path distance and no sensor-local forward-X gate.
                ego_swept_path_points_xy = build_ego_rooted_path_xy(
                    ego_x_m=loc.x,
                    ego_y_m=loc.y,
                    path_points=transition_corridor_points_world,
                )
                if use_swept_path_clearance_override:
                    d_min_ego_swept_path_m = (
                        lidar_min_along_path_distance_in_swept_tube(
                            lidar_actor,
                            lidar_frame,
                            ego_swept_path_points_xy,
                            tube_half_width_m=(
                                EGO_HALF_WIDTH_M + DEFAULT_PATH_CLEAR_MARGIN_M
                            ),
                            z_min=-1.0,
                            z_max=2.5,
                            min_along_path_m=NOODLE_X_MIN_M,
                            max_along_path_m=NOODLE_MAX_DIST_M,
                        )
                    )

                # Separate, WIDER corroborating query for the braking-
                # governance decision only (see control/hazard_governance.py). Not
                # used for the visualized/telemetry transition corridor
                # above -- that stays at the normal width for consistency
                # with prior artifacts/runs/plots. This one exists purely to catch a
                # pedestrian sitting just outside the normal corridor's
                # narrow band, which is exactly what produced the
                # 2026-09-18 false-clear regression.
                d_min_transition_path_wide_m, _ = (
                    lidar_min_distance_along_transition_corridor(
                        lidar_actor,
                        lidar_frame,
                        route_points_world,
                        loc,
                        start_offset_m=signed_route_lateral_offset_m,
                        target_offset_m=requested_lateral_offset_m,
                        blend_distance_m=transition_blend_distance_m,
                        half_width_m=NOODLE_HALF_WIDTH_M + GOVERNANCE_WIDTH_MARGIN_M,
                        z_min=-1.0,
                        z_max=2.5,
                        max_dist_m=NOODLE_MAX_DIST_M,
                        x_min_m=NOODLE_X_MIN_M,
                    )
                )

                # -------------------------------------------------
                # Map-based drivability check (independent of LiDAR clearance)
                # -------------------------------------------------
                # LiDAR clearance answers "is anything in this corridor right
                # now?"; this answers "is this corridor geometrically on a
                # driving lane at all?" A path can be LiDAR-clear and still
                # run off the road, or vice versa -- neither substitutes for
                # the other. project_to_road=False inside check_corridor_
                # drivability is what makes this meaningful: it refuses to
                # silently snap an off-road sample onto the nearest road.
                # Observational only in this first version: it does not gate
                # braking or steering.
                if speed_state.get("monitor_map_drivability", True):
                    commanded_path_drivability = check_corridor_drivability(
                        carla_map,
                        corridor_points_world.get(requested_lateral_offset_m),
                    )
                    transition_path_drivability = check_corridor_drivability(
                        carla_map, transition_corridor_points_world
                    )

                # -------------------------------------------------
                # Dynamic vehicle-occupancy check (independent of LiDAR
                # clearance and map drivability)
                # -------------------------------------------------
                # Map drivability answers "is this corridor on a driving
                # lane at all?"; LiDAR clearance answers "is any material
                # return sitting in this corridor right now?" -- neither
                # answers "is another VEHICLE currently occupying this
                # corridor?" specifically. This is the "check whether a car
                # is in its way to swerve" gap the advisor raised
                # (2026-09-08) and Quentin flagged (2026-09-18) as the one
                # traffic-related addition promoted into Week 3. Kept
                # observational this week, same as the drivability check
                # above: it does not gate braking or steering.
                if speed_state.get("monitor_vehicle_occupancy", True):
                    occupancy_actors = gather_occupancy_actors(world, vehicle)
                    commanded_path_occupancy = check_corridor_occupancy(
                        corridor_points_world.get(requested_lateral_offset_m),
                        occupancy_actors,
                        lateral_half_width_m=NOODLE_HALF_WIDTH_M,
                    )
                    transition_path_occupancy = check_corridor_occupancy(
                        transition_corridor_points_world,
                        occupancy_actors,
                        lateral_half_width_m=NOODLE_HALF_WIDTH_M,
                    )
            else:
                d_min_ahead, noodle_points_world = lidar_min_distance_along_route_noodle(
                    lidar_actor,
                    lidar_frame,
                    route_points_world,
                    loc,
                    half_width_m=NOODLE_HALF_WIDTH_M,
                    z_min=-1.0,
                    z_max=2.5,
                    max_dist_m=NOODLE_MAX_DIST_M,
                    x_min_m=NOODLE_X_MIN_M
                )
        else:
            d_min_ahead, noodle_points_world = lidar_min_distance_in_lane_noodle(
                world,
                vehicle,
                lidar_actor,
                lidar_frame,
                lookahead_m=lookahead_m,
                step_m=NOODLE_STEP_M,
                half_width_m=NOODLE_HALF_WIDTH_M,
                z_min=-1.0,
                z_max=2.5,
                max_dist_m=NOODLE_MAX_DIST_M,
                x_min_m=NOODLE_X_MIN_M
            )

    # stash points for debug drawing in main()
    speed_state["noodle_points_world"] = noodle_points_world
    speed_state["corridor_distances_m"] = corridor_distances_m
    speed_state["corridor_points_world"] = corridor_points_world
    speed_state["transition_corridor_points_world"] = transition_corridor_points_world
    
    # -------------------------------------------------
    # SPEED + HAZARD CONTROL (MODE-BASED / HIERARCHICAL)
    # -------------------------------------------------
    # Goal:
    # - throttle and brake NEVER fight each other
    # - if hazard is active, throttle is fully suppressed
    # - if we stop due to hazard, we hold position without jitter
    # - once hazard clears, smoothly transition back to cruise
    #
    # NOTE: we keep your existing braking math (trigger distance, brake_target, ramp smoothing)
    # exactly the same, but we decide who "owns" the throttle/brake using a simple mode variable.

    # Always compute these so telemetry return stays consistent:
    speed_mps = get_speed_mps(vehicle)  #  measure current speed (m/s) so we can compare to target
    speed_error = target_speed_mps - speed_mps  #  positive = too slow, negative = too fast

    # -------------------------------------------------
    # binary LiDAR braking logic below:
    # -------------------------------------------------
    # NOTE: base_distance_m / headway_seconds are defined in main() and passed into this function.
    # trigger_distance = base_distance_m + speed_mps * headway_seconds
    trigger_distance_m = base_distance_m + speed_mps * headway_seconds
    # trigger_distance_m is the distance at which we want to start braking based on LiDAR hazard detection.

    # -------------------------------------------------
    # Which corridor's LiDAR reading governs the braking hazard decision
    # -------------------------------------------------
    # DISABLED AGAIN 2026-09-18 (second round). hazard_governance.
    # select_hazard_governing_distance() was hardened with a wider
    # corroborating corridor after a first attempt produced a dangerous
    # false-clear (min_ped_distance=1.99m, min_TTC=0.37s, zero braking).
    # That specific danger IS fixed -- a live re-run of the exact failing
    # configuration, then the full 12-run matrix with its automated
    # dangerous-near-miss detector, both came back clean (0/12 near misses).
    #
    # But the full matrix surfaced a DIFFERENT problem: hazard_governing_
    # source itself flip-flops tick-to-tick between "original" and
    # "transition" as the two corridors' readings cross each other's
    # thresholds independently, causing visible drive_mode chatter
    # (CRUISE <-> HAZARD_BRAKE <-> RECOVER repeatedly within ~2 seconds in
    # one live run) and a real behavioral regression: `recovered` dropped
    # from the safe baseline's 4/12 to 1/12, and one run's outcome degraded
    # from slowed_avoided to full_stop. Passing the specific near-miss
    # check does not mean this is safe to ship -- it has a different, real
    # cost (control chatter, worse recovery completion) that needs its own
    # fix (e.g. hysteresis/a minimum dwell time on the governing SOURCE
    # itself, not just a wider corridor) before another attempt (tried and reverted 2026-09-18).
    hazard_governing_distance_m = d_min_ahead
    hazard_governing_source = "original"

    hazard_active = (
        hazard_governing_distance_m is not None and
        hazard_governing_distance_m < trigger_distance_m
    )

    # -------------------------------------------------
    # Ego-rooted swept-path experiment (opt-in, off by default)
    # -------------------------------------------------
    # Before path commitment, swept LiDAR is additive so an obstacle on the
    # intended maneuver cannot be missed while the original route still owns
    # braking (test16's coverage gap). The stable authority decision below
    # then makes the swept path exclusive for the rest of the maneuver. This
    # is not yet a general object tracker; pedestrian ground truth remains an
    # explicit experimental limitation for authorizing that handoff.
    if use_swept_path_clearance_override and d_min_ego_swept_path_m is not None:
        if (
            hazard_governing_distance_m is None
            or d_min_ego_swept_path_m < hazard_governing_distance_m
        ):
            hazard_governing_distance_m = d_min_ego_swept_path_m
            hazard_governing_source = "ego_swept"
        if d_min_ego_swept_path_m < trigger_distance_m:
            hazard_active = True

    swept_path_clearance_m = None
    swept_path_clear_now = False
    if (
        use_swept_path_clearance_override
        and pedestrian_x_m is not None
        and pedestrian_y_m is not None
        and ego_swept_path_points_xy
        and abs(requested_lateral_offset_m) > PATH_COMMIT_THRESHOLD_M
    ):
        swept_path_clearance_m = pedestrian_clearance_from_swept_path_m(
            pedestrian_x_m=pedestrian_x_m,
            pedestrian_y_m=pedestrian_y_m,
            path_points=ego_swept_path_points_xy,
        )
    swept_path_decision = update_swept_path_clearance_decision(
        previous_clear_ticks=speed_state.get("swept_path_clear_ticks", 0),
        required_clear_ticks=SWEPT_PATH_CLEAR_TICKS_REQ,
        requested_lateral_offset_m=requested_lateral_offset_m,
        actual_lateral_offset_m=signed_route_lateral_offset_m,
        clearance_m=swept_path_clearance_m,
        path_drivability_status=(
            transition_path_drivability.get("status")
            if transition_path_drivability is not None
            else None
        ),
        path_occupancy_status=(
            transition_path_occupancy.get("status")
            if transition_path_occupancy is not None
            else None
        ),
        lidar_distance_m=d_min_ego_swept_path_m,
        trigger_distance_m=trigger_distance_m,
    )
    swept_path_clear_now = swept_path_decision.clear_now
    speed_state["swept_path_clear_ticks"] = (
        swept_path_decision.consecutive_clear_ticks
    )
    swept_path_confirmed_clear = swept_path_decision.confirmed_clear
    if swept_path_confirmed_clear:
        hazard_active = False
        hazard_governing_distance_m = d_min_ego_swept_path_m
        hazard_governing_source = "ego_swept_clear"

    # Stable single-path authority handoff. The original route governs until
    # the ego has genuinely entered a pedestrian-clear maneuver path. After
    # commitment, only the ego-rooted intended path governs; an obstacle on
    # that path is therefore handled at its own swept-LiDAR distance instead
    # of keeping an unrelated original-lane pedestrian active.
    if use_swept_path_clearance_override:
        active_path_authority = update_active_path_authority(
            authority_was_active=(
                speed_state.get("active_braking_path") == "ego_swept"
            ),
            previous_commit_ticks=speed_state.get("active_path_commit_ticks", 0),
            required_commit_ticks=ACTIVE_PATH_COMMIT_TICKS_REQ,
            requested_lateral_offset_m=requested_lateral_offset_m,
            actual_lateral_offset_m=signed_route_lateral_offset_m,
            pedestrian_clearance_m=swept_path_clearance_m,
            pedestrian_clearance_required=(
                pedestrian_x_m is not None and pedestrian_y_m is not None
            ),
            path_drivability_status=(
                transition_path_drivability.get("status")
                if transition_path_drivability is not None
                else None
            ),
        )
    else:
        active_path_authority = ActivePathAuthorityDecision(
            active=False,
            consecutive_commit_ticks=0,
        )
    speed_state["active_path_commit_ticks"] = (
        active_path_authority.consecutive_commit_ticks
    )
    speed_state["active_braking_path"] = (
        "ego_swept" if active_path_authority.active else "original"
    )
    if use_swept_path_clearance_override and active_path_authority.active:
        hazard_governing_distance_m = d_min_ego_swept_path_m
        hazard_governing_source = "ego_swept_active"
        hazard_active = (
            d_min_ego_swept_path_m is not None
            and d_min_ego_swept_path_m < trigger_distance_m
        )

    swept_path_lidar_status = classify_swept_path_lidar_observation(
        d_min_ego_swept_path_m, trigger_distance_m
    )

    # -------------------------------------------------
    # Geometric ego-clearance override (2026-09-27, opt-in, off by default)
    # -------------------------------------------------
    # Original-lane braking above is blind to the ego's own actual position
    # -- it only knows whether the original lane was EVER occupied, never
    # whether the ego has since physically cleared the pedestrian via a
    # verified-safe swerve (test17 finding). This suppresses hazard_active
    # ONLY when the ego's real, current position is confirmed clear of the
    # pedestrian's real, current position for GEOMETRIC_CLEAR_TICKS_REQ
    # consecutive ticks -- ground truth, not a second LiDAR corridor (the
    # mechanism that failed twice before: false clearance, then chatter).
    # pedestrian_x_m/y_m default to None, so every existing caller that
    # doesn't pass them gets byte-for-byte identical behavior to before.
    if (
        use_geometric_clearance_override
        and pedestrian_x_m is not None
        and pedestrian_y_m is not None
    ):
        _fwd = tf.get_forward_vector()
        _ego_pedestrian_distance_m = compute_ego_pedestrian_distance_m(
            ego_x_m=loc.x, ego_y_m=loc.y,
            pedestrian_x_m=pedestrian_x_m, pedestrian_y_m=pedestrian_y_m,
        )
        _pedestrian_is_behind = is_pedestrian_behind_ego(
            ego_x_m=loc.x, ego_y_m=loc.y,
            ego_forward_x=_fwd.x, ego_forward_y=_fwd.y,
            pedestrian_x_m=pedestrian_x_m, pedestrian_y_m=pedestrian_y_m,
        )
        if _pedestrian_is_behind and is_ego_geometrically_clear_of_pedestrian(distance_m=_ego_pedestrian_distance_m):
            speed_state["geometric_clear_ticks"] = speed_state.get("geometric_clear_ticks", 0) + 1
        else:
            speed_state["geometric_clear_ticks"] = 0
    else:
        speed_state["geometric_clear_ticks"] = 0

    # geometric_confirmed_clear is applied to BOTH hazard_active (below,
    # suppresses new/continued braking) and hazard_clear (further down,
    # lets the mode state machine actually transition HAZARD_BRAKE/STOP_HOLD
    # -> RECOVER) -- applying it to only one of the two would leave the mode
    # stuck in HAZARD_BRAKE with throttle force-suppressed even after
    # brake_target has already dropped to 0, which would look like "slows
    # down and coasts" rather than the "swerve without unnecessary braking"
    # this override exists to demonstrate.
    geometric_confirmed_clear = speed_state["geometric_clear_ticks"] >= GEOMETRIC_CLEAR_TICKS_REQ
    geometric_clear_can_release = (
        geometric_confirmed_clear and not active_path_authority.active
    )
    if geometric_clear_can_release:
        hazard_active = False

    # -------------------------------------------------
    # Scripted ("oracle onset") hazard decision (2026-10-02, opt-in)
    # -------------------------------------------------
    # For the steering-plus-braking baseline: every controller must start
    # reacting at the SAME predeclared moment, independent of LiDAR detection
    # timing, so the comparison measures physical achievability rather than
    # perception. When scripted_hazard_active is not None it replaces the
    # LiDAR hazard decision (LiDAR distances are still measured and logged);
    # the brake ramp, mode state machine, and STOP_HOLD logic are unchanged.
    # None (the default) leaves every existing caller's behavior identical.
    hazard_source = "lidar"
    if scripted_hazard_active is not None:
        hazard_active = bool(scripted_hazard_active)
        hazard_source = "scripted"

    active_path_occupancy_status = (
        transition_path_occupancy.get("status")
        if transition_path_occupancy is not None
        else None
    )
    active_path_release_blocked = is_active_path_release_blocked(
        active_path_authority=active_path_authority.active,
        path_occupancy_status=active_path_occupancy_status,
    )

    # -------------------------------------------------
    # Simple brake ramp (optional comfort layer)
    # -------------------------------------------------
    # Goal: reduce 'on/off' / '0/1' jitter, but still allow emergency full brake close-in.
    # NOTE: panic_distance_m is defined in main() and passed into this function.

    # -------------------------------------------------
    # Brake profile: compute brake_target from obstacle distance
    # -------------------------------------------------
    # All profiles share the same ramp-rate limiter below, so comparisons
    # are fair -- only the *target* differs, not the ramp speed.
    #
    # penetration = 0.0 at the trigger edge (just entered hazard zone)
    #             = 1.0 at panic_distance (worst-case, closest point)
    #
    # Profiles:
    #   proportional_ramp  -- brake_target = penetration        (linear, baseline)
    #   step_constant      -- brake_target = 1.0 immediately    (slam-brakes, max jerk)
    #   cautious_ramp      -- brake_target = min(penetration, 0.5) (half-force cap)
    #   exponential        -- brake_target = penetration^2      (gentle->urgent curve)

    brake_target = 0.0
    if hazard_active and hazard_governing_distance_m is not None:
        if panic_distance_m > 0.0 and hazard_governing_distance_m <= panic_distance_m:
            brake_target = 1.0
        else:
            denom = max(1e-3, (trigger_distance_m - max(0.0, panic_distance_m)))
            penetration = clamp(
                (trigger_distance_m - hazard_governing_distance_m) / denom, 0.0, 1.0
            )

            if brake_profile == "step_constant":
                brake_target = 1.0
            elif brake_profile == "cautious_ramp":
                brake_target = clamp(penetration, 0.0, 0.5)
            elif brake_profile == "exponential":
                brake_target = penetration * penetration
            else:
                # "proportional_ramp" (default) and any unknown value
                brake_target = penetration
    if scripted_hazard_active:
        brake_target = clamp(float(scripted_brake_target), 0.0, 1.0)

    # RL override: agent's chosen brake force replaces profile-computed target.
    # The ramp limiter still applies, so the agent doesn't need to learn smoothing.
    if rl_brake_override is not None:
        brake_target = float(max(0.0, min(1.0, rl_brake_override)))

    # Ramp brake_prev toward brake_target
    b_prev = speed_state.get("brake_prev", 0.0)

    if brake_target > b_prev:
        b_new = min(brake_target, b_prev + ramp_up_per_s * fixed_dt)
    else:
        b_new = max(brake_target, b_prev - ramp_down_per_s * fixed_dt)

    # NOTE: we don't commit brake_prev until we know which mode we're in (below).


    # -------------------------------------------------
    # Drive modes (simple state machine)
    # -------------------------------------------------
    # This prevents the PI speed controller from "fighting" hazard braking at low speeds.

    # --- small "near stop" threshold ---
    STOP_SPEED_EPS_MPS = 0.20   # ~0.45 mph (tune if needed)

    # --- hazard exit tuning (prevents mode flipping due to LiDAR noise) ---
    HAZARD_CLEAR_MARGIN_M = 1.0     # must be this much ABOVE trigger distance to consider "clear"
    HAZARD_CLEAR_TICKS_REQ = 10     # must be clear for this many ticks in a row (~0.2s at dt=0.02)

    # --- hold tuning ---
    HOLD_BRAKE = 0.25              # steady brake to prevent creeping at standstill (tune)
    USE_HANDBRAKE_IN_HOLD = True   # optional: makes the stop rock-solid
    
    # --- CRUISE smoothing knobs (prevents snap throttle<->brake transitions) ---
    OVERSPEED_COAST_START_MPS = 0.3*0.44704    # if we're >0.3mph too fast, stop throttling (coast)
    OVERSPEED_BRAKE_START_MPS = 0.8*0.44704   # if we're >0.8mph too fast, start gentle braking
    # was 2mph -- matched CRUISE_BRAKE_DISABLE_BAND exactly, so overspeed braking NEVER fired for small
    # overshoots. At 35mph+ the car had enough momentum that coasting alone couldn't damp oscillations.

    # --- Disable cruise braking near target (prevents mystery braking) ---
    CRUISE_BRAKE_DISABLE_BAND_MPS = 0.5*0.44704  # +/-~0.5mph band -- was 2mph which masked all overspeed braking

    # --- Slew limiters (smooth commands) ---
    THROTTLE_SLEW_PER_S = 1.5
    CRUISE_BRAKE_SLEW_PER_S = 2.5

    # --- PI integrator bleed when overspeeding (reduces ping-pong) ---
    # 0.95 was too aggressive (7.7% remaining after 1s → chronic undershoot).
    # 0.999 was too gentle (95% remaining → no damping of overshoot).
    # 0.98 per tick = ~36% remaining after 1s: drains integrator during overshoot without causing undershoot.
    ITERM_DECAY_WHEN_OVERSPEED = 0.98

    # Defaults (these will be applied this tick)
    throttle_cmd = 0.0
    brake_cmd = 0.0
    hand_brake_cmd = False

    # Mode memory (stored in speed_state so it persists tick-to-tick)
    prev_mode = speed_state.get("drive_mode", "CRUISE")
    mode = prev_mode  # CRUISE | HAZARD_BRAKE | STOP_HOLD | RECOVER

    # Decide if hazard is "really clear" (more conservative than hazard_active False).
    #
    # When in STOP_HOLD: require a POSITIVE confirmation that the obstacle is far
    # away. A None governing reading means the LiDAR returned nothing — this
    # happens when a stopped pedestrian falls into a scan gap or their mesh
    # settles at very close range. Treating None as "clear" here caused the
    # ego to resume and drive into a stopped pedestrian. In STOP_HOLD,
    # None = "unknown" not "safe".
    #
    # In all other modes: None still means nothing detected = clear (normal cruise).
    #
    # Uses hazard_governing_distance_m (not the raw original-corridor
    # d_min_ahead) so hazard-clear detection and hazard-active detection
    # always agree on which corridor is being judged this tick.
    if prev_mode == "STOP_HOLD":
        hazard_clear = (
            hazard_governing_distance_m is not None and
            hazard_governing_distance_m > (trigger_distance_m + HAZARD_CLEAR_MARGIN_M)
        ) or geometric_clear_can_release or swept_path_confirmed_clear
    else:
        hazard_clear = (
            (hazard_governing_distance_m is None) or
            (hazard_governing_distance_m > (trigger_distance_m + HAZARD_CLEAR_MARGIN_M))
        ) or geometric_clear_can_release or swept_path_confirmed_clear

    # A speed-dependent LiDAR threshold may shrink below a still-stationary
    # vehicle as the ego slows. Do not interpret that as permission to resume
    # while actor occupancy says the committed path remains blocked.
    if active_path_release_blocked:
        hazard_clear = False
    if scripted_hazard_active is not None:
        hazard_clear = not scripted_hazard_active

    # Count consecutive clear ticks (for stability)
    if hazard_clear:
        speed_state["hazard_clear_ticks"] = speed_state.get("hazard_clear_ticks", 0) + 1
    else:
        speed_state["hazard_clear_ticks"] = 0

    # The swept-path decision already contains its own consecutive-clear
    # latch. Requiring the generic state machine to debounce it a second time
    # delayed release until after test18 case A had physically stopped.
    hazard_clear_stable = (
        speed_state["hazard_clear_ticks"] >= HAZARD_CLEAR_TICKS_REQ
        or swept_path_confirmed_clear
    )

    # ----------------
    # MODE TRANSITIONS
    # ----------------
    if mode == "CRUISE":
        if hazard_active:
            mode = "HAZARD_BRAKE"

    elif mode == "HAZARD_BRAKE":
        if (
            hazard_active and speed_mps <= STOP_SPEED_EPS_MPS
        ) or should_hold_for_blocked_active_path(
            release_blocked=active_path_release_blocked,
            speed_mps=speed_mps,
        ):
            mode = "STOP_HOLD"
        elif hazard_clear_stable:
            mode = "RECOVER"

    elif mode == "STOP_HOLD":
        if hazard_clear_stable:
            mode = "RECOVER"

    elif mode == "RECOVER":
        if hazard_active:
            mode = "HAZARD_BRAKE"  # re-arm immediately if hazard returns while recovering
        elif speed_state.get("brake_prev", 0.0) <= 0.02:
            mode = "CRUISE"

    # Zero integrator on first tick of RECOVER so PI starts fresh when cruise resumes.
    if prev_mode != "RECOVER" and mode == "RECOVER":
        speed_state["i_term"] = 0.0

    speed_state["drive_mode"] = mode


    # ---------------------
    # ACTIONS (PER MODE)
    # ---------------------
    if mode == "CRUISE":
        # -------------------------------------------------
        # target-speed controller (smoothed + coast band + taper)
        # -------------------------------------------------
        KP = speed_state["kp"]
        KI = speed_state["ki"]

        # PI integration with clamped anti-windup.
        # Back-calculation anti-windup was removed: when KP alone saturates the output
        # (KP * large_error >> 1.0), back-calculation sets i_term deeply negative, destroying
        # accumulated error memory and causing slow/no convergence to target speed.
        # Simple clamp is the right tool: i_term is bounded so its max contribution is I_TERM_MAX * KI.
        # During the hard-acceleration phase KP dominates (full throttle); once within ~2mph of target
        # the integrator contribution takes over for steady-state tracking.
        speed_state["i_term"] += speed_error * fixed_dt
        I_TERM_MAX = 5.0   # KI * I_TERM_MAX = max I contribution to throttle (0.10 * 5.0 = 0.50)
        speed_state["i_term"] = clamp(speed_state["i_term"], -I_TERM_MAX, I_TERM_MAX)

        throttle_raw = clamp(KP * speed_error + KI * speed_state["i_term"], 0.0, 1.0)

        brake_raw = 0.0

        # -------------------------------------------------
        # Overspeed logic (coast band + brake band)
        # -------------------------------------------------
        # NOTE: approach taper was removed. It scaled down both P and I contributions near target,
        # creating a false equilibrium ~3mph below target speed. The i_term clamp above now limits
        # overshoot without sacrificing steady-state tracking.
        overspeed_mps = -speed_error  # positive if too fast

        if overspeed_mps > OVERSPEED_COAST_START_MPS:
            # bleed integrator so throttle doesn't snap back
            speed_state["i_term"] *= ITERM_DECAY_WHEN_OVERSPEED

            # cut throttle first
            throttle_raw = 0.0

            if overspeed_mps > OVERSPEED_BRAKE_START_MPS:
                brake_raw = clamp(
                    (overspeed_mps - OVERSPEED_BRAKE_START_MPS) * 0.35,
                    0.0,
                    1.0
                )
            else:
                brake_raw = 0.0  # coast only

        # -------------------------------------------------
        # Guard: never cruise-brake if we're close enough to target speed
        # -------------------------------------------------
        if abs(speed_error) <= CRUISE_BRAKE_DISABLE_BAND_MPS:
            brake_raw = 0.0

        # -------------------------------------------------
        # Slew-rate limiting (prevents snap transitions)
        # -------------------------------------------------

        # --- throttle smoothing ---
        t_prev = speed_state.get("throttle_prev", 0.0)
        max_t_step = THROTTLE_SLEW_PER_S * fixed_dt
        throttle_cmd = clamp(throttle_raw, t_prev - max_t_step, t_prev + max_t_step)
        throttle_cmd = clamp(throttle_cmd, 0.0, 1.0)

        # --- brake smoothing (cruise only) ---
        b_prev_cruise = speed_state.get("brake_prev_cruise", 0.0)

        if brake_raw <= 1e-6:
            # clear aggressively so no lingering brake near target
            brake_cmd = 0.0
            speed_state["brake_prev_cruise"] = 0.0
        else:
            max_b_step = CRUISE_BRAKE_SLEW_PER_S * fixed_dt
            brake_cmd = clamp(brake_raw, b_prev_cruise - max_b_step, b_prev_cruise + max_b_step)
            brake_cmd = clamp(brake_cmd, 0.0, 1.0)
            speed_state["brake_prev_cruise"] = brake_cmd

        # store previous throttle for next tick
        speed_state["throttle_prev"] = throttle_cmd

        # In cruise, clear the hazard brake ramp state
        speed_state["brake_prev"] = 0.0
        b_new = 0.0


    elif mode == "HAZARD_BRAKE":
        # IMPORTANT: stop PI from "charging up" while hazard braking
        speed_state["i_term"] *= 0.90

        # If hazard is active, throttle is fully suppressed (no fighting)
        throttle_cmd = 0.0

        # Apply ramped brake (your same ramp logic)
        speed_state["brake_prev"] = b_new
        brake_cmd = b_new
        
        # --- keep slew-limiter state sane across mode transitions ---
        speed_state["throttle_prev"] = throttle_cmd
        speed_state["brake_prev_cruise"] = 0.0


    elif mode == "STOP_HOLD":
        # When stopped due to hazard: do NOT let PI request throttle at all
        speed_state["i_term"] = 0.0

        throttle_cmd = 0.0

        # Hold steady brake to prevent creeping / micro-movement
        b_new = max(speed_state.get("brake_prev", 0.0), HOLD_BRAKE)
        speed_state["brake_prev"] = b_new
        brake_cmd = b_new

        # For telemetry, just say the ramp target is what we're holding
        brake_target = b_new

        if USE_HANDBRAKE_IN_HOLD:
            hand_brake_cmd = True
        
        # --- keep slew-limiter state sane across mode transitions ---
        speed_state["throttle_prev"] = throttle_cmd
        speed_state["brake_prev_cruise"] = 0.0


    elif mode == "RECOVER":
        # Smoothly ramp brake down to zero, THEN allow cruise to take over
        speed_state["i_term"] = 0.0  # hold at zero so PI is fresh when CRUISE resumes (no windup burst)

        throttle_cmd = 0.0

        # Ramp brake down toward 0 using your ramp_down_per_s
        b_prev = speed_state.get("brake_prev", 0.0)
        b_new = max(0.0, b_prev - ramp_down_per_s * fixed_dt)
        speed_state["brake_prev"] = b_new
        brake_cmd = b_new

        brake_target = 0.0

        # --- keep slew-limiter state sane across mode transitions ---
        speed_state["throttle_prev"] = throttle_cmd
        speed_state["brake_prev_cruise"] = 0.0


    # FINAL HARD GUARANTEE: if braking, no throttle (prevents controls fighting)
    if brake_cmd > 0.001:
        throttle_cmd = 0.0


    # -------------------------------------------------
    # Apply the control to the vehicle.
    # -------------------------------------------------
    control = carla.VehicleControl(
        throttle=throttle_cmd,  #  throttle comes from speed controller now
        steer=steer_cmd,
        brake=brake_cmd,  #  brake comes from speed controller when overspeeding
        hand_brake=hand_brake_cmd
    )
    vehicle.apply_control(control)

    # Return "telemetry" so main() can log metrics without recomputing everything.
    return {
        "cte_m": cte_m,                     # lane centering error (meters)
        "heading_error_rad": heading_error, # heading misalignment (radians)
        "steer_cmd": steer_cmd,             # applied steering command [-1,1]
        "lateral_offset_requested_m": requested_lateral_offset_m,
        "signed_route_lateral_offset_m": signed_route_lateral_offset_m,
        "lateral_offset_error_m": requested_lateral_offset_m - signed_route_lateral_offset_m,
        "speed_mps": speed_mps,             # measured speed (m/s)
        "speed_error_mps": speed_error,     # target - current (m/s)
        
        # LiDAR hazard info:
        "d_min_ahead_m": d_min_ahead,       # minimum LiDAR distance ahead (meters)
        "d_min_original_path_m": d_min_ahead,
        "d_min_commanded_path_m": d_min_commanded_path_m,
        "d_min_left_candidate_m": d_min_left_candidate_m,
        "d_min_right_candidate_m": d_min_right_candidate_m,
        "d_min_transition_path_m": d_min_transition_path_m,
        "d_min_transition_path_wide_m": d_min_transition_path_wide_m,
        "d_min_ego_swept_path_m": d_min_ego_swept_path_m,
        "ego_swept_path_lidar_status": swept_path_lidar_status,
        "active_braking_path": speed_state.get("active_braking_path", "original"),
        "active_path_commit_ticks": speed_state.get("active_path_commit_ticks", 0),
        "active_path_release_blocked": active_path_release_blocked,
        "swept_path_clearance_m": swept_path_clearance_m,
        "swept_path_clear_now": swept_path_clear_now,
        "swept_path_confirmed_clear": swept_path_confirmed_clear,
        # Diagnostic geometry used by parked-car validation; consumers must
        # not treat this path object itself as a control signal.
        "ego_swept_path_points_xy": ego_swept_path_points_xy,
        "commanded_path_drivability": commanded_path_drivability,
        "transition_path_drivability": transition_path_drivability,
        "commanded_path_occupancy": commanded_path_occupancy,
        "transition_path_occupancy": transition_path_occupancy,
        "hazard_governing_source": hazard_governing_source,  # "original" | "transition"
        "hazard_source": hazard_source,  # "lidar" (default) | "scripted"
        "hazard_governing_distance_m": hazard_governing_distance_m,
        "trigger_distance_m": trigger_distance_m,  # computed safety trigger distance for THIS tick (meters)
        "hazard_brake_cmd": 1.0 if hazard_active else 0.0, # 0 or 1 depending on whether hazard is active--no ramp for now.
        "brake_target": brake_target,       # what the ramp is trying to move toward [0..1]

        # Actual commands applied this tick (for terminal dashboard logging):
        "throttle_cmd": throttle_cmd,
        "brake_cmd": brake_cmd,
        "brake_prev_state": b_new,  # ramped brake state (this is what you were tuning)

        "cone_yaw_deg": cone_yaw_deg,       # current yaw/rotation of the hazard detection cone based on steering (steering-aware hazard detection)
        "cone_half_angle_deg": cone_half,   # current half-angle of the hazard detection cone (steering-aware hazard detection)

        # Debug / sanity: which mode "owned" throttle/brake this tick
        "drive_mode": mode,

        # Braking profile in use (for sweep CSV / comparison plots)
        "brake_profile": brake_profile,

        # World-frame pose, reusing the `tf` already read above -- added for
        # Week 3 Workstream 3 (trajectory-visualization tooling), which needs
        # a controller-independent per-tick pose record. No new CARLA calls.
        "pos_x_m": loc.x,
        "pos_y_m": loc.y,
        "pos_z_m": loc.z,
        "yaw_deg": tf.rotation.yaw,
        "pitch_deg": tf.rotation.pitch,
        "roll_deg": tf.rotation.roll,
    }
