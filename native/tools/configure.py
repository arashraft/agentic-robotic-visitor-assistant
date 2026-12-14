#!/usr/bin/python3
"""Generate configuration for installed ROS2 Humble APIs."""
import copy
import math
from pathlib import Path
import yaml


def generate(root):
    d = root / 'src/go1_navigation/config'
    c = yaml.safe_load((d / 'navigation.yaml').read_text())
    ns = '/go1_nav5/'
    for key, lo, hi in (
        ('speed', 0.05, 0.60),
        ('side_speed', 0.01, 0.30),
        ('reverse_speed', 0.01, 0.30),
        ('yaw_speed', 0.1, 0.90),
        ('cloud_max_age', 0.2, 0.65),
        ('odom_max_age', 0.1, 0.30),
        ('obstacle_height', 0.10, 0.30),
        ('history', 2.0, 3.0),
    ):
        if not math.isfinite(c[key]) or not lo <= c[key] <= hi:
            raise ValueError('Invalid bounded parameter ' + key)
    if c['terrain_profile'] != 'flat' or c['initial_map'] != 'confirmed_clear_room':
        raise ValueError('Navigation live-map profile requires the confirmed-clear flat demo room')
    if not (
        0.45 <= c['heartbeat_max_age'] <= 0.8
        and 1.0 <= c['heartbeat_resume_grace'] <= 10.0
        and 0.2 <= c.get('heartbeat_reconfirm_s', 1.0) <= 1.0
    ):
        raise ValueError(
            'Heartbeat pause must be .45-.80 s; resume window 1-10 s; reconfirm .2-1 s'
        )
    xmin, xmax, ymin, ymax = c['boundary']
    if 'soft_boundary' in c:
        sx0, sx1, sy0, sy1 = c['soft_boundary']
        if not (xmin < sx0 < sx1 < xmax and ymin < sy0 < sy1 < ymax):
            raise ValueError('Soft boundary must be inside hard boundary')
    if not xmin < -0.8 < 0.8 < xmax or not ymin < -0.8 < 0.8 < ymax:
        raise ValueError('Boundary must contain the initial .8 m clearance disk')
    l, w, p = c['footprint_half_length'], c['footprint_half_width'], c['footprint_padding']
    if l < 0.4 or w < 0.3 or p < 0.04:
        raise ValueError('Footprint must retain the leg-motion envelope')
    params = {}

    def node(name, **kw):
        params[name] = {'ros__parameters': dict(use_sim_time=False, **kw)}

    node(
        'planner_server',
        expected_planner_frequency=3.0,
        planner_plugins=['GridBased'],
        GridBased=dict(
            plugin='nav2_smac_planner/SmacPlanner2D',
            tolerance=0.25,
            allow_unknown=False,
            max_iterations=100000,
            max_on_approach_iterations=1000,
            max_planning_time=0.20,
            cost_travel_multiplier=2.0,
            smoother=dict(max_iterations=100, w_smooth=0.3, w_data=0.2, tolerance=1e-10),
        ),
    )
    node(
        'controller_server',
        controller_frequency=20.0,
        odom_topic=ns + 'odom',
        min_x_velocity_threshold=0.001,
        min_y_velocity_threshold=0.001,
        min_theta_velocity_threshold=0.001,
        failure_tolerance=1.0,
        progress_checker_plugin='progress_checker',
        goal_checker_plugins=['goal_checker', 'waypoint_checker'],
        controller_plugins=['FollowPath'],
        progress_checker=dict(
            plugin='nav2_controller::SimpleProgressChecker',
            required_movement_radius=0.05,
            movement_time_allowance=15.0,
        ),
        goal_checker=dict(
            plugin='nav2_controller::SimpleGoalChecker',
            xy_goal_tolerance=c['goal_tolerance'],
            yaw_goal_tolerance=3.142,
            stateful=True,
        ),
        waypoint_checker=dict(
            plugin='nav2_controller::SimpleGoalChecker',
            xy_goal_tolerance=0.10,
            yaw_goal_tolerance=3.142,
            stateful=True,
        ),
        FollowPath=dict(
            plugin='nav2_mppi_controller::MPPIController',
            motion_model='Omni',
            time_steps=40,
            model_dt=0.05,
            batch_size=500,
            iteration_count=1,
            vx_std=0.25,
            vy_std=0.18,
            wz_std=0.45,
            vx_max=c['speed'],
            vx_min=-c['reverse_speed'],
            vy_max=c['side_speed'],
            wz_max=c['yaw_speed'],
            prune_distance=2.5,
            transform_tolerance=0.10,
            temperature=0.3,
            gamma=0.015,
            visualize=False,
            regenerate_noises=False,
            retry_attempt_limit=1,
            critics=[
                'ConstraintCritic',
                'CostCritic',
                'GoalCritic',
                'PathAlignCritic',
                'PathFollowCritic',
                'PathAngleCritic',
                'PreferForwardCritic',
            ],
            ConstraintCritic=dict(enabled=True, cost_power=1, cost_weight=4.0),
            CostCritic=dict(
                enabled=True,
                cost_power=1,
                cost_weight=3.81,
                critical_cost=300.0,
                consider_footprint=True,
                collision_cost=1000000.0,
                near_goal_distance=0.5,
            ),
            GoalCritic=dict(enabled=True, cost_power=1, cost_weight=5.0, threshold_to_consider=1.2),
            PathAlignCritic=dict(
                enabled=True,
                cost_power=1,
                cost_weight=8.0,
                max_path_occupancy_ratio=0.05,
                trajectory_point_step=4,
                threshold_to_consider=0.4,
                offset_from_furthest=8,
                use_path_orientations=False,
            ),
            PathFollowCritic=dict(
                enabled=True,
                cost_power=1,
                cost_weight=5.0,
                offset_from_furthest=5,
                threshold_to_consider=1.2,
            ),
            PathAngleCritic=dict(
                enabled=True,
                cost_power=1,
                cost_weight=2.0,
                offset_from_furthest=4,
                threshold_to_consider=0.4,
                max_angle_to_furthest=1.0,
                forward_preference=True,
            ),
            PreferForwardCritic=dict(
                enabled=True, cost_power=1, cost_weight=2.0, threshold_to_consider=0.4
            ),
        ),
    )
    # Separate heading-aware controller; point-goal behavior remains identical.
    controller = params['controller_server']['ros__parameters']
    controller['controller_plugins'].append('FollowHuman')
    controller['goal_checker_plugins'].append('human_checker')
    controller['human_checker'] = dict(
        plugin='nav2_controller::SimpleGoalChecker',
        xy_goal_tolerance=0.10,
        yaw_goal_tolerance=0.15,
        stateful=False,
    )
    human = copy.deepcopy(controller['FollowPath'])
    human['critics'].insert(3, 'GoalAngleCritic')
    human['GoalAngleCritic'] = dict(
        enabled=True, cost_power=1, cost_weight=8.0, threshold_to_consider=3.0
    )
    human['PathAlignCritic']['use_path_orientations'] = True
    human['PathAngleCritic']['enabled'] = False
    human['PreferForwardCritic']['cost_weight'] = 1.0
    controller['FollowHuman'] = human
    common = dict(
        use_sim_time=False,
        global_frame='go1_odom',
        robot_base_frame='go1_base_footprint',
        transform_tolerance=0.15,
        resolution=0.05,
        update_frequency=10.0,
        publish_frequency=5.0,
        track_unknown_space=True,
        always_send_full_costmap=True,
        plugins=['static_layer', 'inflation_layer'],
        static_layer=dict(
            plugin='nav2_costmap_2d::StaticLayer',
            map_topic=ns + 'world_map',
            map_subscribe_transient_local=True,
            first_map_only=False,
            use_maximum=False,
        ),
        inflation_layer=dict(
            plugin='nav2_costmap_2d::InflationLayer', cost_scaling_factor=4.0, inflation_radius=0.8
        ),
    )
    local = copy.deepcopy(common)
    local.update(
        rolling_window=True,
        width=6,
        height=6,
        footprint=str([[l, w], [l, -w], [-l, -w], [-l, w]]),
        footprint_padding=p,
    )
    glob = copy.deepcopy(common)
    glob.update(
        rolling_window=False,
        robot_radius=math.hypot(l + p, w + p) + 0.03,
        footprint_padding=0.0,
        update_frequency=5.0,
        publish_frequency=2.0,
    )
    params['local_costmap'] = {'local_costmap': {'ros__parameters': local}}
    params['global_costmap'] = {'global_costmap': {'ros__parameters': glob}}
    node(
        'behavior_server',
        costmap_topic='local_costmap/costmap_raw',
        footprint_topic='local_costmap/published_footprint',
        cycle_frequency=20.0,
        behavior_plugins=['spin'],
        global_frame='go1_odom',
        robot_base_frame='go1_base_footprint',
        transform_tolerance=0.15,
        simulate_ahead_time=1.5,
        max_rotational_vel=c['yaw_speed'],
        min_rotational_vel=min(0.35, c['yaw_speed']),
        rotational_acc_lim=1.5,
        spin=dict(plugin='nav2_behaviors/Spin'),
    )
    node(
        'velocity_smoother',
        smoothing_frequency=50.0,
        scale_velocities=True,
        feedback='OPEN_LOOP',
        max_velocity=[c['speed'], c['side_speed'], c['yaw_speed']],
        min_velocity=[-c['reverse_speed'], -c['side_speed'], -c['yaw_speed']],
        max_accel=[0.6, 0.5, 1.5],
        max_decel=[-0.8, -0.8, -1.6],
        odom_topic=ns + 'odom',
        odom_duration=0.1,
        deadband_velocity=[0.0, 0.0, 0.0],
        velocity_timeout=0.20,
    )
    node(
        'live_world',
        raw_cloud=c['zed_cloud'],
        depth_max_age=c['cloud_max_age'],
        odom_max_age=c['odom_max_age'],
        half_length=l + p,
        half_width=w + p,
        speed=c['speed'],
        side_speed=c['side_speed'],
        reverse_speed=c['reverse_speed'],
        yaw_speed=c['yaw_speed'],
        range=c['map_update_range'],
        obstacle_height=c['obstacle_height'],
        history=c['history'],
        forward_history=0.30,
        cloud_stride=3,
    )
    node(
        'lifecycle_manager',
        autostart=False,
        bond_timeout=4.0,
        attempt_respawn_reconnection=False,
        node_names=['planner_server', 'controller_server', 'behavior_server', 'velocity_smoother'],
    )
    (d / 'nav2.yaml').write_text(yaml.safe_dump(params, sort_keys=False))
    zed = yaml.safe_load((d / 'zed_navigation.yaml').read_text())
    zed['/**']['ros__parameters']['depth']['max_depth'] = 6.0
    (d / 'zed_navigation.yaml').write_text(yaml.safe_dump(zed, sort_keys=False))
    print(
        'Navigation live local map + MPPI Omni. Forward %.2f, lateral/reverse %.2f/%.2f m/s, yaw %.2f rad/s. Room %s.'
        % (c['speed'], c['side_speed'], c['reverse_speed'], c['yaw_speed'], c['boundary'])
    )


if __name__ == '__main__':
    generate(Path(__file__).resolve().parents[1])
