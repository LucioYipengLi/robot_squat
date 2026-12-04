"""Task dispatch, task isolation and real standard PPO updates without a simulator."""

import hashlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from isaaclab.utils import to_dict

from isaaclab_rl.rsl_rl import create_rsl_rl_runner

from g1.rl import __main__ as cli
from g1.rl.evaluation.config import load_suite, validate_suite
from g1.rl.runner import create_task_runner
from g1.rl.task_registry import TASK_FAMILIES, TaskFamily, get_task_family, resolve_task_family
from g1.tasks.upper_limb_agent.runner import UpperLimbOnPolicyRunner


@pytest.fixture
def upper_task():
    task = "G1-Test-Upper-v0"
    gym.register(
        task,
        entry_point="g1.tasks.upper_limb_agent.env:TestEnv",
        kwargs={"env_cfg_entry_point": "g1.tasks.upper_limb_agent.config.g1.env_cfg:TestCfg"},
    )
    yield task
    gym.registry.pop(task, None)


def test_common_dispatch_import_does_not_load_tasks_or_rl_runtime():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import g1.rl.runner; "
            "assert not any(x in sys.modules for x in ('g1.tasks', 'torch', 'isaaclab', 'rsl_rl'))",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_upper_runner_import_does_not_load_lower_training_modules():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import g1.tasks.upper_limb_agent.runner; "
            "assert not any(x in sys.modules for x in "
            "('g1.tasks.lower_limb_agent.runner', 'g1.rl.diagnostics', "
            "'g1.tasks.lower_limb_agent.curriculum_state', 'g1.tasks.lower_limb_agent.config.g1.env_cfg', "
            "'g1.tasks.upper_limb_agent.config.g1.env_cfg', 'g1.tasks.upper_limb_agent.mdp'))",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_upper_g1_resolves_its_own_configs():
    from isaaclab_tasks.utils.hydra import resolve_task_config

    task = "Template-G1-Upper-v0"
    assert resolve_task_family(task) == "upper_limb_agent"
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=["physics=isaacsim_physx"])
    assert env_cfg.task_family == "upper_limb_agent"
    assert type(env_cfg).__module__ == "g1.tasks.upper_limb_agent.config.g1.env_cfg"
    assert type(agent_cfg).__module__ == "g1.tasks.upper_limb_agent.config.g1.agents.rsl_rl_ppo_cfg"
    assert env_cfg.commands.wrist_pose.asset_name == "robot" and env_cfg.curriculum is None
    assert env_cfg.commands.wrist_pose.reference_body_name == "pelvis"
    assert env_cfg.commands.wrist_pose.body_names == ("left_wrist_yaw_link", "right_wrist_yaw_link")
    for index, side in enumerate(("left", "right")):
        position = getattr(env_cfg.rewards, f"{side}_position")
        assert position.weight == 1.0
        assert position.params == {
            "command_name": "wrist_pose",
            "arm_index": index,
            "std": 0.1,
            "sigma_fine": 0.01,
            "fine_weight": 0.4,
        }
        orientation = getattr(env_cfg.rewards, f"{side}_orientation")
        assert orientation.weight > 0
        assert orientation.func.__name__ == "end_effector_orientation_tracking"
        assert orientation.params["arm_index"] == index
        assert 0 < orientation.params["sigma_fine"] <= orientation.params["sigma_coarse"]
        assert 0 <= orientation.params["fine_weight"] <= 1
    assert len(env_cfg.actions.joint_pos.joint_names) == 17
    assert env_cfg.actions.joint_pos.class_type.__name__ == "UpperJointPositionAction"
    assert env_cfg.rewards.joint_acc.func.__name__ == "joint_acc_l2_substeps"
    assert env_cfg.rewards.joint_acc.params == {"action_name": "joint_pos"}
    assert env_cfg.rewards.target_speed.weight == -5.0e-3
    assert env_cfg.rewards.workspace_quality.weight == 0.2
    assert env_cfg.rewards.workspace_quality.func.__name__ == "workspace_quality_bonus"
    assert env_cfg.commands.wrist_pose.workspace_quality.position_tolerance_m == 0.05
    assert env_cfg.commands.wrist_pose.height_task is None
    assert env_cfg.rewards.target_speed.func.__name__ == "joint_target_speed_excess_l2"
    assert env_cfg.rewards.target_speed.params == {"action_name": "joint_pos", "soft_limit": 2.5}
    for name in ("joint_vel", "torque_limits"):
        penalty = getattr(env_cfg.rewards, name)
        assert penalty.weight < 0
        assert penalty.params["asset_cfg"].joint_names == env_cfg.actions.joint_pos.joint_names
        assert penalty.params["asset_cfg"].preserve_order
    assert env_cfg.rewards.joint_vel.func.__name__ == "joint_vel_l2"
    assert env_cfg.rewards.torque_limits.func.__name__ == "joint_torque_limits"
    assert env_cfg.rewards.torque_limits.params["soft_ratio"] == 0.8
    assert env_cfg.rewards.end_effector_acc.weight < 0
    assert env_cfg.rewards.end_effector_acc.func.__name__ == "end_effector_relative_lin_acc_l2_substeps"
    assert env_cfg.rewards.end_effector_acc.params == {"action_name": "joint_pos"}
    assert env_cfg.actions.joint_pos.acceleration_body_names == env_cfg.commands.wrist_pose.body_names
    assert env_cfg.actions.joint_pos.acceleration_reference_body_name == env_cfg.commands.wrist_pose.reference_body_name
    assert env_cfg.actions.joint_pos.preserve_order
    assert env_cfg.scene.robot.spawn.fix_root_link
    assert not hasattr(env_cfg.events, "reset_base")
    assert not hasattr(env_cfg, "training_phase")
    assert agent_cfg.experiment_name == "g1_upper"
    assert agent_cfg.obs_groups == {"actor": ["policy"], "critic": ["policy"]}


def test_mobile_upper_owns_velocity_commands_and_upper_actions_and_uses_latest_lower_legs():
    from isaaclab.utils.string import resolve_matching_names_values

    from isaaclab_tasks.utils.hydra import resolve_task_config

    from g1.tasks.lower_limb_agent.config.g1.env_cfg import ActionsCfg as LowerActionsCfg
    from g1.tasks.lower_limb_agent.config.g1.utils.assets import G1_29DOF_CFG as lower
    from g1.tasks.upper_limb_agent.config.g1.env_cfg import ActionsCfg as UpperActionsCfg
    from g1.tasks.upper_limb_agent.mdp.actions import LEG_JOINT_NAMES

    task = "Template-G1-Upper-Mobile-v0"
    env, agent = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=["physics=isaacsim_physx"])
    assert resolve_task_family(task) == "upper_limb_agent"
    assert env.actions.joint_pos.class_type.__name__ == "FrozenLowerAction"
    upper_joints = env.actions.joint_pos.joint_names
    assert env.actions.joint_pos.clip_legacy_lower
    assert env.actions.joint_pos.clip == UpperActionsCfg().joint_pos.clip
    _, clipped_upper, _ = resolve_matching_names_values(env.actions.joint_pos.clip, upper_joints)
    _, clipped_lower, _ = resolve_matching_names_values(LowerActionsCfg().joint_pos.clip, LEG_JOINT_NAMES)
    assert set(clipped_upper).isdisjoint(clipped_lower)
    assert len(clipped_upper) == 17 and len(clipped_lower) == 12
    assert list(vars(env.actions)) == ["lower_command", "height_offset", "pelvis_offset", "joint_pos"]
    assert env.actions.lower_command.command_ranges == ((-0.5, 1.0), (-0.2, 0.2), (-0.8, 0.8))
    assert env.actions.lower_command.reward_reference_scale == (0.3, 0.1, 0.3)
    assert env.actions.lower_command.enabled
    assert env.actions.height_offset.height_offset_range == (-0.4, 0.05)
    assert env.actions.height_offset.reward_reference_range == (-0.25, 0.02)
    assert env.actions.pelvis_offset.offset_ranges == ((-0.03, 0.03), (-0.03, 0.03))
    assert env.commands.wrist_pose.range_curriculum.num_levels == 11
    assert env.actions.height_offset.enabled
    assert env.commands.wrist_pose.height_task.probability == 0.30
    assert env.commands.wrist_pose.height_task.shift_range == (-0.15, -0.05)
    assert env.commands.wrist_pose.height_task.hold_episode
    assert env.rewards.action_rate.func.__name__ == "action_term_rate_l2"
    assert env.rewards.action_rate.params == {"action_name": "joint_pos"}
    assert env.rewards.action_rate.weight == -0.03
    assert env.rewards.lower_command_rate.weight == -0.10
    assert env.rewards.base_vertical_acc.weight == -0.12
    assert env.rewards.base_vertical_acc.func.__name__ == "base_vertical_acc_excess_l2_substeps"
    assert env.rewards.base_vertical_acc.params == {"action_name": "joint_pos", "soft_limit": 4.0}
    assert env.rewards.lower_command_rate.func.__name__ == "lower_command_rate_l2"
    assert env.rewards.lower_command_rate.params == {
        "action_name": "lower_command",
        "height_action_name": "height_offset",
        "pelvis_action_name": "pelvis_offset",
    }
    assert env.observations.policy.actions.func.__name__ == "term_action"
    assert env.observations.policy.lower_command.func.__name__ == "lower_velocity_command"
    assert env.observations.policy.height_offset.func.__name__ == "lower_height_offset"
    from g1.tasks.upper_limb_agent.mdp.actions import UpperJointPositionAction

    assert issubclass(env.actions.joint_pos.class_type, UpperJointPositionAction)
    assert env.rewards.joint_acc.func.__name__ == "joint_acc_l2_substeps"
    assert env.rewards.joint_acc.params == {"action_name": "joint_pos"}
    assert env.rewards.end_effector_acc.func.__name__ == "end_effector_relative_lin_acc_l2_substeps"
    assert env.rewards.end_effector_acc.params == {"action_name": "joint_pos"}
    assert env.actions.joint_pos.acceleration_reference_body_name == env.commands.wrist_pose.reference_body_name
    assert env.actions.joint_pos.acceleration_body_names == env.commands.wrist_pose.body_names
    assert env.rewards.target_speed.weight == -5.0e-3
    assert env.rewards.target_speed.params == {"action_name": "joint_pos", "soft_limit": 2.5}
    assert len(env.actions.joint_pos.joint_names) == 17
    assert not env.scene.robot.spawn.fix_root_link
    for name in ("legs", "feet"):
        assert env.scene.robot.actuators[name] is not lower.actuators[name]
        assert to_dict(env.scene.robot.actuators[name]) == to_dict(lower.actuators[name])
    assert env.scene.robot.actuators["arms"].stiffness == 40
    assert env.events.reset_root is not None and env.events.reset_joints is not None
    assert env.terminations.fallen is not None and env.terminations.low_height is not None
    assert env.rewards.termination.weight < 0
    assert env.curriculum is None
    assert agent.experiment_name == "g1_upper_mobile"


def test_mobile_height_target_overrides_are_independent_of_fixed_upper_and_lower_commands():
    from isaaclab_tasks.utils.hydra import resolve_task_config

    mobile, _ = resolve_task_config(
        "Template-G1-Upper-Mobile-v0",
        "rsl_rl_cfg_entry_point",
        overrides=[
            "physics=isaacsim_physx",
            "env.commands.wrist_pose.height_task.probability=0.0",
            "env.commands.wrist_pose.height_task.shift_range=[-0.30,0.10]",
            "env.commands.wrist_pose.height_task.hold_episode=false",
        ],
    )
    height = mobile.commands.wrist_pose.height_task
    assert height.probability == 0 and tuple(height.shift_range) == (-0.30, 0.10) and not height.hold_episode
    assert mobile.actions.height_offset.height_offset_range == (-0.4, 0.05)
    fixed, _ = resolve_task_config(
        "Template-G1-Upper-v0", "rsl_rl_cfg_entry_point", overrides=["physics=isaacsim_physx"]
    )
    assert fixed.commands.wrist_pose.height_task is None
    another, _ = resolve_task_config(
        "Template-G1-Upper-Mobile-v0", "rsl_rl_cfg_entry_point", overrides=["physics=isaacsim_physx"]
    )
    assert another.commands.wrist_pose.height_task.probability == 0.30


def test_family_is_inferred_from_registration_and_explicit_selection_is_a_check(upper_task):
    assert resolve_task_family(upper_task) == "upper_limb_agent"
    assert resolve_task_family(upper_task, expected="upper_limb_agent") == "upper_limb_agent"
    for task in ("Template-G1-v0", "Template-G1-Phase2-v0", "Template-G1-Phase3-v0"):
        assert resolve_task_family(task) == "lower_limb_agent"
    with pytest.raises(ValueError, match="belongs to lower_limb_agent"):
        resolve_task_family("Template-G1-v0", expected="upper_limb_agent")
    with pytest.raises(ValueError, match="not registered"):
        resolve_task_family("G1-Unregistered-Upper-v0")
    with pytest.raises(ValueError, match="Unknown task family"):
        get_task_family("missing_task")
    with pytest.raises(ValueError, match="environment task_family"):
        create_task_runner(SimpleNamespace(unwrapped=SimpleNamespace(cfg=SimpleNamespace())), object())


def test_new_family_must_own_its_runner_factory(monkeypatch):
    monkeypatch.setitem(TASK_FAMILIES, "another_task", TaskFamily("g1.tasks.lower_limb_agent.runner:create_runner"))
    with pytest.raises(ValueError, match="must implement its runner factory"):
        get_task_family("another_task")


@pytest.mark.parametrize("entry", [None, "other_package.env:Cfg", "g1.tasks.missing_task.config:Cfg"])
def test_unknown_registration_never_defaults_to_lower_limb(monkeypatch, upper_task, entry):
    monkeypatch.setitem(gym.spec(upper_task).kwargs, "env_cfg_entry_point", entry)
    with pytest.raises(ValueError, match="recognized project task family|Unknown task family"):
        resolve_task_family(upper_task)


def test_callable_registration_is_read_without_constructing_configuration(monkeypatch, upper_task):
    class Cfg:
        def __init__(self):
            pytest.fail("Task selection must not instantiate the environment configuration")

    Cfg.__module__ = "g1.tasks.upper_limb_agent.config.g1.env_cfg"
    monkeypatch.setitem(gym.spec(upper_task).kwargs, "env_cfg_entry_point", Cfg)
    assert resolve_task_family(upper_task) == "upper_limb_agent"


def test_runner_checks_resolved_family_against_live_configuration():
    with pytest.raises(ValueError, match="differs from environment task_family"):
        create_task_runner(_UpperEnv(), _agent(), task_family="lower_limb_agent")


@pytest.mark.parametrize("action", ["train", "play"])
def test_task_selection_is_visible_in_action_help(monkeypatch, capsys, action):
    backend = SimpleNamespace(create_rsl_rl_runner=create_rsl_rl_runner, run=lambda argv: 0)
    monkeypatch.setattr(cli, "importlib", SimpleNamespace(import_module=lambda name: backend))
    monkeypatch.setenv("WORLD_SIZE", "1")
    assert cli.main([action, "--help"]) == 0
    help_text = capsys.readouterr().out
    assert "--task-family" in help_text and "upper_limb_agent" in help_text


@pytest.mark.parametrize("action", ["train", "play"])
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("equals_form", [False, True])
def test_upper_cli_forwards_native_options_and_restores_backend(
    monkeypatch, upper_task, action, fail, explicit, equals_form
):
    original_argv = sys.argv
    task_args = [f"--task={upper_task}"] if equals_form else ["--task", upper_task]
    native = [*task_args, "--seed", "42", "env.scene.num_envs=4"]
    if action == "play":
        native.append("--train_env_cfg")

    def resolve_checkpoint(*_):
        return None

    def create_env(*_):
        return None

    backend = SimpleNamespace(
        create_rsl_rl_runner=create_rsl_rl_runner,
        _resolve_checkpoint=resolve_checkpoint,
        create_isaaclab_env=create_env,
    )

    def run(argv):
        assert argv == native and sys.argv[1:] == native
        assert backend.create_rsl_rl_runner.func is create_task_runner
        assert backend.create_rsl_rl_runner.keywords == {
            "task_family": "upper_limb_agent",
            "snapshot_path": None,
            "evaluation": action == "play",
        }
        if fail:
            raise RuntimeError("backend failed")

    backend.run = run
    monkeypatch.setattr(cli, "importlib", SimpleNamespace(import_module=lambda name: backend))
    monkeypatch.setenv("WORLD_SIZE", "1")
    family_args = ["--task-family", "upper_limb_agent"] if explicit else []
    args = [action, *family_args, *native]
    if fail:
        with pytest.raises(RuntimeError, match="backend failed"):
            cli.main(args)
    else:
        assert cli.main(args) == 0
    assert sys.argv is original_argv
    assert backend.create_rsl_rl_runner is create_rsl_rl_runner
    assert backend._resolve_checkpoint is resolve_checkpoint
    assert backend.create_isaaclab_env is create_env


@pytest.mark.parametrize("phase", [1, 2])
def test_upper_train_resolves_checkpoint_through_native_signature_before_constructing_env(monkeypatch, phase):
    from g1.tasks.upper_limb_agent import checkpoint_sampling

    args = SimpleNamespace(checkpoint="latest")
    env_cfg = SimpleNamespace(domain_randomization=SimpleNamespace(phase=phase))
    agent_cfg = object()
    restored = []

    def resolve(native_args, native_agent_cfg, log_root):
        assert (native_args, native_agent_cfg, log_root) == (args, agent_cfg, "/logs")
        return "/logs/model.pt"

    def create(task, cfg, args_cli, *, convert_marl_to_single_agent):
        assert (task, cfg, args_cli) == ("Upper", env_cfg, args)
        assert convert_marl_to_single_agent is False
        assert restored == ([(env_cfg, "/logs/model.pt")] if phase == 2 else [])
        return "env"

    monkeypatch.setattr(checkpoint_sampling, "configure_dr_checkpoint_sampling", lambda *pair: restored.append(pair))
    backend = SimpleNamespace(_resolve_checkpoint=resolve, create_isaaclab_env=create)
    with cli._upper_training_checkpoint_adapter(backend):
        assert backend._resolve_checkpoint(args, agent_cfg, "/logs") == "/logs/model.pt"
        assert backend.create_isaaclab_env("Upper", env_cfg, args, convert_marl_to_single_agent=False) == "env"


def test_upper_lower_migration_cli_forwards_source_and_uses_fresh_optimizer(tmp_path, monkeypatch):
    from g1.tasks.upper_limb_agent import checkpoint_lower, checkpoint_sampling

    source = tmp_path / "upper.pt"
    torch.save({"infos": {}}, source)
    lower = tmp_path / "lower.pt"
    lower.touch()
    native = ["--task", "Template-G1-Upper-Mobile-v0", "--checkpoint", str(source)]
    cfg = SimpleNamespace(legacy_observations=False, actions=SimpleNamespace())
    migration = object()
    restored = []

    def prepare(env_cfg, path, saved, replacement, height):
        assert (env_cfg, path, saved, replacement, height) == (cfg, source, {"infos": {}}, lower, [-0.39, 0.05])
        assert restored == [(cfg, source)]
        return migration

    def run(argv):
        assert argv == [*native, "--no-resume_optimizer_state"]
        backend._resolve_checkpoint(None, None, str(tmp_path))
        env = backend.create_isaaclab_env(native[1], cfg)
        assert env.unwrapped._frozen_lower_migration is migration

    backend = SimpleNamespace(
        create_rsl_rl_runner=create_rsl_rl_runner,
        _resolve_checkpoint=lambda args, agent, path: source,
        create_isaaclab_env=lambda task, cfg: SimpleNamespace(unwrapped=SimpleNamespace(cfg=cfg)),
        run=run,
    )
    monkeypatch.setattr(checkpoint_lower, "prepare_frozen_lower_migration", prepare)
    monkeypatch.setattr(checkpoint_sampling, "configure_dr_checkpoint_sampling", lambda *args: restored.append(args))
    monkeypatch.setattr(cli, "importlib", SimpleNamespace(import_module=lambda name: backend))
    migration_args = ["--frozen-lower-checkpoint", str(lower), "--upper-height-range", "-0.39", "0.05"]
    assert cli.main(["train", *native, *migration_args]) == 0
    with pytest.raises(SystemExit) as error:
        cli.main(["train", *native, *migration_args, "--resume_optimizer_state"])
    assert error.value.code == 2


@pytest.mark.parametrize(
    "args",
    [
        ["train", "--task-family", "upper_limb_agent", "--task", "Template-G1-v0"],
        ["train", "--task-family", "upper_limb_agent", "--curriculum-snapshot", "state.json", "--checkpoint", "x.pt"],
        ["teleop", "--task-family", "upper_limb_agent"],
        ["eval", "--task-family", "upper_limb_agent", "--plan-only"],
    ],
)
def test_unsupported_combinations_fail_before_backend_import(monkeypatch, args):
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(cli, "importlib", SimpleNamespace(import_module=lambda name: pytest.fail(name)))
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2


def test_automatic_family_controls_task_specific_options(monkeypatch, upper_task, capsys):
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(cli, "importlib", SimpleNamespace(import_module=lambda name: pytest.fail(name)))
    with pytest.raises(SystemExit):
        cli.main(["train", "--task", upper_task, "--curriculum-snapshot", "state.json", "--checkpoint", "x.pt"])
    assert "upper_limb_agent does not support --curriculum-snapshot" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["play", "--task", "Template-G1-v0", "--train_env_cfg"])
    assert "Curriculum playback requires play_mode()" in capsys.readouterr().err


def test_eval_help_keeps_simulator_free_dispatch():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from g1.rl.__main__ import main; "
            "\ntry: main(['eval', '--help'])\nexcept SystemExit as e: assert e.code == 0\n"
            "assert not any(x in sys.modules for x in ('g1.tasks', 'isaaclab', 'torch'))",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_eval_remains_lower_only_and_teleop_dispatches_upper_without_family_flag(upper_task):
    suite = load_suite("g1_core")
    suite["task"] = upper_task
    with pytest.raises(ValueError, match="eval currently supports only"):
        validate_suite(suite)
    from g1.rl.teleop import _parse_args

    args = _parse_args(["--task", upper_task])
    assert args.task_family == "upper_limb_agent"
    assert args.visualizer in ("newton_gl", ["newton_gl"])


def _agent():
    return SimpleNamespace(
        class_name="OnPolicyRunner",
        device="cpu",
        num_steps_per_env=4,
        save_interval=1,
        logger="tensorboard",
        obs_groups={"actor": ["policy"], "critic": ["policy"]},
        actor={
            "class_name": "MLPModel",
            "hidden_dims": [8],
            "activation": "elu",
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.1},
        },
        critic={"class_name": "MLPModel", "hidden_dims": [8], "activation": "elu"},
        algorithm={"class_name": "PPO", "num_learning_epochs": 1, "num_mini_batches": 1},
    )


class _UpperEnv:
    """Small numerical task with no lower-limb commands, phases, events or monitors."""

    num_envs, num_actions, device, max_episode_length = 4, 2, "cpu", 4

    def __init__(self):
        self.cfg = SimpleNamespace(task_family="upper_limb_agent")
        self.unwrapped = self
        self.state = torch.zeros(self.num_envs, 3)
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)

    def get_observations(self):
        return TensorDict({"policy": self.state.clone()}, batch_size=[self.num_envs])

    def step(self, actions):
        self.state[:, :2] += actions * 0.02
        self.episode_length_buf += 1
        rewards = -self.state.square().sum(dim=1)
        dones = self.episode_length_buf >= self.max_episode_length
        self.state[dones] = 0
        self.episode_length_buf[dones] = 0
        return self.get_observations(), rewards, dones, {}


def test_upper_real_ppo_matches_upstream_and_supports_save_load_play(tmp_path, monkeypatch):
    """Identical seeds produce identical PPO weights; the task runner adds no training hooks."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    monkeypatch.setenv("WORLD_SIZE", "1")
    torch.manual_seed(42)
    reference = OnPolicyRunner(_UpperEnv(), to_dict(_agent()), device="cpu")
    reference.logger.git_status_repos = []
    reference.learn(2)

    torch.manual_seed(42)
    runner = create_task_runner(_UpperEnv(), _agent(), str(tmp_path))
    runner.logger.git_status_repos = []
    assert type(runner) is UpperLimbOnPolicyRunner
    runner.learn(2)
    for name in ("actor_state_dict", "critic_state_dict"):
        expected, actual = reference.alg.save()[name], runner.alg.save()[name]
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    checkpoint = tmp_path / "model_1.pt"
    assert checkpoint.is_file()
    assert "g1_curriculum" not in (torch.load(checkpoint, weights_only=False)["infos"] or {})
    playback = create_task_runner(_UpperEnv(), _agent(), evaluation=True)
    playback.load(checkpoint, map_location="cpu")
    obs = _UpperEnv().get_observations()
    with torch.inference_mode():
        torch.testing.assert_close(
            playback.get_inference_policy()(obs), runner.get_inference_policy()(obs), rtol=0, atol=0
        )
    tags = EventAccumulator(str(tmp_path)).Reload().Tags()["scalars"]
    assert any(tag.startswith("Loss/") for tag in tags)
    assert not any(tag.startswith(("Performance/", "TaskDistribution/")) for tag in tags)
    assert not (tmp_path / "mode_comparison").exists()


def test_mobile_runner_keeps_frozen_parameters_outside_ppo_and_checks_model_identity(tmp_path, monkeypatch):
    from g1.tasks.upper_limb_agent.frozen_lower import DEFAULT_LOWER_CHECKPOINT

    path = Path(__file__).resolve().parents[1] / DEFAULT_LOWER_CHECKPOINT
    if not path.is_file():
        pytest.skip("The selected private Lower checkpoint is not installed")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    model = torch.nn.Linear(3, 2).requires_grad_(False)
    frozen = SimpleNamespace(
        path=path,
        interface={"input_dim": 650},
        metadata={"sha256": digest, "interface": {"input_dim": 650}},
        model=model,
    )
    env = _UpperEnv()
    env.action_manager = SimpleNamespace(
        active_terms=["joint_pos"], get_term=lambda name: SimpleNamespace(frozen_policy=frozen)
    )
    monkeypatch.setenv("WORLD_SIZE", "1")
    before = {key: value.clone() for key, value in model.state_dict().items()}
    runner = create_task_runner(env, _agent(), str(tmp_path))
    runner.logger.git_status_repos = []
    runner.learn(2)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    checkpoint = tmp_path / "model_1.pt"
    infos = torch.load(checkpoint, weights_only=False)["infos"]
    assert infos["g1_frozen_lower"]["sha256"] == digest
    assert (tmp_path / infos["g1_frozen_lower"]["artifact"]).is_file()
    runner.load(checkpoint)
    frozen.metadata["sha256"] = "different-policy"
    with pytest.raises(ValueError, match="Frozen Lower"):
        runner.load(checkpoint)
    fixed = create_task_runner(_UpperEnv(), _agent(), evaluation=True)
    with pytest.raises(ValueError, match="mobile Upper"):
        fixed.load(checkpoint)


def test_upper_lower_migration_archives_new_pair_and_height_with_fresh_statistics(tmp_path):
    from g1.tasks.upper_limb_agent.checkpoint_lower import (
        configure_checkpoint_playback,
        prepare_frozen_lower_migration,
    )
    from g1.tasks.upper_limb_agent.config.g1.mobile_env_cfg import MobileActionsCfg, MobileCommandsCfg
    from g1.tasks.upper_limb_agent.mdp.range_curriculum import RangeCurriculum
    from g1.tasks.upper_limb_agent.symmetry import LEGACY_OBSERVATION_DIM

    def frozen(name, depth, clip):
        path = tmp_path / name / "model.pt"
        (path.parent / "params").mkdir(parents=True)
        (path.parent / "params/env.yaml").write_text(f"clip: {clip!r}", encoding="utf-8")
        state = {"family": "g1.lower_limb_agent", "distribution": {"ranges": {"height_offset": [depth, 0.05]}}}
        torch.save({"actor_state_dict": {}, "infos": {"g1_curriculum": state}}, path)
        interface = {"input_dim": 650, "action_dim": 12, "clip": clip}
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        return SimpleNamespace(path=path, interface=interface, metadata={"sha256": sha256, "interface": interface})

    def config():
        return SimpleNamespace(
            task_family="upper_limb_agent",
            legacy_observations=False,
            actions=MobileActionsCfg(),
            commands=MobileCommandsCfg(),
        )

    class Env(_UpperEnv):
        num_actions = 23

        def __init__(self, cfg, lower):
            super().__init__()
            self.cfg = cfg
            self.step_dt = 1 / 60
            self.state = torch.zeros(self.num_envs, LEGACY_OBSERVATION_DIM)
            self.observation_manager = SimpleNamespace(group_obs_dim={"policy": (LEGACY_OBSERVATION_DIM,)})
            self.common_step_counter = 0
            wrist = cfg.commands.wrist_pose
            actions = cfg.actions
            limits = (
                actions.height_offset.height_offset_range,
                *actions.lower_command.command_ranges,
                *actions.pelvis_offset.offset_ranges,
            )
            self.course = RangeCurriculum(
                wrist.range_curriculum,
                limits,
                wrist.height_task.shift_range,
                (True, True, True),
                self.num_envs,
                self.device,
                planar_probability=wrist.planar_task.probability,
            )
            self.cmd = SimpleNamespace(range_curriculum=self.course)
            self.command_manager = SimpleNamespace(active_terms=["wrist_pose"], get_term=lambda _: self.cmd)
            terms = {
                "lower_command": SimpleNamespace(cfg=actions.lower_command),
                "height_offset": SimpleNamespace(cfg=actions.height_offset),
                "pelvis_offset": SimpleNamespace(cfg=actions.pelvis_offset),
                "joint_pos": SimpleNamespace(
                    cfg=actions.joint_pos, _joint_names=list(actions.joint_pos.joint_names), frozen_policy=lower
                ),
            }
            self.action_manager = SimpleNamespace(
                active_terms=list(terms), action_term_dim=[3, 1, 2, 17], get_term=terms.__getitem__
            )

        def reset(self):
            assert self.cmd._restoring_ranges

    old_lower = frozen("old", -0.405, None)
    new_lower = frozen("new", -0.39, {"hip": [-1.0, 1.0]})
    old = Env(config(), old_lower)
    old.course.level = 10
    old.course.ema.fill_(0.95)
    old.course.planar_sampling.probability = 0.4
    source = tmp_path / "source/model.pt"
    create_task_runner(old, _agent()).save(source)
    original = torch.load(source, weights_only=True)

    cfg = config()
    with pytest.raises(ValueError, match="Pass --upper-height-range -0.39 0.05"):
        prepare_frozen_lower_migration(cfg, source, original, new_lower.path, None)
    migration = prepare_frozen_lower_migration(cfg, source, original, new_lower.path, (-0.39, 0.05))
    env = Env(cfg, new_lower)
    runner = create_task_runner(env, _agent())
    with pytest.raises(ValueError, match="control interface mismatch"):
        runner.load(source)
    env._frozen_lower_migration = migration
    with pytest.raises(ValueError, match="fresh training optimizer"):
        runner.load(source)
    load_cfg = {"actor": True, "critic": True, "optimizer": False, "iteration": True}
    new_lower.interface["action_dim"] = 13
    with pytest.raises(ValueError, match="Frozen Lower model or interface differs"):
        runner.load(source, load_cfg=load_cfg)
    new_lower.interface["action_dim"] = 12
    runner.load(source, load_cfg=load_cfg)
    assert not hasattr(env, "_frozen_lower_migration")
    assert env.course.level == 10 and env.course.planar_probability == 0.4
    assert not env.course.ema.any()
    for model in ("actor", "critic"):
        for name, parameter in getattr(runner.alg, model).state_dict().items():
            torch.testing.assert_close(parameter, original[f"{model}_state_dict"][name])

    output = tmp_path / "migrated/model.pt"
    runner.save(output)
    saved = torch.load(output, weights_only=True)["infos"]
    assert saved["g1_frozen_lower"]["sha256"] == new_lower.metadata["sha256"]
    assert saved["g1_frozen_lower"]["interface"]["clip"] == new_lower.interface["clip"]
    assert saved["g1_joint_target_clip"]["upper"] == cfg.actions.joint_pos.clip
    assert saved["g1_joint_target_clip"]["clip_legacy_lower"]
    playback = config()
    configure_checkpoint_playback(playback, output)
    archive = output.parent / saved["g1_frozen_lower"]["artifact"]
    assert playback.actions.joint_pos.checkpoint_path == str(archive)
    assert playback.actions.height_offset.height_offset_range == (-0.39, 0.05)
    assert playback.actions.joint_pos.clip == cfg.actions.joint_pos.clip
    assert playback.legacy_observations
    create_task_runner(Env(playback, new_lower), _agent(), evaluation=True).load(output)
    original["infos"].pop("g1_joint_target_clip")
    legacy_playback = config()
    configure_checkpoint_playback(legacy_playback, source, saved=original)
    assert legacy_playback.actions.joint_pos.clip is None
    assert not legacy_playback.actions.joint_pos.clip_legacy_lower


def test_mobile_control_checkpoint_records_layout_rejects_legacy_and_physical_remapping(tmp_path):
    from g1.tasks.upper_limb_agent.checkpoint_observations import configure_checkpoint_observations
    from g1.tasks.upper_limb_agent.config.g1.mobile_env_cfg import MobileActionsCfg, MobileObservationsCfg
    from g1.tasks.upper_limb_agent.symmetry import FULL_OBS_TERMS, FULL_OBSERVATION_DIM, OBS_HISTORY, OBS_TERMS

    class MobileEnv(_UpperEnv):
        num_actions = 23

        def __init__(self, width=109):
            super().__init__()
            self.state = torch.zeros(self.num_envs, width)
            self.step_dt = 1 / 60
            self.observation_manager = SimpleNamespace(group_obs_dim={"policy": (width,)})
            if width == FULL_OBSERVATION_DIM:
                self.cfg.observations = MobileObservationsCfg()
                self.observation_manager.active_terms = {"policy": [name for name, _ in FULL_OBS_TERMS]}
                self.observation_manager.group_obs_term_dim = {
                    "policy": [(length * OBS_HISTORY,) for _, length in FULL_OBS_TERMS]
                }
                self.observation_manager.group_obs_concatenate = {"policy": True}

            actions = MobileActionsCfg()
            self.command_cfg, self.height_cfg = actions.lower_command, actions.height_offset
            terms = {
                "lower_command": SimpleNamespace(cfg=self.command_cfg),
                "height_offset": SimpleNamespace(cfg=self.height_cfg),
                "pelvis_offset": SimpleNamespace(cfg=actions.pelvis_offset),
                "joint_pos": SimpleNamespace(_joint_names=[f"upper_{i}" for i in range(17)], cfg=actions.joint_pos),
            }
            self.action_manager = SimpleNamespace(
                active_terms=["lower_command", "height_offset", "pelvis_offset", "joint_pos"],
                action_term_dim=[3, 1, 2, 17],
                get_term=terms.__getitem__,
            )

    env = MobileEnv()
    runner = create_task_runner(env, _agent(), str(tmp_path))
    checkpoint = tmp_path / "model.pt"
    runner.save(checkpoint)
    saved = torch.load(checkpoint, weights_only=False)
    control = saved["infos"]["g1_control_interface"]
    assert control["action_dimensions"] == [3, 1, 2, 17] and control["policy_observation_dim"] == 109
    assert control["velocity_reward_reference"] == [0.3, 0.1, 0.3] and control["commands_enabled"]
    assert control["schema_version"] == 4 and control["action_mapping"] == "episode_range"
    assert control["velocity_magnitude_normalization"] == "episode_range"
    assert control["height_offset_range"] == [-0.4, 0.05] and control["height_enabled"]
    env.command_cfg.enabled = env.height_cfg.enabled = False
    runner.load(checkpoint)
    # Reward-only changes do not invalidate A2's identical control/observation layout.
    old_magnitude = torch.load(checkpoint, weights_only=False)
    old_magnitude["infos"]["g1_control_interface"].pop("velocity_magnitude_normalization")
    a2 = tmp_path / "a2.pt"
    torch.save(old_magnitude, a2)
    runner.load(a2)
    env.height_cfg.height_offset_range = (-0.25, 0.02)
    with pytest.raises(ValueError, match="control interface mismatch"):
        runner.load(checkpoint)
    env.height_cfg.height_offset_range = (-0.4, 0.05)
    # A1 has identical tensor dimensions but different physical action semantics.
    old = torch.load(checkpoint, weights_only=False)
    old["infos"]["g1_control_interface"]["schema_version"] = 3
    old["infos"]["g1_control_interface"].pop("action_mapping")
    a1 = tmp_path / "a1.pt"
    torch.save(old, a1)
    with pytest.raises(ValueError, match="A1 schema-3"):
        runner.load(a1)
    env.action_manager.active_terms.reverse()
    with pytest.raises(ValueError, match="control interface mismatch"):
        runner.load(checkpoint)
    env.action_manager.active_terms.reverse()
    saved["infos"].pop("g1_control_interface")
    legacy = tmp_path / "legacy.pt"
    torch.save(saved, legacy)
    with pytest.raises(ValueError, match="23 actions"):
        runner.load(legacy)
    saved["infos"]["g1_control_interface"] = {
        **control,
        "schema_version": 1,
        "action_dimensions": [3, 17],
        "policy_observation_dim": 106,
    }
    torch.save(saved, legacy)
    with pytest.raises(ValueError, match="control interface mismatch"):
        runner.load(legacy)

    full_env = MobileEnv(FULL_OBSERVATION_DIM)
    full = create_task_runner(full_env, _agent(), str(tmp_path))
    with pytest.raises(ValueError, match="fresh optimizer"):
        full.load(checkpoint)
    full.load(checkpoint, load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": True})
    for model in ("actor", "critic"):
        old_weights = getattr(runner.alg, model).state_dict()
        new_weights = getattr(full.alg, model).state_dict()
        for key in old_weights:
            if key != "mlp.0.weight":
                torch.testing.assert_close(new_weights[key], old_weights[key], rtol=0, atol=0)
        old_blocks = old_weights["mlp.0.weight"].split([w for _, w in OBS_TERMS], -1)
        old = dict(zip((n for n, _ in OBS_TERMS), old_blocks, strict=True))
        full_blocks = new_weights["mlp.0.weight"].split([w * OBS_HISTORY for _, w in FULL_OBS_TERMS], -1)
        for (name, width), block in zip(FULL_OBS_TERMS, full_blocks, strict=True):
            frames = block.reshape(block.shape[0], OBS_HISTORY, width)
            retained_width = old[name].shape[-1]
            torch.testing.assert_close(frames[:, -1, :retained_width], old[name], rtol=0, atol=0)
            assert not frames[:, :-1].any() and not frames[:, -1, retained_width:].any()
    full_path = tmp_path / "full.pt"
    full.save(full_path)
    full.load(full_path)
    cfg = SimpleNamespace(legacy_observations=False)
    configure_checkpoint_observations(cfg, checkpoint)
    assert cfg.legacy_observations
    configure_checkpoint_observations(cfg, full_path)
    assert not cfg.legacy_observations
    fixed = create_task_runner(_UpperEnv(), _agent(), evaluation=True)
    with pytest.raises(ValueError, match="mobile Upper"):
        fixed.load(checkpoint)


def test_runner_archives_workspace_map_without_changing_policy_or_blocking_legacy_load(tmp_path, monkeypatch):
    import json

    from g1.tasks.upper_limb_agent.mdp.workspace_quality import WorkspaceQualityCfg, WorkspaceQualityMap

    monkeypatch.setenv("WORLD_SIZE", "1")
    env = _UpperEnv()
    quality = WorkspaceQualityMap("data/workspace_q0_v1.npz", "cpu")
    command = SimpleNamespace(
        workspace_quality_map=quality, cfg=SimpleNamespace(workspace_quality=WorkspaceQualityCfg())
    )
    env.command_manager = SimpleNamespace(active_terms=["wrist_pose"], get_term=lambda name: command)
    runner = create_task_runner(env, _agent(), str(tmp_path))
    path = tmp_path / "checkpoint.pt"
    before = {key: value.clone() for key, value in runner.alg.save()["actor_state_dict"].items()}
    runner.save(path)
    saved = torch.load(path, weights_only=False, map_location="cpu")
    metadata = saved["infos"]["g1_workspace_quality"]
    assert metadata["map_sha256"] == quality.sha256
    assert hashlib.sha256((tmp_path / metadata["artifact"]).read_bytes()).hexdigest() == quality.sha256
    assert (
        json.loads((tmp_path / metadata["artifact"]).with_suffix(".json").read_text())["q_reference"]
        == quality.q_reference
    )
    for key, value in before.items():
        torch.testing.assert_close(saved["actor_state_dict"][key], value, rtol=0, atol=0)
    # Old checkpoints lack Q metadata; their network dimensions are still valid.
    saved["infos"].pop("g1_workspace_quality")
    legacy = tmp_path / "legacy.pt"
    torch.save(saved, legacy)
    runner.load(legacy, map_location="cpu")
    (tmp_path / metadata["artifact"]).write_bytes(b"wrong map")
    with pytest.raises(ValueError, match="Archived workspace Q"):
        runner.save(tmp_path / "another.pt")
