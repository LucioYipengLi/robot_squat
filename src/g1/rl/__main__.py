# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run with ``uv run python -m g1.rl train|play|teleop|eval --task ...``."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path

from .task_registry import TASK_FAMILIES, get_task_family, resolve_task_family


@contextmanager
def _runner_adapter(backend, factory, *, upper_playback=False):
    """Scope the upstream constructor seam to one synchronous CLI invocation.

    The local IsaacLab entrypoints import create_rsl_rl_runner at module scope and expose no
    runner-factory argument. Replacing that reference for this call reuses their launch,
    video, logging and cleanup logic without editing or copying the upstream scripts.
    """
    from isaaclab_rl.rsl_rl import create_rsl_rl_runner

    original = backend.create_rsl_rl_runner
    if original is not create_rsl_rl_runner:
        raise RuntimeError("Unsupported IsaacLab runner constructor seam; review the project adapter")

    if upper_playback:
        resolve_checkpoint = backend._resolve_checkpoint

        def resolve_upper_checkpoint(args, agent_cfg, env_cfg, log_root):
            checkpoint = resolve_checkpoint(args, agent_cfg, env_cfg, log_root)
            if checkpoint is not None:
                from g1.tasks.upper_limb_agent.checkpoint_lower import configure_checkpoint_playback

                configure_checkpoint_playback(env_cfg, checkpoint)
            return checkpoint

        backend._resolve_checkpoint = resolve_upper_checkpoint
    backend.create_rsl_rl_runner = factory
    try:
        yield
    finally:
        backend.create_rsl_rl_runner = original
        if upper_playback:
            backend._resolve_checkpoint = resolve_checkpoint


@contextmanager
def _upper_training_checkpoint_adapter(backend, *, lower_checkpoint=None, upper_height_range=None):
    """Configure the saved pair or a requested replacement before building managers."""
    resolve_checkpoint = backend._resolve_checkpoint
    create_env = backend.create_isaaclab_env
    checkpoint = None

    def resolve_training_checkpoint(args, agent_cfg, log_root):
        nonlocal checkpoint
        checkpoint = resolve_checkpoint(args, agent_cfg, log_root)
        return checkpoint

    def create_training_env(task, env_cfg, *args, **kwargs):
        dr_resume = getattr(getattr(env_cfg, "domain_randomization", None), "phase", 1) > 1
        if dr_resume or lower_checkpoint is not None:
            if checkpoint is None:
                raise ValueError("Upper domain randomization or Lower migration requires --checkpoint")
            from g1.tasks.upper_limb_agent.checkpoint_sampling import configure_dr_checkpoint_sampling

            configure_dr_checkpoint_sampling(env_cfg, checkpoint)
        migration = None
        if checkpoint is not None and hasattr(env_cfg, "actions"):
            import torch

            from g1.tasks.upper_limb_agent.checkpoint_lower import (
                prepare_frozen_lower_migration,
                restore_checkpoint_pair,
                restore_joint_target_clip,
            )

            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if lower_checkpoint is None:
                restore_checkpoint_pair(env_cfg, checkpoint, saved)
                restore_joint_target_clip(env_cfg, saved.get("infos") or {})
            else:
                migration = prepare_frozen_lower_migration(
                    env_cfg, checkpoint, saved, lower_checkpoint, upper_height_range
                )
        env = create_env(task, env_cfg, *args, **kwargs)
        if migration is not None:
            env.unwrapped._frozen_lower_migration = migration
        return env

    backend._resolve_checkpoint = resolve_training_checkpoint
    backend.create_isaaclab_env = create_training_env
    try:
        yield
    finally:
        backend._resolve_checkpoint = resolve_checkpoint
        backend.create_isaaclab_env = create_env


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="G1 training/playback/teleop and fixed-condition evaluation", add_help=False, allow_abbrev=False
    )
    parser.add_argument("action", choices=("train", "play", "teleop", "eval", "failures"))
    parser.add_argument(
        "--task-family",
        choices=tuple(TASK_FAMILIES),
        default=None,
        help="Optional task-family check; train/play/teleop infer the family from --task by default",
    )
    parser.add_argument("--curriculum-snapshot", help="Explicit curriculum JSON for a legacy checkpoint only")
    parser.add_argument("--rl_library", choices=("rsl_rl",), default="rsl_rl")
    parser.add_argument("--frontend", choices=("torch",), default="torch")
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments in (["--help"], ["-h"]):
        parser.print_help()
        return 0
    selected, remaining = parser.parse_known_args(arguments)
    lower_checkpoint = upper_height_range = None
    if selected.action == "train":
        parser.add_argument(
            "--frozen-lower-checkpoint", type=Path, help="Upper Mobile: migrate to this frozen Lower checkpoint"
        )
        parser.add_argument(
            "--upper-height-range", type=float, nargs=2, metavar=("MIN", "MAX"), help="Explicit migration bounds in m"
        )
        selected, remaining = parser.parse_known_args(arguments)
        lower_checkpoint, upper_height_range = selected.frozen_lower_checkpoint, selected.upper_height_range
        if lower_checkpoint is None and upper_height_range is not None:
            parser.error("--upper-height-range requires --frozen-lower-checkpoint")
        if lower_checkpoint is not None:
            lower_checkpoint = lower_checkpoint.expanduser().resolve()
            if not lower_checkpoint.is_file():
                parser.error(f"--frozen-lower-checkpoint must name an existing file: {lower_checkpoint}")
            if not any(arg == "--checkpoint" or arg.startswith("--checkpoint=") for arg in remaining):
                parser.error("--frozen-lower-checkpoint requires the source Upper --checkpoint")
            if "--resume_optimizer_state" in remaining:
                parser.error("Frozen Lower migration uses a fresh PPO optimizer")
            if "--no-resume_optimizer_state" not in remaining:
                remaining.append("--no-resume_optimizer_state")
    if "--distributed" in remaining or int(os.environ.get("WORLD_SIZE", "1")) > 1:
        parser.error("Project entrypoints currently support single-process training only")
    if selected.action == "failures":
        if selected.curriculum_snapshot or selected.task_family not in (None, "upper_limb_agent"):
            parser.error("failures supports Upper Mobile checkpoints without --curriculum-snapshot")
        from .failures.cli import run

        return run(remaining)
    if selected.action == "eval":
        if selected.curriculum_snapshot:
            parser.error("eval uses its suite conditions; omit --curriculum-snapshot")
        # Keep help, planning and report generation usable without importing a simulator.
        from .evaluation.cli import run

        return run(remaining, task_family=selected.task_family)
    if selected.curriculum_snapshot and not any(
        arg == "--checkpoint" or arg.startswith("--checkpoint=") for arg in remaining
    ):
        parser.error("--curriculum-snapshot requires --checkpoint")

    from isaaclab.app.sim_launcher import fuse_kit_args
    from isaaclab.utils import configure_logging

    from .runner import create_task_runner

    # The launcher applies --info/--verbose to the root logger and its handlers.
    configure_logging(save_logs_to_file=False)
    if selected.action == "teleop":
        if "--train_env_cfg" in remaining:
            parser.error("Curriculum playback requires play_mode(); omit --train_env_cfg")
        from .teleop import run

        if not any(arg in remaining for arg in ("--help", "-h")):
            task_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
            task_parser.add_argument("--task", required=True)
            task, _ = task_parser.parse_known_args(remaining)
            try:
                family = get_task_family(resolve_task_family(task.task, expected=selected.task_family))
            except ValueError as error:
                parser.error(str(error))
            if selected.curriculum_snapshot and not family.curriculum_snapshot:
                parser.error("Upper teleop restores its checkpoint curriculum; omit --curriculum-snapshot")

        original_argv = sys.argv
        try:
            sys.argv = [original_argv[0], *remaining]
            return run(fuse_kit_args(remaining), snapshot_path=selected.curriculum_snapshot)
        finally:
            sys.argv = original_argv
    family_name = selected.task_family
    if "--help" in remaining or "-h" in remaining:
        parser.print_help()
    else:
        task_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        task_parser.add_argument("--task")
        task, _ = task_parser.parse_known_args(remaining)
        if task.task is None:
            parser.error("--task is required for train/play")
        if lower_checkpoint is not None and task.task != "Template-G1-Upper-Mobile-v0":
            parser.error("--frozen-lower-checkpoint is a training option for Template-G1-Upper-Mobile-v0")
        try:
            family_name = resolve_task_family(task.task, expected=selected.task_family)
            family = get_task_family(family_name)
        except ValueError as error:
            parser.error(str(error))
        if selected.action == "play" and family.requires_play_mode and "--train_env_cfg" in remaining:
            parser.error("Curriculum playback requires play_mode(); omit --train_env_cfg")
        if selected.curriculum_snapshot and not family.curriculum_snapshot:
            parser.error(f"{family_name} does not support --curriculum-snapshot")
    backend = importlib.import_module(f"isaaclab_rl.entrypoints.backends.{selected.action}_rsl_rl")
    factory = partial(
        create_task_runner,
        task_family=family_name,
        snapshot_path=selected.curriculum_snapshot,
        evaluation=selected.action == "play",
    )
    training_adapter = (
        _upper_training_checkpoint_adapter(
            backend, lower_checkpoint=lower_checkpoint, upper_height_range=upper_height_range
        )
        if selected.action == "train" and family_name == "upper_limb_agent"
        else nullcontext()
    )
    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], *remaining]
        with (
            _runner_adapter(
                backend,
                factory,
                upper_playback=selected.action == "play" and family_name == "upper_limb_agent",
            ),
            training_adapter,
        ):
            result = backend.run(fuse_kit_args(remaining))
        return result or 0
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    raise SystemExit(main())
