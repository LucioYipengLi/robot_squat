"""Resolve a saved Upper/Lower pair and prepare an explicit training migration."""

from dataclasses import dataclass
from pathlib import Path

import torch

from g1.rl.evaluation.jobs import digest_file
from g1.rl.evaluation.upper_fixed_targets import resolve_upper_height_range

from .checkpoint_observations import configure_checkpoint_observations
from .frozen_lower import DEFAULT_LOWER_CHECKPOINT


@dataclass(frozen=True)
class FrozenLowerMigration:
    source: Path
    lower_sha256: str
    height_range: tuple[float, float] | None


def select_checkpoint_lower(checkpoint, lower, default_path):
    """Find the saved Lower, preferring the portable copy alongside the Upper."""
    archive = Path(checkpoint).parent / (lower.get("artifact") or "artifacts/frozen_lower_model.pt")
    original = Path(lower.get("checkpoint") or default_path).expanduser()
    default = Path(default_path).expanduser()
    for path in (archive, original, default):
        if path.is_file() and digest_file(path) == lower["sha256"]:
            return path.resolve()
    raise ValueError(f"Matching frozen Lower model not found for {checkpoint}; expected archive at {archive}")


def lower_training_height(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    state = (saved.get("infos") or {}).get("g1_curriculum") or {}
    if state.get("family") != "g1.lower_limb_agent" or "actor_state_dict" not in saved:
        raise ValueError(f"Expected a frozen Lower actor checkpoint with curriculum metadata: {path}")
    height = state.get("distribution", {}).get("ranges", {}).get("height_offset")
    if height is None:
        raise ValueError(f"Frozen Lower checkpoint does not record its training height range: {path}")
    return height


def restore_checkpoint_height(env_cfg, infos):
    height = (infos.get("g1_control_interface") or {}).get("height_offset_range")
    if height is not None:
        env_cfg.actions.height_offset.height_offset_range = tuple(height)


def restore_checkpoint_pair(env_cfg, checkpoint, saved):
    infos = saved.get("infos") or {}
    lower = infos.get("g1_frozen_lower")
    if lower is None or not hasattr(env_cfg, "legacy_observations"):
        return
    joint = env_cfg.actions.joint_pos
    # Preserve explicit paths. Runner.load still verifies their hash and interface.
    if Path(joint.checkpoint_path).expanduser().resolve() == Path(DEFAULT_LOWER_CHECKPOINT).resolve():
        joint.checkpoint_path = str(select_checkpoint_lower(checkpoint, lower, joint.checkpoint_path))
    restore_checkpoint_height(env_cfg, infos)


def configure_checkpoint_playback(env_cfg, checkpoint, *, saved=None):
    if saved is None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    restore_joint_target_clip(env_cfg, saved.get("infos") or {}, playback=True)
    configure_checkpoint_observations(env_cfg, saved=saved)
    restore_checkpoint_pair(env_cfg, checkpoint, saved)


def restore_joint_target_clip(env_cfg, infos, *, playback=False):
    settings = infos.get("g1_joint_target_clip")
    if settings is None:
        if not playback:
            return
        settings = {"upper": None, "clip_legacy_lower": False}
    joint = env_cfg.actions.joint_pos
    joint.clip = settings["upper"]
    if hasattr(joint, "clip_legacy_lower"):
        joint.clip_legacy_lower = settings["clip_legacy_lower"]


def prepare_frozen_lower_migration(env_cfg, checkpoint, saved, lower_path, requested_height):
    infos = saved.get("infos") or {}
    control = infos.get("g1_control_interface") or {}
    if (
        not hasattr(env_cfg, "legacy_observations")
        or control.get("schema_version") != 4
        or not infos.get("g1_frozen_lower")
        or not infos.get("g1_upper_ranges")
    ):
        raise ValueError("Frozen Lower migration requires a schema-4 Upper Mobile checkpoint with its saved pair")
    if env_cfg.commands.wrist_pose.range_curriculum.reset_on_load:
        raise ValueError(
            "Frozen Lower migration preserves curriculum progress; set range_curriculum.reset_on_load=false"
        )

    lower_path = Path(lower_path).expanduser().resolve(strict=True)
    upper_height = tuple(control["height_offset_range"])
    lower_height = lower_training_height(lower_path)
    common = resolve_upper_height_range(upper_height, lower_height)
    if requested_height is None and any(
        abs(old - limit) > 1e-9 for old, limit in zip(upper_height, common, strict=True)
    ):
        raise ValueError(
            f"Upper height range {upper_height} exceeds the new Lower training range {tuple(lower_height)}. "
            f"Pass --upper-height-range {common[0]:g} {common[1]:g} to confirm the common range."
        )
    height = (
        upper_height
        if requested_height is None
        else resolve_upper_height_range(upper_height, lower_height, requested_height)
    )
    env_cfg.actions.joint_pos.checkpoint_path = str(lower_path)
    env_cfg.actions.height_offset.height_offset_range = height
    changed_height = height if height != upper_height else None
    return FrozenLowerMigration(Path(checkpoint).resolve(), digest_file(lower_path), changed_height)


def lower_interfaces_match(expected, actual, *, replacement=False):
    # The replacement controller reads and validates its own position-target clip.
    if replacement and "clip" in actual:
        expected = {**expected, "clip": actual["clip"]}
    return expected == actual
