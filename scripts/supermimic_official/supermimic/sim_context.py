# Copyright 2026 The SuperMimic Authors. Licensed under the Apache License, Version 2.0
# (see ../LICENSE.supermimic). Source: HybridRobotics/supermimic@5fb92297, src/supermimic/sim_context.py
# Isaac Lab port changes: the three SimContextSpec readers read the Isaac Lab env's sampled values (see comment in file).
"""Per-env sim-context conditioning for the world model."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEGENERATE_HALF_WIDTH = 1e-3
"""Half-widths at or below this are treated as constant. Float32 ULP for
O(1) values is ~1e-7; dividing ``(raw - mean)`` by ``half_width`` amplifies
that noise by ``1/half_width``. At 1e-3 the worst-case amplified noise is
~1e-4 — well below the [-1, 1] signal range. Below ~1e-6 the noise
overwhelms the signal entirely. All default DR ranges
(foot_friction ±0.45, base_com ±0.025–0.05, encoder_bias ±0.01) clear
this threshold."""


def _mean_scale(lo: float, hi: float) -> tuple[float, float]:
  """Range → (mean, scale). Half-widths below the precision floor get
  scale=1.0 so ``(raw - mean) ≈ 0`` instead of amplifying float-ULP noise."""
  assert hi >= lo, f"empty range: lo={lo}, hi={hi}"
  half = (hi - lo) / 2.0
  return (lo + hi) / 2.0, half if half > _DEGENERATE_HALF_WIDTH else 1.0


_ENTITY_IDS_ATTR = {"body": "body_ids", "site": "site_ids", "geom": "geom_ids"}


class SimContextSpec(ABC):
  name: str
  dim: int

  @abstractmethod
  def bind(self, env: ManagerBasedRlEnv) -> list[tuple[float, float]]:
    """Resolve indices and ``dim``; return each column's DR range ``(lo, hi)``."""
    ...

  @abstractmethod
  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    """Return raw per-env values of shape ``(num_envs, dim)``."""
    ...

  @staticmethod
  def _global_entity_id(asset, entity_type: str, local_idx: int) -> int:
    """Asset-local entity index → mjModel global index. DR writes at global
    ids; reading at asset-local silently returns an unrandomized neighbor."""
    return int(getattr(asset.indexing, _ENTITY_IDS_ATTR[entity_type])[local_idx].item())


# --- Isaac Lab port: the three specs read the values the Isaac Lab env sampled at start-up.
# Official specs (FootFrictionSpec/CoMOffsetSpec/EncoderBiasSpec) read mjlab's MuJoCo model fields
# (geom_friction of the first foot geom, body_ipos of torso_link, entity encoder_bias) and take their
# ranges from env.cfg.events. Same columns, same ranges, same raw quantities:
#   foot_friction: the shared per-env foot friction; base_com: the torso's absolute CoM position in its
#   body frame (as body_ipos, NOT the offset); encoder_bias: per-joint bias in canonical joint order.


class FootFrictionSpec(SimContextSpec):
  name = "foot_friction"
  dim = 1

  def bind(self, env) -> list[tuple[float, float]]:
    return [tuple(env.cfg_t.foot_friction_range)]

  def read(self, env) -> torch.Tensor:
    return env.foot_friction


class CoMOffsetSpec(SimContextSpec):
  name = "base_com"
  dim = 3

  def bind(self, env) -> list[tuple[float, float]]:
    return [tuple(r) for r in env.cfg_t.com_ranges]

  def read(self, env) -> torch.Tensor:
    return env.robot.data.body_com_pose_b.torch[:, env.com_body_sim, :3]


class EncoderBiasSpec(SimContextSpec):
  name = "encoder_bias"
  dim = 0  # set in bind()

  def bind(self, env) -> list[tuple[float, float]]:
    self.dim = env.num_actions
    return [tuple(env.cfg_t.encoder_bias_range)] * self.dim

  def read(self, env) -> torch.Tensor:
    return env.encoder_bias


class SimContext(nn.Module):
  def __init__(self, specs: list[SimContextSpec], ranges: list[tuple[float, float]]):
    super().__init__()
    self.specs = list(specs)
    stats = [_mean_scale(lo, hi) for lo, hi in ranges]
    self.register_buffer("mean", torch.tensor([m for m, _ in stats]))
    self.register_buffer("scale", torch.tensor([s for _, s in stats]))

  @classmethod
  def from_env(cls, env: ManagerBasedRlEnv) -> SimContext:
    """Discover, build, bind, and validate from the env's active DR events.

    Spec order here is the column layout of the normalized context: the replay
    buffer's ``sim_ctx`` field and the Dynamics input.
    """
    candidates: tuple[type[SimContextSpec], ...] = (
      FootFrictionSpec,
      CoMOffsetSpec,
      EncoderBiasSpec,
    )
    specs = [c() for c in candidates if c.name in env.cfg.events]
    if not specs:
      raise RuntimeError(
        "No sim_ctx specs derived from env.cfg.events. "
        "Enable at least one DR event (foot_friction, base_com, encoder_bias) "
        "in the task cfg."
      )
    return cls(specs, [r for s in specs for r in s.bind(env)]).to(env.device)

  @property
  def output_dim(self) -> int:
    return sum(spec.dim for spec in self.specs)

  def read(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    """Normalized per-env context ``(num_envs, output_dim)``, in spec order."""
    return (torch.cat([s.read(env) for s in self.specs], -1) - self.mean) / self.scale

  def find(self, name: str) -> slice | None:
    """The columns spec ``name`` occupies in a normalized context."""
    offset = 0
    for spec in self.specs:
      if spec.name == name:
        return slice(offset, offset + spec.dim)
      offset += spec.dim
    return None

  def denormalize(self, sim_ctx: torch.Tensor, columns: slice) -> torch.Tensor:
    """Raw values of ``columns`` in the normalized context ``sim_ctx``."""
    return sim_ctx[..., columns] * self.scale[columns] + self.mean[columns]
