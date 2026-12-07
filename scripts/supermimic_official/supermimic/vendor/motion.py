# Copyright 2026 The MjLab Developers. Licensed under the Apache License, Version 2.0
# (see LICENSE.mjlab in this directory's parent).
# Vendored from HybridRobotics/mjlab_research@379c55e8:
#   - MOTION_FIELDS, resolve_motion_file, load_clip, MotionLoader:
#       src/mjlab/tasks/tracking/mdp/commands.py (verbatim)
#   - CsvMotion (renamed from MotionLoader): src/mjlab/scripts/csv_to_npz.py (verbatim body),
#     and csv_to_npz_arrays(): the np.savez field list of csv_to_npz.main() without the
#     W&B upload or the simulator replay (which only renders a video there).
# Only imports were changed (mjlab.utils.lab_api.math -> vendored lab_math).
"""Reference-motion loading for the Isaac Lab port of SuperMimic."""

from __future__ import annotations

import glob
import json
import math
import os

import numpy as np
import torch

from supermimic.vendor.forward_kinematics import ForwardKinematics
from supermimic.vendor.lab_math import (
  axis_angle_from_quat,
  quat_conjugate,
  quat_mul,
  quat_slerp,
)

# Per-frame arrays of a motion file, which also holds ``joint_names`` and ``fps``.
MOTION_FIELDS = (
  "root_pos_w",
  "root_quat_w",
  "root_lin_vel_w",
  "root_ang_vel_w",
  "joint_pos",
  "joint_vel",
)


def resolve_motion_file(source: str | list[str]) -> list[str]:
  """The file paths of a motion source, with ``~`` expanded: a list's paths, an
  existing path as it is, or the sorted matches of a glob, which must have some."""
  if isinstance(source, list):
    return [os.path.expanduser(path) for path in source]
  source = os.path.expanduser(source)
  if not os.path.exists(source) and any(c in source for c in "*?[]"):
    files = sorted(glob.glob(source))
    if not files:
      raise ValueError(f"No files matched pattern: {source}")
    return files
  return [source]


def load_clip(path: str) -> dict[str, np.ndarray]:
  """The arrays of the motion ``.npz`` file at ``path``."""
  keys = (*MOTION_FIELDS, "joint_names", "fps")
  with np.load(path) as data:
    missing = [key for key in keys if key not in data.files]
    if missing:
      raise ValueError(
        f"{path}: the motion file lacks {missing}; convert the motion with "
        "mjlab.scripts.csv_to_npz"
      )
    return {key: data[key] for key in keys}


class MotionLoader:
  """Reference motion as per-frame tensors on ``device``: the root link's world pose
  and twist and the joint positions and velocities of all clips, concatenated.
  ``body_state`` computes the tracked bodies from them with ``fk``.

  ``motion_file`` is ``.npz`` files (one file, a list or a glob) or a directory
  written by ``scripts/pack_motions.py``. ``motion_ends[i]`` is the exclusive end
  frame of clip ``i`` and ``motion_names[i]`` its name. The clips share ``fps``,
  have ``fk.joint_names`` as their joints and at least two frames each.
  """

  def __init__(
    self, motion_file: str | list[str], fk: ForwardKinematics, device: str = "cpu"
  ) -> None:
    files = resolve_motion_file(motion_file)
    if len(files) == 1 and os.path.isdir(files[0]):
      root = files[0]
      clips = []
      data = {key: np.load(os.path.join(root, f"{key}.npy")) for key in MOTION_FIELDS}
      motion_ends = np.load(os.path.join(root, "motion_ends.npy"))
      fps = float(np.load(os.path.join(root, "fps.npy")).item())
      with open(os.path.join(root, "joint_names.json")) as fh:
        clip_joints = [json.load(fh)]
      with open(os.path.join(root, "motion_names.json")) as fh:
        names = json.load(fh)
    else:
      clips = [load_clip(path) for path in files]
      motion_ends = np.cumsum([clip["joint_pos"].shape[0] for clip in clips])
      fps = float(clips[0]["fps"].item())
      clip_joints = [clip["joint_names"].tolist() for clip in clips]
      names = [os.path.splitext(os.path.basename(p))[0] for p in files]
      for path, clip in zip(files, clips, strict=True):
        clip_fps = float(clip["fps"].item())
        if clip_fps != fps:
          raise ValueError(f"{path}: fps {clip_fps} is not the {fps} of {files[0]}")

    for path, joints in zip(files, clip_joints, strict=True):
      if joints != fk.joint_names:
        raise ValueError(
          f"{path}: motion joints {joints} are not the robot's {fk.joint_names}"
        )

    # A reset frame comes before its clip's last frame, so a clip needs two frames.
    for name, length in zip(names, np.diff(motion_ends, prepend=0), strict=True):
      if length < 2:
        raise ValueError(f"motion clip {name} has {length} frame(s), fewer than 2")

    # The clips join after the checks, whose errors name the file at fault.
    if clips:
      data = {
        key: np.concatenate([clip[key] for clip in clips]) for key in MOTION_FIELDS
      }
    self.joint_pos = torch.tensor(data["joint_pos"], dtype=torch.float32, device=device)
    self.joint_vel = torch.tensor(data["joint_vel"], dtype=torch.float32, device=device)
    self.root_pos_w = torch.tensor(
      data["root_pos_w"], dtype=torch.float32, device=device
    )
    self.root_quat_w = torch.tensor(
      data["root_quat_w"], dtype=torch.float32, device=device
    )
    self.root_lin_vel_w = torch.tensor(
      data["root_lin_vel_w"], dtype=torch.float32, device=device
    )
    self.root_ang_vel_w = torch.tensor(
      data["root_ang_vel_w"], dtype=torch.float32, device=device
    )
    self.fk = fk
    self.fps = fps
    self.time_step_total = self.joint_pos.shape[0]
    self.motion_ends = torch.as_tensor(motion_ends, dtype=torch.long, device=device)
    self.motion_names: list[str] = names

  def body_state(
    self, frames: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """World positions, wxyz quaternions, linear and angular velocities of the
    tracked bodies at ``frames``, without env origins."""
    return self.fk(
      self.root_pos_w[frames],
      self.root_quat_w[frames],
      self.joint_pos[frames],
      self.root_lin_vel_w[frames],
      self.root_ang_vel_w[frames],
      self.joint_vel[frames],
    )



class CsvMotion:
  def __init__(
    self,
    motion_file: str,
    joint_names: list[str],
    input_fps: float,
    output_fps: float,
    device: torch.device | str,
    line_range: tuple[int, int] | None = None,
  ):
    self.motion_file = motion_file
    self.joint_names = joint_names
    self.input_fps = input_fps
    self.output_fps = output_fps
    self.input_dt = 1.0 / self.input_fps
    self.output_dt = 1.0 / self.output_fps
    self.device = device
    self.line_range = line_range
    self._load_motion()
    self._interpolate_motion()
    self._compute_velocities()

  def _load_motion(self):
    """Loads the motion from the csv file."""
    if self.line_range is None:
      motion = torch.from_numpy(np.loadtxt(self.motion_file, delimiter=","))
    else:
      motion = torch.from_numpy(
        np.loadtxt(
          self.motion_file,
          delimiter=",",
          skiprows=self.line_range[0] - 1,
          max_rows=self.line_range[1] - self.line_range[0] + 1,
        )
      )
    if motion.shape[1] != 7 + len(self.joint_names):
      raise ValueError(
        f"{self.motion_file} has {motion.shape[1]} columns; it needs a base "
        f"position, a base quaternion and {len(self.joint_names)} joint positions"
      )
    motion = motion.to(torch.float32).to(self.device)
    # motion[:, 2] -= 0.05
    self.motion_base_poss_input = motion[:, :3]
    self.motion_base_rots_input = motion[:, 3:7]
    self.motion_base_rots_input = self.motion_base_rots_input[
      :, [3, 0, 1, 2]
    ]  # convert to wxyz
    self.motion_dof_poss_input = motion[:, 7:]

    self.input_frames = motion.shape[0]
    self.duration = (self.input_frames - 1) * self.input_dt

  def _interpolate_motion(self):
    """Interpolates the motion to the output fps."""
    # Include the end point when it lands on the output grid. The tolerance stops
    # float rounding from dropping it (e.g. 2.3 / 0.02 = 114.99999999999999).
    num_frames = math.floor(self.duration / self.output_dt + 1e-6) + 1
    times = (
      torch.arange(num_frames, device=self.device, dtype=torch.float32) * self.output_dt
    )
    self.output_frames = times.shape[0]
    index_0, index_1, blend = self._compute_frame_blend(times)
    self.motion_base_poss = self._lerp(
      self.motion_base_poss_input[index_0],
      self.motion_base_poss_input[index_1],
      blend.unsqueeze(1),
    )
    self.motion_base_rots = self._slerp(
      self.motion_base_rots_input[index_0],
      self.motion_base_rots_input[index_1],
      blend,
    )
    self.motion_dof_poss = self._lerp(
      self.motion_dof_poss_input[index_0],
      self.motion_dof_poss_input[index_1],
      blend.unsqueeze(1),
    )
    print(
      f"Motion interpolated, input frames: {self.input_frames}, "
      f"input fps: {self.input_fps}, "
      f"output frames: {self.output_frames}, "
      f"output fps: {self.output_fps}"
    )

  def _lerp(
    self, a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor
  ) -> torch.Tensor:
    """Linear interpolation between two tensors."""
    return a * (1 - blend) + b * blend

  def _slerp(
    self, a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor
  ) -> torch.Tensor:
    """Spherical linear interpolation between two quaternions."""
    slerped_quats = torch.zeros_like(a)
    for i in range(a.shape[0]):
      slerped_quats[i] = quat_slerp(a[i], b[i], float(blend[i]))
    return slerped_quats

  def _compute_frame_blend(
    self, times: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes the frame blend for the motion."""
    phase = times / self.duration
    index_0 = (phase * (self.input_frames - 1)).floor().long()
    index_1 = torch.minimum(index_0 + 1, torch.tensor(self.input_frames - 1))
    blend = phase * (self.input_frames - 1) - index_0
    return index_0, index_1, blend

  def _compute_velocities(self):
    """Computes the velocities of the motion."""
    self.motion_base_lin_vels = torch.gradient(
      self.motion_base_poss, spacing=self.output_dt, dim=0
    )[0]
    self.motion_dof_vels = torch.gradient(
      self.motion_dof_poss, spacing=self.output_dt, dim=0
    )[0]
    self.motion_base_ang_vels = self._so3_derivative(
      self.motion_base_rots, self.output_dt
    )

  def _so3_derivative(self, rotations: torch.Tensor, dt: float) -> torch.Tensor:
    """Computes the derivative of a sequence of SO3 rotations.

    Args:
      rotations: shape (B, 4).
      dt: time step.
    Returns:
      shape (B, 3).
    """
    q_prev, q_next = rotations[:-2], rotations[2:]
    q_rel = quat_mul(q_next, quat_conjugate(q_prev))  # shape (B−2, 4)

    omega = axis_angle_from_quat(q_rel) / (2.0 * dt)  # shape (B−2, 3)
    omega = torch.cat(
      [omega[:1], omega, omega[-1:]], dim=0
    )  # repeat first and last sample
    return omega



def csv_to_npz_arrays(path: str, joint_names: list[str], input_fps: float = 30.0, output_fps: float = 50.0,
                      device: str = "cpu") -> dict[str, np.ndarray]:
  """The arrays mjlab's csv_to_npz.main() saves, for one CSV clip."""
  motion = CsvMotion(path, joint_names, input_fps, output_fps, device)
  return dict(
    fps=np.array([output_fps]),
    joint_names=np.array(joint_names),
    joint_pos=motion.motion_dof_poss.cpu().numpy(),
    joint_vel=motion.motion_dof_vels.cpu().numpy(),
    root_pos_w=motion.motion_base_poss.cpu().numpy(),
    root_quat_w=motion.motion_base_rots.cpu().numpy(),
    root_lin_vel_w=motion.motion_base_lin_vels.cpu().numpy(),
    root_ang_vel_w=motion.motion_base_ang_vels.cpu().numpy(),
  )
