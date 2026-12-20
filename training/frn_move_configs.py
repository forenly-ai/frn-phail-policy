"""FRN · "move the X left / right / forward" data generation for MolmoSpaces v0.2.9 (Franka, OmniCam).

"move" episodes (move-mug-left, MoveSpoonRightTask, MoveMarkerForwardTask, ...) and MolmoSpaces ships no
generator for them. This file adds one by reusing the pick-and-place-next-to machinery:

  * sampler  = Ai2's next-to sampler (picks an object on a bench, fills the task config), then draws a
               direction (left / right / forward, robot frame) and a distance (12-25 cm);
  * planner  = Ai2's next-to planner, except that the drop point is the object's own start point moved
               along that direction (collision-free, same supporting surface, via place_object_near);
  * success  = the object moved at least `min_move` along the direction, stayed within `max_side` of the
               line, and still rests on the same surface (not lifted, not dropped).

The camera system is the same as the MolmoBot-Data OmniCam sets, so the output joins the E10 mixture as is.
Install: copy into molmo_spaces/data_generation/config/ so the registry auto-imports it (modal_uret.py does).
Robot frame: DROID convention, +x forward (away from the robot base), +y left.
"""

import logging
from typing import Any

import mujoco
import numpy as np

from molmo_spaces.configs.base_pick_and_place_next_to_configs import PickAndPlaceNextToDataGenConfig
from molmo_spaces.configs.camera_configs import FrankaOmniPurposeCameraSystem
from molmo_spaces.configs.policy_configs import PickAndPlaceNextToPlannerPolicyConfig
from molmo_spaces.configs.robot_configs import BaseRobotConfig, FrankaRobotConfig
from molmo_spaces.configs.task_configs import PickAndPlaceNextToTaskConfig
from molmo_spaces.configs.task_sampler_configs import PickAndPlaceNextToTaskSamplerConfig
from molmo_spaces.data_generation.config_registry import register_config
from molmo_spaces.env.data_views import create_mlspaces_body
from molmo_spaces.policy.solvers.object_manipulation.pick_and_place_next_to_planner_policy import (
    PickAndPlaceNextToPlannerPolicy,
)
from molmo_spaces.tasks.pick_and_place_next_to_task import PickAndPlaceNextToTask
from molmo_spaces.tasks.pick_and_place_next_to_task_sampler import PickAndPlaceNextToTaskSampler
from molmo_spaces.utils.constants.object_constants import PICK_AND_PLACE_OBJECTS
from molmo_spaces.utils.mj_model_and_data_utils import body_aabb, body_base_pos
from molmo_spaces.utils.mujoco_scene_utils import get_supporting_geom, place_object_near

log = logging.getLogger(__name__)

DIRS = {"left": (0.0, 1.0), "right": (0.0, -1.0), "forward": (1.0, 0.0)}
PROMPTS = {
    "left": ["move the {o} to the left", "move the {o} left", "slide the {o} to the left"],
    "right": ["move the {o} to the right", "move the {o} right", "slide the {o} to the right"],
    "forward": ["move the {o} forward", "push the {o} forward", "move the {o} away from you"],
}


def _dir_world(robot_base_pose: np.ndarray, name: str) -> np.ndarray:
    """Unit XY vector of a robot-frame direction, in world coordinates."""
    v = np.array([*DIRS[name], 0.0])
    w = robot_base_pose[:3, :3] @ v
    w[2] = 0.0
    return w / max(np.linalg.norm(w), 1e-9)


class MoveTaskConfig(PickAndPlaceNextToTaskConfig):
    move_dir: str | None = None
    move_dist: float | None = None
    prompt_idx: int = 0
    min_move: float = 0.08  # success: moved at least this far along the direction (m)
    max_side: float = 0.07  # success: at most this far off the line (m)
    max_z_change: float = 0.03  # success: still on the same surface


class MoveTask(PickAndPlaceNextToTask):
    def get_task_description(self) -> str:
        tc = self.config.task_config
        name = tc.referral_expressions["pickup_name"]
        return PROMPTS[tc.move_dir][tc.prompt_idx % 3].format(o=name)

    def reset(self):
        observation, info = super(PickAndPlaceNextToTask, self).reset()
        print(f"Goal: {self.get_task_description()} ({self.config.task_config.move_dist:.2f} m)")
        return observation, info

    def get_info(self) -> list[dict[str, Any]]:
        out = []
        tc = self.config.task_config
        for i in range(self._env.n_batch):
            data = self._env.mj_datas[i]
            obj = create_mlspaces_body(data, tc.pickup_obj_name)
            start = np.asarray(tc.pickup_obj_start_pose[:3])
            now = obj.pose[:3, 3]
            base = self._env.current_robot.robot_view.base.pose
            d = _dir_world(base, tc.move_dir)
            delta = now - start
            along = float(delta[:2] @ d[:2])
            side = float(np.linalg.norm(delta[:2] - along * d[:2]))
            dz = float(abs(delta[2]))
            success = along >= tc.min_move and side <= tc.max_side and dz <= tc.max_z_change
            out.append({"success": success, "along": along, "side": side, "dz": dz,
                        "episode_step": self.episode_step_count})
        return out


class MoveTaskSampler(PickAndPlaceNextToTaskSampler):
    def _sample_task(self, env):
        self._configure_pick_and_place(env)
        tc = self.config.task_config
        tc.move_dir = str(np.random.choice(list(DIRS)))
        tc.move_dist = float(np.random.uniform(0.12, 0.25))
        tc.prompt_idx = int(np.random.randint(0, 3))
        return MoveTask(env, self.config)


class MovePlannerPolicy(PickAndPlaceNextToPlannerPolicy):
    def _get_placement_poses(self, grasp_pose_world, pickup_obj, place_receptacle):
        om = self.task.env.object_managers[self.task.env.current_batch_index]
        data = om.data
        tc = self.config.task_config
        body = create_mlspaces_body(data, pickup_obj.object_id)
        body_base = body_base_pos(data, body.body_id, visible_only=False)
        original_pose = body.pose.copy()

        base = self.task.env.current_robot.robot_view.base.pose
        target = np.asarray(tc.pickup_obj_start_pose[:3]) + _dir_world(base, tc.move_dir) * tc.move_dist
        support = get_supporting_geom(data, pickup_obj.object_id)
        if support is None:
            raise ValueError("no supporting geom under the pickup object")
        try:
            place_object_near(data=data, object_id=pickup_obj.object_id, placement_point=target,
                              min_dist=0.0, max_dist=0.03, max_tries=100, supporting_geom_id=support,
                              reference_pos=base[:3, 3], z_eps=0.003)
            placement_xy = pickup_obj.position.copy()[:2]
            c, s = body_aabb(data.model, data, pickup_obj.object_id)
            bottom_z, top_z = c[2] - s[2] / 2, c[2] + s[2] / 2
        finally:
            body.pose = original_pose
            mujoco.mj_forward(data.model, data)

        clearance = max(grasp_pose_world[2, 3] - body_base[2], 0.0)
        pre = grasp_pose_world.copy()
        pre[:2, 3] = placement_xy
        pre[2, 3] = top_z + clearance + self.policy_config.place_z_offset
        if not self.check_feasible_ik(pre):
            raise ValueError("IK failed for preplace pose (move)")
        place = pre.copy()
        place[2, 3] = bottom_z + clearance + 0.01
        if not self.check_feasible_ik(place):
            raise ValueError("IK failed for place pose (move)")
        post = place.copy()
        post[:3, 3] -= self.policy_config.end_z_offset * post[:3, 2]
        if not self.check_feasible_ik(post):
            raise ValueError("IK failed for post place pose (move)")
        return pre, place, post


class MovePlannerPolicyConfig(PickAndPlaceNextToPlannerPolicyConfig):
    def model_post_init(self, __context) -> None:
        self.policy_cls = MovePlannerPolicy
        self.policy_factory = MovePlannerPolicy


@register_config("FrankaMoveOmniCamConfig")
class FrankaMoveOmniCamConfig(PickAndPlaceNextToDataGenConfig):
    task_type: str = "pick_and_place_next_to"  # same pipeline branch as next-to
    robot_config: BaseRobotConfig = FrankaRobotConfig()
    camera_config: FrankaOmniPurposeCameraSystem = FrankaOmniPurposeCameraSystem()
    task_sampler_config: PickAndPlaceNextToTaskSamplerConfig = PickAndPlaceNextToTaskSamplerConfig(
        task_sampler_class=MoveTaskSampler,
        pickup_types=PICK_AND_PLACE_OBJECTS,
        samples_per_house=20,
        min_object_to_receptacle_dist=0.15,
    )
    task_config: MoveTaskConfig = MoveTaskConfig(task_cls=MoveTask)
    policy_config: MovePlannerPolicyConfig = MovePlannerPolicyConfig()

    @property
    def tag(self) -> str:
        return "franka_move_omnicam_datagen"
