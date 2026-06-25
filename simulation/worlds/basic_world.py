import pybullet as p
import pybullet_data


class BasicWorld:
    """
    Flat plane with a configurable set of static box obstacles.
    obstacle_specs: list of (position, half_extents) tuples.
    """

    DEFAULT_OBSTACLES = [
        ([2.0, 0.0, 0.25], [0.25, 0.25, 0.25]),
        ([0.0, 2.5, 0.25], [0.25, 0.25, 0.25]),
        ([-1.5, 1.0, 0.25], [0.25, 0.25, 0.25]),
        ([3.0, -1.0, 0.25], [0.5, 0.25, 0.25]),
    ]

    def __init__(self, obstacle_specs: list | None = None):
        self.obstacle_specs = obstacle_specs if obstacle_specs is not None else self.DEFAULT_OBSTACLES
        self.obstacle_ids: list[int] = []
        self.plane_id: int = -1

    def build(self, client_id: int):
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client_id)
        self.plane_id = p.loadURDF("plane.urdf", physicsClientId=client_id)

        for pos, half_extents in self.obstacle_specs:
            col_id = p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=half_extents,
                physicsClientId=client_id,
            )
            vis_id = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=half_extents,
                rgbaColor=[0.8, 0.3, 0.3, 1.0],
                physicsClientId=client_id,
            )
            body_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=col_id,
                baseVisualShapeIndex=vis_id,
                basePosition=pos,
                physicsClientId=client_id,
            )
            self.obstacle_ids.append(body_id)

    def add_obstacle(self, pos: list, half_extents: list, client_id: int) -> int:
        col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents, physicsClientId=client_id)
        vis_id = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=[0.8, 0.3, 0.3, 1.0],
            physicsClientId=client_id,
        )
        body_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col_id,
            baseVisualShapeIndex=vis_id,
            basePosition=pos,
            physicsClientId=client_id,
        )
        self.obstacle_ids.append(body_id)
        self.obstacle_specs.append((pos, half_extents))
        return body_id
