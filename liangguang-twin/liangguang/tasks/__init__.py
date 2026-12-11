"""Stable L1–L4 curriculum and opt-in blind L5 frontier."""

from liangguang.tasks.curriculum import (
    FRONTIER_TASK_REGISTRY,
    MULTIDOF_TASK_REGISTRY,
    TASK_REGISTRY,
    TaskInstance,
    build_task_instance,
    list_task_specs,
)

from .custom import (
    CustomDesignTask,
    CustomDesignSpec,
    build_custom_design_task,
    sample_procedural_design_task,
)

__all__ = [
    "CustomDesignTask",
    "CustomDesignSpec",
    "build_custom_design_task",
    "sample_procedural_design_task",
    "FRONTIER_TASK_REGISTRY",
    "MULTIDOF_TASK_REGISTRY",
    "TASK_REGISTRY",
    "TaskInstance",
    "build_task_instance",
    "list_task_specs",
]
