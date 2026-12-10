"""Public, seedable blank-board specifications for single-photon optical instruments."""

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator

from liangguang.core.types import BenchState, ComponentType, TaskSpec, TaskTier
from liangguang.physics.jones import hwp_matrix, qwp_matrix, rho_to_stokes, state_vector
from .curriculum import TaskInstance


Family = Literal["target_state", "target_povm", "target_distribution", "target_transfer"]
Polarization = Literal["H", "V", "D", "A", "R", "L"]


class ComplexMatrix(BaseModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, strict=True, revalidate_instances="always"
    )
    real: list[list[float]]
    imag: list[list[float]]

    @model_validator(mode="after")
    def square(self):
        if any(len(a) != 2 or any(len(r) != 2 for r in a) for a in (self.real, self.imag)):
            raise ValueError("Expected two real and imaginary 2 by 2 arrays")
        return self

    def array(self):
        return np.array(self.real) + 1j * np.array(self.imag)

    @classmethod
    def from_array(cls, a):
        return cls(real=a.real.tolist(), imag=a.imag.tolist())


class CustomDesignSpec(BaseModel):
    """Stokes order Z,X,Y. Effect and transfer matrices use the H,V basis.
    Port order is ascending APD id. State collection traces over detected ports.
    Direct transfer compares the absolute subnormalized output density matrix.
    Interferometry measures transfer relative to a loss-calibrated reference
    and additionally checks the phase of the Jones amplitude.
    """

    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, strict=True, revalidate_instances="always"
    )
    family: Family
    bloch: list[float] | None = None
    effects: list[ComplexMatrix] | None = None
    distributions: dict[Polarization, list[float]] | None = None
    matrix: ComplexMatrix | None = None
    interferometric: bool = False

    @model_validator(mode="after")
    def physical(self):
        fields = {
            "target_state": "bloch",
            "target_povm": "effects",
            "target_distribution": "distributions",
            "target_transfer": "matrix",
        }
        if {k for k in fields.values() if getattr(self, k) is not None} != {fields[self.family]}:
            raise ValueError("Supply exactly the target data for the selected family")
        if self.interferometric and self.matrix is None:
            raise ValueError("Interferometry requires a transfer matrix")
        if self.bloch is not None and (len(self.bloch) != 3 or np.linalg.norm(self.bloch) > 1 + 1e-12):
            raise ValueError("Expected a vector in the unit Bloch ball")
        if self.effects is not None:
            effects = [e.array() for e in self.effects]
            if (
                not 2 <= len(effects) <= 6
                or any(
                    not np.allclose(e, e.conj().T, atol=1e-9, rtol=0) or np.linalg.eigvalsh(e)[0] < -1e-9
                    for e in effects
                )
                or np.linalg.norm(sum(effects) - np.eye(2)) > 1e-8
            ):
                raise ValueError("Require 2 to 6 positive Hermitian effects summing to identity")
        if self.distributions is not None:
            sizes = {len(p) for p in self.distributions.values()}
            if (
                len(sizes) != 1
                or not 2 <= sizes.pop() <= 8
                or any(min(p) < 0 or abs(sum(p) - 1) > 1e-9 for p in self.distributions.values())
            ):
                raise ValueError("Distributions must be normalized over the same 2 to 8 ports")
        if self.matrix is not None and np.linalg.norm(self.matrix.array(), 2) > 1 + 1e-9:
            raise ValueError("Transfer must be passive")
        return self


def sample_procedural_design_task(
    family: Family, seed: int, holdout_topology: bool = False
) -> CustomDesignSpec:
    """Compose passive Jones operators to generate realizable public contracts."""
    rng = np.random.default_rng(seed % (1 << 128))
    angle = rng.uniform(25, 40) if holdout_topology else rng.uniform(3, 20)
    rotation = hwp_matrix(angle)
    if holdout_topology:
        rotation = qwp_matrix(rng.uniform(15, 60)) @ rotation
    if family == "target_state":
        ket = rotation[:, 0]
        s = rho_to_stokes(np.outer(ket, ket.conj()))
        return CustomDesignSpec(family=family, bloch=[s.s1, s.s2, s.s3])
    if family == "target_transfer":
        if holdout_topology:
            rotation = np.diag(np.sqrt(rng.uniform(0.3, 0.8, 2))) @ rotation
        return CustomDesignSpec(family=family, matrix=ComplexMatrix.from_array(rotation))
    weights = rng.uniform(0.2, 0.8, 2)
    branches = [1 - weights, weights]
    if holdout_topology:
        split = rng.uniform(0.2, 0.8)
        branches = [1 - weights, weights * split, weights * (1 - split)]
    effects = [rotation.conj().T @ np.diag(w) @ rotation for w in branches]
    if family == "target_povm":
        return CustomDesignSpec(family=family, effects=[ComplexMatrix.from_array(e) for e in effects])
    if family == "target_distribution":
        distributions = {
            k: [float(np.vdot(state_vector(k), e @ state_vector(k)).real) for e in effects]
            for k in ("H", "D", "R")
        }
        return CustomDesignSpec(family=family, distributions=distributions)
    raise ValueError(f"Unknown design family {family}")


class CustomDesignTask(TaskInstance):
    """A blank-board TaskInstance with a validated public instrument specification."""

    @property
    def design_spec(self) -> CustomDesignSpec:
        return CustomDesignSpec.model_validate(self.spec.target_metadata["custom_spec"])


def build_custom_design_task(spec: CustomDesignSpec | dict, seed: int) -> TaskInstance:
    design = CustomDesignSpec.model_validate(spec)
    public = design.model_dump(exclude_none=True)
    prompt = "从空板搭建目标光路。Stokes 顺序为 Z,X,Y，输出端口按 APD ID 升序排列。"
    instructions = {
        "target_state": "汇总各探测端口的偏振密度矩阵，按 Uhlmann 保真度验收。",
        "target_povm": "所有端口共用一个损耗标定系数，用随机输入检验各效应和完备性。",
        "target_distribution": "每种输入分别统计归一化端口概率和绝对通量。",
        "target_transfer": (
            "用恒等臂标定插损，在合束前测演化臂并扫描参考相位。"
            if design.interferometric
            else "在一个端口测量未归一化输出密度矩阵，保留绝对透射率。"
        ),
    }
    prompt += instructions[design.family]
    thresholds = {
        "target_state": {"min_fidelity": 0.98},
        "target_transfer": {
            "transfer_error": 0.05,
            "max_fringe_error": 0.05,
            "blocked_fringe": 0.02,
            "shifted_fringe": 0.02,
        },
        "target_distribution": {"tvd_max": 0.03, "max_prob_err": 0.03},
        "target_povm": {"max_prob_err": 0.03, "completeness_residual": 0.02},
    }[design.family]
    # Transfer throughput is referenced to the Frobenius power on the maximally mixed input.
    power = np.linalg.norm(design.matrix.array()) ** 2 / 2 if design.matrix else 1.0
    task = TaskSpec(
        task_id="custom_" + design.family,
        tier=TaskTier.L5,
        title=design.family,
        title_en=design.family,
        description=prompt,
        goal_summary=prompt,
        category="程序化设计",
        difficulty=5,
        max_steps=80,
        max_total_components=64,
        max_photon_budget=2_000_000,
        max_integration_s=60,
        component_budget={t.value: (1 if t == ComponentType.PPKTP else 64) for t in ComponentType},
        blind_mode=True,
        target_metadata={
            "custom_spec": public,
            "thresholds": {**thresholds, "min_throughput": float(0.05 * power)},
        },
    )
    return CustomDesignTask(
        task, seed, BenchState(width=36, height=14), prompt, {"verifier_type": "custom"}
    )
