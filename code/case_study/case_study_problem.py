"""
CaseStudyProblem and CaseStudyGymEnv: lightweight subclasses that wire a
Calibration object into the standard Evaluator pipeline without touching any
existing files.

  CaseStudyProblem  - subclass of Problem; carries the Calibration in its
                      metadata and overrides create_env() to instantiate
                      CaseStudyGymEnv.
  CaseStudyGymEnv   - subclass of VaccineAllocationGymEnv; overrides
                      _create_env() to instantiate CaseStudyEnvironment.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import numpy as np
import torch

from rl.evaluation import Problem
from rl.gym_env import VaccineAllocationGymEnv
from case_study.case_study_env import CaseStudyEnvironment
from case_study.calibration import Calibration


class CaseStudyGymEnv(VaccineAllocationGymEnv):
    """Gym wrapper that instantiates CaseStudyEnvironment (or the subclass given as
    sim_env_cls, e.g. the revision-1 event recorder) instead of the default."""

    def _create_env(self, seed: Optional[int] = None) -> None:
        self.sim_env = (self.sim_env_cls or CaseStudyEnvironment)(
            randomize=self.randomize,
            env_params=self.env_params,
            env_params_range=self.env_params_range,
            seed=seed,
        )


@dataclass
class CaseStudyProblem(Problem):
    """
    Problem subclass that injects a Calibration into env_params and creates
    a CaseStudyGymEnv on demand.

    The base Problem fields (beta_mean, delta_mean, etc.) are still populated
    with the calibrated population means so that summary_dict and theorem
    analysis behave correctly.
    """

    # Calibrated arrays are stored as serializable lists in metadata via build_from
    # (see classmethod below); no extra dataclass fields are introduced.

    def to_env_params(self) -> Dict[str, Any]:
        params = super().to_env_params()
        # Attach the calibration dict the case-study env expects.
        cs = self.metadata.get("case_study")
        if cs is None:
            raise ValueError(
                "CaseStudyProblem.metadata['case_study'] missing; build via "
                "CaseStudyProblem.from_calibration."
            )
        params["case_study"] = cs
        # network_type is irrelevant for CaseStudyEnvironment but the parent
        # to_env_params expects a value; keep whatever was set on self.
        return params

    def create_env(self, device: Optional[torch.device] = None):
        from params import device as default_device
        if device is None:
            device = default_device

        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        env = CaseStudyGymEnv(
            env_params=self.to_env_params(),
            randomize=False,
            max_episode_steps=self.max_steps,
            decision_interval=self.decision_interval,
            device=device,
        )
        return env

    @classmethod
    def from_calibration(
        cls,
        calibration: Calibration,
        problem_id: str,
        seed: int = 42,
        max_steps: int = 50,
        decision_interval: int = 100,
        dt: float = 0.01,
    ) -> "CaseStudyProblem":
        """
        Build a CaseStudyProblem from a Calibration object.

        The Calibration is stored under metadata["case_study"] as a dict of
        Python lists (rather than numpy arrays) so the Problem can be pickled
        and round-tripped through the standard evaluation pipeline.
        """
        N = int(calibration.group_sizes.sum())
        K = len(calibration.group_sizes)
        size_weights = calibration.group_sizes / calibration.group_sizes.sum()

        case_study_dict = {
            "group_sizes": calibration.group_sizes.tolist(),
            "beta": calibration.beta.tolist(),
            "delta": calibration.delta.tolist(),
            "gamma": calibration.gamma.tolist(),
            "d": calibration.d.tolist(),
            "contact_matrix": calibration.contact_matrix.tolist(),
            "label": calibration.label,
            "eta_mode": calibration.eta_mode,
            "notes": calibration.notes,
        }
        # Revision-1 keys, only when set (old instances keep their behavior)
        if calibration.graph_seed is not None:
            case_study_dict["graph_seed"] = int(calibration.graph_seed)
        if calibration.init_counts_by_group is not None:
            case_study_dict["init_counts_by_group"] = calibration.init_counts_by_group

        metadata = {
            "case_study": case_study_dict,
            "label": calibration.label,
            "eta_mode": calibration.eta_mode,
        }

        return cls(
            problem_id=problem_id,
            seed=seed,
            N=N,
            K=K,
            avg_deg=float(calibration.avg_deg),
            network_type="sbm_case_study",
            beta_mean=float((calibration.beta * size_weights).sum()),
            beta_std=float(calibration.beta.std()),
            delta_mean=float((calibration.delta * size_weights).sum()),
            delta_std=float(calibration.delta.std()),
            gamma_beta_ratio=float(
                ((calibration.gamma / np.where(calibration.beta > 0,
                                               calibration.beta, 1.0))
                 * size_weights).sum()
            ),
            d_mean=float((calibration.d * size_weights).sum()),
            d_std=float(calibration.d.std()),
            e=calibration.eta,
            p_paid=calibration.p_paid,
            C_illness=calibration.C_illness,
            C_free_vax=calibration.C_free_vax,
            dt=dt,
            decision_interval=decision_interval,
            max_steps=max_steps,
            init_S=calibration.init_compartments["S"],
            init_I=calibration.init_compartments["I"],
            init_V=calibration.init_compartments["V"],
            metadata=metadata,
        )
