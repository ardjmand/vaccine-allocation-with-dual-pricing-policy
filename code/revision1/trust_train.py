"""
Trust-gated guidance (TGI) for train.py.

    python train.py <recipe P> --kl-regularization --guidance-loss cross_entropy \
        --kl-schedule constant --kl-coef 1 --kl-coef-end 1 --heuristic-horizon 10 \
        --trust-pool <RUNS_ROOT>/trust/pool/pool.csv --trust-label H10 \
        [--trust-mode teacher|prior|random] [--trust-omega 0.3]

Each training episode draws its instance seed from the label pool, with replacement.
Env i draws with np.random.default_rng([env_seed, i, 20261209]); train.py's env_seed
depends on the run seed and the start step, so a resumed run draws the same sequence
every time. The episode is trusted if its pool label is 1 (column w_<label>, or w_RG
in random mode). The guidance term, with the constant weight 1, is

    L = mean over trusted transitions of mean_k BCE(p_k, h_k)
        + omega * mean over untrusted transitions of mean_k BCE(p_k, 1),

where p_k is the policy's probability that group k is free (action 1 = free) and an
empty part contributes 0. On trusted transitions h is the teacher's designation at the
visited state (teacher and random modes; the network heuristic is called only there)
or the constant q = q_H10 of the pool (prior mode; no teacher call).

The settings are recorded in trust_config.json next to the checkpoints. A resume or rerun
is refused if pool_sha256, label, mode, omega or q differ; the pool path is kept there for
information only. Every PPO update adds one row to trust_log.csv there (rewritten atomically).

Implementation choices that Section 11 does not fix:
- each part of L is normalised per minibatch: the mean over the trusted (or untrusted)
  transitions of the minibatch; a part with no transition in the minibatch gives 0;
- the pool draws are with replacement, with a per-env RNG keyed by (env_seed, env index);
- the greedy statistics of trust_log.csv (agreement with the teacher on trusted transitions, free share on
  untrusted ones) come from one no-grad pass
  of the eval-mode network over the whole rollout before each update: the policy that
  collected the rollout, in its deployed greedy form (free if p > 0.5);
- the trainer's TensorBoard histogram 'distributions/heuristic_targets' now holds the
  target, weight and flag entries of the coded vectors.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from revision1.settings import atomic_write_text

HORIZON = {"H10": 10, "H30": 30}
CHECKED = ("pool_sha256", "label", "mode", "omega", "q")  # trust_config keys a resume must match
LOG_COLUMNS = ["step", "episodes_started", "trusted_started", "trusted_transitions", "trusted_groups",
               "trusted_agree", "untrusted_transitions", "untrusted_groups", "untrusted_free"]


class GatedTeacher:
    """Replaces the trainer's heuristic_policy. get_action returns one float32 vector
    [target_1, ..., target_K, weight, trusted] per transition; gated_loss decodes it."""

    def __init__(self, teacher, mode, omega, q=None):
        self.teacher, self.mode, self.omega, self.q = teacher, mode, omega, q

    def get_action(self, obs, env):
        K = env.sim_env.K
        if not env._trust:
            return np.concatenate([np.ones(K, dtype=np.float32), np.float32([self.omega, 0.0])])
        if self.mode == "prior":
            target = np.full(K, self.q, dtype=np.float32)
        else:
            # The heuristic caches the mixing matrix under id(sim_env); untrusted episodes are
            # skipped, so a new env could reuse the id of a freed one: recompute it every call
            self.teacher.reset()
            target = self.teacher.get_action(obs, env).astype(np.float32)
        return np.concatenate([target, np.float32([1.0, 1.0])])


def gated_loss(probs, coded):
    """Guidance loss of one minibatch.

    probs: list of [K] P(free) tensors; coded: list of [K + 2] GatedTeacher vectors."""
    p = torch.stack(probs)
    c = torch.stack(coded).to(p.dtype)
    K = p.shape[1]
    target, weight, trusted = c[:, :K], c[:, K], c[:, K + 1] > 0.5
    ce = F.binary_cross_entropy(p, target, reduction="none").mean(dim=1)  # mean over groups
    t, u = trusted.to(p.dtype), (~trusted).to(p.dtype)
    return (ce * t).sum() / t.sum().clamp(min=1) + (ce * weight * u).sum() / u.sum().clamp(min=1)


def greedy_counts(probs, coded):
    """int64 tensor [trusted transitions, trusted groups, trusted agree, untrusted transitions,
    untrusted groups, untrusted free] of the greedy designations p > 0.5; a trusted designation
    agrees if it equals target > 0.5. probs and coded as in gated_loss."""
    p = torch.stack(probs)
    c = torch.stack(coded).to(p.dtype)
    K = p.shape[1]
    greedy, target, trusted = p > 0.5, c[:, :K] > 0.5, c[:, K + 1] > 0.5
    agree = (greedy == target).sum(dim=1)
    n_t, n_u = trusted.sum(), (~trusted).sum()
    return torch.stack([n_t, n_t * K, (agree * trusted).sum(), n_u, n_u * K, (greedy.sum(dim=1) * ~trusted).sum()])


class TrustGate:
    """Trust-gated guidance for one train.py run: TrustGate(args) checks the flags and loads
    the pool, wrap_envs() installs the pool seeder, attach() gates the trainer's teacher and loss."""

    def __init__(self, args):
        # Sequential: VecEnv worker threads would race the episode counters of pool_reset
        if (args.algorithm != "ppo" or args.num_envs < 2 or not args.sequential or args.batched_gpu
                or args.nimf_training):
            raise ValueError("--trust-pool needs PPO on the sequential VecEnv path "
                             "(--num-envs > 1, --sequential, no --batched-gpu, no --nimf-training)")
        if args.reward_view != "net":
            raise ValueError("--trust-pool needs --reward-view net")
        if args.trust_label is None:
            raise ValueError("--trust-pool needs --trust-label")
        if args.trust_mode != "teacher" and args.trust_label != "H10":
            raise ValueError(f"--trust-mode {args.trust_mode} needs --trust-label H10")
        if args.trust_omega < 0:
            raise ValueError("--trust-omega must be >= 0")
        pool = Path(args.trust_pool).resolve()
        meta = json.loads((pool.parent / "pool_meta.json").read_text(encoding="utf-8"))
        if hashlib.sha256(pool.read_bytes()).hexdigest() != meta["pool_sha256"]:
            raise ValueError(f"{pool} does not match pool_sha256 in pool_meta.json")
        col = "w_RG" if args.trust_mode == "random" else f"w_{args.trust_label}"
        df = pd.read_csv(pool, usecols=["seed", col])
        self.seeds = df["seed"].to_numpy(np.int64)
        self.flags = df[col].to_numpy() == 1
        self.mode, self.label, self.omega = args.trust_mode, args.trust_label, float(args.trust_omega)
        self.config = dict(pool=str(pool), pool_sha256=meta["pool_sha256"], label=self.label,
                           mode=self.mode, omega=self.omega)
        if self.mode == "prior":
            self.config["q"] = float(meta["q_H10"])
        self.started = self.trusted_started = 0  # episode resets since the last trust_log row

    def wrap_envs(self, env, env_seed):
        """A reset of env i without a seed draws the instance seed from the pool."""
        for i, gym_env in enumerate(env.envs):
            self._wrap(gym_env, np.random.default_rng([env_seed, i, 20261209]))

    def _wrap(self, gym_env, rng):
        reset = gym_env.reset

        def pool_reset(seed=None, options=None):
            assert seed is None, "training episodes draw their instance seed from the pool"
            j = int(rng.integers(len(self.seeds)))
            gym_env._trust = bool(self.flags[j])
            self.started += 1
            self.trusted_started += gym_env._trust
            return reset(seed=int(self.seeds[j]), options=options)

        gym_env.reset = pool_reset

    def attach(self, trainer, checkpoint_dir, start_step):
        """Check the trainer's settings, record or check trust_config.json, then gate the
        teacher and the guidance loss and start the trust log (rows after start_step dropped)."""
        cfg = trainer.config
        if not (cfg.use_kl_regularization and cfg.guidance_loss == "cross_entropy"
                and cfg.kl_schedule == "constant" and cfg.kl_coef == 1.0 and cfg.kl_coef_end == 1.0):
            raise ValueError("--trust-pool needs --kl-regularization --guidance-loss cross_entropy "
                             "--kl-schedule constant --kl-coef 1 --kl-coef-end 1")
        if (cfg.shaping or cfg.imitation_until > 0 or cfg.imitation_teacher_acts or cfg.teacher_flip_prob > 0
                or cfg.teacher_prior_prob is not None):
            raise ValueError("--trust-pool excludes --shaping, --imitation-until, --imitation-teacher-acts, "
                             "--teacher-flip-prob and --teacher-prior-prob")
        if self.mode != "prior" and cfg.heuristic_horizon != HORIZON[self.label]:
            raise ValueError(f"--trust-mode {self.mode} --trust-label {self.label} needs "
                             f"--heuristic-horizon {HORIZON[self.label]}")
        ck_dir = Path(checkpoint_dir)
        cfg_file = ck_dir / "trust_config.json"
        if start_step > 0 or cfg_file.exists():
            recorded = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
            if any(recorded.get(k) != self.config.get(k) for k in CHECKED):
                raise ValueError(f"Run {ck_dir.name} was trained with trust settings {recorded or None}, "
                                 f"not {self.config}")
        elif not atomic_write_text(cfg_file, json.dumps(self.config, indent=2)):
            raise SystemExit(f"could not write {cfg_file}")

        trainer.heuristic_policy = GatedTeacher(trainer.heuristic_policy, self.mode, self.omega,
                                                self.config.get("q"))
        self.trainer, self._ppo_update = trainer, trainer._ppo_update
        trainer._ppo_update = self._update
        trainer._compute_guidance_loss = gated_loss

        self.log_file = ck_dir / "trust_log.csv"
        self.rows = []
        if self.log_file.exists():
            with open(self.log_file, newline="") as f:
                self.rows = [[int(v) for v in r] for r in list(csv.reader(f))[1:] if int(r[0]) <= start_step]
            self._write_log()
        print(f"Trust-gated guidance: {self.config}")

    def _update(self):
        counts = self._greedy_counts()
        metrics = self._ppo_update()
        self.rows.append([self.trainer.timesteps_collected, self.started, self.trusted_started] + counts.tolist())
        self.started = self.trusted_started = 0
        self._write_log()
        return metrics

    def _greedy_counts(self):
        """greedy_counts of the policy that collected the rollout, in its deployed form: one no-grad pass
        of the eval-mode network over the whole rollout buffer, in chunks of graph_batch_size as in the
        update. The network has dropout but no batch normalization, so in eval mode the pass draws no
        random numbers and changes no state: training is unchanged."""
        trainer = self.trainer
        policy, buf, n = trainer.policy, trainer.rollout_buffer, trainer.config.graph_batch_size
        probs = []
        policy.eval()
        with torch.no_grad():
            for i in range(0, len(buf.observations), n):
                probs += policy.evaluate_actions_batched(buf.observations[i:i + n], buf.actions[i:i + n],
                                                          return_probs=True)[3]
        policy.train()
        return greedy_counts(probs, [torch.as_tensor(h, device=trainer.device) for h in buf.heuristic_actions])

    def _write_log(self):
        text = "\n".join(",".join(map(str, r)) for r in [LOG_COLUMNS] + self.rows) + "\n"
        if not atomic_write_text(self.log_file, text):
            raise SystemExit(f"could not write {self.log_file}")
