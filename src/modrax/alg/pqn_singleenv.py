"""Single-environment PQN variant where vectorization is done via jax.vmap instead of batched envs.

Each function here operates on a single environment (no B dimension). Use jax.vmap over these
functions to parallelize across num_envs, instead of relying on the vectorized Env wrappers.
"""

import dataclasses
from typing import Any, Callable

import einops
import jax
import jax.numpy as jnp
import optax
from flax import nnx, struct
from jaxtyping import Array, Float, Key, PyTree

from modrax.alg.base import Alg
from modrax.alg.pqn import PQNConfig, PQNNetwork, compute_total_updates, pqn_loss
from modrax.env.base import Env, EnvState, StateWithMetrics
from modrax.network.base import Network
from modrax.optimizer import Optimizer
from modrax.rollout.eval_rollout import eval_rollout
from modrax.rollout.trajectory_rollout import Trajectory
from modrax.utils import (
    compute_training_metrics,
    update_network_minibatches,
)

""" HELPERS """


def compute_targets_single(
    rewards: Float[Array, " T"],
    dones: Float[Array, " T"],
    q_targets: Float[Array, "T A"],
    config: PQNConfig,
) -> Float[Array, " T"]:
    """Compute lambda-return targets for a single environment (no B dimension).

    Equivalent to compute_targets from pqn.py, but operates on [T] arrays instead of [B, T].
    Use jax.vmap(compute_targets_single, in_axes=(0, 0, 0, None)) to recover the batched version.
    """

    def backwards_step(carry, step_data):
        reward, done, q_val = step_data
        lambda_returns, next_q = carry

        target_bootstrap = reward + config.gamma * (1 - done) * next_q
        delta = lambda_returns - next_q
        lambda_returns = target_bootstrap + config.gamma * config.lambd * delta
        lambda_returns = (1 - done) * lambda_returns + done * reward
        next_q = jnp.max(q_val, axis=-1)
        return (lambda_returns, next_q), lambda_returns

    last_q = jnp.max(q_targets[-1], axis=-1)
    lambda_return = rewards[-2] + config.gamma * (1 - dones[-2]) * last_q
    prev_q = jnp.max(q_targets[-2], axis=-1)

    _, targets = jax.lax.scan(
        backwards_step,
        (lambda_return, prev_q),
        (rewards[:-2], dones[:-2], q_targets[:-2]),
        reverse=True,
    )
    return jnp.concatenate([targets, lambda_return[None]], axis=0)


""" ROLLOUT """


def make_step_fn_single(env: Env) -> Callable:
    """Create a single-env step function with auto-reset from an env Env wrapper."""

    def step_fn(state: StateWithMetrics, action, key: Key[Array, ""]):
        reset_state = env.reset_single(key)
        return env.step_single(state, reset_state, action, key)

    return step_fn


def trajectory_rollout_single(
    network: Network,
    step_fn: Callable,
    env_state: StateWithMetrics,
    num_steps: int,
    key: Key[Array, ""],
) -> tuple[StateWithMetrics, Trajectory]:
    """Collect num_steps of experience from a single environment.

    Equivalent to trajectory_rollout from rollout/trajectory_rollout.py, but operates on a
    single environment (no B dimension). Use jax.vmap over (env_state, key) to parallelize
    across num_envs — network weights are shared via closure.

    Args:
        network: Policy network. Weights are shared across all vmap instances.
        step_fn: Single-env step function: (state, action, key) -> (StepOutput, StateWithMetrics).
            Use make_step_fn_single(env) to construct this from an Env wrapper.
        env_state: Single environment state (no batch dimension).
        num_steps: Number of steps to collect.
        key: Single PRNG key.

    Returns:
        (final_env_state, trajectory) where trajectory has shape [T, ...].
    """
    graphdef, net_state = nnx.split(network)

    def step(env_state: EnvState, step_key: Key[Array, ""]):
        policy_key, env_key = jax.random.split(step_key)

        # Add dummy batch dim: network.policy expects [B, ...] input
        batched_state = jax.tree.map(lambda x: x[None], env_state)
        net = nnx.merge(graphdef, net_state)
        action, out = net.policy(batched_state, policy_key)
        action = action[0]
        out = jax.tree.map(lambda x: x[0], out)

        step_out, new_state = step_fn(env_state, action, env_key)

        traj = Trajectory(
            obs=env_state.obs,
            info=env_state.info,
            actions=action,
            rewards=step_out.reward,
            action_masks=env_state.action_mask,
            network_output=out,
            dones=step_out.done,
            episode_returns=env_state.episode_return + step_out.reward,
            episode_lengths=env_state.episode_length + 1,
        )
        return new_state, traj

    step_keys = jax.random.split(key, num_steps)
    final_state, trajectory = jax.lax.scan(step, env_state, step_keys)
    return final_state, trajectory


""" ALGORITHM """


@struct.dataclass
class PQNSingleEnvState:
    agent_state: Any
    env_states: StateWithMetrics  # [B, ...]
    step: int


class PQNSingleEnvAlg(Alg):
    """PQN variant where env parallelism is done via jax.vmap instead of vectorized env wrappers.

    The env is never batched — all rollout functions operate on a single environment.
    B parallel environments are run by vmapping trajectory_rollout_single over (env_states, keys).
    """

    def __init__(
        self,
        env: Env,
        network: Network,
        optimizer: Optimizer,
        cfg: PQNConfig,
        key: Key[Array, ""],  # Network RNG
        env_initial_state_keys: Key[Array, " B"],  # Env initial state RNGs.
    ):
        super().__init__(env, network, optimizer, cfg, key)
        num_envs = env_initial_state_keys.shape[0]
        self.cfg = dataclasses.replace(cfg, num_envs=num_envs)

        self.total_steps = cfg.total_steps
        self.env_steps_per_epoch = cfg.num_envs * cfg.num_timesteps
        self.num_epochs = self.total_steps // self.env_steps_per_epoch
        self.total_updates = compute_total_updates(cfg)

        self.eps_scheduler = optax.linear_schedule(
            cfg.start_eps, cfg.end_eps, int(cfg.eps_decay * self.num_epochs)
        )
        self.step_fn_single = make_step_fn_single(env)

        env_states = jax.vmap(env.reset_single)(env_initial_state_keys)
        self.state = PQNSingleEnvState(nnx.split((self.network, self.optimizer)), env_states, 0)
        self.loop = nnx.jit(self.loop)

    def loop(self, state: PQNSingleEnvState, key: Key[Array, ""]) -> tuple[PQNSingleEnvState, dict]:
        rollout_key, update_key = jax.random.split(key)
        network, optimizer = nnx.merge(*state.agent_state)
        assert isinstance(network, PQNNetwork)
        assert isinstance(optimizer, Optimizer)

        network.eps = self.eps_scheduler(state.step)

        # Split network for use inside vmap (weights shared across all env instances)
        graphdef, net_state = nnx.split(network)

        def rollout_fn(env_state: EnvState, key: Key[Array, ""]):
            net = nnx.merge(graphdef, net_state)
            return trajectory_rollout_single(net, self.step_fn_single, env_state, self.cfg.num_timesteps, key)

        rollout_keys = jax.random.split(rollout_key, self.cfg.num_envs)
        new_env_states, trajectories = jax.vmap(rollout_fn)(state.env_states, rollout_keys)
        # trajectories: [B, T, ...]

        q_targets = network.train_forward(einops.rearrange(trajectories.obs, "b t ... -> (b t) ..."))
        assert isinstance(q_targets, jax.Array)
        q_targets = q_targets.reshape(self.cfg.num_envs, self.cfg.num_timesteps, -1)

        targets = jax.vmap(compute_targets_single, in_axes=(0, 0, 0, None))(
            trajectories.rewards, trajectories.dones, q_targets, self.cfg
        )
        all_data = {
            "trajectory": jax.tree.map(lambda x: x[:, :-1], trajectories),
            "targets": targets,
        }
        minibatch_size = (self.cfg.num_envs * self.cfg.num_timesteps) // self.cfg.num_minibatches

        infos = None
        epoch_keys = jax.random.split(update_key, self.cfg.num_updates)
        for epoch_key in epoch_keys:
            minibatches = make_transition_minibatches_einops(all_data, epoch_key, minibatch_size)
            _loss, infos = update_network_minibatches(network, optimizer, minibatches, pqn_loss, self.cfg)  # type: ignore[arg-type]

        metrics = compute_training_metrics(trajectories)
        if infos is not None:
            metrics.update(jax.tree.map(lambda x: x.mean(), infos))

        return PQNSingleEnvState(nnx.split((network, optimizer)), new_env_states, state.step + 1), metrics

    def __call__(self, key):
        self.state, metrics = self.loop(self.state, key)
        return metrics

    def eval(self, key: Key[Array, ""]):
        network, _ = nnx.merge(*self.state.agent_state)
        assert isinstance(network, PQNNetwork)
        network = nnx.clone(network)
        network.eps = 0.0

        if network.is_recurrent:
            network.reset(jnp.ones(self.cfg.num_envs))
        # TODO: Would be nice to place the rng argument first.
        return eval_rollout(self.env, network, self.cfg.num_envs, key, max_steps=1000)


def make_transition_minibatches_einops(all_data: PyTree, key: Key[Array, ""], minibatch_size: int):
    """Create minibatches by flattening B x T, shuffling all transitions, then batching."""

    flat_data = jax.tree.map(lambda x: einops.rearrange(x, "b t ... -> (b t) ..."), all_data)
    #  x.reshape(-1, *x.shape[2:]), all_data)
    num_samples = jax.tree.leaves(flat_data)[0].shape[0]

    num_batches = num_samples // minibatch_size

    permutation = jax.random.permutation(key, num_samples)
    shuffled_data = jax.tree.map(lambda x: x[permutation][: num_batches * minibatch_size], flat_data)
    minibatches = jax.tree.map(
        # lambda x: x.reshape(num_batches, minibatch_size, *x.shape[1:]), shuffled_data
        lambda x: einops.rearrange(
            x,
            "(num_batches minibatch_size) ... -> num_batches minibatch_size ...",
            num_batches=num_batches,
            minibatch_size=minibatch_size,
        ),
        shuffled_data,
    )  # Extra dimension to match train_forward requirements
    return minibatches
