"""Tests for pqn_singleenv.py.

For each function with a B (num_envs) batch dimension, verifies that
jax.vmap(single_env_fn)(batched_input) matches the original batched function exactly.
"""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from modrax.alg.pqn import PQNConfig, PQNNetwork, PQNNetworkOutput, compute_targets
from modrax.alg.pqn_singleenv import (
    PQNSingleEnvAlg,
    compute_targets_single,
    make_step_fn_single,
    trajectory_rollout_single,
)
from modrax.env.base import Env, StateWithMetrics
from modrax.env.gymnax import GymnaxConfig, GymnaxEnv
from modrax.optimizer import Optimizer, OptimizerConfig
from modrax.policy import epsilon_greedy_policy
from modrax.rollout.trajectory_rollout import trajectory_rollout

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class CartPoleNetwork(PQNNetwork):
    """Minimal feedforward network for CartPole-v1 (obs_shape=(4,), action_size=2)."""

    def __init__(self, rngs: nnx.Rngs):
        self.is_recurrent = False
        self.eps = nnx.data(0.0)
        self.linear1 = nnx.Linear(4, 32, rngs=rngs)
        self.linear2 = nnx.Linear(32, 2, rngs=rngs)

    def __call__(self, obs):
        x = jax.nn.relu(self.linear1(obs))
        return self.linear2(x)

    def train_forward(self, obs):
        return self.__call__(obs)

    def policy(self, env_state: StateWithMetrics, key):
        q_values = self.__call__(env_state.obs)
        action = epsilon_greedy_policy(q_values, env_state.action_mask, key, self.eps)
        return action, PQNNetworkOutput(q_values, None)


@pytest.fixture
def env():
    return GymnaxEnv(GymnaxConfig(env_name="CartPole-v1"))


@pytest.fixture
def network():
    return CartPoleNetwork(rngs=nnx.Rngs(0))


@pytest.fixture
def cfg():
    return PQNConfig(
        num_envs=4,
        num_timesteps=16,
        num_minibatches=4,
        num_updates=2,
        total_steps=4 * 16 * 10,
    )


# ---------------------------------------------------------------------------
# Test 1: compute_targets_single matches compute_targets
# ---------------------------------------------------------------------------


def test_compute_targets_single_matches_batched():
    """vmap(compute_targets_single) must exactly reproduce compute_targets output."""
    B, T, A = 4, 16, 3
    key = jax.random.key(42)
    k1, k2, k3 = jax.random.split(key, 3)

    rewards = jax.random.normal(k1, (B, T))
    # Mix of zeros and ones to exercise the done-reset logic
    dones = jax.random.bernoulli(k2, 0.15, (B, T)).astype(jnp.float32)
    q_targets = jax.random.normal(k3, (B, T, A))

    cfg = PQNConfig()

    expected = compute_targets(rewards, dones, q_targets, cfg)
    actual = jax.vmap(compute_targets_single, in_axes=(0, 0, 0, None))(rewards, dones, q_targets, cfg)

    assert expected.shape == actual.shape
    assert jnp.allclose(expected, actual, atol=1e-5), f"max diff: {jnp.max(jnp.abs(expected - actual))}"


def test_compute_targets_single_no_dones():
    """Edge case: no episode endings — pure lambda-return bootstrap."""
    B, T, A = 2, 8, 4
    key = jax.random.key(0)
    rewards = jax.random.normal(key, (B, T))
    dones = jnp.zeros((B, T))
    q_targets = jax.random.normal(key, (B, T, A))

    cfg = PQNConfig()

    expected = compute_targets(rewards, dones, q_targets, cfg)
    actual = jax.vmap(compute_targets_single, in_axes=(0, 0, 0, None))(rewards, dones, q_targets, cfg)

    assert jnp.allclose(expected, actual, atol=1e-5)


# ---------------------------------------------------------------------------
# Test 2: trajectory_rollout_single vmapped matches trajectory_rollout
# ---------------------------------------------------------------------------


def test_trajectory_rollout_single_matches_batched(env: Env, network):
    """vmap(trajectory_rollout_single) must match trajectory_rollout for CartPole.

    CartPole transitions are deterministic (the env ignores its step key), and with eps=0
    the policy is deterministic (argmax). So both rollouts produce identical trajectories
    regardless of which random keys are used — enabling exact equality checks.
    T=8 is short enough to guarantee no episode resets from any typical starting state.
    """
    B, T = 4, 8
    init_keys = jax.random.split(jax.random.key(0), B)
    env_states = jax.vmap(env.reset_single)(init_keys)

    # Batched rollout
    _, traj_batched = trajectory_rollout(network, env.step, env_states, T, jax.random.key(1))

    # Vmapped single-env rollout (different keys — doesn't matter for deterministic CartPole)
    step_fn = make_step_fn_single(env)
    rollout_keys = jax.random.split(jax.random.key(2), B)

    def rollout_fn(env_state, key):
        return trajectory_rollout_single(network, step_fn, env_state, T, key)

    _, traj_single = jax.vmap(rollout_fn)(env_states, rollout_keys)

    # Shapes must match
    assert traj_batched.obs.shape == traj_single.obs.shape, (
        f"obs shape mismatch: {traj_batched.obs.shape} vs {traj_single.obs.shape}"
    )
    assert traj_batched.rewards.shape == traj_single.rewards.shape
    assert traj_batched.dones.shape == traj_single.dones.shape
    assert traj_batched.actions.shape == traj_single.actions.shape

    # Values must be identical (CartPole is deterministic, eps=0 policy is deterministic)
    assert jnp.allclose(
        traj_batched.obs.astype(jnp.float32), traj_single.obs.astype(jnp.float32), atol=1e-5
    ), (
        f"obs max diff: {jnp.max(jnp.abs(traj_batched.obs.astype(jnp.float32) - traj_single.obs.astype(jnp.float32)))}"
    )
    assert jnp.array_equal(traj_batched.actions, traj_single.actions), "actions differ"
    assert jnp.allclose(traj_batched.rewards, traj_single.rewards, atol=1e-5)
    assert jnp.array_equal(traj_batched.dones, traj_single.dones)


# ---------------------------------------------------------------------------
# Test 3: PQNSingleEnvAlg smoke test
# ---------------------------------------------------------------------------


def test_pqn_single_env_alg_runs(env, network, cfg):
    """PQNSingleEnvAlg should run a few training steps and return metric dicts."""
    optimizer = Optimizer(OptimizerConfig(learning_rate=1e-3), network, cfg.total_steps)
    alg = PQNSingleEnvAlg(env, network, optimizer, cfg, key=jax.random.key(0))

    for i in range(2):
        metrics = alg(jax.random.key(i))
        assert isinstance(metrics, dict)
        assert "Rew." in metrics
        assert "loss" in metrics
