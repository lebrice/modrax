"""Train PPO with GTrXL on Craftax."""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import os
import time
import typing
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, NamedTuple, TypeAlias

import imageio.v3 as iio
import jax
import jax.numpy as jnp
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import optax
import orbax.checkpoint as ocp
import wandb
from craftax.craftax.envs.craftax_symbolic_env import EnvState
from craftax.craftax_env import make_craftax_env_from_name
from flax import nnx, struct
from jaxtyping import Array, Bool, Float, Int, Key, PyTree
from rich import print
from tqdm import tqdm

Shape: TypeAlias = Sequence[int]


@dataclass(frozen=True)
class Config:
    pass


# """Training utilities for RL algorithms."""

# os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


@dataclass(frozen=True)
class WandbConfig:
    enabled: bool = False
    project: str = ""
    entity: str | None = None
    run_name: str | None = None
    tags: tuple[str] | None = None


@dataclass(frozen=True)
class TrainConfig(Config):
    env_cfg: EnvConfig
    network_cfg: Config
    optimizer_cfg: OptimizerConfig
    alg_cfg: Config

    seed: int

    eval_interval: int = 0

    wandb: WandbConfig = field(default_factory=WandbConfig)
    display_network: bool = False
    save_path: str | None = None
    save_gif_wandb: bool = False
    save_gif_local: bool = False
    num_gif_trajectories: int = 5


def log_metrics(metrics: dict, config: TrainConfig, filename: str):
    """Log metrics to wandb and/or save to JSONL."""
    if config.wandb.enabled:
        wandb.log(metrics)
    if config.save_path is not None:
        save_metrics_jsonl(metrics, os.path.join(config.save_path, filename))


def log_trajectories(
    env: Env,
    trajectories: StateWithMetrics,
    config: TrainConfig,
    epoch: int,
    n_trajectories: int = 2,
    fps: int = 10,
):
    """Render trajectories and log as GIFs to wandb and/or save to disk."""
    if not (config.save_gif_local or config.save_gif_wandb):
        return

    rendered = render_trajectories(env, jax.tree.map(lambda x: x[:, :n_trajectories], trajectories))

    for i, frames in enumerate(rendered):
        if config.save_gif_local and config.save_path is not None:
            path = os.path.join(config.save_path, f"trajectory_{epoch}_{i}.gif")
            iio.imwrite(path, frames, extension=".gif", plugin="pillow", loop=0, fps=fps)
        if config.save_gif_wandb and config.wandb.enabled:
            video = wandb.Video(frames.transpose(0, 3, 1, 2), fps=fps, format="mp4")
            wandb.log({f"eval_trajectories/traj_{i}": video})


def flatten_cfg(config: TrainConfig) -> dict:
    """Flatten TrainConfig into a flat dict with prefixed keys for wandb."""
    flat = {}
    for f in dataclasses.fields(config):
        value = getattr(config, f.name)
        if dataclasses.is_dataclass(value):
            for inner_f in dataclasses.fields(value):
                flat[f"{f.name}.{inner_f.name}"] = getattr(value, inner_f.name)
        else:
            flat[f.name] = value
    return flat


def train(env: Env, network: Network, optimizer: Optimizer, alg: Alg, cfg: TrainConfig) -> Network:
    """Run training loop. Supports both standard and recurrent networks."""
    key = jax.random.key(cfg.seed)

    num_params = sum(p.size for p in jax.tree.leaves(nnx.state(network, nnx.Param)))
    print(f"Training a network with {num_params:} parameters...")

    if cfg.display_network:
        nnx.display(network)

    # Wandb
    if cfg.wandb.enabled:
        wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            name=cfg.wandb.run_name,
            tags=cfg.wandb.tags,
            config=flatten_cfg(cfg),
        )

    # Training loop
    num_epochs = alg.total_steps // (alg.env_steps_per_epoch)
    pbar = tqdm(range(num_epochs), desc="Training")
    start = time.time()

    for epoch in pbar:
        key, epoch_key = jax.random.split(key)

        # Alg epoch
        metrics = alg(epoch_key)

        # Metrics
        total_steps = epoch * alg.env_steps_per_epoch
        metrics["epoch"] = epoch
        metrics["steps_M"] = total_steps / 1e6
        metrics["steps/s"] = total_steps / (time.time() - start)

        formatted_metrics = format_metrics(metrics)
        pbar.set_postfix({k: v for k, v in formatted_metrics.items() if not k.startswith("info/")})

        log_metrics(formatted_metrics, cfg, "metrics.jsonl")

        # Evaluation
        if cfg.eval_interval and (epoch % cfg.eval_interval == 0 or epoch == num_epochs - 1):
            eval_key, key = jax.random.split(key)
            eval_metrics, trajectories = alg.eval(eval_key)
            eval_metrics["epoch"] = epoch
            eval_metrics["steps_M"] = total_steps / 1e6
            eval_metrics = {f"eval/{k}": v for k, v in format_metrics(eval_metrics).items()}

            pprint(eval_metrics)
            log_metrics(eval_metrics, cfg, "eval.jsonl")
            log_trajectories(env, trajectories, cfg, epoch, n_trajectories=cfg.num_gif_trajectories)

    # Save checkpoint
    if cfg.save_path is not None:
        checkpoint_path = os.path.join(cfg.save_path, "checkpoint")
        network.save(checkpoint_path)
        print(f"Checkpoint saved to {checkpoint_path}")

    if cfg.wandb.enabled:
        wandb.finish()

    print("\nTraining completed!")
    return network


@struct.dataclass
class Trajectory:
    """A sequence of experience collected over T steps from B parallel envs. Returned in (B, T, ...) order."""

    obs: Float[Array, "T B ..."]
    info: Any
    actions: Float[Array, "T B ..."]
    rewards: Float[Array, "T B"]
    action_masks: Float[Array, "T B A"]
    network_output: Any
    dones: Float[Array, "T B"]
    episode_returns: Float[Array, "T B"]
    episode_lengths: Float[Array, "T B"]


def trajectory_rollout(
    network: Network,
    step_fn: Callable,
    env_state: StateWithMetrics,
    num_steps: int,
    key: Key[Array, ""],
    random_action=False,
) -> tuple[StateWithMetrics, Trajectory]:
    """Collect num_steps of experience from B parallel envs for on-policy training.

    Resets network hidden state on episode boundaries. Output arrays are transposed
    to (B, T, ...) order for convenient per-env processing.

    Args:
        network: Policy network (state is reset when an env terminates).
        step_fn: env.step — called as step_fn(state, action, keys).
        env_state: Initial batched env state with shape B.
        num_steps: Number of environment steps to collect.
        key: Single PRNG key.
        random_action: If True, sample uniformly from valid actions (ignoring the network policy).

    Returns:
        final_env_state: Env state after the last step.
        trajectory: Trajectory with arrays in (B, T, ...) order.
    """

    def step(carry, step_key):
        network, env_state = carry
        obs = env_state.obs
        action_mask = env_state.action_mask

        policy_key, env_key = jax.random.split(step_key)

        # Run network
        action, out = network.policy(env_state, policy_key)
        if random_action:
            uniform_logits = jnp.where(action_mask, 0.0, -jnp.inf)
            action = jax.random.categorical(key, uniform_logits)

        # Step environment
        env_keys = jax.random.split(env_key, obs.shape[0])
        step_output, new_env_state = step_fn(env_state, action, env_keys)
        network.reset(step_output.done)  # Reset network state based on environments that terminated

        trajectory = Trajectory(
            obs=obs,
            info=env_state.info,
            actions=action,
            rewards=step_output.reward,
            action_masks=action_mask,
            network_output=out,
            dones=step_output.done,
            episode_returns=env_state.episode_return + step_output.reward,
            episode_lengths=env_state.episode_length + 1,
        )

        return (network, new_env_state), trajectory

    step_keys = jax.random.split(key, num_steps)
    (_, final_env_state), trajectory = nnx.scan(step)((network, env_state), step_keys)

    trajectory = jax.tree_util.tree_map(
        lambda x: jnp.swapaxes(x, 0, 1), trajectory
    )  # Transpose to (B, T, ...)

    return final_env_state, trajectory


@dataclass(frozen=True)
class OptimizerConfig(Config):
    optimizer_type: Literal["adam", "radam", "sgd", "rmsprop", "muon"] = "adam"
    learning_rate: float = 3e-4
    lr_decay: bool = False
    gradient_clip: float | None = None


class Optimizer(nnx.Optimizer):
    """Optimizer with config-based initialization for consistent interface."""

    def __init__(
        self,
        config: OptimizerConfig,
        network: Network | nnx.Module,
        total_num_updates: int | None = None,
    ):
        # Learning rate (constant or linear decay)
        lr = config.learning_rate
        if config.lr_decay:
            assert total_num_updates is not None, "Need to pass `total_num_updates` to Optimizer"
            lr = optax.linear_schedule(config.learning_rate, 0.0, total_num_updates)

        # Create optax optimizer based on config
        if config.optimizer_type == "adam":
            optax_optimizer = optax.adam(lr)
        elif config.optimizer_type == "radam":
            optax_optimizer = optax.radam(lr)
        elif config.optimizer_type == "sgd":
            optax_optimizer = optax.sgd(lr)
        elif config.optimizer_type == "rmsprop":
            optax_optimizer = optax.rmsprop(lr)
        elif config.optimizer_type == "muon":
            optax_optimizer = optax.contrib.muon(lr)
        else:
            raise ValueError(f"Unknown optimizer type: {config.optimizer_type}")

        # Optionally chain with gradient clipping
        if config.gradient_clip is not None:
            optax_optimizer = optax.chain(
                optax.clip_by_global_norm(config.gradient_clip),
                optax_optimizer,
            )

        # Initialize parent nnx.Optimizer
        super().__init__(model=network, tx=optax_optimizer, wrt=nnx.Param)
        self.config = config

        # Warmup update to initialize the optimizer state and prevent recompilation.
        # Uses nnx.value_and_grad to match the real training code path.
        def _warmup(model):
            return jnp.array(0.0), {}

        _, grads = nnx.value_and_grad(_warmup, has_aux=True)(network)
        self.update(network, grads)


class MLP(nnx.Module):
    """Simple implementation of MLP for general use"""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        output_dim: int,
        activation_fn: Callable,
        rngs: nnx.Rngs,
        layer_norm: bool = False,
    ):
        self.activation_fn = activation_fn
        self.layer_norm = layer_norm

        # Build layers
        self.layers = nnx.List()
        self.layer_norms = nnx.List()
        layer_sizes = [input_dim] + list(hidden_dims)

        for i in range(len(layer_sizes) - 1):
            self.layers.append(nnx.Linear(layer_sizes[i], layer_sizes[i + 1], rngs=rngs))
            if layer_norm:
                self.layer_norms.append(
                    nnx.LayerNorm(layer_sizes[i + 1], use_scale=False, use_bias=False, rngs=rngs)
                )

        # Output layer
        self.output_layer = nnx.Linear(layer_sizes[-1], output_dim, rngs=rngs)

    def __call__(self, x: Float[Array, "... D"]) -> Float[Array, "... D"]:
        """Apply MLP to the last dimension, broadcasting over all leading dims."""
        x = x.astype(jnp.float32)

        for i, layer in enumerate(self.layers):
            x = layer(x)
            if self.layer_norm:
                x = self.layer_norms[i](x)
            x = self.activation_fn(x)

        return self.output_layer(x)


@dataclass(frozen=True)
class NetworkConfig(Config):
    pass


class Network(nnx.Module):
    """Base class for all network types. Enables loading/saving functionality"""

    def policy(self, env_state: StateWithMetrics, key: Key[Array, ""]) -> tuple[Int[Array, " B"], Any]:
        """Select actions given the current env state. Returns (actions, network_output)
        where network_output contains algorithm-specific data stored during rollout collection."""
        raise NotImplementedError

    def reset(self, done: Float[Array, " B"]):
        return

    def get_carry(self):
        return None

    def save(self, checkpoint_dir_path: str) -> None:
        """Save network to checkpoint directory.

        Args:
            checkpoint_dir_path: Path to directory where the checkpoint will be saved.
            Note that checkpoints are saved in directory (which contains all necessary files)
            instead of a single file (e.g. checkpoint.pkl)
        """
        # Orbax needs absolute path
        checkpoint_dir_path = os.path.abspath(checkpoint_dir_path)
        os.makedirs(checkpoint_dir_path, exist_ok=True)

        # Split the model into graph definition and state
        _, state = nnx.split(self)

        # Save the state (orbax compatible)
        checkpointer = ocp.StandardCheckpointer()
        params_path = os.path.join(checkpoint_dir_path, "params")
        checkpointer.save(params_path, state)
        checkpointer.wait_until_finished()

    def load_checkpoint(self, checkpoint_path: str) -> Network:
        """Load network from checkpoint directory."""
        # Orbax needs absolute path
        checkpoint_path = os.path.abspath(checkpoint_path)

        # TODO: potentially better to use abstract state here (see https://flax.readthedocs.io/en/latest/guides/checkpointing.html)
        graphdef, state = nnx.split(self)

        # Restore the actual state using orbax
        checkpointer = ocp.StandardCheckpointer()
        restored_state = checkpointer.restore(os.path.join(checkpoint_path, "params"), state)

        return nnx.merge(graphdef, restored_state)


class Alg(ABC):
    total_steps: int  # Subclasses must set in __init__
    env_steps_per_epoch: int

    def __init__(
        self,
        env: Env,
        network: Network,
        optimizer: Optimizer,
        cfg,
        key: Key[Array, ""],
    ):
        self.env = env
        self.network = network
        self.optimizer = optimizer
        self.cfg = cfg

    @abstractmethod
    def __call__(self, key: Key[Array, ""]) -> dict[str, float]:
        pass

    @abstractmethod
    def eval(self, key: Key[Array, ""]) -> tuple[dict[str, float], StateWithMetrics]:
        pass


@dataclass(frozen=True)
class EnvConfig(Config):
    env_name: str = ""
    auto_reset: bool = True
    optimistic_reset: bool = False
    num_reset_envs: int = 8  # number of resets to pre-compute per step


class Env:
    obs_shape: Shape
    action_size: int
    config: EnvConfig

    def __init__(self, config: EnvConfig):
        if config.optimistic_reset and not config.auto_reset:
            print("Optimistic resets require auto_reset=True. Proceeding with auto_resets")
            config = dataclasses.replace(config, auto_reset=True)

        self.config = config

    @nnx.jit(static_argnames=["self"])
    def reset(self, keys: Key[Array, " B"]) -> StateWithMetrics:
        """Reset B environments in parallel.

        Args:
            keys: B PRNG keys, one per environment.

        Returns:
            StateWithMetrics with episode_return and episode_length initialized to 0.
        """
        return jax.vmap(self.reset_single)(keys)

    @nnx.jit(static_argnames=["self"])
    def step(
        self,
        state: StateWithMetrics,
        action: Float[Array, "B ..."],
        keys: Key[Array, " B"],
    ) -> tuple[StepOutput, StateWithMetrics]:
        """Step B environments in parallel.

        Handles auto-reset and optimistic resets based on config.

        Args:
            state: Current batched environment state with metrics.
            action: Batched actions, one per environment.
            keys: B PRNG keys for stochastic transitions and resets.

        Returns:
            Tuple of (StepOutput, StateWithMetrics)
        """
        if self.config.optimistic_reset:
            num_resets = self.config.num_reset_envs
            reset_keys = jax.random.split(keys[0], num_resets)
            reset_state = jax.vmap(self.reset_single)(reset_keys)
            indices = jax.vmap(lambda k: jax.random.choice(k, jnp.arange(num_resets)))(keys)
            reset_state = jax.tree.map(lambda x: x[indices], reset_state)
        elif self.config.auto_reset:
            reset_state = jax.vmap(self.reset_single)(keys)
        else:
            reset_state = state

        return jax.vmap(self.step_single)(state, reset_state, action, keys)

    def render(self, state: State | StateWithMetrics) -> np.ndarray:
        """Render a single environment state to RGB image (H, W, 3) uint8."""
        raise NotImplementedError("Subclasses must implement render")

    def batch_render(self, states: StateWithMetrics) -> np.ndarray:
        """Render a batch of states [B ...], returning array of shape (B, H, W, 3) uint8."""
        frames = [self.render(jax.tree.map(lambda x: x[i], states)) for i in range(states.obs.shape[0])]
        return np.stack(frames)

    def sample_action(self, key: Key[Array, ""], num_envs: int) -> Int[Array, " B"]:
        """Sample random actions for num_envs environments."""
        return jax.random.randint(key, (num_envs,), 0, self.action_size)

    def reset_single(self, key: Key[Array, ""]) -> StateWithMetrics:
        """Reset a single environment and wrap with metrics."""
        state = self._inner_reset_fn(key)
        return StateWithMetrics(
            env_state=state.env_state,
            obs=state.obs,
            action_mask=state.action_mask,
            info=state.info,
            episode_return=jnp.zeros(()),
            episode_length=jnp.zeros((), dtype=jnp.int32),
        )

    def step_single(
        self,
        state: StateWithMetrics,
        reset_state: StateWithMetrics,
        action: Float[Array, ...],
        key: Key[Array, ""],
    ) -> tuple[StepOutput, StateWithMetrics]:
        """Step a single environment with auto-reset and metric tracking."""
        inner_state = State(
            env_state=state.env_state,
            obs=state.obs,
            action_mask=state.action_mask,
            info=state.info,
        )
        step_output, new_state = self._inner_step_fn(inner_state, action, key)

        if self.config.auto_reset:
            new_state = jax.lax.cond(
                step_output.done > 0,
                lambda: State(
                    env_state=reset_state.env_state,
                    obs=reset_state.obs,
                    action_mask=reset_state.action_mask,
                    info=reset_state.info,
                ),
                lambda: new_state,
            )
            episode_return = (state.episode_return + step_output.reward) * (1 - step_output.done)
            episode_length = jnp.int32((state.episode_length + 1) * (1 - step_output.done))
        else:
            episode_return = state.episode_return + step_output.reward
            episode_length = state.episode_length + 1

        return step_output, StateWithMetrics(
            env_state=new_state.env_state,
            obs=new_state.obs,
            action_mask=new_state.action_mask,
            info=new_state.info,
            episode_return=episode_return,
            episode_length=episode_length,
        )

    def _inner_reset_fn(self, key: Key[Array, ""]) -> State:
        """Reset a single environment. Subclasses must override this."""
        raise NotImplementedError("Subclasses must implement _inner_reset_fn")

    def _inner_step_fn(
        self, state: State, action: Float[Array, ...], key: Key[Array, ""]
    ) -> tuple[StepOutput, State]:
        """Step a single environment. Subclasses must override this."""
        raise NotImplementedError("Subclasses must implement _inner_step_fn")

    def __hash__(self) -> int:
        """Hash based on config."""
        return hash(str(dataclasses.asdict(self.config)))


class StepOutput(NamedTuple):
    reward: Float[Array, ""]
    done: Bool[Array, ""]
    truncation: Bool[Array, ""]
    info: Any


class State(NamedTuple):
    env_state: EnvState
    obs: Float[Array, ...]
    action_mask: Bool[Array, ...]
    info: Any = None


class StateWithMetrics(NamedTuple):
    """Add episode-level metrics (return and length)."""

    env_state: EnvState
    obs: Float[Array, ...]
    action_mask: Bool[Array, ...]
    info: Any
    episode_return: Float[Array, ""]
    episode_length: Int[Array, ""]


"""
Implementation of GTrXL as described in "Stabilizing Transformers for Reinforcement Learning"
Follows the notation and description in "Stabilizing Transformers for Reinforcement Learning"

Inspired by:
- https://github.com/Reytuag/transformerXL_PPO_JAX
- https://github.com/kimiyoung/transformer-xl
"""


@nnx.jit(static_argnames=["env", "num_envs", "max_steps", "num_trajectories"])
def eval_rollout(
    env: Env,
    network: Network,
    num_envs: int,
    key: Key[Array, ""],
    max_steps: int = 1000,
    num_trajectories: int = 10,
) -> tuple[dict[str, Float[Array, ""]], StateWithMetrics]:
    """Run evaluation episodes and return mean metrics + trajectories.

    Resets the env, runs up to max_steps, and tracks the first completed episode per env.
    If an env never finishes, its accumulated return/length at max_steps is used.
    """
    eval_env_state = env.reset(jax.random.split(key, num_envs))

    def step(carry, step_key):
        network, env_state, done_mask, ep_returns, ep_lengths = carry
        policy_key, env_key = jax.random.split(step_key)

        action, _ = network.policy(env_state, policy_key)
        env_keys = jax.random.split(env_key, num_envs)
        step_output, new_env_state = env.step(env_state, action, env_keys)
        network.reset(step_output.done)

        first_done = step_output.done & ~done_mask
        current_return = env_state.episode_return + step_output.reward
        current_length = env_state.episode_length + 1

        ep_returns = jnp.where(first_done, current_return, ep_returns)
        ep_lengths = jnp.where(first_done, current_length, ep_lengths)
        done_mask = done_mask | step_output.done

        return (network, new_env_state, done_mask, ep_returns, ep_lengths), jax.tree.map(
            lambda x: x[:num_trajectories], new_env_state
        )

    step_keys = jax.random.split(key, max_steps)
    (_, final_env_state, done_mask, episode_returns, episode_lengths), trajectories = nnx.scan(step)(
        (
            network,
            eval_env_state,
            jnp.zeros(num_envs, dtype=jnp.bool_),
            jnp.zeros(num_envs),
            jnp.zeros(num_envs, dtype=jnp.int32),
        ),
        step_keys,
    )

    # For envs that never finished, use their accumulated return/length
    episode_returns = jnp.where(done_mask, episode_returns, final_env_state.episode_return)
    episode_lengths = jnp.where(done_mask, episode_lengths, final_env_state.episode_length)

    metrics = {
        "eval_return": episode_returns.mean(),
        "eval_length": episode_lengths.mean(),
    }
    return metrics, trajectories


def softmax_policy(
    logits: Float[Array, "B A"],
    action_mask: Float[Array, "B A"],
    key: Key[Array, ""],
) -> Float[Array, " B"]:
    masked_logits = jnp.where(action_mask, logits, -jnp.inf)
    action = jax.random.categorical(key, masked_logits)

    return action


"""
Gating module for GTrXL

Inspired by:
- https://github.com/Reytuag/transformerXL_PPO_JAX
- https://github.com/kimiyoung/transformer-xl
"""

from functools import partial

from flax import nnx

from modrax.network.relative_attention import RelativeMultiHeadSelfAttention


class Gating(nnx.Module):
    def __init__(self, features: int, bias_init: float = 0.0, *, rngs: nnx.Rngs):
        linear = partial(
            nnx.Linear,
            in_features=features,
            out_features=features,
            use_bias=False,
        )

        self.dense_r_y = linear(rngs=rngs)
        self.dense_r_x = linear(rngs=rngs)
        self.dense_z_y = linear(rngs=rngs)
        self.dense_z_x = linear(rngs=rngs)
        self.dense_h_y = linear(rngs=rngs)
        self.dense_h_rx = linear(rngs=rngs)

        self.gating_bias = nnx.Param(jnp.full((features,), bias_init))

    def __call__(self, x: Float[Array, "B ... D"], y: Float[Array, "B ... D"]):
        r = jax.nn.sigmoid(self.dense_r_x(x) + self.dense_r_y(y))
        z = jax.nn.sigmoid(self.dense_z_x(x) + self.dense_z_y(y) - self.gating_bias)
        h = jnp.tanh(self.dense_h_rx(r * x) + self.dense_h_y(y))
        g = (1 - z) * x + (z * h)
        return g


class GatingTransformerLayer(nnx.Module):
    def __init__(
        self,
        num_heads: int,
        io_features: int,
        qkv_features: int,
        gating: bool = False,
        gating_bias: float = 0.0,
        *,
        rngs: nnx.Rngs,
    ):
        self.num_heads = num_heads
        self.io_features = io_features
        self.qkv_features = qkv_features
        self.gating = gating
        self.gating_bias = gating_bias

        self.attention = RelativeMultiHeadSelfAttention(
            num_heads=num_heads,
            in_features=io_features,
            qkv_features=qkv_features,
            out_features=io_features,
            rngs=rngs,
        )

        self.ln1 = nnx.LayerNorm(io_features, rngs=rngs)
        self.ln2 = nnx.LayerNorm(io_features, rngs=rngs)

        self.dense1 = nnx.Linear(io_features, io_features, rngs=rngs)
        self.dense2 = nnx.Linear(io_features, io_features, rngs=rngs)

        if gating:
            self.gate1 = Gating(io_features, gating_bias, rngs=rngs)
            self.gate2 = Gating(io_features, gating_bias, rngs=rngs)

    def __call__(
        self,
        M: Float[Array, "B M H D"],
        E: Float[Array, "B T H D"],
        mask: Float[Array, "... T M+T"] | None,
    ):
        E_tilde = jnp.concat([M, E], axis=1)  # [B, M+T, H, D]
        E_tilde = self.ln1(E_tilde)
        E = self.ln1(E)  # Not in paper but done by https://github.com/Reytuag/transformerXL_PPO_JAX

        Y_bar = self.attention(E, E_tilde, mask=mask)

        if self.gating:
            Y = self.gate1(E, jax.nn.relu(Y_bar))
        else:
            Y = E + Y_bar

        E_bar = self.dense1(self.ln2(Y))
        E_bar = self.dense2(jax.nn.gelu(E_bar))

        if self.gating:
            # https://github.com/Reytuag/transformerXL_PPO_JAX version
            # E = self.gate2(E_bar, jax.nn.relu(Y))

            E = self.gate2(Y, jax.nn.relu(E_bar))  # Paper version
        else:
            E = E_bar + Y

        return E  # [B, T, D]


@struct.dataclass
class GTrXLRecurrentState:
    memory: Float[Array, "B M L D"]
    mask: Bool[Array, "B 1 1 M+1"]


class GatedTransformerXL(nnx.Module):
    def __init__(
        self,
        input_dim: int,
        num_heads: int,
        num_layers: int,
        rollout_memory_len: int,
        segment_len: int,
        rngs: nnx.Rngs,
        gating: bool = False,
        gating_bias: float = 0.0,
        cached_train: bool = True,
    ):
        self.output_dim = input_dim
        self.qkv_features = input_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.gating = gating
        self.gating_bias = gating_bias
        self.segment_len = segment_len
        self.rollout_memory_len = rollout_memory_len
        self.cached_train = cached_train

        @nnx.split_rngs(splits=self.num_layers)
        @nnx.vmap
        def make_transformer_layer(rng):
            return GatingTransformerLayer(
                num_heads=self.num_heads,
                io_features=self.qkv_features,
                qkv_features=self.qkv_features,
                gating=self.gating,
                gating_bias=self.gating_bias,
                rngs=rng,
            )

        self.tf_layers = make_transformer_layer(rngs)

    def initialize_carry(self, batch_size: int):
        memory = jnp.zeros((batch_size, self.rollout_memory_len, self.num_layers, self.qkv_features))
        mask = jnp.zeros((batch_size, 1, 1, 1 + self.rollout_memory_len))

        self.carry = nnx.Variable(GTrXLRecurrentState(memory=memory, mask=mask))

    def reset(self, done: Float[Array, " B"]):
        done = done[:, None, None, None]  # Add dimensions for broadcasting

        # Reset memory/mask for states that are done
        memory = jnp.where(done, 0, self.carry.memory)
        mask = jnp.where(done, 0, self.carry.mask)

        self.carry.value = GTrXLRecurrentState(memory=memory, mask=mask)

    def _forward(
        self,
        x: Float[Array, "B T D"],
        memory: Float[Array, "B M L D"],
        mask: Bool[Array, "B 1 1 M+1"],
    ):
        @nnx.scan(in_axes=(0, 2, nnx.Carry), out_axes=(nnx.Carry, 0))
        def layer_forward(layer, memory, x):
            out = layer(memory, x, mask=mask)

            return out, x

        y, hidden = layer_forward(self.tf_layers, memory, x)

        # Hidden: [L, B, T, D] -> [B, T, L, D]
        hidden = jnp.transpose(hidden, (1, 2, 0, 3))

        return hidden, y

    def online_train_forward(
        self,
        x: Float[Array, "B T D"],
        init_carry: GTrXLRecurrentState,
        saved_states: GTrXLRecurrentState,
    ):
        init_memory = init_carry.memory
        mask = saved_states.mask

        # Split minibatch into segments (along time dimension)
        num_segments = x.shape[1] // self.segment_len
        segment_encoded_obs = jnp.reshape(
            x, (x.shape[0], num_segments, self.segment_len, *x.shape[2:])
        )  # [B, NumSeg, SegLen, D]

        # Add attention to current obs
        mask = mask.at[:, :, :, :, -1].set(1)

        mask = mask.swapaxes(1, 3)
        mask = mask.squeeze(1)
        mask = mask.reshape(mask.shape[0], num_segments, 1, self.segment_len, -1)
        mask = jnp.concat(
            [
                mask,
                jnp.zeros((mask.shape[0], num_segments, 1, self.segment_len, self.segment_len - 1)),
            ],
            axis=-1,
        )  # [B, NumSeg, 1, SegLen, M+SegLen]

        # Varying roll so that each segment element only attends to last M + itself
        mask = jax.vmap(lambda x, shift: jnp.roll(x, shift, -1), in_axes=(-2, 0), out_axes=-2)(
            mask, jnp.arange(self.segment_len)
        )

        def step_segment(carry, mask, obs):
            self, memory = carry
            hidden, out = self._forward(obs, memory, mask)
            new_memory = jnp.roll(memory, -hidden.shape[1], axis=1)
            new_memory = memory.at[:, -hidden.shape[1] :].set(hidden)

            new_memory = jax.lax.stop_gradient(new_memory)
            return (self, new_memory), out

        _, out = nnx.scan(step_segment, in_axes=(nnx.Carry, 1, 1), out_axes=(nnx.Carry, 1))(
            (self, init_memory), mask, segment_encoded_obs
        )
        return out.reshape(x.shape[0], x.shape[1], -1)

    def cached_train_forward(
        self,
        x: Float[Array, "B T D"],
        init_carry: GTrXLRecurrentState,
        saved_states: GTrXLRecurrentState,
    ):
        init_memory = init_carry.memory
        saved_memory = saved_states.memory
        mask = saved_states.mask

        # Split minibatch into segments (along time dimension)
        num_segments = x.shape[1] // self.segment_len
        segment_batch_size = x.shape[0] * num_segments
        segment_encoded_obs = jnp.reshape(
            x, (segment_batch_size, self.segment_len, *x.shape[2:])
        )  # [B * NumSeg, SegLen, D]

        """ MEMORY """
        memory = jnp.reshape(
            saved_memory,
            (saved_memory.shape[0], num_segments, self.segment_len, *saved_memory.shape[2:]),
        )  # [B, NumSeg, SegLen, L, D]

        def update_memory(prev_memory, curr_memory):
            new_memory = jnp.concat([prev_memory[:, self.segment_len :], curr_memory], axis=1)
            return new_memory, prev_memory

        # Scan over segments
        _, segment_memory = nnx.scan(
            update_memory,
            in_axes=(nnx.Carry, 1),
            out_axes=(nnx.Carry, 1),
        )(init_memory, memory)  # [B, NumSeg, M, L, D]

        memory = jnp.reshape(
            segment_memory, (segment_batch_size, init_memory.shape[1], *segment_memory.shape[3:])
        )  # [B * NumSeg, M, L, D]

        """ MASK """
        mask = mask.at[:, :, :, :, -1].set(1)  # Add attention to the current observation

        # Reshape per segment
        mask = jnp.reshape(
            mask, (segment_batch_size, 1, self.segment_len, mask.shape[-1])
        )  # [B * NumSeg, 1, SegLen, M+1]
        mask = jnp.concat(
            [mask, jnp.zeros((segment_batch_size, 1, self.segment_len, self.segment_len - 1))],
            axis=-1,
        )  # [B * NumSeg, 1, SegLen, M+SegLen]

        # Varying roll so that each segment element only attends to last M + itself
        mask = jax.vmap(lambda x, shift: jnp.roll(x, shift, -1), in_axes=(-2, 0), out_axes=-2)(
            mask, jnp.arange(self.segment_len)
        )

        _, out = self._forward(segment_encoded_obs, memory, mask)
        return out.reshape((x.shape[0], x.shape[1], -1))

    def train_forward(
        self,
        x: Float[Array, "B T D"],
        init_carry: GTrXLRecurrentState,
        saved_states: GTrXLRecurrentState,
    ):
        if self.cached_train:
            return self.cached_train_forward(x, init_carry, saved_states)
        else:
            return self.online_train_forward(x, init_carry, saved_states)

    def _eval_forward(self, x: Float[Array, "B D"]):
        # Reshape [B, D] -> [B, 1, D]
        x = x[:, None, :]
        memory, mask = self.carry.memory, self.carry.mask

        # Add attention to current observation
        mask = mask.at[:, :, :, -1].set(1)

        hidden, x = self._forward(x, memory, mask)

        # Memory is [B, M, L, D]. This adds the new memory to the end, like a queue
        # Roll memory and add new hidden state
        memory = jnp.roll(memory, -hidden.shape[1], axis=1)
        memory = memory.at[:, -hidden.shape[1] :].set(hidden)

        # Roll mask for next generation
        mask = jnp.roll(mask, -hidden.shape[1], axis=-1)
        new_carry = GTrXLRecurrentState(memory=memory, mask=mask)

        return new_carry, x

    def __call__(self, x: Float[Array, "B D"]):
        new_carry, x = self._eval_forward(x)

        # Create carry to store for trainining later
        store_carry = GTrXLRecurrentState(memory=new_carry.memory[:, -1], mask=self.carry.mask)

        self.carry.value = new_carry
        return store_carry, x[:, 0, :]


"""Utility functions."""

Out = typing.TypeVar("Out")
ConfigType = typing.TypeVar("ConfigType", bound=Config)


def add_cli(fn: Callable[[ConfigType], Out]):
    """Adds the simple command-line interface to run this function.

    The wrapped function should accept a dataclass as its first (and only) argument.
    When the wrapped function is called with no arguments, this dataclass is obtained
    from the command-line. When a value is passed, the function behaves as usual.
    """
    import rich_argparse
    import simple_parsing

    # Make the CLI nicer to look at.
    class _FormatterClass(rich_argparse.RichHelpFormatter, simple_parsing.SimpleHelpFormatter): ...  # type: ignore

    # @functools.wraps(fn)
    def wrapper(cfg: ConfigType | None = None) -> Out:
        # If a config is passed, use it. If not, get one from the command-line arguments.
        if not cfg:
            # Inspect the function to figure out the type of config that needs to be parsed.
            config_type = typing.get_type_hints(fn).popitem()[1]
            cfg = simple_parsing.parse(config_type, formatter_class=_FormatterClass, description=fn.__doc__)
            assert cfg
        return fn(cfg)

    return wrapper


def fig_to_rgb_array(fig: matplotlib.figure.Figure) -> np.ndarray:
    """Convert matplotlib figure to RGB array.

    Args:
        fig: Matplotlib figure

    Returns:
        RGB array of shape (H, W, 3) with dtype uint8
    """
    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()  # type: ignore
    width, height = fig.canvas.get_width_height()
    rgb_array = np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
    plt.close(fig)
    return rgb_array


def mean_episode_metric(values: Float[Array, ...], dones: Float[Array, ...]) -> Array:
    """Compute done-weighted mean of a per-step metric."""
    num_dones = jnp.sum(dones)
    return jnp.sum(values * dones) / jnp.maximum(num_dones, 1)


def compute_training_metrics(trajectory: Any):
    """Compute standard training metrics from trajectory and update infos."""
    metrics = {
        "Rew.": trajectory.rewards.sum(axis=1).mean(),
        "Ep.Ret.": mean_episode_metric(trajectory.episode_returns, trajectory.dones),
        "Ep.Len.": mean_episode_metric(trajectory.episode_lengths, trajectory.dones),
    }

    if isinstance(trajectory.info, dict):
        for key, value in trajectory.info.items():
            metrics[f"info/{key}"] = mean_episode_metric(value, trajectory.dones)

    return metrics


def to_python_float(value: Any, ndigits: int = 4) -> float:
    """Convert value to Python float, handling JAX arrays."""
    if hasattr(value, "mean"):
        return round(float(value.item()), ndigits)
    return round(float(value), ndigits)


def format_metrics(metrics: dict[str, Any], precision: int = 3) -> dict[str, str]:
    """Format numeric metrics as strings for display."""
    formatted = {}
    for key, value in metrics.items():
        value = to_python_float(value, precision)
        formatted[key] = value
    return formatted


def pprint(d: dict[str, Any], ndigits: int = 3) -> None:
    """Pretty print a nested dict with formatted float leaves."""

    def format_value(value: Any):
        if isinstance(value, dict):
            return {k: format_value(v) for k, v in value.items()}
        elif isinstance(value, float) or isinstance(value, int):
            return round(value, ndigits)
        else:
            return str(value)

    print(format_value(d))
    return


def save_metrics_jsonl(metrics: dict[str, Any], save_path: str) -> None:
    """Save metrics to a JSONL file.

    Args:
        metrics: Dictionary of metrics to save
        save_path: Path to the JSONL file (will be created if it doesn't exist)
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    # Append metrics as a single JSON line
    with open(save_path, "a") as f:
        f.write(json.dumps(metrics) + "\n")


def make_trajectory_minibatches(data: PyTree, key: Key[Array, ""], minibatch_size: int):
    batch_size = jax.tree_util.tree_leaves(data)[0].shape[0]

    # Shuffle trajectories (permute envs only)
    permutation = jax.random.permutation(key, batch_size)
    data = jax.tree_util.tree_map(lambda x: x[permutation], data)

    num_batches = batch_size // minibatch_size

    # Reshape into minibatches: (B, T, ...) -> (num_batches, minibatch_size, T, ...)
    minibatches = jax.tree_util.tree_map(lambda x: x.reshape(num_batches, minibatch_size, *x.shape[1:]), data)

    return minibatches


def make_transition_minibatches(all_data: PyTree, key: Key[Array, ""], minibatch_size: int):
    """Create minibatches by flattening B x T, shuffling all transitions, then batching."""
    flat_data = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), all_data)
    num_samples = jax.tree.leaves(flat_data)[0].shape[0]

    num_batches = num_samples // minibatch_size

    permutation = jax.random.permutation(key, num_samples)
    shuffled_data = jax.tree.map(lambda x: x[permutation][: num_batches * minibatch_size], flat_data)
    minibatches = jax.tree.map(
        lambda x: x.reshape(num_batches, minibatch_size, *x.shape[1:]), shuffled_data
    )  # Extra dimension to match train_forward requirements
    return minibatches


def update_network_minibatches(
    network: nnx.Module,
    optimizer: Optimizer,
    minibatches: Any,
    loss_fn: Callable[[Network, Any, Any], tuple[Float[Array, ""], dict]],
    config,
):
    """Efficiently scan loss computation and gradient updates over minibatches.
    See https://flax.readthedocs.io/en/stable/guides/performance.html

    loss_fn(network, minibatch, config) -> (scalar_loss, info_dict)
    """

    def _update(graph_state, minibatch: Any):
        graphdef, state = graph_state
        network, optimizer = nnx.merge(graphdef, state)

        (loss, info), grads = nnx.value_and_grad(loss_fn, has_aux=True)(network, minibatch, config)
        optimizer.update(network, grads)

        graph_state = nnx.split((network, optimizer))
        return graph_state, (loss, info)

    # Scan update over minibatches
    graph_state = nnx.split((network, optimizer))
    graph_state, (loss, infos) = jax.lax.scan(
        _update,
        graph_state,
        minibatches,
    )

    # Update objects after training
    nnx.update((network, optimizer), graph_state[-1])
    return loss, infos


def update_network(network: Network, optimizer: Optimizer, data: Any, loss_fn: Callable, config):
    (loss, info), grads = nnx.value_and_grad(loss_fn, has_aux=True)(network, data, config)
    optimizer.update(grads)
    return loss, info


def finite_mean(x: Array) -> Array:
    """Return the mean of non -inf entries."""
    mask = x != -jnp.inf
    return jnp.where(mask, x, 0.0).sum() / jnp.maximum(mask.sum(), 1)


def ema_update(source: nnx.Module, target: nnx.Module, tau: float):
    """Update target network parameters with exponential moving average of source."""
    source_params = nnx.state(source, nnx.Param)
    target_params = nnx.state(target, nnx.Param)
    new_target_params = jax.tree.map(lambda s, t: tau * s + (1 - tau) * t, source_params, target_params)
    nnx.update(target, new_target_params)

    # Copy non-parameter state (e.g. BatchNorm running stats) directly
    source_batch_stats = nnx.state(source, nnx.BatchStat)
    nnx.update(target, source_batch_stats)


def render_trajectories(
    env: Env,
    trajectories: StateWithMetrics,  # [T, B, H, W, 3]
) -> list[np.ndarray]:
    """Render trajectories into a list of numpy arrays, one per trajectory.

    Each array has shape (T, H, W, 3) with dtype uint8.
    """
    num_trajectories = trajectories.obs.shape[1]
    return [env.batch_render(jax.tree.map(lambda x: x[:, i], trajectories)) for i in range(num_trajectories)]


"""Wrapper for Craftax and Craftax-Classic from https://github.com/MichaelTMatthews/Craftax"""


@dataclass(frozen=True)
class CraftaxConfig(EnvConfig):
    env_name: Literal[
        "Craftax-Symbolic-v1",
        "Craftax-Pixels-v1",
        "Craftax-Classic-Symbolic-v1",
        "Craftax-Classic-Pixels-v1",
    ] = "Craftax-Symbolic-v1"


@functools.cache
def get_achievements():
    # Lazy import since it loads textures (and initializes jax to do so).
    # We want the import (and CLI, tests, etc) to be very quick.
    from craftax.craftax.constants import Achievement

    return Achievement


class CraftaxEnv(Env):
    def __init__(self, config: CraftaxConfig):

        self._env = make_craftax_env_from_name(config.env_name, auto_reset=False)
        self._env_params = self._env.default_params

        # Get observation and action shapes from environment spaces
        self.obs_shape = self._env.observation_space(self._env_params).shape  # type: ignore
        self.action_size = self._env.action_space(self._env_params).n  # type: ignore

        super().__init__(config)

    def _inner_reset_fn(self, key: Key[Array, ""]) -> State:
        obs, craftax_state = self._env.reset(key, self._env_params)

        return State(
            env_state=craftax_state,
            obs=obs,
            action_mask=jnp.ones(self.action_size, dtype=jnp.bool),
            info=self._achievements_info(craftax_state),
        )

    def _inner_step_fn(self, state: State, action: Array, key: Key[Array, ""]) -> tuple[StepOutput, State]:
        obs, craftax_state, reward, done, info = self._env.step(
            key, state.env_state, action, self._env_params
        )

        step_output = StepOutput(
            reward=reward, done=done.astype(bool), truncation=jnp.bool_(False), info=info
        )
        new_state = State(
            env_state=craftax_state,
            obs=obs,
            action_mask=jnp.ones(self.action_size, dtype=jnp.bool),
            info=self._achievements_info(craftax_state),
        )

        return step_output, new_state

    @staticmethod
    def _achievements_info(craftax_state) -> dict:
        achievements = craftax_state.achievements * 100.0
        return {a.name.lower(): achievements[a.value] for a in get_achievements()}

    def _get_renderer(self):
        if "Classic" in self.config.env_name:
            from craftax.craftax_classic.renderer import render_craftax_pixels
        else:
            from craftax.craftax.renderer import render_craftax_pixels
        return render_craftax_pixels

    def render(self, state: State | StateWithMetrics) -> np.ndarray:
        rgb_array = self._get_renderer()(state.env_state, block_pixel_size=16)
        return np.array(rgb_array, dtype=np.uint8)

    def batch_render(self, states: StateWithMetrics) -> np.ndarray:
        frames = jax.vmap(self._get_renderer(), in_axes=(0, None))(states.env_state, 16)
        return np.array(frames, dtype=np.uint8)


@dataclass(frozen=True)
class PPOConfig(Config):
    name: str = "PPO"

    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coeff: float = 0.5
    entropy_coeff: float = 0.01

    total_steps: int = int(1e7)
    num_envs: int = 1024
    num_gen_steps: int = 128
    num_minibatches: int = 8
    num_updates: int = 3


""" NETWORK """


@struct.dataclass
class PPONetworkOutput:
    policy: Any
    value: Any
    carry: Any


class PPONetwork(Network):
    """Abstract base class for PPO networks"""

    def train_forward(
        self,
        obs: Float[Array, "B T ..."],
        dones: Float[Array, "B T"],
        init_carry,
        saved_carry,
    ) -> PPONetworkOutput:
        raise NotImplementedError

    def policy(self, env_state, key: Key[Array, ""]) -> tuple[Int[Array, " B"], PPONetworkOutput]:
        raise NotImplementedError


""" HELPERS """


def compute_total_updates(cfg: PPOConfig) -> int:
    num_updates = cfg.total_steps // (cfg.num_envs * cfg.num_gen_steps)
    return num_updates * cfg.num_updates * cfg.num_minibatches


def compute_gae_advantages(
    trajectory: Trajectory, config: PPOConfig
) -> tuple[Float[Array, "B T"], Float[Array, "B T"]]:
    def backwards_fn(gae_and_next_val, transition):
        gae, next_val = gae_and_next_val
        done, val, reward = transition

        delta = reward + config.gamma * next_val * (1 - done) - val
        gae = delta + config.gamma * config.gae_lambda * (1 - done) * gae

        return (gae, val), gae

    values = trajectory.network_output.value.squeeze(-1)  # [B, T]
    last_val = values[:, -1]

    transitions = (trajectory.dones[:, :-1], values[:, :-1], trajectory.rewards[:, :-1])
    _, advantages = nnx.scan(backwards_fn, in_axes=(nnx.Carry, 1), out_axes=(nnx.Carry, 1), reverse=True)(
        (jnp.zeros_like(last_val), last_val), transitions
    )
    returns = advantages + values[:, :-1]
    return advantages, returns


def ppo_loss(network: PPONetwork, minibatch, config: PPOConfig):
    # Network forward
    batch = minibatch["trajectory"]
    out = network.train_forward(batch.obs, batch.dones, minibatch["init_carry"], batch.network_output.carry)
    values, action_logits = out.value.squeeze(-1), out.policy
    old_values = batch.network_output.value.squeeze(-1)

    # Apply action mask to logits
    action_mask = batch.action_masks
    masked_logits = jnp.where(action_mask, action_logits, -jnp.inf)
    masked_prev_logits = jnp.where(action_mask, batch.network_output.policy, -jnp.inf)

    prev_log_probs = jax.nn.log_softmax(masked_prev_logits, axis=-1)  # type: ignore
    log_probs = jax.nn.log_softmax(masked_logits, axis=-1)  # type: ignore

    # Get log probs for taken actions
    actions = batch.actions[..., None]
    current_log_probs = jnp.take_along_axis(log_probs, actions, axis=-1).squeeze(-1)
    old_log_probs = jnp.take_along_axis(prev_log_probs, actions, axis=-1).squeeze(-1)

    # Compute entropy (only over valid actions)
    probs = jnp.exp(log_probs)
    entropy = -jnp.sum(probs * jnp.where(action_mask, log_probs, 0.0), axis=-1)

    # Normalize advantages
    advantages = (minibatch["advantage"] - minibatch["advantage"].mean()) / (
        minibatch["advantage"].std() + 1e-8
    )

    # Actor loss with clipping
    prob_ratio = jnp.exp(current_log_probs - old_log_probs)
    clipped_ratio = prob_ratio.clip(1.0 - config.clip_eps, 1.0 + config.clip_eps)
    actor_loss = -jnp.minimum(prob_ratio * advantages, clipped_ratio * advantages)

    # Critic loss with clipping
    value_pred_clipped = old_values + (values - old_values).clip(-config.clip_eps, config.clip_eps)
    value_losses = jnp.square(values - minibatch["return"])
    value_losses_clipped = jnp.square(value_pred_clipped - minibatch["return"])
    critic_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped)

    # Total loss
    total_loss = (
        actor_loss.mean() + config.value_coeff * critic_loss.mean() - config.entropy_coeff * entropy.mean()
    )

    info = {
        "actor_loss": actor_loss.mean(),
        "critic_loss": critic_loss.mean(),
        "entropy": entropy.mean(),
        "loss": total_loss,
    }

    return total_loss, info


""" ALGORITHM """


@struct.dataclass
class PPOState:
    agent_state: Any
    env_state: StateWithMetrics
    step: int


class PPOAlg(Alg):
    def __init__(
        self,
        env: Env,
        network: Network,
        optimizer: Optimizer,
        cfg: PPOConfig,
        key: Key[Array, ""],
    ):
        super().__init__(env, network, optimizer, cfg, key)
        self.total_steps = cfg.total_steps
        self.env_steps_per_epoch = cfg.num_envs * cfg.num_gen_steps
        self.num_epochs = self.total_steps // self.env_steps_per_epoch

        env_state = self.env.reset(jax.random.split(key, self.cfg.num_envs))
        self.state = PPOState(nnx.split((network, optimizer)), env_state, 0)
        self.loop = nnx.jit(self._loop)

    def _loop(self, state: PPOState, key: Key[Array, ""]):
        rollout_key, update_key = jax.random.split(key)
        network, optimizer = nnx.merge(*state.agent_state)

        # Generate data
        init_carry = network.get_carry()
        env_state, data = trajectory_rollout(
            network, self.env.step, state.env_state, self.cfg.num_gen_steps, rollout_key
        )

        # Bootstrap using last value so [B T] -> [B T-1]
        advantages, returns = compute_gae_advantages(data, self.cfg)

        all_data = {
            "trajectory": jax.tree.map(lambda x: x[:, :-1], data),
            "advantage": advantages,
            "return": returns,
            "init_carry": init_carry,
        }

        # Run multiple epochs of updates
        epoch_keys = jax.random.split(update_key, self.cfg.num_updates)
        for epoch_key in epoch_keys:
            minibatch_size = self.cfg.num_envs // self.cfg.num_minibatches
            minibatches = make_trajectory_minibatches(all_data, epoch_key, minibatch_size)
            loss, infos = update_network_minibatches(network, optimizer, minibatches, ppo_loss, self.cfg)

        metrics = compute_training_metrics(data)
        metrics.update(jax.tree.map(lambda x: x.mean(), infos))

        return PPOState(nnx.split((network, optimizer)), env_state, state.step + 1), metrics

    def __call__(self, key: Key[Array, ""]):
        self.state, metrics = self.loop(self.state, key)
        return metrics

    def eval(self, key):
        network, _ = nnx.merge(*self.state.agent_state)
        network = nnx.clone(network)

        if network.is_recurrent:
            network.reset(jnp.ones(self.cfg.num_envs))

        return eval_rollout(self.env, network, self.cfg.num_envs, key, max_steps=2000)


@dataclass(frozen=True)
class CraftaxGTrXLNetworkConfig(Config):
    encoder_dim: int = 256
    policy_hidden_dims: tuple[int, ...] = (256, 256)
    value_hidden_dims: tuple[int, ...] = (256, 256)
    num_heads: int = 8
    num_layers: int = 2
    gating: bool = True
    gating_bias: float = 2.0
    segment_len: int = 64
    rollout_memory_len: int = 128
    cached_train: bool = True


@dataclass(frozen=True)
class CraftaxGTrXLPPOConfig(TrainConfig):
    env_cfg: CraftaxConfig = CraftaxConfig(
        env_name="Craftax-Symbolic-v1",
        optimistic_reset=True,
    )
    network_cfg: CraftaxGTrXLNetworkConfig = CraftaxGTrXLNetworkConfig()
    optimizer_cfg: OptimizerConfig = OptimizerConfig(learning_rate=2e-4, gradient_clip=1.0, lr_decay=True)
    alg_cfg: PPOConfig = PPOConfig(
        total_steps=1_000_000_000,
        num_gen_steps=129,  # + 1 since we use 1 for bootstrapping
        num_minibatches=8,
        gamma=0.999,
        gae_lambda=0.8,
        entropy_coeff=0.002,
        num_updates=4,
        num_envs=1024,
    )
    wandb: WandbConfig = WandbConfig(enabled=True, project="modrax")
    eval_interval: int = 100
    seed: int = 0
    save_gif_wandb: bool = True
    num_gif_trajectories: int = 2


class CraftaxGTrXLNetwork(PPONetwork):
    def __init__(
        self,
        obs_shape: Shape,
        num_actions: int,
        num_envs: int,
        cfg: CraftaxGTrXLNetworkConfig,
        rngs: nnx.Rngs,
    ):
        self.is_recurrent = True

        relu = jax.nn.relu
        self.encoder = nnx.Linear(math.prod(obs_shape), cfg.encoder_dim, rngs=rngs)
        self.gtrxl = GatedTransformerXL(
            input_dim=cfg.encoder_dim,
            num_heads=cfg.num_heads,
            num_layers=cfg.num_layers,
            rollout_memory_len=cfg.rollout_memory_len,
            segment_len=cfg.segment_len,
            rngs=rngs,
            gating=cfg.gating,
            gating_bias=cfg.gating_bias,
            cached_train=cfg.cached_train,
        )
        self.gtrxl.initialize_carry(num_envs)
        self.policy_head = MLP(cfg.encoder_dim, cfg.policy_hidden_dims, num_actions, relu, rngs=rngs)
        self.value_head = MLP(cfg.encoder_dim, cfg.value_hidden_dims, 1, relu, rngs=rngs)

    def train_forward(
        self,
        obs: Float[Array, "B T ..."],
        dones: Float[Array, "B T"],
        init_carry: GTrXLRecurrentState,
        saved_carry: GTrXLRecurrentState,
    ):
        encoded = self.encoder(obs.reshape(*obs.shape[:2], -1))
        encoded = self.gtrxl.train_forward(encoded, init_carry, saved_carry)

        policy_logits = self.policy_head(encoded)
        value = self.value_head(encoded)
        return PPONetworkOutput(policy_logits, value, None)

    def policy(self, env_state: StateWithMetrics, key: Key[Array, ""]):
        obs = env_state.obs.reshape(env_state.obs.shape[0], -1)
        encoded = self.encoder(obs)
        carry, out = self.gtrxl(encoded)

        policy_logits, value = self.policy_head(out), self.value_head(out)
        action = softmax_policy(policy_logits, env_state.action_mask, key)
        return action, PPONetworkOutput(policy_logits, value, carry)

    def reset(self, done: Float[Array, " B"]):
        self.gtrxl.reset(done)

    def get_carry(self):
        return self.gtrxl.carry.value


@add_cli
def main(cfg: CraftaxGTrXLPPOConfig):
    key = jax.random.key(cfg.seed)

    # Init objects
    env = CraftaxEnv(cfg.env_cfg)
    network = CraftaxGTrXLNetwork(
        env.obs_shape, env.action_size, cfg.alg_cfg.num_envs, cfg.network_cfg, nnx.Rngs(cfg.seed)
    )
    optimizer = Optimizer(cfg.optimizer_cfg, network, total_num_updates=compute_total_updates(cfg.alg_cfg))
    alg = PPOAlg(env, network, optimizer, cfg.alg_cfg, key=key)

    train(env, network, optimizer, alg, cfg)


if __name__ == "__main__":
    main()
