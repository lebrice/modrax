"""Shared base class and fixtures for environment tests."""

import operator
from typing import ClassVar, NamedTuple

import jax
import jax.numpy as jnp
import pytest
from jaxtyping import Array, Key, PyTree

from modrax.env.base import Env, EnvConfig, State, StateWithMetrics, StepOutput

type KeyArray[D] = Key[Array, D]


def slice[D: PyTree](x: D, index: int) -> D:
    return jax.tree.map(operator.itemgetter(index), x)


def run_env_test(env, num_envs=2, num_steps=4, test_render=True):
    """Run standard environment test: reset, step, and verify outputs.

    Args:
        env: Environment instance to test
        num_envs: Number of parallel environments
        num_steps: Number of steps to run
        test_render: Whether to test rendering functionality

    Returns:
        Final state after all steps
    """
    key = jax.random.key(0)
    state = env.reset(jax.random.split(key, num_envs))

    for _ in range(num_steps):
        key, step_key = jax.random.split(key)
        action = env.sample_action(step_key, num_envs)
        out, state = env.step(state, action, jax.random.split(key, num_envs))

    # Verify StepOutput properties
    assert out.reward.shape == (num_envs,)
    assert out.done.shape == (num_envs,)
    assert out.info is not None

    # Verify State properties
    assert state.obs.shape[0] == num_envs
    assert state.episode_length.shape == (num_envs,)
    assert state.episode_return.shape == (num_envs,)

    if test_render:
        single_state = jax.tree.map(lambda x: x[0], state)
        frame = env.render(single_state)
        assert frame.shape[-1] == 3
        assert len(frame.shape) == 3

    return state


class RolloutResult(NamedTuple):
    all_states: State
    step_outputs: StepOutput
    final_state: State


class BaseEnvTest[EnvType: Env]:
    """Base class for environment wrapper tests."""

    EnvConfigClass: ClassVar[type[EnvConfig]]
    EnvClass: ClassVar[type[Env]]
    test_render = True

    @pytest.fixture(scope="class")
    def env_name(self, request: pytest.FixtureRequest):
        return getattr(request, "param", self.EnvConfigClass().env_name)

    @pytest.fixture(scope="class")
    def env_config(self, env_name: str, request: pytest.FixtureRequest) -> EnvConfig:
        return getattr(request, "param", self.EnvConfigClass(env_name=env_name))

    @pytest.fixture(scope="class")
    def env(self, env_config: EnvConfig) -> EnvType:
        return self.EnvClass(env_config)  # type: ignore

    # @pytest.fixture(scope="class")
    # def env(self) -> Env:
    #     """Needs to be implemented by a subclass to return the environment to use for tests."""
    #     raise NotImplementedError

    @pytest.fixture(scope="class")
    def num_envs(self, request: pytest.FixtureRequest) -> int:
        return getattr(request, "param", 2)

    @pytest.fixture(scope="class")
    def num_steps(self, request: pytest.FixtureRequest) -> int:
        return getattr(request, "param", 4)

    @pytest.fixture(scope="class")
    def seed(self, request: pytest.FixtureRequest) -> int:
        return getattr(request, "param", 0)

    @pytest.fixture(scope="class")
    def key(self, seed: int):
        return jax.random.key(seed)

    @pytest.fixture(scope="class")
    def initial_state(self, env: Env, key: jax.Array, num_envs: int):
        return env.reset(jax.random.split(key, num_envs))

    @pytest.fixture(scope="class")
    def rollout_result(self, env: Env, initial_state: State, key, num_envs: int, num_steps: int):
        state = initial_state
        rollout_key = key

        @jax.jit
        def _step(env_state: State, step_index: jax.Array):
            step_key = jax.random.fold_in(rollout_key, step_index)
            action_key, step_key = jax.random.split(step_key)
            action = env.sample_action(action_key, num_envs)
            step_keys = jax.random.split(step_key, num_envs)
            step_output, new_env_state = env.step(env_state, action, step_keys)
            return new_env_state, (new_env_state, step_output)

        final_state, (all_states, step_outputs) = jax.lax.scan(
            _step, init=state, xs=jnp.arange(num_steps), length=num_steps
        )

        return RolloutResult(all_states=all_states, step_outputs=step_outputs, final_state=final_state)

    @pytest.fixture(scope="class")
    def step_outputs(self, rollout_result: RolloutResult):
        return rollout_result.step_outputs

    @pytest.fixture(scope="class")
    def final_step_output(self, rollout_result: RolloutResult):
        return jax.tree.map(operator.itemgetter(-1), rollout_result.step_outputs)

    @pytest.fixture(scope="class")
    def final_state(self, rollout_result: RolloutResult):
        return rollout_result.final_state

    ## -- Tests -- ##

    def test_initial_state_properties(self, initial_state: State, num_envs: int):
        assert initial_state.obs.shape[0] == num_envs
        assert isinstance(initial_state, StateWithMetrics)
        assert initial_state.episode_length.shape == (num_envs,)
        assert initial_state.episode_return.shape == (num_envs,)

    def test_step_output_properties(self, num_steps: int, step_output: StepOutput, num_envs: int):
        assert step_output.reward.shape == (
            num_steps,
            num_envs,
        )
        assert step_output.done.shape == (
            num_steps,
            num_envs,
        )
        assert step_output.info is not None

    def test_final_state_properties(self, final_state, num_envs):
        assert final_state.obs.shape[0] == num_envs
        assert final_state.episode_length.shape == (num_envs,)
        assert final_state.episode_return.shape == (num_envs,)

    def test_rendering(self, env: EnvType, final_state: State, request: pytest.FixtureRequest):
        if not self.test_render:
            pytest.skip("Render checks disabled for this environment")

        single_state = jax.tree.map(lambda x: x[0], final_state)
        frame = env.render(single_state)
        assert len(frame.shape) == 3
        assert frame.shape[-1] == 3
        # Save an image to a gitignored folder for inspection.
        from pathlib import Path

        from PIL import Image

        savepath = Path("tests/.renders") / f"test_render_{request.node.name}.png"
        savepath.parent.mkdir(exist_ok=True)
        Image.fromarray(frame).save(savepath)

    def test_batch_rendering(
        self, env: EnvType, rollout_result: RolloutResult, request: pytest.FixtureRequest
    ):
        if not self.test_render:
            pytest.skip("Render checks disabled for this environment")

        frames = env.batch_render(rollout_result.all_states)
        assert len(frames.shape) == 4
        assert frames.shape[-1] == 3
        # Save an image to a gitignored folder for inspection.
        from pathlib import Path

        from PIL import Image

        # Save a gif
        savepath = Path("tests/.renders") / f"test_render_{request.node.name}.gif"
        savepath.parent.mkdir(exist_ok=True)
        frames_list = [Image.fromarray(frame) for frame in frames]
        frames_list[0].save(savepath, save_all=True, append_images=frames_list[1:], duration=200, loop=0)
