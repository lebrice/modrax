"""Test optimistic resets for PGX environments."""

import pytest
from helpers import BaseEnvTest, run_env_test

from modrax.env.pgx import PGXConfig, PGXEnv


def test_pgx_optimistic_reset():
    """Test PGX environment with optimistic resets enabled."""
    config = PGXConfig(
        env_name="minatar-asterix",
        optimistic_reset=True,
        num_reset_envs=4,
    )
    env = PGXEnv(config)
    run_env_test(env, num_envs=8, num_steps=16, test_render=False)


class TestPgxOptimisticReset(BaseEnvTest):
    @pytest.fixture(scope="class")
    def env(self):
        config = PGXConfig(
            env_name="minatar-asterix",
            optimistic_reset=True,
            num_reset_envs=4,
        )
        return PGXEnv(config)

    @pytest.fixture(scope="class")
    def num_envs(self):
        return 8

    @pytest.fixture(scope="class")
    def num_steps(self):
        return 16

    @pytest.fixture(scope="class")
    def test_render(self):
        return False
