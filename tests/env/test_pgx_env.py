"""Test PGX environment wrapper."""

import pytest
from helpers import BaseEnvTest, run_env_test

from modrax.env.base import EnvState
from modrax.env.pgx import PGXConfig, PGXEnv

TEST_ENVS = [
    "tic_tac_toe",
    "minatar-asterix",
    "minatar-freeway",
]


@pytest.mark.parametrize("env_name", TEST_ENVS)
def test_pgx_env(env_name):
    """Test PGX environment initialization, reset, and step."""
    config = PGXConfig(env_name=env_name)
    env = PGXEnv(config)
    run_env_test(env, num_envs=4, num_steps=8)


class TestPgxEnv(BaseEnvTest[PGXEnv]):
    @pytest.fixture(scope="class", params=TEST_ENVS)
    def env_name(self, request):
        return request.param

    @pytest.fixture(scope="class")
    def env(self, env_name):
        config = PGXConfig(env_name=env_name)
        return PGXEnv(config)

    @pytest.fixture(scope="class")
    def num_envs(self):
        return 4

    @pytest.fixture(scope="class")
    def num_steps(self):
        return 8

    @pytest.mark.xfail(reason="Seems like rendering doesn't work with PGX environments.", raises=TypeError)
    def test_rendering(self, env: PGXEnv, final_state: EnvState, request: pytest.FixtureRequest):
        return super().test_rendering(env, final_state, request)

    @pytest.mark.xfail(reason="Seems like rendering doesn't work with PGX environments.", raises=TypeError)
    def test_batch_rendering(self, env: PGXEnv, final_state: EnvState, request: pytest.FixtureRequest):
        return super().test_batch_rendering(env, final_state, request)
