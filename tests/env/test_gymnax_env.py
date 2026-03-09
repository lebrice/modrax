"""Test Gymnax environment wrapper."""

import pytest
from helpers import BaseEnvTest, run_env_test

from modrax.env.gymnax import GymnaxConfig, GymnaxEnv

TEST_ENVS = [
    "CartPole-v1",
    "Breakout-MinAtar",
    "FourRooms-misc",
    "Catch-bsuite",
]


@pytest.mark.parametrize("env_name", TEST_ENVS)
def test_gymnax_env(env_name):
    """Test Gymnax environment initialization, reset, and step."""
    config = GymnaxConfig(env_name=env_name)
    env = GymnaxEnv(config)
    run_env_test(env)


# TODO: parametrize the class instead of adding a fixture method.
# @pytest.mark.parametrize("env_name", TEST_ENVS)
class TestGymnaxEnv(BaseEnvTest):
    EnvConfigClass = GymnaxConfig
    EnvClass = GymnaxEnv

    @pytest.fixture(scope="class", params=TEST_ENVS)
    def env_name(self, request):
        return request.param

    @pytest.fixture(scope="class")
    def env(self, env_name: str):
        config = GymnaxConfig(env_name=env_name)
        return GymnaxEnv(config)
