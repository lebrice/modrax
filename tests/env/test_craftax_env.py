"""Test Craftax environment wrapper."""

import pytest
from helpers import BaseEnvTest, run_env_test

from modrax.env.craftax import CraftaxConfig, CraftaxEnv

TEST_ENVS = [
    # "Craftax-Symbolic-v1",
    "Craftax-Classic-Symbolic-v1",
]


@pytest.mark.parametrize("env_name", TEST_ENVS)
def test_craftax_env(env_name):
    """Test Craftax environment initialization, reset, and step."""
    config = CraftaxConfig(env_name=env_name)
    env = CraftaxEnv(config)
    run_env_test(env)


# @pytest.mark.parametrize("env_name", TEST_ENVS, indirect=True)
class TestCraftaxEnv(BaseEnvTest):
    EnvConfigClass = CraftaxConfig
    EnvClass = CraftaxEnv

    @pytest.fixture(scope="class", params=TEST_ENVS)
    def env_name(self, request):
        return request.param

    @pytest.fixture(scope="class")
    def env(self, env_name):
        config = CraftaxConfig(env_name=env_name)
        return CraftaxEnv(config)
