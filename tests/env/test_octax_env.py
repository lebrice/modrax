"""Test Octax environment wrapper."""

import pytest
from helpers import BaseEnvTest, run_env_test

from modrax.env.octax import OctaxConfig, OctaxEnv

TEST_ENVS = [
    "tetris",
    "pong",
    "brix",
]


try:
    from octax.environments import create_environment  # type: ignore
except ImportError:
    create_environment = None

pytestmark = pytest.mark.skipif(create_environment is None, reason="Octax is not installed.")


@pytest.mark.parametrize("env_name", TEST_ENVS)
def test_octax_env(env_name):
    """Test Octax environment initialization, reset, and step."""
    config = OctaxConfig(env_name=env_name)
    env = OctaxEnv(config)
    run_env_test(env)


class TestOctaxEnv(BaseEnvTest):
    @pytest.fixture(scope="class", params=TEST_ENVS)
    def env_name(self, request):
        return request.param

    @pytest.fixture(scope="class")
    def env(self, env_name):
        config = OctaxConfig(env_name=env_name)
        return OctaxEnv(config)
