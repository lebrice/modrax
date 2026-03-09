"""Test MuJoCo Playground environment wrapper."""

import pytest
from helpers import BaseEnvTest, run_env_test

from modrax.env.mujoco_playground import MuJoCoPlaygroundConfig, MuJoCoPlaygroundEnv

TEST_ENVS = [
    "CartpoleBalance",
    "HopperStand",
]


@pytest.mark.parametrize("env_name", TEST_ENVS)
def test_mujoco_env(env_name):
    """Test MuJoCo environment initialization, reset, and step."""
    config = MuJoCoPlaygroundConfig(env_name=env_name)
    env = MuJoCoPlaygroundEnv(config)
    run_env_test(env, test_render=False)


class TestMujocoEnv(BaseEnvTest):
    @pytest.fixture(scope="class", params=TEST_ENVS)
    def env_name(self, request):
        return request.param

    @pytest.fixture(scope="class")
    def env(self, env_name):
        config = MuJoCoPlaygroundConfig(env_name=env_name)
        return MuJoCoPlaygroundEnv(config)

    @pytest.fixture(scope="class")
    def test_render(self):
        return False
