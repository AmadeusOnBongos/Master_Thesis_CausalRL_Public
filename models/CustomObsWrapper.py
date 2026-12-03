import gymnasium as gym
from gymnasium import ObservationWrapper, spaces
import numpy as np
from utilities.constants import FORBIDDEN_VAR_NAMES 


class CustomObsWrapper(ObservationWrapper):
    """
    Produces a Dict observation containing:
       - 'image': (3,7,7) CHW tensor derived from MiniGrid's raw image
       - 'varA', 'varB', ... : custom variables
    """

    def __init__(self, env):
        super().__init__(env)
        
        custom_vars = [key for key in env.observation_space.spaces.keys() if key not in FORBIDDEN_VAR_NAMES]
        dict_spaces = {"image": env.observation_space['image']}
        for var in custom_vars:
            dict_spaces[var] = env.observation_space.spaces[var]

        # Define your new observation space
        self.observation_space = spaces.Dict(dict_spaces)

    def observation(self, obs):
        output = {"image": obs["image"]}
        
        custom_vars = [key for key in self.env.observation_space.spaces.keys() if key not in FORBIDDEN_VAR_NAMES]
        for name in custom_vars:
            # copy value exactly (assumes already numpy array or scalar convertible)
            output[name] = np.array(obs[name], dtype=self.observation_space.spaces[name].dtype)

        return output