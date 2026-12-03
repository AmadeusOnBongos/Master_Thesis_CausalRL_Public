import torch as th
from gymnasium import spaces
from torch import nn
import gymnasium as gym

from stable_baselines3.common.preprocessing import get_flattened_obs_dim, is_image_space
from stable_baselines3.common.type_aliases import TensorDict
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, NatureCNN

class CustomCombinedExtractor(BaseFeaturesExtractor):
    """
    Copy of Stable Baselines3 CombinedExtractor that uses a custom CNN instead of NatureCNN for image observations.
    Always concatenates image features first, then other features.
    """

    def __init__(
        self,
        observation_space: spaces.Dict,
        cnn_output_dim: int = 256,
        normalized_image: bool = False,
    ) -> None:
        super().__init__(observation_space, features_dim=1)

        extractors: dict[str, nn.Module] = {}

        # Separate image and non-image keys
        image_keys = [k for k, s in observation_space.spaces.items() if is_image_space(s, normalized_image=normalized_image)]
        other_keys = [k for k in observation_space.spaces if k not in image_keys]

        total_concat_size = 0
        # Add image extractors first
        for key in image_keys:
            subspace = observation_space.spaces[key]
            extractors[key] = NatureCNN(subspace, features_dim=cnn_output_dim, normalized_image=normalized_image)
            total_concat_size += cnn_output_dim
        # Then add other extractors
        for key in other_keys:
            subspace = observation_space.spaces[key]
            extractors[key] = nn.Flatten()
            total_concat_size += get_flattened_obs_dim(subspace)

        self.extractors = nn.ModuleDict(extractors)
        self._features_dim = total_concat_size
        self._ordered_keys = image_keys + other_keys  # Save order for forward

    def forward(self, observations: TensorDict) -> th.Tensor:
        encoded_tensor_list = []
        for key in self._ordered_keys:
            extractor = self.extractors[key]
            encoded_tensor_list.append(extractor(observations[key]))
        return th.cat(encoded_tensor_list, dim=1)
        
class CustomCNN(BaseFeaturesExtractor):
    """
    Copy of Stable Baselines3 CustomCNN that can be used in CombinedExtractor but with modified architecture.
    The kernel size, stride, and padding have been changed to work better with small images like in MiniGrid.
    """

    def __init__(
        self,
        observation_space: gym.Space,
        features_dim: int = 128,
        normalized_image: bool = False,
    ) -> None:
        assert isinstance(observation_space, spaces.Box), (
            "CustomCNN must be used with a gym.spaces.Box ",
            f"observation space, not {observation_space}",
        )
        super().__init__(observation_space, features_dim)
        # We assume CxHxW images (channels first)
        # Re-ordering will be done by pre-preprocessing or wrapper
        assert is_image_space(observation_space, check_channels=False, normalized_image=normalized_image), (
            "You should use CustomCNN "
            f"only with images not with {observation_space}\n"
            "(you are probably using `CnnPolicy` instead of `MlpPolicy` or `MultiInputPolicy`)\n"
            "If you are using a custom environment,\n"
            "please check it using our env checker:\n"
            "https://stable-baselines3.readthedocs.io/en/master/common/env_checker.html.\n"
            "If you are using `VecNormalize` or already normalized channel-first images "
            "you should pass `normalize_images=False`: \n"
            "https://stable-baselines3.readthedocs.io/en/master/guide/custom_env.html"
        )
        n_input_channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            # nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            # nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with th.no_grad():
            n_flatten = self.cnn(th.as_tensor(observation_space.sample()[None]).float()).shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return self.linear(self.cnn(observations))