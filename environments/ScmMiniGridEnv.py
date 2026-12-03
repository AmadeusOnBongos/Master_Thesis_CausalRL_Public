from __future__ import annotations

from gymnasium import spaces

import pygame
import textwrap

from utilities.equation_evaluator import evaluate_structural_equations, sample_noise
from utilities.constants import OBJECT_TYPE_INTERACTIONS, CAUSAL_REWARD_VAR_NAME

from minigrid.core.constants import COLOR_NAMES
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Door, Goal, Key, Wall, Ball, Box
import minigrid.core.world_object as world_object
from minigrid.manual_control import ManualControl
from minigrid.minigrid_env import MiniGridEnv
from minigrid.core.actions import Actions

from typing import Any
import numpy as np
import warnings
import copy

class ScmMiniGridEnv(MiniGridEnv):
    """
    A customizable MiniGrid environment that incorporates a Structural Causal Model (SCM) for generating observations and rewards based on the agent's interactions with the environment. 
    The SCM is defined by a context dictionary that specifies variables, noise, and interventions. 
    The environment supports both regular MiniGrid actions and SCM interventions, allowing for complex causal dynamics to be modeled and studied.
    """
    def __init__(
        self,
        scm_context,
        use_env_rewards = True,
        size = 10,
        agent_start_pos = (1, 1),
        agent_start_dir = 0,
        max_steps: int | None = None,
        param_bins: int = 10,
        persistent_interventions: bool = True,
        alpha: float = 1.0,
        beta: float = 1.0,
        **kwargs,
    ):
        self.param_bins = param_bins
        self.agent_start_pos = agent_start_pos
        self.agent_start_dir = agent_start_dir
        self.scm_context = scm_context
        self.alpha = alpha
        self.beta = beta
        
        self.episode_noise = {}
        for noise_var, spec in scm_context["noise"].items():
            self.episode_noise[noise_var] = sample_noise(spec)
        
        self.evaluated_context = evaluate_structural_equations(
            scm_context["variables"],
            self.episode_noise,
            scm_context["interventions"]
        )
        self.initial_evaluated_context = copy.deepcopy(self.evaluated_context)
        
        width = self.scm_context.get("map", {}).get("width", size)
        height = self.scm_context.get("map", {}).get("height", size)
        default_view_size = int(min(width, height) / 2)
        agent_view_size = self.scm_context.get("map", {}).get("agent_view_size", default_view_size)
        
        self.local_vars = {}
        for var_name, var_info in scm_context["variables"].items():
            if var_info.get("type") == "local":
                self.local_vars[var_name] = var_info
                
        self.persistent_interventions = persistent_interventions
        
        mission_space = MissionSpace(mission_func=self._gen_mission)

        if max_steps is None:
            max_steps = 4 * width**2
        screen_size = 960

        super().__init__(
            mission_space = mission_space,
            width = width,
            height = height,
            # Set this to True for maximum speed
            # see_through_walls=True,
            max_steps = max_steps,
            agent_view_size = agent_view_size,
            screen_size = screen_size,
            **kwargs,
        )
        
        # Customise action space according to context
        self.action_space, self.custom_actions_map = self._custom_action_space(scm_context)
        # print(self.custom_actions_map)
        
        # Customise obsevation space according to context
        self.observation_space = self._custom_obs_space(scm_context)
        
        self.use_env_rewards = use_env_rewards
        
        
    def _custom_action_space(self, scm_context):
        """
        Custom action space that includes both regular MiniGrid actions and SCM interventions based on the provided context
        
        Arguments:
            - scm_context: A dictionary defining the SCM context, including variables, noise, and interventions. The variables should specify which ones are intervenable.

        Returns:
            - A tuple containing the custom action space and a mapping of custom action indices to variable names for interventions.
        
        """
        context_vars = scm_context["variables"]
        ctrl_vars = [var for var, props in context_vars.items() if props.get("intervenable", False)]
                
        base_actions = len(self.actions)
        custom_actions_map = {
            base_actions + i: var
            for i, var in enumerate(ctrl_vars)
        }
        
        total_actions = base_actions + len(ctrl_vars)
        
        return spaces.MultiDiscrete([total_actions, self.param_bins]), custom_actions_map
    
    def _custom_obs_space(self, scm_context):
        """
        Custom observation space that includes both the regular MiniGrid observations and the observable SCM variables based on the provided context
        
        Arguments:
            - scm_context: A dictionary defining the SCM context, including variables, noise, and interventions. The variables should specify which ones are observable.
        
        Returns:
            - A gymnasium.spaces.Dict observation space that combines the base MiniGrid observation space with additional spaces for each observable SCM variable. Each SCM variable is represented as a Box space containing a single float value.
        
        """
        context_vars = scm_context["variables"]
        # Base MiniGrid obs space
        base_obs_space = self.observation_space

        # New SCM fields
        scm_obs = {}
        for var_name, var_info in context_vars.items():
            if var_info.get("observable", False):
                # Each SCM variable is just a scalar float (1D)
                scm_obs[var_name] = spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(1,),
                    dtype=np.float32
                )

        # Merge base and SCM obs spaces
        return spaces.Dict({
            **base_obs_space.spaces,
            **scm_obs
        })

    @staticmethod
    def _gen_mission() -> str:
        return "scm custom minigrid"

    def _gen_grid(self, width, height):
        """
        Generate a new grid based on the provided SCM context. 
        This method is called during environment reset to create the initial state of the environment. 
        The grid is generated according to the specifications in the SCM context, including fixed objects, walls, and random obstacles. 
        It also initializes the agent's position and the goal position as defined in the context.
        
        Arguments:
            - width: The width of the grid to be generated.
            - height: The height of the grid to be generated.
        
        Returns:
            - None. This method initializes the grid and places objects, the agent, and the goal according to the SCM context. The generated grid becomes the initial state of the environment for the episode.
        """
        # Create an empty grid
        self.grid = Grid(width, height)

        # Generate the surrounding walls
        self.grid.wall_rect(0, 0, width, height)

        # Generate walls
        walls = self.scm_context.get("map", {}).get("walls", [])
        for wall in walls:
            self.grid.set(wall[0], wall[1], Wall())
        
        # list for storng all randoom objs to spawn in after fixed objs are placed
        random_placement_queue = []
        
        # Place fixed objects
        fixed_objects = self.scm_context.get("map", {}).get("fixed_objects", [])
        for obj in fixed_objects:
            object_class = getattr(world_object, obj["type"], None)
            if object_class is not None:
                if obj['type'] == 'Door':
                    fixed_obj = object_class(obj["color"], is_locked=obj.get("is_locked", False))
                elif obj['type'] == 'Box':
                    contains = obj.get('contains', None)
                    if contains is not None:
                        contained_object_class = getattr(world_object, contains['type'], None)
                        if contained_object_class is not None:
                            contained_object = contained_object_class(contains['color'])
                        else:
                            contained_object = None
                    else:
                        contained_object = None
                    fixed_obj = object_class(obj["color"], contains=contained_object)
                else:
                    fixed_obj = object_class(obj["color"])
                
                if(obj['position'] is not None):
                    self.put_obj(fixed_obj, obj["position"][0], obj["position"][1])
                else:
                    # store in a list for spawing randomly later
                    random_placement_queue.append(fixed_obj)

        # Place goal
        goal_pos = self.scm_context.get("map", {}).get("goal_pos", None)
        if goal_pos is not None:
            self.put_obj(Goal(), goal_pos[0], goal_pos[1])

        # Place the agent
        agent_start_pos = self.scm_context.get("map", {}).get("agent_start_pos", None)
        agent_start_dir = self.scm_context.get("map", {}).get("agent_start_dir", 0)
        if agent_start_pos is not None:
            self.agent_pos = tuple(agent_start_pos)
            self.agent_dir = agent_start_dir
        else:
            self.place_agent()

        self.mission = "scm custom minigrid"
        
        self.interaction_objects_map = {}
        
        if self.local_vars:
            for var_name, var_info in self.local_vars.items():
                self.interaction_objects_map[var_name] = []
                for i in range(var_info.get("instances", 1)):
                    object_class = getattr(world_object, var_info["object_type"], None)
                    local_obj = None
                    if object_class is not None:
                        if var_info['object_type'] == 'Door':
                            local_obj = object_class(var_info["color"], is_locked=var_info.get("is_locked", False))
                        elif var_info['object_type'] == 'Box':
                            contains = var_info.get('contains', None)
                            if contains is not None:
                                contained_object_class = getattr(world_object, contains['type'], None)
                                if contained_object_class is not None:
                                    contained_object = contained_object_class(contains['color'])
                                else:
                                    contained_object = None
                            else:
                                contained_object = None
                            local_obj = object_class(var_info["color"], contains=contained_object)
                        else:
                            local_obj = object_class(var_info["color"])
                        
                        try:
                            obj_info = {
                                "object": local_obj,
                                "type": var_info["object_type"],
                                "color": var_info["color"],
                                "instance": i,
                                "trigger": var_info["interaction"]["trigger"],
                                "effect": var_info["interaction"]["effect"],
                                "active": var_info["interaction"].get("active", False)
                            }
                            
                            if var_info["spawn_dependency"] is not None:
                                # If spawn_dependency, place near the spawn_dependency object
                                corr_var_name = var_info["spawn_dependency"]["with"]
                                vicinity = var_info["spawn_dependency"]["vicinity"]
                                if corr_var_name in self.interaction_objects_map and self.interaction_objects_map[corr_var_name]:
                                    corr_obj_pos = self.interaction_objects_map[corr_var_name][i]['position']
                                    placement_top = [corr_obj_pos[0] - vicinity, corr_obj_pos[1] - vicinity]
                                    position = self.place_obj(local_obj, top=placement_top, max_tries=100, size=[vicinity*2+1, vicinity*2+1])
                                    obj_info["position"] = position
                                    obj_info["spawn_dependency_with"] = corr_var_name
                                    obj_info["spawn_dependency_vicinity"] = vicinity
                            else:
                                position = self.scm_context["variables"][var_name].get("spawn_pos", None)
                                if position is not None:
                                    # Place at specified spawn position
                                    self.put_obj(local_obj, position[0], position[1])
                                else:
                                    # Place randomly
                                    # placement_top = [1,1]
                                    # position = self.place_obj(local_obj, top=placement_top, max_tries=100, size=[self.width-2, self.height-2])
                                    position = self.place_obj(local_obj)
                                obj_info["position"] = position
                            
                            self.interaction_objects_map[var_name].append(obj_info)
                            
                        except RecursionError as e:
                            if var_info["spawn_dependency"] is not None:
                                warnings.warn(f"Failed to place object for variable '{var_name}' with spawn_dependency to variable '{var_name['spawn_dependency']['with']}. Consider increasing the map size, reducing number of objects, changing the vicinity, or choosing a new seed. Error: {e}")
                            else:
                                warnings.warn(f"Failed to place object for variable '{var_name}'. Consider increasing the map size, reducing number of objects, or choosing a new seed. Error: {e}")    
        
        random_obstacles = self.scm_context.get("map", {}).get("random_obstacles", None)
        if random_obstacles is not None:
            for i in range(random_obstacles['amount']):
                random_placement_queue.append(Wall(color=random_obstacles['color']))
        
        for obj in random_placement_queue:
            # place all fixed objs with random spawns
            # placement_top = [1,1]
            # self.place_obj(obj, top=placement_top, max_tries=100, size=[self.width-2, self.height-2])
            self.place_obj(obj)
            
        
    def detect_interactions(self, action_name, was_carrying, old_fwd_cell, new_fwd_cell):
        """
        Detect if the agent is interacting with any local SCM variables.
        
        Arguments:
            - action_name: The name of the action that the agent just took.
            - was_carrying: The object the agent was carrying before taking the action (if any).
            - old_fwd_cell: The cell in front of the agent before taking the action.
            - new_fwd_cell: The cell in front of the agent after taking the action.
        
        Returns:
            - A list of variable names corresponding to the local SCM variables that the agent interacted with based on the action taken and the state of the environment before and after the action.
        
        """
        interactions = []
        
        for var_name, obj_list in self.interaction_objects_map.items():
            for obj_info in obj_list:
                if obj_info["trigger"] == "view" and obj_info['position'] != "agent" and "view" in OBJECT_TYPE_INTERACTIONS[obj_info["type"]]:
                    # Check if object exists and if the agent can see the object
                    if self.grid.get(*obj_info['position']) == obj_info['object'] and self.in_view(obj_info["position"][0], obj_info["position"][1]):
                        interactions.append(var_name)
                
                elif obj_info["trigger"] == action_name and obj_info['trigger'] in OBJECT_TYPE_INTERACTIONS[obj_info["type"]]:
                    
                    if (old_fwd_cell == obj_info["object"] and obj_info['trigger'] == 'pickup' and was_carrying is None and old_fwd_cell.can_pickup()):
                        # If the object is in front and the agent can pick it up, set it as active
                        obj_info['active'] = True
                        # interactions.append(var_name)
                    
                    elif obj_info['trigger'] == 'toggle' and old_fwd_cell == obj_info["object"]:
                        # If the object is in front and the agent toggles it, toggle the active state
                        obj_info['active'] = not obj_info['active']
                        # if obj_info['active']:
                        #     interactions.append(var_name)
                        
                if obj_info['active']:
                    # If the object is already active, add it to interactions
                    interactions.append(var_name)
        
        if interactions == []:
            interactions = None
        
        return interactions
    
    def update_int_obj_map(self, action_name, was_carrying, old_fwd_cell, old_fwd_pos, new_fwd_cell, new_fwd_pos):
        """
        Update the interaction objects map if a local object was moved.
        This is needed to ensure that the interaction objects are in sync with the evaluated context.
        
        Arguments:
            - action_name: The name of the action that the agent just took.
            - was_carrying: The object the agent was carrying before taking the action (if any).
            - old_fwd_cell: The cell in front of the agent before taking the action.
            - old_fwd_pos: The position in front of the agent before taking the action.
            - new_fwd_cell: The cell in front of the agent after taking the action.
            - new_fwd_pos: The position in front of the agent after taking the action.
            
        Returns:
            - None. This function updates the interaction objects map in place.
        """
        
        if (action_name == 'drop'):
            # Agent used drop action while not carrying anything, so just return
            if(was_carrying is None):
                return
            # If the agent dropped an object, update the interaction objects map
            for var_name, obj_list in self.interaction_objects_map.items():
                for obj_info in obj_list:
                    if obj_info['object'] == was_carrying and new_fwd_cell == obj_info['object'] and old_fwd_cell is None:
                        obj_info['active'] = False
                        self.interaction_objects_map[var_name][obj_info['instance']]['position'] = tuple(np.int64(x) for x in new_fwd_pos)
                        return
                    
        elif (action_name == 'pickup'):
            # Agent used pickup action while not in front of an object or when already carrying an object, so just return
            if (old_fwd_cell is None or was_carrying is not None):
                return
            # Agent used pickup action, so update the interaction objects map
            for var_name, obj_list in self.interaction_objects_map.items():
                for obj_info in obj_list:
                    if obj_info['object'] == self.carrying and old_fwd_cell == obj_info['object'] and new_fwd_cell is None:
                        self.interaction_objects_map[var_name][obj_info['instance']]['position'] = 'agent'
                        return
    
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ):
        """
        Reset the environment to an initial state and return the initial observation and info. 
        This method also resamples noise for the new episode, evaluates the structural equations to get the initial context, and injects observable SCM variables into the initial observation.
        
        Arguments:
            - seed: An optional integer seed for random number generation to ensure reproducibility.
            - options: An optional dictionary of additional options for resetting the environment.
        
        Returns:
            - obs: The initial observation after resetting the environment, which includes both the regular MiniGrid observations and the observable SCM variables based on the provided context.
            - info: A dictionary containing additional information about the reset operation, which may include details about the initial state of the environment and the evaluated context.
        
        """
        obs, info = super().reset(seed=seed, options=options)
        
        # Resample noise for the new episode
        self.episode_noise = {}
        for noise_var, spec in self.scm_context["noise"].items():
            self.episode_noise[noise_var] = sample_noise(spec)
        
        # Reset evaluated context
        self.evaluated_context = evaluate_structural_equations(
            self.scm_context["variables"],
            self.episode_noise,
            self.scm_context["interventions"]
        )
        
        # Inject observable SCM variables into obs
        for var_name in self.observation_space.spaces:
            if var_name in self.evaluated_context:
                obs[var_name] = np.array([self.evaluated_context[var_name]], dtype=np.float32)
        
        return obs, info
    
    def step(self, action_input):
        """
        Take a step in the environment using the provided action input, which can represent either a regular MiniGrid action or an SCM intervention.
        This method processes the action input, applies the corresponding action or intervention, detects interactions with local SCM variables, 
        evaluates the structural equations to update the context, and calculates the reward based on both environment dynamics and causal effects.
        
        Arguments:
            - action_input: A 2D continuous array where the first element represents the action index (which can correspond to either a regular MiniGrid action or an SCM intervention) 
            and the second element represents a parameter for the action (which is scaled to a float in the range [0, 1] for non-human render modes). In human render mode, 
            the action_input can also be a tuple or list directly containing the action index and parameter without scaling.
        
        Returns:
            - obs: The new observation after taking the step, which includes both the regular MiniGrid observations and the observable SCM variables based on the updated context.
            - total_reward: The total reward obtained from taking the step, which is a combination of the environment reward (if use_env_rewards is True) and the causal reward derived from the evaluated context.
            - terminated: A boolean indicating whether the episode has terminated after taking the step.
            - truncated: A boolean indicating whether the episode has been truncated after taking the step (e.g., due to reaching a time limit).
            - info: A dictionary containing additional information about the step, which may include details about the action taken, the interactions detected, and the evaluated context after the step.
            
        """

        if self.render_mode != "human":
            # In non-human render modes, action is expected to be a 2D continuous array
            action = int(action_input[0])
            # Quick hack: Scale param int to float in [0, 1] range
            param = float(np.clip(action_input[1]/self.param_bins, 0, 1.0))
        else:
            # normalize incoming action: accept int, tuple, or list
            if isinstance(action_input, (list, tuple)):
                # action from manual demo
                action = int(action_input[0])
                # no need to scale param in manual mode
                param = float(action_input[1]) if action_input[1] is not None else None
            else:
                # action from model demo
                action = int(action_input[0])
                # Quick hack: Scale param int to float in [0, 1] range
                param = float(np.clip(action_input[1]/self.param_bins, 0, 1.0))

        base_action_count = len(self.actions)
        obs = None
        terminated = False
        truncated = False
        env_reward = 0
        info = {}
        action_name = None
        old_fwd_pos = self.front_pos
        old_fwd_cell = self.grid.get(*old_fwd_pos)
        triggered_interactions = None
        was_carrying = self.carrying
        do_key = None
        
        if action < base_action_count:
            # Regular MiniGrid action
            action_name = self.actions(action).name
            obs, env_reward, terminated, truncated, info = super().step(action)
        else:
            # SCM intervention
            # self.step_count += 1
            var_name = self.custom_actions_map[int(action)]

            expanded_value = None
            # param only needs to be expanded if not None and not in human render mode
            if param is not None:
                if self.render_mode != "human":
                    # Convert param in [0, 1] to appropriate intervention value
                    var_info = self.scm_context["variables"][var_name]
                    param_range = var_info["interventions"].get("range", [0, 1])
                    expanded_value = param * (param_range[1] - param_range[0]) + param_range[0]
                    # Clip and clamp to valid range
                    expanded_value = int(max(int(param_range[0]), min(int(param_range[1]), expanded_value)))
                else:
                    expanded_value = param

            # Apply the intervention
            do_key = f"do_{var_name}"
            self.scm_context["interventions"][do_key] = expanded_value

            # No movement or environment change — just apply intervention
            # obs = self.gen_obs()
            obs, env_reward, terminated, truncated, info = super().step(Actions.done)
            action_name = do_key
            info = {"intervention_action": action_name}            
        
        # Handle episode time limit
        # if self.step_count >= self.max_steps:
        #     truncated = True

        new_fwd_pos = self.front_pos
        new_fwd_cell = self.grid.get(*new_fwd_pos)
        
        if action_name in ["pickup", "drop"]:
            # If the action is pickup or drop, we need to update the interaction objects map
            self.update_int_obj_map(action_name, was_carrying, old_fwd_cell, old_fwd_pos, new_fwd_cell, new_fwd_pos)
        
        # Detect interactions with local SCM variables with data from before executing the action
        triggered_interactions = self.detect_interactions(action_name, was_carrying, old_fwd_cell, new_fwd_cell)

        # Evaluate causal equations
        self.evaluated_context = evaluate_structural_equations(
            self.scm_context["variables"],
            self.episode_noise,
            self.scm_context["interventions"],
            triggered_interactions=triggered_interactions
        )

        if not self.persistent_interventions:
            if action >= base_action_count and do_key is not None:
                # Reset the intervention after applying
                self.scm_context["interventions"][do_key] = None

        # Causal reward (if using causal R variable)
        causal_reward = self.evaluated_context.get(CAUSAL_REWARD_VAR_NAME, 0)
        
        # Set environment reward to 0 if not using env rewards
        if not self.use_env_rewards:
            env_reward = 0
        
        total_reward = self.alpha * env_reward + self.beta * causal_reward

        # Inject observable SCM variables into obs
        for var_name in self.observation_space.spaces:
            if var_name in self.evaluated_context:
                obs[var_name] = np.array([self.evaluated_context[var_name]], dtype=np.float32)

        info["evaluated_context"] = self.evaluated_context
        
        var_keys = self.scm_context["variables"].keys()
        context_str = ", ".join(
            f"{k}={round(float(v), 2)}"
            for k, v in self.evaluated_context.items()
            if k in var_keys
        )

        self.mission = f"SCM Vars: {context_str}\nStep: {self.step_count}\tAction: {action_name}\nReward: {total_reward:.2f}"

        return obs, total_reward, terminated, truncated, info
    
    def render(self):
        """
        Render the environment, including the grid and the mission description with the current evaluated SCM context.
        
        Arguments:
            - None. This method uses the current state of the environment and the evaluated SCM context to generate a visual representation of the grid and display relevant information about the mission, 
            including the values of the SCM variables, the current step, action taken, and reward obtained.
            
        Returns:
            - If render_mode is "human", this method renders the environment to the screen and returns None. 
            If render_mode is "rgb_array", this method returns an RGB array representing the rendered environment.
        
        """
        
        img = self.get_frame(self.highlight, self.tile_size, self.agent_pov)

        if self.render_mode == "human":
            img = np.transpose(img, axes=(1, 0, 2))
            if self.render_size is None:
                self.render_size = img.shape[:2]
            if self.window is None:
                pygame.init()
                pygame.display.init()
                self.window = pygame.display.set_mode(
                    (self.screen_size, self.screen_size)
                )
                pygame.display.set_caption("minigrid")
            if self.clock is None:
                self.clock = pygame.time.Clock()
            surf = pygame.surfarray.make_surface(img)

            # Create background with mission description
            offset = surf.get_size()[0] * 0.2 # Increased offset to 0.2 from 0.1 to accommodate more text at the bottom
            # offset = 32 if self.agent_pov else 64
            bg = pygame.Surface(
                (int(surf.get_size()[0] + offset), int(surf.get_size()[1] + offset))
            )
            bg.convert()
            bg.fill((255, 255, 255))
            bg.blit(surf, (offset / 2, 0))

            bg = pygame.transform.smoothscale(bg, (self.screen_size, self.screen_size))

            font_size = 22
            
            # text = self.mission
            # font = pygame.freetype.SysFont(pygame.font.get_default_font(), font_size)
            # text_rect = font.get_rect(text, size=font_size)
            # text_rect.center = bg.get_rect().center
            # text_rect.y = bg.get_height() - font_size * 1.5
            # font.render_to(bg, text_rect, text, size=font_size)
            
            '''Customised rendering of mission text to support line wrapping'''
            font = pygame.freetype.SysFont(pygame.font.get_default_font(), font_size)

            # Split mission into lines by newline or wrap long lines
            wrapped_lines = []
            for line in self.mission.split("\n"):
                wrapped_lines.extend(textwrap.wrap(line, width=50))  # Optional wrapping

            # Start near the bottom, stacked up
            line_height = font_size + 4
            start_y = bg.get_height() - line_height * len(wrapped_lines) - 10
            x_margin = 10

            for i, line in enumerate(wrapped_lines):
                font.render_to(
                    bg,
                    (x_margin, start_y + i * line_height),
                    line,
                    size=font_size,
                    fgcolor=(0, 0, 0)
                )
            '''End of custom rendering'''

            self.window.blit(bg, (0, 0))
            pygame.event.pump()
            self.clock.tick(self.metadata["render_fps"])
            pygame.display.flip()

        elif self.render_mode == "rgb_array":
            return img
    

# def main():
#     env = ScmMiniGridEnv(render_mode="human")

#     # enable manual control for testing
#     manual_control = ManualControl(env, seed=42)
#     manual_control.start()

    
# if __name__ == "__main__":
#     main()