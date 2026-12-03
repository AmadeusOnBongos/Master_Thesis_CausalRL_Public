from minigrid.manual_control import ManualControl
from minigrid.core.actions import Actions
import tkinter as tk
from tkinter import simpledialog, Tk

class CustomManualControl(ManualControl):
    """
    Manual control with support for custom actions defined in the environment's custom_actions_map.
    Custom actions can be triggered by pressing keys 0-9 for the first 10 custom actions, and keys [0-9] (numpad) for the next 10 custom actions if there are more than 10. 
    When a custom action key is pressed, the user is prompted to enter a parameter value for the intervention associated with that action. 
    The parameter value can be left empty to indicate a NULL intervention.
    """
    
    def __init__(self, env, seed=None, allow_param_input=False):
        """
        Initializes the CustomManualControl with the given environment and seed. 
        Also takes an optional argument to allow parameter input for custom actions.
        
        Arguments:
            - env: The environment to control, which should have a custom_actions_map attribute defining the custom actions available.
            - seed: An optional random seed for reproducibility.
            - allow_param_input: A boolean flag indicating whether to prompt the user for parameter input when a custom action is triggered. 
            If True, the user will be prompted to enter a parameter value for the intervention associated with the custom action. 
            If False, custom actions will be triggered without any parameter input (treated as NULL interventions).
        
        Returns:
            - None. This method initializes the manual control interface and sets up the key mappings for both standard and custom actions. 
            The user can then interact with the environment using the keyboard, and if allow_param_input is True, they will be prompted for parameters when triggering custom actions.
        
        """
        
        super().__init__(env, seed)
        self.custom_actions_map = env.custom_actions_map
        self.allow_param_input = allow_param_input
        # Assert that custom actions map has less than 10 actions
        assert len(self.custom_actions_map) < 20, "Too many custom actions. Must be less than 20."
        
    def key_handler(self, event):
        """
        Handles key press events to control the agent in the environment.
        Maps specific keys to standard actions, and also supports custom actions defined in the environment's custom_actions_map.
        If allow_param_input is True, prompts the user for a parameter value when a custom action is triggered.
        
        Arguments:
            - event: The key press event triggered by the user. This event contains information about which key was pressed.
        
        Returns:
            - None. This method processes the key press event, determines the corresponding action (standard or custom), and then calls the step function to execute that action in the environment. 
            If a custom action is triggered and allow_param_input is True, it also handles prompting the user for a parameter value and passing that to the step function.
        
        """
        key: str = event.key
        print("pressed", key)

        if key == "escape":
            self.env.close()
            return
        if key == "backspace":
            self.reset()
            return

        key_to_action = {
            "left": Actions.left,
            "right": Actions.right,
            "up": Actions.forward,
            "space": Actions.toggle,
            "pageup": Actions.pickup,
            "pagedown": Actions.drop,
            "tab": Actions.pickup,
            "left shift": Actions.drop,
            "enter": Actions.done,
        }
        
        # Custom key mappings for custom actions
        len_custom_actions = len(self.custom_actions_map)
        if(len_custom_actions > 0):
            custom_action_keys = list(self.custom_actions_map)
            for i in range(10):
                # Break if we exceed the number of custom actions
                if(i >= len_custom_actions):
                    break
                
                # Map custom actions to keys 0 to 9 (top row of keyboard)
                key_to_action[str(i)] = custom_action_keys[i]
                
            if(len_custom_actions > 9 and len_custom_actions <= 20):
                for i in range(10, 20):
                    # Break if we exceed the number of custom actions
                    if(i >= len_custom_actions):
                        break
                    
                    # Map custom actions to numpad keys 0 to 9 (right-most end of keyboard)
                    key_to_action["[" + str(i - 10) + "]"] = custom_action_keys[i]
        
        if self.allow_param_input:
            if key in key_to_action.keys():
                action = key_to_action[key]

                # If this is a custom SCM action, prompt the user for a parameter
                if action in self.custom_actions_map:
                    # Try tkinter popup first, fallback to console input
                    prompt_text = "Enter parameter in variable range for intervention (leave empty for NULL / remove intervention):"
                    # Try to include variable name and range if available
                    try:
                        var_name = self.env.custom_actions_map[action]
                        var_info = self.env.scm_context["variables"].get(var_name, {})
                        intr = var_info.get("interventions", {})
                        intv_range = intr.get("range", None)
                        if intv_range is not None:
                            prompt_text += f"\nVar '{var_name}'. Enter parameter in range {intv_range} or leave empty for NULL: "
                        else:
                            prompt_text += f"\nVar '{var_name}'. No range specified. Enter numeric parameter in range [0, 1] or leave empty for NULL: "
                    except Exception:
                        pass

                    param_val = None
                    try:
                        root = Tk()
                        root.withdraw()
                        user_input = simpledialog.askstring("Intervention parameter", prompt_text, parent=root)
                        root.destroy()
                        # treat empty string or cancelled dialog as null
                        if user_input is None or user_input.strip() == "":
                            param_val = None
                            print(prompt_text + "\nUser entered NULL parameter.")
                        else:
                            try:
                                p = float(user_input.strip())
                                
                                # clamp to range if available
                                if intv_range is not None:
                                    if p < intv_range[0]:
                                        p = intv_range[0]
                                    elif p > intv_range[1]:
                                        p = intv_range[1]
                                
                                    # no need to scale for internal representation, 
                                    # because scaling and rescaling can change the actual value inputted for testing
                                    # p = (p - intv_range[0]) / (intv_range[1] - intv_range[0])

                                # if no range specified, clamp to [0, 1]
                                else:
                                    if p < 0.0:
                                        p = 0.0
                                    elif p > 1.0:
                                        p = 1.0
                                
                                param_val = p
                                print(prompt_text + f"\nUser entered {float(user_input.strip())}, interpreted as {param_val} after clamping/scaling.")
                            
                            except ValueError:
                                print("Invalid numeric input, ignoring parameter (treated as NULL).")
                                param_val = None
                    
                    except Exception:
                        # Fallback: console input
                        try:
                            user_input = input(prompt_text)
                            if user_input is None or user_input.strip() == "":
                                param_val = None
                            else:
                                p = float(user_input.strip())
                                
                                # clamp to range if available
                                if intv_range is not None:
                                    if p < intv_range[0]:
                                        p = intv_range[0]
                                    elif p > intv_range[1]:
                                        p = intv_range[1]
                                    
                                    # then scale to [0, 1] for internal representation
                                    p = (p - intv_range[0]) / (intv_range[1] - intv_range[0])
                                
                                # if no range specified, clamp to [0, 1]
                                else:
                                    if p < 0.0:
                                        p = 0.0
                                    elif p > 1.0:
                                        p = 1.0
                                
                                param_val = p
                        
                        except Exception:
                            print("No valid input received; using NULL parameter.")
                            param_val = None

                    # Call step with param if provided, otherwise call with action only
                    if param_val is None:
                        self.step((action, None))
                    else:
                        self.step((action, param_val))
                else:
                    self.step((action, None))
            else:
                print(key)

        
        else:
            if key in key_to_action.keys():
                action = key_to_action[key]
                self.step(action)
            else:
                print(key)