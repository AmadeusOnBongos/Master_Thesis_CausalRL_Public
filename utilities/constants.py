ALLOWED_INTERACTION_TRIGGERS = ['toggle', 'pickup', 'view']

ALLOWED_INTERTACTION_OBJECT_TYPES = ['Door', 'Key', 'Box', 'Ball', 'Goal']

ALLOWED_BOX_CONTENTS = ['Key', 'Ball']

OBJECT_TYPE_INTERACTIONS = {
    'Door': ['toggle', 'view'],
    'Key': ['pickup', 'view'],
    'Box': ['pickup', 'toggle', 'view'],
    'Ball': ['pickup', 'view'],
    'Goal': ['view']
}

ALLOWED_NOISE_DISTRIBUTIONS = ['constant', 'normal', 'uniform']

MAP_ATTRIBUTES = ['width', 'height', 'agent_start_pos', 'agent_start_dir', 'agent_view_size', 'goal_pos', 'walls', 'fixed_objects', 'random_obstacles']

FIXED_MAP_ATTRIBUTES = ['width', 'height', 'agent_start_pos', 'agent_start_dir', 'agent_view_size']

VAR_ATTRIBUTES = ["equation", "observable", "intervenable", "interventions", "type", "spawn_pos","object_type", "is_locked", "contains", "color", "instances", "interaction", "spawn_dependency"]

SCM_ATTRIBUTES = ['variables', 'noise', 'interventions']

FORBIDDEN_VAR_NAMES = ['image', 'mission', 'direction']

CAUSAL_REWARD_VAR_NAME = "R"