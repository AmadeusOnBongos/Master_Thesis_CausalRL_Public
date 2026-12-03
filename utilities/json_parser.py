import json
from minigrid.core.constants import COLORS
from utilities.equation_evaluator import evaluate_structural_equations, sample_noise
from utilities.constants import (
    ALLOWED_INTERACTION_TRIGGERS, 
    ALLOWED_INTERTACTION_OBJECT_TYPES, 
    OBJECT_TYPE_INTERACTIONS, 
    ALLOWED_NOISE_DISTRIBUTIONS, 
    VAR_ATTRIBUTES, 
    MAP_ATTRIBUTES, 
    FIXED_MAP_ATTRIBUTES, 
    ALLOWED_BOX_CONTENTS, 
    SCM_ATTRIBUTES, 
    FORBIDDEN_VAR_NAMES,
    CAUSAL_REWARD_VAR_NAME
)

def parse_scm_json(scm_file_path, map_file_path):
    """
    Parses a Structural Causal Model (SCM) JSON file into a structured dictionary.

    Args:
        scm_file_path (str): Path to the SCM JSON file.
        map_file_path (str): Path to the map JSON file.

    Returns:
        dict: Parsed SCM model ready for environment construction.
    """
    
    scm_data = None
    with open(scm_file_path, 'r') as f:
        scm_data = json.load(f)

    map_data = None
    with open(map_file_path, 'r') as f:
        map_data = json.load(f)

    assert set(scm_data.keys()) == set(SCM_ATTRIBUTES), f'SCM JSON file must ONLY contain the following top-level attributes: {SCM_ATTRIBUTES}. Found: {list(scm_data.keys())}'

    variables = scm_data.get('variables', {})
    assert variables != {}, f'Variables missing in scm json file'
    assert CAUSAL_REWARD_VAR_NAME in variables, f'Causal reward variable "{CAUSAL_REWARD_VAR_NAME}" is missing in scm json file variables. Causal reward variable must be included in variables with name "{CAUSAL_REWARD_VAR_NAME}".'
    
    noise = scm_data.get('noise', {})
    assert noise != {}, f'Noise missing in scm json file'
    
    interventions = scm_data.get('interventions', {})
    assert interventions != {}, f'Interventions missing scm in json file'

    map = map_data.get('map', {})
    assert map != {}, f'Map missing in map json file'
    width = map.get('width', None)
    height = map.get('height', None)
    
    occupied_spaces = {}
    used_names = []
    
    local_vars = []

    for var_name, var_info in variables.items():
        assert var_name not in FORBIDDEN_VAR_NAMES, f"Variable name {var_name} is forbidden. Forbidden names are {FORBIDDEN_VAR_NAMES}."
        assert var_name not in used_names, f"Variable name {var_name} is duplicated. Variable names must be unique."
        used_names.append(var_name)
        
        assert isinstance(var_info, dict), f"Variable {var_name} info must be a dictionary."
        for key in var_info.keys():
            assert key in VAR_ATTRIBUTES, f"Variable {var_name} has an unrecognized attribute '{key}'. Recognized attributes are {VAR_ATTRIBUTES}."
        
        assert 'equation' in var_info and isinstance(var_info['equation'], str), f"Variable {var_name} missing equation or equation is not a string."
        
        assert 'observable' in var_info or isinstance(var_info['observable'], bool), f"Variable {var_name} missing observable info or observable is not a boolean."
        assert 'intervenable' in var_info or isinstance(var_info['intervenable'], bool), f"Variable {var_name} missing intervenable info or intervenable is not a boolean."
        
        if var_info['intervenable']:
            assert 'interventions' in var_info, f"intervenable variable {var_name} missing interventions info."
            assert isinstance(var_info['interventions'], dict), f"Variable {var_name} interventions must be a dictionary." 
            assert 'range' in var_info['interventions'], f"Variable {var_name} interventions missing range."
            intv_range = var_info['interventions'].get('range', None)
            assert isinstance(intv_range, list) and len(intv_range) == 2 and all(isinstance(x, (int, float)) for x in intv_range) and intv_range[0] < intv_range[1], f"Variable {var_name} interventions range must be a list of two numbers [min, max] with min < max."
        
        assert 'type' in var_info and isinstance(var_info['type'], str), f"Variable {var_name} missing type or type is not a string."
        if var_info['type'] not in ['local', 'global']:
            raise ValueError(f"Variable {var_name} has an unsupported type: {var_info['type']}. Supported types are 'local' and 'global'.")
        
        if var_info['type'] == 'local':
            assert 'spawn_pos' in var_info and (var_info['spawn_pos'] is None or (isinstance(var_info['spawn_pos'], list) and len(var_info['spawn_pos']) == 2 and all(isinstance(x, int) for x in var_info['spawn_pos']))), f"Local variable {var_name} missing spawn_pos or spawn_pos is not null or a list of two integers."
            if var_info['spawn_pos'] is not None:
                assert width is not None and height is not None, f'Map attributes width and height must be defined before defining spawn_pos for local variable {var_name}.'
                assert str(var_info['spawn_pos']) not in occupied_spaces, f'Local variable {var_name} spawn_pos {var_info["spawn_pos"]} overlaps with another object: {occupied_spaces[str(var_info["spawn_pos"])]}.'
                assert var_info['spawn_pos'][0] >= 1 and var_info['spawn_pos'][0] < width - 1, f'Local variable {var_name} spawn_pos x-coordinate must be in [1, {width-2}]. Boundary walls occupy outermost cells.'
                assert var_info['spawn_pos'][1] >= 1 and var_info['spawn_pos'][1] < height - 1, f'Local variable {var_name} spawn_pos y-coordinate must be in [1, {height-2}]. Boundary walls occupy outermost cells.'
                occupied_spaces[str(var_info['spawn_pos'])] = "var_" + var_name
            
            assert 'instances' in var_info, f"Local variable {var_name} missing instances info."
            assert isinstance(var_info['instances'], int) and var_info['instances'] > 0, f"Local variable {var_name} must have a positive integer number of instances."
            if var_info['instances'] > 1:
                assert var_info['spawn_pos'] is None, f"Local variable {var_name} has multiple instances, so spawn_pos must be set to null in json."
            
            assert 'object_type' in var_info, f"Local variable {var_name} missing object type."
            if var_info['object_type'] not in ALLOWED_INTERTACTION_OBJECT_TYPES:
                raise ValueError(f"Local variable {var_name} has an unsupported object type: {var_info['object_type']}. Supported types are 'Door', 'Key', 'Box', and 'Ball'")
            if var_info['object_type'] == 'Door':
                assert 'is_locked' in var_info and isinstance(var_info['is_locked'], bool), f"Local variable {var_name} of object type Door must have a boolean is_locked attribute."
            if var_info['object_type'] == 'Box':
                assert 'contains' in var_info, f"Local variable {var_name} of object type Box must have a contains attribute."
                assert var_info['contains'] in [None] or isinstance(var_info['contains'], dict), f"Local variable {var_name} Box has an unsupported contains type: {var_info['contains']}. Supported types are dict and null."
                contained_object = var_info['contains']
                if contained_object is not None:
                    assert 'type' in contained_object, f"Local variable {var_name} Box with a contained object must have a type attribute for the contained object."
                    assert contained_object['type'] in ALLOWED_BOX_CONTENTS, f"Local variable {var_name} Box can only contain the following object types: {ALLOWED_BOX_CONTENTS}."
                    assert 'color' in contained_object, f"Local variable {var_name} Box must have a color attribute for the contained object."
                    assert contained_object['color'] in COLORS, f"Local variable {var_name} Box has an unsupported color for the contained object: {contained_object['color']}. Supported colors are {list(COLORS.keys())}."
            
            assert 'color' in var_info, f"Local variable {var_name} missing color."
            if var_info['color'] not in COLORS:
                raise ValueError(f"Local variable {var_name} has an unsupported color: {var_info['color']}. Supported colors are {list(COLORS.keys())}.")
            
            assert 'interaction' in var_info and isinstance(var_info['interaction'], dict), f"Local variable {var_name} missing interaction info or interaction is not a dictionary."
            int_var = var_info['interaction']
            assert 'trigger' in int_var and isinstance(int_var['trigger'], str), f"Local variable {var_name} interaction missing trigger or trigger is not a string."
            if int_var['trigger'] not in ALLOWED_INTERACTION_TRIGGERS:
                raise ValueError(f"Local variable {var_name} has an unsupported interaction trigger: {int_var['trigger']}. Supported triggers are 'toggle', 'pickup','drop', and view.")
            assert 'effect' in int_var, f"Local variable {var_name} missing effect equation in interaction object."
            int_var['active'] = False
            for int_obj_type in OBJECT_TYPE_INTERACTIONS:
                if var_info['object_type'] == int_obj_type:
                    if int_var['trigger'] not in OBJECT_TYPE_INTERACTIONS[int_obj_type]:
                        raise ValueError(f"Local variable {var_name} has an unsupported interaction trigger: {int_var['trigger']} for object type {int_obj_type}. Supported triggers are {OBJECT_TYPE_INTERACTIONS[int_obj_type]}.")      
            
            assert 'spawn_dependency' in var_info or var_info['spawn_dependency'] is None, f'Variable {var_name} missing spawn_dependency info. If no spawn_dependency exists, set spawn_dependency to null.'
            if var_info['spawn_dependency'] is not None:
                assert var_info['spawn_pos'] is None, f'Variable {var_name} has spawn_dependency defined, so spawn_pos must be set to null in json.'
                assert isinstance(var_info['spawn_dependency'], dict), f'Variable {var_name} spawn_dependency must be a dictionary.'
                assert 'with' in var_info['spawn_dependency'], f'Variable {var_name} spawn_dependency missing "with" field.'
                assert var_info['spawn_dependency']['with'] in local_vars, f'Variable {var_name} spawn_dependency "with" field must reference a local variable defined before it in JSON.'
                corr_with = var_info['spawn_dependency']['with']
                assert variables[corr_with]['instances'] == var_info['instances'], f'Variable {var_name} spawn_dependency "with" field must reference a local variable with the same number of instances.'
                
                assert 'vicinity' in var_info['spawn_dependency'], f'Variable {var_name} spawn_dependency missing "vicinity" field.'
                vicinity = var_info['spawn_dependency'].get('vicinity', None)
                assert vicinity is not None and isinstance(vicinity, int) and 4 > vicinity > 0, f'Variable {var_name} spawn_dependency vicinity must be a positive integer between 1 and 3.'
                
            local_vars.append(var_name)
            
                
    for noise_var, noise_info in noise.items():
        assert 'distribution' in noise_info, f"Noise {noise_var} missing distribution info."
        assert noise_info['distribution'] in ALLOWED_NOISE_DISTRIBUTIONS, f"Noise {noise_var} has an unsupported distribution: {noise_info['distribution']}. Supported distributions are {ALLOWED_NOISE_DISTRIBUTIONS}."
        if noise_info['distribution'] == 'constant':
            assert 'value' in noise_info, f'Noise {noise_var} is of a constant distribution, but is missing value.'
        elif noise_info['distribution'] == 'normal':
            assert 'mean' in noise_info, f'Noise {noise_var} is of a normal distribution, but is missing mean.'
            assert 'std' in noise_info, f'Noise {noise_var} is of a normal distribution, but is missing std (standard deviation).'
        elif noise_info['distribution'] == 'uniform':
            assert 'high' in noise_info, f'Noise {noise_var} is of a uniform distribution, but is missing high value (upper bound).'
            assert 'low' in noise_info, f'Noise {noise_var} is of a uniform distribution, but is missing low value (lower bound).'
    
    assert len(interventions) == len(variables), f'Number of interventions must match number of variables.'
    allowed_intv_keys = ['do_' + var_name for var_name in variables.keys()]
    for intv_key, intv_value in interventions.items():
        assert intv_key in allowed_intv_keys, f'Intervention key {intv_key} is not recognized. Recognized intervention keys are {allowed_intv_keys}.'
        var_name = intv_key[3:]  # remove 'do_' prefix
        var_info = variables[var_name]
        if var_info['intervenable']:
            if intv_value is not None:
                assert isinstance(intv_value, (int, float)), f'Intervention value for {intv_key} must be a number (int or float) or null.'
                intv_range = var_info['interventions']['range']
                assert intv_value >= intv_range[0] and intv_value <= intv_range[1], f'Intervention value for {intv_key} must be within the range {intv_range}.'
        else:
            assert intv_value is None, f'Intervention value for unintervenable variable {intv_key} must be null.'
        
    
    for map_attr in map:
        assert map_attr in MAP_ATTRIBUTES, f'Map attribute {map_attr} is not recognized. Recognized attributes are {MAP_ATTRIBUTES}.'
        for attr in FIXED_MAP_ATTRIBUTES:
            assert attr in map, f'Map attribute {attr} is missing in map json file. Required map attributes are {FIXED_MAP_ATTRIBUTES}.'
        
        if map_attr == 'width' or map_attr == 'height':
            assert isinstance(map[map_attr], int) and map[map_attr] > 0, f'Map attribute {map_attr} must be a positive integer.'
        
        if map_attr == 'agent_start_dir':
            assert isinstance(map[map_attr], int) and map[map_attr] in [0, 1, 2, 3], f'Map attribute {map_attr} must be an integer in [0, 1, 2, 3].'
        if map_attr == 'agent_view_size':
            assert isinstance(map[map_attr], int) and min(width, height) > map[map_attr] >= 7 and map[map_attr] % 2 == 1, f'Map attribute {map_attr} must be an odd integer >=7 and less than min(width, height).'
        
        if map_attr == 'agent_start_pos' or map_attr == 'goal_pos':
            assert width is not None and height is not None, f'Map attributes width and height must be defined before defining agent_start_pos or goal_pos.'
            assert isinstance(map[map_attr], list) and len(map[map_attr]) == 2, f'Map attribute {map_attr} must be a list of two integers.'
            assert map[map_attr][0] >= 1 and map[map_attr][0] < width - 1, f'Map attribute {map_attr} x-coordinate must be in [1, {width-2}]. Boundary walls occupy outermost cells.'
            assert map[map_attr][1] >= 1 and map[map_attr][1] < height - 1, f'Map attribute {map_attr} y-coordinate must be in [1, {height-2}]. Boundary walls occupy outermost cells.'
            assert str(map[map_attr]) not in occupied_spaces, f'Map attribute {map_attr} at position {map[map_attr]} overlaps with another object: {occupied_spaces[str(map[map_attr])]}.'
            occupied_spaces[str(map[map_attr])] = map_attr
        
        if map_attr == 'walls':
            assert isinstance(map[map_attr], list), f'Map attribute {map_attr} must be a list of wall positions.'
            for wall in map[map_attr]:
                assert isinstance(wall, list) and len(wall) == 2, f'Each wall position in {map_attr} must be a list of two integers.'
                assert width is not None and height is not None, f'Map attributes width and height must be defined before defining walls.'
                assert wall[0] >= 1 and wall[0] < width - 1, f'Wall x-coordinate must be in [1, {width-2}]. Boundary walls occupy outermost cells.'
                assert wall[1] >= 1 and wall[1] < height - 1, f'Wall y-coordinate must be in [1, {height-2}]. Boundary walls occupy outermost cells.'
                assert str(wall) not in occupied_spaces, f'Wall at position {wall} overlaps with another object: {occupied_spaces[str(wall)]}.'
                occupied_spaces[str(wall)] = 'wall_' + str(wall)
        
        if map_attr == 'random_obstacles':
            assert isinstance(map[map_attr], dict), f'Map attribute {map_attr} must be a dict.'
            assert 'color' in map[map_attr] and isinstance(map[map_attr]['color'], str), f'Map attribute {map_attr} must have a string color attribute.'
            assert map[map_attr]['color'] in COLORS, f'Map attribute {map_attr} has an unsupported color: {obj["color"]}. Supported colors are {list(COLORS.keys())}.'
            assert 'amount' in map[map_attr] and isinstance(map[map_attr]['amount'], int) and map[map_attr]['amount'] > 0, f'Map attribute {map_attr} must have a non-zero positive integer amount attribute.'
        
        if map_attr == 'fixed_objects':
            assert isinstance(map[map_attr], list), f'Map attribute {map_attr} must be a list of objects.'
            for obj in map[map_attr]:
                assert 'type' in obj, f'Fixed object missing type.'
                assert obj['type'] in ALLOWED_INTERTACTION_OBJECT_TYPES, f'Fixed object has an unsupported type: {obj["type"]}. Supported types are {ALLOWED_INTERTACTION_OBJECT_TYPES}.'
                assert 'color' in obj, f'Fixed object missing color.'
                assert obj['color'] in COLORS, f'Fixed object has an unsupported color: {obj["color"]}. Supported colors are {list(COLORS.keys())}.'
                
                assert 'position' in obj, f'Fixed object missing position.'
                assert ((isinstance(obj['position'], list) and len(obj['position']) == 2) or obj['position'] == None), f'Fixed object position must be a list of two integers or null.'
                if obj['position'] is None and obj['type'] == 'Door':
                    raise ValueError(f'Fixed object of type Door cannot have a null position.')
                if obj['position'] is not None:
                    assert width is not None and height is not None, f'Map attributes width and height must be defined before defining fixed object positions.'
                    assert obj['position'][0] >= 1 and obj['position'][0] < width - 1, f'Fixed object x-coordinate must be in [1, {width-2}]. Boundary walls occupy outermost cells.'
                    assert obj['position'][1] >= 1 and obj['position'][1] < height - 1, f'Fixed object y-coordinate must be in [1, {height-2}]. Boundary walls occupy outermost cells.'
                    assert str(obj['position']) not in occupied_spaces, f'Fixed object at position {obj["position"]} overlaps with another object: {occupied_spaces[str(obj["position"])]}.'
                    occupied_spaces[str(obj['position'])] = f'fixed_object_{obj["type"]}_{obj["color"]}_{obj["position"]}'
                
                if obj['type'] == 'Door':
                    assert 'is_locked' in obj and isinstance(obj['is_locked'], bool), f'Fixed object of type Door must have a boolean is_locked attribute.'
                if obj['type'] == 'Box':
                    assert 'contains' in obj, f'Fixed object of type Box must have a contains attribute.'
                    assert obj['contains'] in [None] or isinstance(obj['contains'], dict), f'Fixed object Box has an unsupported contains type: {obj["contains"]}. Supported types are dict and null.'
                    contained_object = obj['contains']
                    if contained_object is not None:
                        assert 'type' in contained_object, f'Fixed object Box with a contained object must have a type attribute for the contained object.'
                        assert contained_object['type'] in ALLOWED_BOX_CONTENTS, f'Fixed object Box can only contain the following object types: {ALLOWED_BOX_CONTENTS}.'
                        assert 'color' in contained_object, f'Fixed object Box must have a color attribute for the contained object.'
                        assert contained_object['color'] in COLORS, f'Fixed object Box has an unsupported color for the contained object: {contained_object["color"]}. Supported colors are {list(COLORS.keys())}.'

    try:
        episode_noise = {}
        for noise_var, spec in noise.items():
            episode_noise[noise_var] = sample_noise(spec)
        context = evaluate_structural_equations(variables, episode_noise, interventions)
    except Exception as e:
        raise ValueError(f"Error running dry run for evaluating structural equations. Make sure the equations are resolvable with python and numpy. Error: {e}")
    
    scm = {
        "variables": variables,
        "noise": noise,
        "interventions": interventions,
        "map": map
    }

    return scm
