from utilities.json_parser import parse_scm_json
from utilities.CustomManualControl import CustomManualControl
from environments.ScmMiniGridEnv import ScmMiniGridEnv
import argparse

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--scm_json", type=str, default="sample_json/scm/observable/intervenable.json", help="Path to SCM JSON file")
    parser.add_argument("--map_json", type=str, default="sample_json/maps/walls/smallWalls.json", help="Path to map JSON file")
    parser.add_argument("--use_env_rewards", action='store_true', default=True, help="Use environment rewards in addition to causal rewards")
    args = parser.parse_args()
    
    scm = parse_scm_json(args.scm_json, args.map_json)
    
    env = ScmMiniGridEnv(scm, render_mode="human", use_env_rewards=args.use_env_rewards)

    # enable manual control for testing
    manual_control = CustomManualControl(env, seed=42, allow_param_input=True)
    manual_control.start()
    