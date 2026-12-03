import argparse
import os
import json
import gymnasium as gym
from minigrid.wrappers import ImgObsWrapper
from stable_baselines3 import PPO, SAC, A2C, DQN
from environments.ScmMiniGridEnv import ScmMiniGridEnv
from utilities.json_parser import parse_scm_json
from models.CustomObsWrapper import CustomObsWrapper
from minigrid.wrappers import RGBImgPartialObsWrapper, RGBImgObsWrapper
import time
import pygame

def main():
    default_model_dir = "training_results\SCM_rewardShaping_control_MAP_smallKeyDoor_ALG_PPO\\2026-03-09_04-04-06_465779"
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default=default_model_dir, help="Base directory where trained models are saved")
    parser.add_argument("--step_delay", type=float, default=0, help="Delay between steps in seconds for rendering")
    args = parser.parse_args()
    
   
    # Load args from json file
    saved_args = None
    args_file = os.path.join(args.model_dir, "args.json")
    # Check if args.json exists
    if not os.path.isfile(args_file):
        raise FileNotFoundError(f"args.json not found in {args_file}. Make sure to include the args.json file when specifying the model_dir.")
    with open(args_file, "r") as f:
        saved_args = json.load(f)
    # Update args with saved args (except for model_dir and step_delay which are only relevant for this demo script)
    for k, v in saved_args.items():
        if k not in ["model_dir", "step_delay"]:
            setattr(args, k, v)
    
    # Load your SCM and environment
    scm = parse_scm_json(args.scm_json, args.map_json)
    env = ScmMiniGridEnv(scm, render_mode="human", use_env_rewards=args.use_env_rewards, max_steps = args.max_steps_per_episode)
    if args.partially_observable:
        env = RGBImgPartialObsWrapper(env)
    else:
        env = RGBImgObsWrapper(env)
    env = CustomObsWrapper(env)

    # Load the trained model
    model_path = os.path.join(args.model_dir, "saved_model_" + args.algorithm + ".zip")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Trained model not found at {model_path}. Make sure to specify the correct model_dir and that the model was saved properly.")
    
    model = None
    if args.algorithm == "PPO":
        model = PPO.load(model_path, env=env)
    elif args.algorithm == "SAC":
        model = SAC.load(model_path, env=env)
    elif args.algorithm == "A2C":
        model = A2C.load(model_path, env=env)
    # elif args.algorithm == "DQN":
    #     model = DQN.load(model_path, env=env)
    else:
        raise ValueError(f"Unsupported algorithm: {args.algorithm}")

    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        env.render()  # Shows the environment window
        if(args.step_delay > 0):
            time.sleep(args.step_delay)  # Delay for rendering

    # Keep the window open until the user closes it
    print("Episode finished. Close the window to exit.")
    while True:
        env.render()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise KeyboardInterrupt
        time.sleep(0.1)
        
    env.close()

if __name__ == "__main__":
    main()

