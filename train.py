import argparse
import os
import csv
import json
from utilities.json_parser import parse_scm_json
from utilities.equation_evaluator import evaluate_structural_equations
from environments.ScmMiniGridEnv import ScmMiniGridEnv
from models.feature_extractor import CnnFeaturesExtractor
from models.CustomObsWrapper import CustomObsWrapper
from models.CustomCombinedExtractor import CustomCombinedExtractor
from stable_baselines3.common.torch_layers import CombinedExtractor

import gymnasium as gym
from minigrid.wrappers import RGBImgPartialObsWrapper, RGBImgObsWrapper
from stable_baselines3 import PPO, SAC, A2C, DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from datetime import datetime

class StatsCallback(BaseCallback):
    def __init__(self, log_path, verbose=0):
        super().__init__(verbose)
        self.log_path = log_path
        self.episode_rewards = []
        self.episode_lengths = []
        self.entropies = []
        self.policy_losses = []

    def _on_step(self) -> bool:
        if self.locals.get("dones") is not None:
            for done, reward, info in zip(self.locals["dones"], self.locals["rewards"], self.locals["infos"]):
                if done:
                    self.episode_rewards.append(info.get("episode", {}).get("r", reward))
                    self.episode_lengths.append(info.get("episode", {}).get("l", 0))
        
        # Log entropy and losses from the model's logger
        if self.num_timesteps % 1000 == 0:
            if hasattr(self.model, 'logger') and self.model.logger.name_to_value:
                entropy = self.model.logger.name_to_value.get("train/entropy_loss", None)
                policy_loss = self.model.logger.name_to_value.get("train/policy_loss", None)
                if entropy is not None:
                    self.entropies.append((self.num_timesteps, entropy))
                if policy_loss is not None:
                    self.policy_losses.append((self.num_timesteps, policy_loss))
        
        return True

    def _on_training_end(self) -> None:
        with open(self.log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["episode_reward", "episode_length"])
            for r, l in zip(self.episode_rewards, self.episode_lengths):
                writer.writerow([r, l])
        
        # Save entropy and losses too
        entropy_path = self.log_path.replace("training_stats.csv", "entropy_log.csv")
        with open(entropy_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestep", "entropy"])
            for step, ent in self.entropies:
                writer.writerow([step, ent])
        
        loss_path = self.log_path.replace("training_stats.csv", "policy_loss_log.csv")
        with open(loss_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestep", "policy_loss"])
            for step, loss in self.policy_losses:
                writer.writerow([step, loss])

def get_next_run_dir(base_dir, experiment_name=None):
    os.makedirs(base_dir, exist_ok=True)
    
    if experiment_name:
        base_dir = os.path.join(base_dir, experiment_name)
        os.makedirs(base_dir, exist_ok=True)
    
    # Format: YYYY-MM-DD_HH-MM-SS_ffffff
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    run_dir = os.path.join(base_dir, timestamp)
    
    os.makedirs(run_dir, exist_ok=True)
    return run_dir

def extract_exp_name(scm_path, map_path, algorithm):
    # Extract the folder name (reward_shaped) and file stem (keyDoor)
    scm_folder = os.path.basename(os.path.dirname(scm_path))
    scm_file = os.path.splitext(os.path.basename(scm_path))[0]

    # Extract the file stem for the map (small_empty)
    map_file = os.path.splitext(os.path.basename(map_path))[0]

    return f"SCM_{scm_folder}_{scm_file}_MAP_{map_file}_ALG_{algorithm}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_name", type=str, default=None, help="Optional name for the experiment (used as a subfolder in save_dir)")
    parser.add_argument("--scm_json", type=str, default="sample_json/scm/rewardShaped/keyDoor.json", help="Path to SCM JSON file")
    parser.add_argument("--map_json", type=str, default="sample_json/maps/empty/smallEmpty.json", help="Path to map JSON file")
    parser.add_argument("--timesteps", type=int, default=2000, help="Number of training timesteps")
    parser.add_argument("--use_env_rewards", type=bool, default=True, help="Use environment rewards in addition to causal rewards")
    parser.add_argument("--partially_observable", type=bool, default=True, help="Whether to use partially observable observations (default: False)")
    parser.add_argument("--training_snapshots", type=int, default=4, help="Save model snapshots and training videos N times during training (e.g. 5 will save every 20 percent of training)")
    parser.add_argument("--save_dir", type=str, default="training_results/", help="Directory to save training results")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor for training")
    parser.add_argument("--algorithm", type=str, default="PPO", help="RL Algorithm to use (default: PPO)")
    parser.add_argument("--max_steps_per_episode", type=int, default=100, help="Maximum steps per episode before termination")
    # parser.add_argument("--ent_coef", type=float, default=0.01, help="Entropy coefficient for training (if applicable)")
    # parser.add_argument("--learning_rate", type=float, default=3e-4, help="Learning rate for training")
    # parser.add_argument("--batch_size", type=int, default=64, help="Batch size for training")
    # parser.add_argument("--n_epochs", type=int, default=10, help="Number of epochs for training")
    args = parser.parse_args()
    
    # Extract experiment name
    if args.experiment_name:
        exp_name = args.experiment_name
    else:
        exp_name = extract_exp_name(args.scm_json, args.map_json, args.algorithm)
    
    # Get next run directory
    run_dir = get_next_run_dir(args.save_dir, experiment_name=exp_name)
    
    # Save arguments to a text file
    args_file = os.path.join(run_dir, "args.json")
    with open(args_file, "w") as f:
        json.dump(vars(args), f, indent=2)
    
    # Update all save paths to be inside run_dir
    model_path = os.path.join(run_dir, "saved_model_" + args.algorithm)
    log_path = os.path.join(run_dir, "training_stats.csv")

    scm = parse_scm_json(args.scm_json, args.map_json)
    # variables = scm["variables"]
    # noise = scm["noise"]
    # interventions = scm["interventions"]
    # context = evaluate_structural_equations(variables, noise, interventions)

    policy_kwargs = dict(
        features_extractor_class=CombinedExtractor
    )

    env = ScmMiniGridEnv(scm, render_mode="rgb_array", use_env_rewards=args.use_env_rewards, max_steps=args.max_steps_per_episode)
    if args.partially_observable:
        env = RGBImgPartialObsWrapper(env)
    else:
        env = RGBImgObsWrapper(env)
    env = CustomObsWrapper(env)
    
    stats_callback = StatsCallback(log_path=log_path)
    
    eval_callback = EvalCallback(
        env,
        best_model_save_path=os.path.join(run_dir, "best_model"),
        log_path=os.path.join(run_dir, "eval_logs"),
        eval_freq=25000,  # Evaluate every 25000 steps
        n_eval_episodes=10,  # Run 10 episodes per evaluation
        deterministic=True,
        render=False,
        verbose=1
    )
    
    callback = [stats_callback, eval_callback]
    
    # Record videos of the training episodes and save model checkpoints at regular intervals if training_snapshots > 0
    if(args.training_snapshots > 0):
        video_folder = os.path.join(run_dir, "training_checkpoints")
        os.makedirs(video_folder, exist_ok=True)
        videos_every_n_step = int(max(1, args.timesteps // args.training_snapshots))
        env = gym.wrappers.RecordVideo(env, video_folder=video_folder, step_trigger=lambda e: e % videos_every_n_step == 0)
        checkpoint_callback = CheckpointCallback(save_freq=videos_every_n_step, save_path=video_folder, name_prefix="saved_model")
        callback = [stats_callback, eval_callback, checkpoint_callback]

    tb_log_dir = os.path.join(run_dir, "tb")
    model = None
    
    if args.algorithm == "PPO":
        model = PPO("MultiInputPolicy", env, policy_kwargs=policy_kwargs, verbose=1, tensorboard_log=tb_log_dir, gamma=args.gamma)
    elif args.algorithm == "SAC":
        model = SAC("MultiInputPolicy", env, policy_kwargs=policy_kwargs, verbose=1, tensorboard_log=tb_log_dir, gamma=args.gamma)
    elif args.algorithm == "A2C":
        model = A2C("MultiInputPolicy", env, policy_kwargs=policy_kwargs, verbose=1, tensorboard_log=tb_log_dir, gamma=args.gamma)
    # elif args.algorithm == "DQN":
    #     model_path = args.model_path + "_dqn"
    #     model = DQN("MultiInputPolicy", env, policy_kwargs=policy_kwargs, verbose=1, tensorboard_log=tb_log_dir, gamma=args.gamma)
    else:
        raise ValueError(f"Unsupported algorithm: {args.algorithm}")

    model.learn(total_timesteps=args.timesteps, callback=callback)

    model.save(model_path)
    print(f"Model saved to {model_path}")
    print(f"Training stats saved to {log_path}")

if __name__ == "__main__":
    main()