@echo off

REM This batch file starts multiple training instances with different SCM and map configurations.

REM Causal Dynamics
@REM start cmd /k "title ALGO_ppo_SCM_causalDynamics_keyDoor_MAP_empty_smallEmpty && call venv\Scripts\activate && python train.py --scm_json sample_json/scm/causalDynamics/keyDoor.json --map_json sample_json/maps/empty/smallEmpty.json --timesteps 1000000 --algorithm PPO --max_steps_per_episode 400 --experiment_name causalDynamics_keyDoor"
@REM timeout /t 2 /nobreak
@REM start cmd /k "title ALGO_ppo_SCM_causalDynamics_resources_MAP_empty_largeEmpty && call venv\Scripts\activate && python train.py --scm_json sample_json/scm/causalDynamics/resources.json --map_json sample_json/maps/empty/largeEmpty.json --timesteps 1000000 --algorithm PPO --max_steps_per_episode 400 --experiment_name causalDynamics_resources_longerTraining --partially_observable False --save_dir training_results/fully_observable/"
@REM timeout /t 2 /nobreak


REM -------------------------------------------------------------------------------------------------------------------


REM Correlation
@REM start cmd /k "title ALGO_ppo_SCM_correlation_graph_MAP_empty_largeEmpty && call venv\Scripts\activate && python train.py --scm_json sample_json/scm/correlation/graph.json --map_json sample_json/maps/empty/largeEmpty.json --timesteps 1000000 --algorithm PPO --max_steps_per_episode 400 --experiment_name correlation_graph_longerTraining --partially_observable False --save_dir training_results/fully_observable/"
@REM timeout /t 2 /nobreak
@REM start cmd /k "title ALGO_ppo_SCM_correlation_local_MAP_empty_largeEmpty && call venv\Scripts\activate && python train.py --scm_json sample_json/scm/correlation/local.json --map_json sample_json/maps/empty/largeEmpty.json --timesteps 1000000 --algorithm PPO --max_steps_per_episode 400 --experiment_name correlation_local_longerTraining --partially_observable False --save_dir training_results/fully_observable/"
@REM timeout /t 2 /nobreak

@REM start cmd /k "title ALGO_ppo_SCM_correlation_graph_MAP_empty_largeEmpty && call venv\Scripts\activate && python train.py --scm_json sample_json/scm/correlation/graph.json --map_json sample_json/maps/empty/largeEmpty.json --timesteps 1000000 --algorithm PPO --max_steps_per_episode 400 --experiment_name correlation_graph_longerTraining --partially_observable True --save_dir training_results/partially_observable/"
@REM timeout /t 2 /nobreak
@REM start cmd /k "title ALGO_ppo_SCM_correlation_local_MAP_empty_largeEmpty && call venv\Scripts\activate && python train.py --scm_json sample_json/scm/correlation/local.json --map_json sample_json/maps/empty/largeEmpty.json --timesteps 1000000 --algorithm PPO --max_steps_per_episode 400 --experiment_name correlation_local_longerTraining --partially_observable True --save_dir training_results/partially_observable/"
@REM timeout /t 2 /nobreak


REM -------------------------------------------------------------------------------------------------------------------


@REM REM Obseervable
start cmd /k "title observable_unexposed_abstract && call venv\Scripts\activate && python train.py --scm_json sample_json/scm/observable_abstract/unexposed.json --map_json sample_json/maps/empty/smallEmpty.json --timesteps 1000000 --algorithm PPO --max_steps_per_episode 400 --experiment_name observable_unexposed_abstract_penalty --partially_observable True --save_dir training_results/partially_observable/"
timeout /t 2 /nobreak
start cmd /k "title observable_exposed_abstract && call venv\Scripts\activate && python train.py --scm_json sample_json/scm/observable_abstract/exposed.json --map_json sample_json/maps/empty/smallEmpty.json --timesteps 1000000 --algorithm PPO --max_steps_per_episode 400 --experiment_name observable_exposed_abstract_penalty --partially_observable True --save_dir training_results/partially_observable/"
timeout /t 2 /nobreak
start cmd /k "title observable_intervenable_abstract && call venv\Scripts\activate && python train.py --scm_json sample_json/scm/observable_abstract/intervenable.json --map_json sample_json/maps/empty/smallEmpty.json --timesteps 1000000 --algorithm PPO --max_steps_per_episode 400 --experiment_name observable_intervenable_abstract_penalty --partially_observable True --save_dir training_results/partially_observable/"
timeout /t 2 /nobreak

start cmd /k "title observable_unexposed && call venv\Scripts\activate && python train.py --scm_json sample_json/scm/observable/unexposed.json --map_json sample_json/maps/walls/smallWalls.json --timesteps 1000000 --algorithm PPO --max_steps_per_episode 400 --experiment_name observable_unexposed_penalty --partially_observable True --save_dir training_results/partially_observable/"
timeout /t 2 /nobreak
start cmd /k "title observable_exposed && call venv\Scripts\activate && python train.py --scm_json sample_json/scm/observable/exposed.json --map_json sample_json/maps/walls/smallWalls.json --timesteps 1000000 --algorithm PPO --max_steps_per_episode 400 --experiment_name observable_exposed_penalty --partially_observable True --save_dir training_results/partially_observable/"
timeout /t 2 /nobreak
start cmd /k "title observable_intervenable && call venv\Scripts\activate && python train.py --scm_json sample_json/scm/observable/intervenable.json --map_json sample_json/maps/walls/smallWalls.json --timesteps 1000000 --algorithm PPO --max_steps_per_episode 400 --experiment_name observable_intervenable_penalty --partially_observable True --save_dir training_results/partially_observable/"
timeout /t 2 /nobreak


REM -------------------------------------------------------------------------------------------------------------------


@REM REM Reward Shaping
@REM start cmd /k "title ALGO_ppo_SCM_rewardShaping_control_MAP_keyDoor_smallKeyDoor && call venv\Scripts\activate && python train.py --scm_json sample_json/scm/rewardShaping/control.json --map_json sample_json/maps/keyDoor/smallKeyDoor.json --timesteps 1000000 --algorithm PPO --max_steps_per_episode 400 --experiment_name rewardShaping_control_longerTraining --partially_observable False --save_dir training_results/fully_observable/"
@REM timeout /t 2 /nobreak
@REM start cmd /k "title ALGO_ppo_SCM_rewardShaping_keyDoor_MAP_walls_smallWalls && call venv\Scripts\activate && python train.py --scm_json sample_json/scm/rewardShaping/keyDoor.json --map_json sample_json/maps/walls/smallWalls.json --timesteps 1000000 --algorithm PPO --max_steps_per_episode 400 --experiment_name rewardShaping_keyDoor"
@REM timeout /t 2 /nobreak


REM Add more lines as needed for more experiments

echo All jobs started!