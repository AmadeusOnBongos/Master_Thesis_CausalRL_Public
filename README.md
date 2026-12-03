# Causal_RL_Thesis
Repo for Masters thesis on Causal Reinforcement Learning

Thesis title: Towards a Causal RL Benchmark: Incorporating Structural Causal Models into MiniGrid Environments
Author: Muhammmad Haris Owais Ahmed

Abstract:
Reinforcement learning environments are commonly implemented using procedural logic,
which makes it difficult to explicitly represent causal relationships between environment
variables. This thesis proposes an approach that integrates structural causal models
(SCMs) into Gymnasium environments, enabling researchers to define environment dynamics 
through declarative causal specifications. In this approach, causal variables and
structural equations describe interactions between environment objects and internal
causal state, while a causal reward variable contributes to the final reward returned to
the agent. The system also supports observable and intervenable variables, allowing
agents to observe internal causal state and perform persistent interventions.

The proposed framework is implemented on top of the MiniGrid environment domain,
providing a flexible testbed for constructing environments with explicitly defined causal
dynamics. A series of experiments built using MiniGrid environments demonstrates
how the approach can model structured environment dynamics, represent correlations
and hidden common causes, expose latent variables, and implement reward shaping
through causal graphs. These results show that complex reinforcement learning environments 
can be generated and modified primarily through changes to the underlying
causal model, enabling researchers to construct controlled test cases for studying causal
reasoning in reinforcement learning agents


-------------------------------------------------------------------------
Please install the requirements before running the project.
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```