# Distributed Real-Time Bidding (RTB) Engine

### Multi-Armed Bandit Marketplace Optimizer

A high-performance simulation of a marketplace auction system. This project implements a **Contextual Bandit** agent to optimize real-time bidding strategies based on dynamic user context.

## 🚀 Phase 1: Core Architecture

The current implementation features a closed-loop Reinforcement Learning (RL) simulation where an agent learns to maximize conversion value in a synthetic marketplace.

### Technical Components

- **Marketplace Environment (`env.py`)**: A stochastic simulation generating 3D context vectors (e.g., Time of Day, User Segment) and evaluating rewards based on hidden conversion weights.
- **LinUCB Agent (`agent.py`)**: A linear-model-based bandit algorithm that balances exploration and exploitation using the Upper Confidence Bound (UCB) formula.
- **Simulation Harness (`main.py`)**: A test-bed that runs 1,000+ iterations to track cumulative regret and conversion rates.

### The Math Behind the Bidding

The agent assumes the expected reward $r$ for an arm $a$ is linear:
$$r_{t,a} = x_{t,a}^\top \theta_a^*$$
By maintaining a covariance matrix $A$ and a reward vector $b$ for each bidding strategy, the engine can adapt to shifting user behaviors in sub-10ms inference time.

## 🛠️ Setup & Usage

1. Ensure you have NumPy installed: `pip install numpy`
2. Run the simulation: `python main.py`

## 📈 Current Progress

- [x] Phase 1: Environment Simulation & RL Brain
- [ ] Phase 2: High-Concurrency API (FastAPI)
- [ ] Phase 3: Distributed Load Testing & Dockerization
