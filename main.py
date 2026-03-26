from env import MarketplaceEnv
from agent import LinUCBAgent

# 1. Setup
N_AUCTIONS = 1000
CONTEXT_DIM = 3
N_ARMS = 3

env = MarketplaceEnv(n_arms=N_ARMS, context_dim=CONTEXT_DIM)
agent = LinUCBAgent(n_arms=N_ARMS, context_dim=CONTEXT_DIM, alpha=1.0)

# Tracking metrics
conversions = 0
results_history = []

print(f"--- Training Agent over {N_AUCTIONS} Auctions ---")

for i in range(1, N_AUCTIONS + 1):
    # Step A: User context appears
    context = env.generate_request()
    
    # Step B: Agent PREDICTS the best bid (Exploration vs Exploitation)
    chosen_arm = agent.predict(context)
    
    # Step C: Get real REWARD from the environment
    reward = env.get_reward(chosen_arm, context)
    
    # Step D: Agent UPDATES its brain (This is the learning!)
    agent.update(chosen_arm, context, reward)
    
    # Logging
    conversions += reward
    if i % 100 == 0:
        current_rate = (conversions / i) * 100
        print(f"Auction {i}: Cumulative Conversion Rate = {current_rate:.2f}%")

print("--- Simulation Finished ---")
print(f"Final Conversion Rate: {(conversions/N_AUCTIONS)*100:.2f}%")