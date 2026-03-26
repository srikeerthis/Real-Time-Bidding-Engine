# test_api.py
import requests
import numpy as np
import time

# Simulation settings
BASE_URL = "http://127.0.0.1:8000"
N_REQUESTS = 10

def simulate_marketplace_traffic():
    for i in range(N_REQUESTS):
        # 1. Create a random context [Is_Dinner, Is_Weekend, Is_Premium]
        context = np.random.randint(0, 2, size=3).tolist()
        
        # 2. Ask the API for a bid
        response = requests.post(f"{BASE_URL}/predict", json={"context": context})
        bid_data = response.json()
        
        arm = bid_data["strategy_id"]
        bid = bid_data["bid_amount_usd"]
        
        print(f"Request {i}: Context {context} -> Strategy {arm} (Bid: ${bid})")
        
        # 3. Simulate a "Reward" (Let's say strategy 1 always wins)
        reward = 1.0 if arm == 1 else 0.0
        
        # 4. Tell the API the result so it can learn
        requests.post(f"{BASE_URL}/update", json={
            "arm": arm,
            "context": context,
            "reward": reward
        })
        
        time.sleep(0.1) # Simulate a tiny delay

if __name__ == "__main__":
    simulate_marketplace_traffic()