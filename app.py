# app.py
from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
import numpy as np
from agent import LinUCBAgent

app = FastAPI(title="Real-Time Bidding Engine")

# Initialize Agent (3 features, 3 bidding strategies)
# In production, you'd load these weights from a database/Redis
agent = LinUCBAgent(n_arms=3, context_dim=3)

class AuctionRequest(BaseModel):
    context: list  # e.g., [1.0, 0.0, 1.0]

class RewardFeedback(BaseModel):
    arm: int
    context: list
    reward: float

@app.post("/predict")
async def predict_bid(request: AuctionRequest):
    """
    Simulates the 'Bidding Service' deciding how to bid on a request.
    """
    context_np = np.array(request.context)
    chosen_arm = agent.predict(context_np)
    
    # Map the 'arm' to a real-world bid value
    bid_map = {0: 1.50, 1: 2.75, 2: 5.00}
    
    return {
        "strategy_id": int(chosen_arm),
        "bid_amount_usd": bid_map[chosen_arm]
    }

@app.post("/update")
async def update_agent(feedback: RewardFeedback, background_tasks: BackgroundTasks):
    """
    Updates the model weights based on the user's action.
    We use BackgroundTasks to ensure this doesn't slow down the main API.
    """
    context_np = np.array(feedback.context)
    
    # Offload the math to a background thread to keep latency low
    background_tasks.add_task(
        agent.update, feedback.arm, context_np, feedback.reward
    )
    
    return {"status": "update_queued"}