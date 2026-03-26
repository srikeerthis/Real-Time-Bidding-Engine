import numpy as np
class LinUCBAgent:
    def __init__(self, n_arms, context_dim, alpha=1.5):
        self.n_arms = n_arms
        self.alpha = alpha
        # Initialize A as Identity and b as Zeros for each arm
        self.A = [np.identity(context_dim) for _ in range(n_arms)]
        self.b = [np.zeros(context_dim) for _ in range(n_arms)]

    def predict(self, context):
        p = np.zeros(self.n_arms)
        for a in range(self.n_arms):
            A_inv = np.linalg.inv(self.A[a]) # Use Sherman-Morrison in Phase 5!
            theta_a = A_inv @ self.b[a]
            
            # UCB Formula: Expected Reward + Uncertainty
            mean = theta_a @ context
            uncertainty = self.alpha * np.sqrt(context @ A_inv @ context)
            p[a] = mean + uncertainty
        return np.argmax(p)

    def update(self, arm, context, reward):
        self.A[arm] += np.outer(context, context)
        self.b[arm] += reward * context