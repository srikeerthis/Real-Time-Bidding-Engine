import numpy as np


class MarketplaceEnv:

    def __init__(self, n_arms=3, context_dim=3):

        self.n_arms = n_arms

        self.context_dim = context_dim

        # Secret weights the agent must learn! 

        # Arm 0: Good for Dinner, Arm 1: Good for Weekends, Arm 2: Generic

        self.secret_theta = np.array([

            [0.8, 0.1, 0.2], # Arm 0

            [0.1, 0.9, 0.1], # Arm 1

            [0.3, 0.3, 0.3]  # Arm 2

        ])


    def generate_request(self):

        """Simulates a user opening the app."""

        # Context: [Is_Dinner (0/1), Is_Weekend (0/1), Is_Premium (0/1)]

        return np.random.randint(0, 2, size=self.context_dim).astype(float)


    def get_reward(self, arm_index, context):

        """Simulates if the user clicked/ordered based on the bid (arm)."""

        # Probability of conversion = context dot secret_weights

        prob = np.dot(context, self.secret_theta[arm_index])

        # Add some noise and clip to [0, 1]

        prob = np.clip(prob + np.random.normal(0, 0.05), 0, 1)

        return 1 if np.random.random() < prob else 0