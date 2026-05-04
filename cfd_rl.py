import gymnasium as gym
from gymnasium import spaces
import numpy as np

from stable_baselines3 import PPO

# ---- FEniCS imports (legacy) ---

# ==============================
# CFD Solver Function
# ==============================
import subprocess

def solve_cfd(radius):

    result = subprocess.check_output(
        ["python3", "fenics_solver.py", str(radius)]
    )

    return float(result)

# ==============================
# RL Environment
# ==============================
class AgenticCFDEnv(gym.Env):

    def __init__(self):
        super().__init__()

        self.radius = 0.05
        self.memory = []

        self.action_space = spaces.Box(
            low=np.array([-0.01]),
            high=np.array([0.01]),
            dtype=np.float32
        )

        self.observation_space = spaces.Box(
            low=np.array([0.01]),
            high=np.array([0.2]),
            dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        self.radius = 0.05
        return np.array([self.radius], dtype=np.float32), {}

    def step(self, action):

        self.radius += float(action[0])
        self.radius = np.clip(self.radius, 0.01, 0.2)

        drag = solve_cfd(self.radius)  
        reward = -drag

        self.memory.append((self.radius, drag))

        terminated = False
        truncated = False

        return np.array([self.radius], dtype=np.float32), reward, terminated, truncated, {}


# ==============================
# Train PPO
# ==============================
if __name__ == "__main__":

    env = AgenticCFDEnv()

    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=5)   # start small

    print("Training finished.")