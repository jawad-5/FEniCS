import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
# load surrogate
checkpoint = torch.load("surrogate_model.pt",weights_only=False)
model = checkpoint["model"]
X_mean = checkpoint["X_mean"]
X_std = checkpoint["X_std"]
Y_mean = checkpoint["Y_mean"]
Y_std = checkpoint["Y_std"]
class CFDEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.steps=0
        self.action_space = gym.spaces.Box(
            low=np.array([-0.005]),
            high=np.array([0.005]),
            dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(
            low=np.array([0.02]),
            high=np.array([0.08]),
            dtype=np.float32
        )
        self.state = np.array([0.04],dtype=np.float32)
    def step(self, action):
        delta_r = action[0]
        new_r = self.state[0] + delta_r
        # clip to valid range
        new_r = np.clip(new_r, 0.02, 0.08)
        assert 0.02 <= new_r <= 0.08
        r_norm = (new_r - X_mean.item()) / X_std.item()
        r_tensor = torch.tensor([[r_norm]], dtype=torch.float32)
        drag_norm = model(r_tensor).item()
        drag = drag_norm * Y_std.item() + Y_mean.item()
        reward = -drag
        self.state = np.array([new_r], dtype=np.float32)
        self.steps += 1
        done = self.steps >= 20   # multi-step episode
        return self.state, reward, done, False, {}
    def reset(self, seed=None, options=None):
        self.state = np.array(
            [np.random.uniform(0.02, 0.08)],
            dtype=np.float32
        )
        self.steps = 0
        return self.state, {}
env = CFDEnv()
agent = PPO("MlpPolicy",env,verbose=1)
agent.learn(total_timesteps=500000)
agent.save("ppo_cfd")
# AFTER (fixed)
obs, _ = env.reset()

best_radius = obs[0]
best_reward = -np.inf

for _ in range(100):

    action, _ = agent.predict(obs, deterministic=True)
    obs, reward, done, truncated, info = env.step(action)

    if reward > best_reward:
        best_reward = reward
        best_radius = obs[0]

    if done:
        obs, _ = env.reset()
print(f"Optimal radius: {best_radius:.6f}")
print(f"Minimum drag:   {-best_reward:.6f}")
data = np.loadtxt("cfd_dataset.csv", delimiter=",", skiprows=1)

best_r = data[np.argmin(data[:,1]), 0]
best_drag = np.min(data[:,1])

print("True best radius:", best_r)
print("True minimum drag:", best_drag)