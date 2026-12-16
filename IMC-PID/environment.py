import gymnasium as gym
import numpy as np


class PendulumEnvironment:

    def __init__(self, render=True):

        if render:
            self.env = gym.make("Pendulum-v1", render_mode="human")#calling the enviroinment
        else:
            self.env = gym.make("Pendulum-v1")

        self.dt = 0.05

    def reset(self, theta=None, theta_dot=0.0):

        observation, info = self.env.reset()
        if theta is not None:
            self.env.unwrapped.state = np.array([theta, theta_dot])
        else:
            theta = np.arctan2(observation[1], observation[0])
            theta_dot = observation[2]

        return theta, theta_dot

    def step(self, action):

        observation, reward, terminated, truncated, info = self.env.step(action)

        theta = np.arctan2(observation[1], observation[0])
        theta_dot = observation[2]

        done = terminated or truncated

        return theta, theta_dot, reward, done

    def close(self):
        self.env.close()