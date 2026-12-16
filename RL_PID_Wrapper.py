import gymnasium as gym
import numpy as np

class PIDWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.Box(
            low=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([15.0, 5.0, 10.0], dtype=np.float32),
            dtype=np.float32
        )

        self.integral = 0.0
        self.prev_error = 0.0
        self.last_obs = None
        self.dt = 0.05

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.integral = 0.0
        self.prev_error = 0.0
        self.last_obs = obs   
        return obs, info

    def step(self, action):
        Kp, Ki, Kd = action

        theta = np.arctan2(self.last_obs[1], self.last_obs[0])
        error = np.sin(-theta)

        # Integral term
        self.integral += error * self.dt
        self.integral = np.clip(self.integral, -5, 5)

        # Derivative term
        derivative = (error - self.prev_error) / self.dt

        # PID control
        u = Kp * error + Ki * self.integral + Kd * derivative
        u = np.clip(u, -2.0, 2.0)

        self.prev_error = error

        obs, reward, terminated, truncated, info = self.env.step([u])
        self.last_obs = obs

        return obs, reward, terminated, truncated, info