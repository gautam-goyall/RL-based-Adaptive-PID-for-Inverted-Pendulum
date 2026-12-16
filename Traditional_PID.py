import gymnasium as gym
import numpy as np
# ================= PID CONTROLLER =================
class PIDController:
    def __init__(self, Kp, Ki, Kd, dt):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.dt = dt

        self.integral = 0.0
        self.prev_error = 0.0

    def compute(self, theta):
        # angular-safe error
        error = np.sin(-theta)

        # integral term
        self.integral += error * self.dt
        self.integral = np.clip(self.integral, -5, 5)

        # derivative term
        derivative = (error - self.prev_error) / self.dt

        # PID output
        u = (
            self.Kp * error +
            self.Ki * self.integral +
            self.Kd * derivative
        )

        # clip torque
        u = np.clip(u, -2.0, 2.0)

        self.prev_error = error

        return u


# ================= MAIN =================
env = gym.make("Pendulum-v1", render_mode="human")

obs, _ = env.reset()

theta0 = np.pi 
theta_dot0 = 0.0

env.unwrapped.state = np.array([theta0, theta_dot0])
obs = np.array([np.cos(theta0), np.sin(theta0), theta_dot0])

dt = 0.05
pid = PIDController(Kp=9.3, Ki=1.0, Kd=2.1, dt=dt)

total_reward = 0
ise = []
for step in range(200):
    theta = np.arctan2(obs[1], obs[0])

    torque = pid.compute(theta)

    obs, reward, done, trunc, _ = env.step([torque])
    total_reward += reward
    ise.append(np.degrees(np.arctan2(obs[1], obs[0]))**2)
    env.render()

    if done or trunc:
        break

print("Total reward:", total_reward)
env.close()