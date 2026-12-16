from controller import IMCPIDController
from environment import PendulumEnvironment
import numpy as np
import time

lam = 1.5

controller = IMCPIDController(lam)

env = PendulumEnvironment(render=True)

theta, theta_dot = env.reset(theta=np.pi, theta_dot=0.0)

dt = env.dt

t=0
ise = []
for step in range(200):

    torque = controller.compute(theta, dt)

    theta, theta_dot, reward, done = env.step(torque)
    t+=reward
    print(
        f"step={step+1}  theta={np.degrees(theta):.3f}  theta_dot={theta_dot:.3f}  torque={torque[0]:.3f}, reward={reward:.3f}"
    )
    ise.append(np.degrees(theta)**2)
    time.sleep(0.05)
    if done:
        break
env.close()
print("Total reward:", t)
print("Kp =", controller.Kp)
print("Ki =", controller.Ki)
print("Kd =", controller.Kd)