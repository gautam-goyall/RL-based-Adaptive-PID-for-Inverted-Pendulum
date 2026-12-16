import time
import matplotlib.pyplot as plt
from controller import IMCPIDController
from environment import PendulumEnvironment

lambda_values = [0.2, 0.5, 1, 2, 4]
steps = 1000
errors_all = {}
for lam in lambda_values:
    print(f"\nRunning simulation for lambda = {lam}")
    render_flag = True if lam in [] else False
    controller = IMCPIDController(lam)
    env = PendulumEnvironment(render=render_flag)
    theta, theta_dot = env.reset()
    dt = env.dt
    errors = []
    for step in range(steps):
        error = (theta)
        errors.append(error)
        torque = controller.compute(theta, dt)
        theta, theta_dot, reward, done = env.step(torque)
        if render_flag:
            print(
                f"λ={lam} step={step} theta={theta:.3f} torque={torque[0]:.3f}"
            )
            time.sleep(dt)
        if done:
            break
    env.close()
    errors_all[lam] = errors
#Plotting the error vs steps for different lambda values
plt.figure(figsize=(8,5))
for lam in lambda_values:
    plt.plot(errors_all[lam], label=f"λ = {lam}")
plt.xlabel("Steps")
plt.ylabel("Error (θ)")
plt.title("Error vs Steps for Different λ")
plt.legend()
plt.grid()
plt.show()