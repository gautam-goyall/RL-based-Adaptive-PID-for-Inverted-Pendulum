import numpy as np

class IMCPIDController:
    # PID parameters
    def __init__(self, lam, torque_limit=2.0):
        self.lam = lam
        c = 10/(3.76*(lam**2) + 0.38*lam + 0.01)
        self.Kp = (3.76*(lam**2) + 2.38*lam + 0.376)*c
        self.Ki = c
        self.Kd = (1.188*(lam**2) + 0.752*lam + 0.019)*c

        self.integral = 0
        self.prev_error = 0

        self.torque_limit = torque_limit

    def reset(self):
        self.integral = 0
        self.prev_error = 0

    def compute(self, theta, dt):

        setpoint = 0
        error = np.sin(setpoint - theta)


        self.integral += error * dt

        derivative = (error - self.prev_error) / dt

        u = (
            self.Kp * error
            + self.Ki * self.integral
            + self.Kd * derivative
        )

        self.prev_error = error
        u = np.clip(u, -self.torque_limit, self.torque_limit)#clipping the signal to the torque limits

        return np.array([u])