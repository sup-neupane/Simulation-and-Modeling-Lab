"""
Lab 4 - Simulation and Modeling, IOE Pulchowk Campus
Mass-Spring-Damper System (Continuous System)
Prepared with reference to Dr. Subarna Shakya's lab sheet.

Equation of motion (normalized by M):
    d²x/dt² + 2*z*W*(dx/dt) + W²*x = W²*F

State vector: u = [x, dx/dt]
State derivatives: du = [dx/dt, W²*(F - x) - 2*z*W*(dx/dt)]

Solved using RK4 (4th-order Runge-Kutta) integration.
"""

import numpy as np
import matplotlib.pyplot as plt

# ── Constants ──────────────────────────────────────────────────────────────────
F  = 4      # Applied force (N) — step input magnitude
W  = 0.7    # Natural frequency (rad/s)
t0 = 0.0    # Start time (s)
T  = 50.0   # End time (s)
dt = 0.01   # Time step (s)

# ── Time array ─────────────────────────────────────────────────────────────────
N = int((T - t0) / dt)          # Number of steps
t = np.arange(N) * dt           # Time values: [0, dt, 2dt, ..., (N-1)*dt]

# ── Derivative function ────────────────────────────────────────────────────────
def du(u, z):
    """
    Returns time derivatives of the state vector.
    u[0] = x       (displacement)
    u[1] = dx/dt   (velocity)
    """
    dxdt   = u[1]
    dvdt   = (W**2) * (F - u[0]) - 2 * z * W * u[1]
    return np.array([dxdt, dvdt])

# ── Simulation ─────────────────────────────────────────────────────────────────
damping_ratios = [-0.2, 0.01, 1.0, 2.0]
line_styles    = ['-', '--', ':', '-.']

fig, ax = plt.subplots(figsize=(10, 6))

for z, ls in zip(damping_ratios, line_styles):
    # Pre-allocate state array; initial conditions: x=0, v=0
    u = np.zeros((N, 2))
    u[0] = [0.0, 0.0]

    # RK4 integration
    for i in range(N - 1):
        m1 = du(u[i],            z)
        m2 = du(u[i] + m1/2*dt,  z)
        m3 = du(u[i] + m2/2*dt,  z)
        m4 = du(u[i] + m3*dt,    z)
        u[i + 1] = u[i] + (dt / 6) * (m1 + 2*m2 + 2*m3 + m4)

    ax.plot(t, u[:, 0], linestyle=ls, label=f'z = {z:.2f}')

# ── Plot formatting ────────────────────────────────────────────────────────────
ax.set_xlabel('Time (t), in sec')
ax.set_ylabel('Displacement x(t), in m')
ax.set_title('Variation of x(t) with Different Damping Ratios (z)')
ax.legend()
ax.grid(True)
plt.tight_layout()
plt.savefig('./lab4_mass_spring_damper.png', dpi=150)
plt.show()
print("Plot saved.")