"""
Lab 1 - Simulation of Chemical Reaction (Continuous System)
Simulation and Modeling, IOE, Pulchowk Campus

Simulates the reaction: Ch1 + Ch2 <=> Ch3
Using Euler's method for numerical integration.

Differential equations:
    dC1/dt = K2*C3 - K1*C1*C2
    dC2/dt = K2*C3 - K1*C1*C2
    dC3/dt = 2*K1*C1*C2 - 2*K2*C3
"""

import numpy as np  #type:ignore
import matplotlib.pyplot as plt #type:ignore
import os


output_dir = os.path.dirname(os.path.abspath(__file__))



k1 = 1       # forward reaction rate constant
k2 = 2       # backward reaction rate constant
dt = 0.001   # time step (seconds)
n  = 1000    # number of iterations



c1 = np.zeros(n)
c2 = np.zeros(n)
c3 = np.zeros(n)

c1[0] = 1.0   # initial amount of Ch1
c2[0] = 1.0   # initial amount of Ch2
c3[0] = 0.0   # initial amount of Ch3 (none at start)



for i in range(1, n):
    dc1 = k2 * c3[i-1] - k1 * c1[i-1] * c2[i-1]
    dc2 = k2 * c3[i-1] - k1 * c1[i-1] * c2[i-1]
    dc3 = 2 * k1 * c1[i-1] * c2[i-1] - 2 * k2 * c3[i-1]

    c1[i] = c1[i-1] + dc1 * dt
    c2[i] = c2[i-1] + dc2 * dt
    c3[i] = c3[i-1] + dc3 * dt




t = np.arange(1, n + 1) * dt   # matches MATLAB's i = [1:n]*dt




fig1, ax1 = plt.subplots(figsize=(6, 4))
ax1.plot(t, c1, 'b', linewidth=1.5, label='C1')
ax1.set_xlabel('t (sec)')
ax1.set_ylabel('C1')
ax1.set_title('Chemical Ch1 vs Time')
ax1.grid(True)
ax1.legend()
fig1.tight_layout()
fig1.savefig(os.path.join(output_dir, 'C1.jpg'), dpi=150)



fig2, ax2 = plt.subplots(figsize=(6, 4))
ax2.plot(t, c2, 'r', linewidth=1.5, label='C2')
ax2.set_xlabel('t (sec)')
ax2.set_ylabel('C2')
ax2.set_title('Chemical Ch2 vs Time')
ax2.grid(True)
ax2.legend()
fig2.tight_layout()
fig2.savefig(os.path.join(output_dir, 'C2.jpg'), dpi=150)




fig3, ax3 = plt.subplots(figsize=(6, 4))
ax3.plot(t, c3, 'k', linewidth=1.5, label='C3')
ax3.set_xlabel('t (sec)')
ax3.set_ylabel('C3')
ax3.set_title('Chemical Ch3 vs Time')
ax3.grid(True)
ax3.legend()
fig3.tight_layout()
fig3.savefig(os.path.join(output_dir, 'C3.jpg'), dpi=150)




fig4, ax4 = plt.subplots(figsize=(8, 5))
ax4.plot(t, c1, 'b', linewidth=1.5, label='C1 (Ch1)')
ax4.plot(t, c2, 'r', linewidth=1.5, label='C2 (Ch2)')
ax4.plot(t, c3, 'k', linewidth=1.5, label='C3 (Ch3)')
ax4.set_xlabel('t (sec)')
ax4.set_ylabel('Concentration')
ax4.set_title('Chemical Reaction Simulation\n(Ch1 + Ch2 ⇌ Ch3)')
ax4.grid(True)
ax4.legend()
fig4.tight_layout()
fig4.savefig(os.path.join(output_dir, 'C_combined.jpg'), dpi=150)

plt.show()



print(f"{'Time':>8} {'C1':>10} {'C2':>10} {'C3':>10}")
print("-" * 42)
for idx in [0, 99, 199, 399, 699, 999]:
    print(f"{t[idx]:8.3f} {c1[idx]:10.6f} {c2[idx]:10.6f} {c3[idx]:10.6f}")

print(f"\nPlots saved to: {output_dir}")