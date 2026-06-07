"""
Lab 5: Simulation of National Econometric System
Simulation and Modeling, IOE Pulchowk Campus
Reference: Dr. Subarna Shakya

Distributed Lag Model Equations:
    Y(i) = 45.45 + 2.27 * (I(i) + G(i))   -- national income
    I(i) = 2 + 0.1 * Y(i-1)               -- investment (uses lagged Y)
    T(i) = 0.2 * Y(i)                      -- taxes
    C(i) = 20 + 0.7 * (Y(i) - T(i))       -- consumption
    G     is given exogenously each year   -- government expenditure
"""

import numpy as np
import matplotlib.pyplot as plt

# ── Initial Conditions ──────────────────────────────────────────────────────
Y0 = 150_000  # Initial national income (lagged value for first iteration)

# Government expenditure over 50 years (given)
G = np.array([
    27210, 36333, 37902, 36307, 32567, 34393, 29630, 38149, 27590, 37048,
    27486, 31001, 35886, 38824, 25541, 41658, 38738, 33249, 32281, 32488,
    29820, 33661, 33704, 39534, 39101, 36242, 31193, 39420, 34123, 30663,
    41841, 40642, 34452, 35827, 35153, 27947, 29723, 32947, 28379, 40041,
    27700, 28292, 27243, 28325, 32278, 29910, 41544, 32173, 27511, 41192
], dtype=float)

n = len(G)

# ── Allocate arrays ──────────────────────────────────────────────────────────
Y = np.zeros(n)
I = np.zeros(n)
T = np.zeros(n)
C = np.zeros(n)

# Set initial Y so the first lag Y(i-1) = Y0
Y[0] = Y0

# ── Simulation loop (starts at i=1, mirroring MATLAB's i=2) ─────────────────
for i in range(1, n):
    I[i] = 2 + 0.1 * Y[i - 1]                  # Investment (lagged Y)
    Y[i] = 45.45 + 2.27 * (I[i] + G[i])        # National income
    T[i] = 0.2 * Y[i]                           # Taxes
    C[i] = 20 + 0.7 * (Y[i] - T[i])            # Consumption

# ── Print tabular summary ────────────────────────────────────────────────────
print(f"{'Year':>5} {'G':>10} {'I':>10} {'Y':>12} {'T':>10} {'C':>12}")
print("-" * 62)
for i in range(1, n):  # skip i=0 (initial condition only)
    print(f"{i:>5} {G[i]:>10.2f} {I[i]:>10.2f} {Y[i]:>12.2f} {T[i]:>10.2f} {C[i]:>12.2f}")

# ── Plot ─────────────────────────────────────────────────────────────────────
time = np.arange(n)

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(time[1:], Y[1:], '-',   color='black',   linewidth=2, label='National Income (Y)')
ax.plot(time[1:], C[1:], '--',  color='red',     linewidth=2, label='Consumption (C)')
ax.plot(time[1:], G[1:], ':',   color='blue',    linewidth=2, label='Government Expenditure (G)')
ax.plot(time[1:], T[1:], '-.',  color='cyan',    linewidth=2, label='Taxes (T)')
ax.plot(time[1:], I[1:], '-',   color='magenta', linewidth=2, label='Investment (I)')

ax.set_title('National Econometric System', fontsize=14)
ax.set_xlabel('Time (in years)')
ax.set_ylabel('Amount (in million dollars)')
ax.legend(loc='upper right')
ax.grid(True)

plt.tight_layout()
plt.savefig('./lab5_nes.png', dpi=150)
plt.show()
print("\nPlot saved to lab5_nes.png")