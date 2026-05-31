import numpy as np
import matplotlib.pyplot as plt

# ── Constants ──────────────────────────────────────────────────────────────────
h    = 0.00002          # time step (s)
ein  = 1.5              # input excitation voltage (V)
a11  = -50              # sec^-1
a21  = -1e4             # sec^-1
a22  = -21.5            # sec^-1
b1   = -a11             # = 50
b2   = -a21             # = 10000
N    = 15000            # number of time steps

# ── Derivative functions ───────────────────────────────────────────────────────
def delv1(v1):
    return a11 * v1 + b1 * ein

def delv2(v1, v2):
    return a21 * v1 + a22 * v2 + b2 * ein

# ── Initial conditions ─────────────────────────────────────────────────────────
v1 = np.zeros(N)
v2 = np.zeros(N)
# v1[0] = 0, v2[0] = 0  (already set by np.zeros)

# ── RK4 simulation ─────────────────────────────────────────────────────────────
for i in range(N - 1):
    # --- V1 update ---
    k1 = delv1(v1[i])
    k2 = delv1(v1[i] + k1 * h / 2)
    k3 = delv1(v1[i] + k2 * h / 2)
    k4 = delv1(v1[i] + k3 * h)
    v1[i + 1] = v1[i] + h * (k1 + 2*k2 + 2*k3 + k4) / 6

    # --- V2 update (uses interpolated v1 mid-step values) ---
    dv1 = v1[i + 1] - v1[i]
    m1 = delv2(v1[i],          v2[i])
    m2 = delv2(v1[i] + dv1/2,  v2[i] + m1 * h / 2)
    m3 = delv2(v1[i] + dv1/2,  v2[i] + m2 * h / 2)
    m4 = delv2(v1[i] + dv1,    v2[i] + m3 * h)
    v2[i + 1] = v2[i] + h * (m1 + 2*m2 + 2*m3 + m4) / 6

# ── Time axis in milliseconds ──────────────────────────────────────────────────
t_ms = np.arange(N) * h * 1000

# ── Plot ───────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
fig.suptitle("R-C Amplifier Circuit Simulation (RK4)", fontsize=13)

ax1.plot(t_ms, v1, color="steelblue")
ax1.set_xlim(0, 300)
ax1.set_ylim(0, 1.8)
ax1.set_xlabel("Time (ms)")
ax1.set_ylabel("V1 (V)")
ax1.set_title("Input capacitor voltage V1")
ax1.grid(True)

ax2.plot(t_ms, v2, color="tomato")
ax2.set_xlim(0, 300)
ax2.set_ylim(0, 180)
ax2.set_xlabel("Time (ms)")
ax2.set_ylabel("V2 (V)")
ax2.set_title("Output capacitor voltage V2")
ax2.grid(True)

plt.tight_layout()
plt.savefig("./rc_amplifier_plot.png", dpi=150)
plt.show()

print("Simulation complete.")
print(f"V1 steady-state ≈ {v1[-1]:.4f} V")
print(f"V2 steady-state ≈ {v2[-1]:.4f} V")