import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2

# ── Constants ──────────────────────────────────────────────────────────────────
a     = 13       # multiplier
c     = 37       # increment
m     = 256      # modulus (range: [0, m-1])
N     = 200      # number of observations
k     = 16       # number of cells (bins)
seed  = 83       # initial seed (r0)
alpha = 0.99     # confidence level

# ── Generate pseudo-random sequence (Linear Congruential Method) ───────────────
x = np.zeros(N, dtype=int)
x[0] = seed
for i in range(1, N):
    x[i] = (x[i-1] * a + c) % m

# ── Plot histogram ─────────────────────────────────────────────────────────────
bin_edges = np.arange(0, m + m//k, m//k)   # k equal-width bins over [0, m)

fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(x, bins=bin_edges, color="mediumseagreen", edgecolor="black", linewidth=0.6)
ax.set_xlim(0, m)
ax.set_xlabel("Number")
ax.set_ylabel("Frequency")
ax.set_title("Histogram of Pseudo-random Sequence")
ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/random_histogram.png", dpi=150)
plt.show()

# ── Chi-square test ────────────────────────────────────────────────────────────
e = np.full(k, N / k)                           # expected frequency per bin (uniform)
o, _ = np.histogram(x, bins=bin_edges)          # observed frequency per bin

D = np.sum((o - e) ** 2 / e)                    # chi-square statistic

df          = k - 1                             # degrees of freedom
chi2_critical = chi2.ppf(alpha, df)             # critical value from table

# ── Report ─────────────────────────────────────────────────────────────────────
print("=" * 45)
print("       CHI-SQUARE TEST RESULTS")
print("=" * 45)
print(f"  Observations (N)     : {N}")
print(f"  Bins / Classes (k)   : {k}")
print(f"  Expected per bin (E) : {e[0]:.2f}")
print(f"  Chi-square statistic : {D:.4f}")
print(f"  Degrees of freedom   : {df}")
print(f"  Confidence level     : {alpha*100:.0f}%")
print(f"  Critical value       : {chi2_critical:.4f}")
print("-" * 45)
if D < chi2_critical:
    print("  RESULT: ACCEPTED — sequence is uniform")
else:
    print("  RESULT: REJECTED — sequence is NOT uniform")
print("=" * 45)
