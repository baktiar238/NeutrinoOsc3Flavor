import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Neutrino Oscillation parameters
dm21 = 7.5e-5       # eV^2
dm31 = 2.5e-3       # eV^2
t12  = np.deg2rad(33.2)
t13  = np.deg2rad(8.6)
t23  = np.deg2rad(46.1)
deltaCP_list = np.deg2rad([217])

# Constants for unit conversions
E_GeV_2_eV = 1e9
km_2_eV = 5.06773e9  # 1 km = 5.06773×10^9 eV^-1

# Energy grid setup (in GeV)
E = np.linspace(0.5, 40, 5000)

# DYNAMIC GEOMETRY BASED ON ZENITH ANGLE (THETA_2)
R = 6371.0              # Earth Radius (km)

# ZENITH ANGLE   # ranges for 90 to 180
theta_zenith = np.deg2rad(134.8)

# 2. Calculate the total chord length L (DQ) using your Law of Cosines formula
L = -2*R*np.cos(theta_zenith)

print(f"Calculated Chord Length L for zenith angle {np.rad2deg(theta_zenith)}° = {L:.2f} km")

# FIXED: 1D PREM Density Lookup Helper Function
def get_prem_density(r_val):
    x_val = r_val / R
    if 0.0 <= r_val < 1221.5:
        return 13.0885 - 8.8381 * (x_val**2)               # Inner Core
    elif 1221.5 <= r_val < 3480.0:
        return 12.5815 - 1.2638*x_val - 3.6426*(x_val**2) - 5.5281*(x_val**3) # Outer Core
    elif 3480.0 <= r_val < 5701.0:
        return 7.9565 - 6.4761*x_val + 5.5283*(x_val**2) - 3.0807*(x_val**3)  # Lower Mantle
    elif 5701.0 <= r_val < 5771.0:
        return 5.3197 - 1.4836 * x_val                     # Transition Zone
    elif 5771.0 <= r_val < 5971.0:
        return 11.2494 - 8.0298 * x_val                    # Middle Transition
    elif 5971.0 <= r_val < 6151.0:
        return 7.1089 - 3.8045  * x_val                    # Middle Transition
    elif 6151.0 <= r_val < 6346.6:
        return 2.6910 + 0.6924 * x_val                     # Upper Mantle/Lid
    elif 6346.6 <= r_val < 6356.0:
        return 2.9000                                      # Lower Crust
    elif 6356.0 <= r_val < 6368.0:
        return 2.6000                                      # Upper Crust
    elif 6368.0 <= r_val <= 6371.0:
        return 1.0200                                      # Ocean Layer
    else:
        return 2.6000                                      # Safety fallback

# GENERATING PREM PROFILE VARIABLE 's' (varying from 0 - L)
num_slices = 380    # Number of discrete segments along the chord
s_edges = np.linspace(0, L, num_slices + 1)
ds_km = L / num_slices

# FIXED: Added explicit grouping parentheses to denominator to resolve order-of-operations bug
total_theta = np.arccos(1 - (L**2 / (2 * R**2)))

segments = []
for i in range(num_slices):
    s_current = s_edges[i] + 0.5 * ds_km   # slice midpoint
    r_val = np.sqrt(R**2 + s_current**2 + 2 * R * s_current * np.cos(theta_zenith))
    x_val = r_val / R
    rho_val = get_prem_density(r_val)
    segments.append({"dx_km": ds_km, "rho": rho_val})

Ye = 0.5

# PMNS matrix
def U_pmns(t12, t13, t23, CP):
    c12, s12 = np.cos(t12), np.sin(t12)
    c13, s13 = np.cos(t13), np.sin(t13)
    c23, s23 = np.cos(t23), np.sin(t23)
    e_M = np.exp(-1j * CP)
    e_P = np.exp(+1j * CP)
    return np.array([
        [c12*c13,                     s12*c13,                     s13*e_M],
        [-s12*c23 - c12*s23*s13*e_P,  c12*c23 - s12*s23*s13*e_P,  s23*c13],
        [ s12*s23 - c12*c23*s13*e_P, -c12*s23 - s12*c23*s13*e_P,  c23*c13]
    ], dtype=complex)

# Main loop over CP phases
for CP in deltaCP_list:
    U = U_pmns(t12, t13, t23, CP)
    P_uu_vals = []

    for Ei in E:
        E_eV = Ei * E_GeV_2_eV
        H_f_vac = U @ np.diag([0, dm21 / (2 * E_eV), dm31 / (2 * E_eV)]) @ U.conjugate().T

        # Initialize total propagation matrix for this specific energy point
        S_total = np.identity(3, dtype=complex)

        for seg in segments:
            dx_km = seg["dx_km"]
            dx_eV = dx_km * km_2_eV
            V = 7.56e-14 * seg["rho"] * Ye
            H_f_matter = H_f_vac + np.diag([V, 0, 0])

            # Computational results per layer:
            evals, evecs = np.linalg.eigh(H_f_matter)
            W, lambdas = evecs, evals

            phase = np.exp(-1j * lambdas * dx_eV)
            S_layer = W @ np.diag(phase) @ W.conjugate().T

            # Sequential matrix multiplication updates total baseline propagation
            S_total = S_layer @ S_total

        # Extract transition amplitudes (Initial flavor is Muon neutrino at Index 1)
        A_uu = S_total[1, 1]
        P_uu_vals.append(np.abs(A_uu)**2)

    P_uu_vals = np.array(P_uu_vals)

    # PLOT 1: Survival Probability Across The Energy Spectrum
    plt.figure(figsize=(10, 5))
    plt.xscale('log')
    ax = plt.gca()
    ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
    plt.xticks([0.5, 1, 2, 5, 10, 20, 40])
    plt.plot(E, P_uu_vals, label="$\\nu_{\\mu} \\rightarrow \\ \\nu_{\\mu}$", color='orange', lw=1.5)
    plt.xlabel(r"$E$ (GeV)")
    plt.ylabel("Survival Probability")
    plt.title(fr"PREM Model Survival Probability ($\theta_{{zenith}}$ = {np.rad2deg(theta_zenith):.1f}°, $\delta_{{CP}}$ = {np.rad2deg(CP):.1f}°)")
    plt.legend(loc="upper right")
    plt.grid(True, which="both", ls="--", alpha=0.7)
    plt.ylim(-0.05, 1.05)
    plt.show()

# PLOT 2: Radial Density Reference Curve (Placed cleanly outside the flavor iteration loop)
r_grid = np.linspace(0, 6371, 2000)
rho_grid = np.array([get_prem_density(r) for r in r_grid])

plt.figure(figsize=(8, 4))
plt.plot(r_grid, rho_grid, color='crimson', lw=2, label="PREM Density profile")
plt.axvline(x=1221.5, color='gray', ls='--', alpha=0.5, label='Inner/Outer Core Bound')
plt.axvline(x=3480.0, color='black', ls='--', alpha=0.7, label='Core-Mantle Boundary (CMB)')
plt.xlabel("Radius from Earth Center $r$ (km)")
plt.ylabel(r"Density $\rho$ ($\mathrm{g/cm^3}$)")
plt.title(r"1D Profile: Density ($\rho$) Variation vs. Radius ($r$)")
plt.grid(True, ls=':', alpha=0.6)
plt.legend(loc="upper right")
plt.xlim(-100, 6500)
plt.ylim(0, 14.5)
plt.show()


