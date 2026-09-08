import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Neutrino Oscillation parameters
dm21 = 7.5e-5       # eV^2
dm31 = 3.2e-3       # eV^2
t12 = np.deg2rad(45)
t13 = np.deg2rad(5)
t23 = np.deg2rad(45)
deltaCP_list = np.deg2rad([217])  # Fixed: Restored the [180] array argument

# Constants for unit conversions
E_GeV_2_eV = 1e9
km_2_eV = 5.06773e9  # 1 km = 5.06773×10^9 eV^-1

# Energy grid setup (in GeV)
E = np.linspace(0.5, 40, 5000)

# Multi-layer density segments array (Tomography Profile)
segments = [
    {"start": 0,    "end": 226,  "rho": 2.6},
    {"start": 226,  "end": 315,  "rho": 2.9},
    {"start": 315,  "end": 985,  "rho": 3.38},
    {"start": 985,  "end": 1074, "rho": 2.9},
    {"start": 1074, "end": 1300, "rho": 2.6}
]

Ye = 0.5

# PMNS matrix
def U_pmns(t12, t13, t23, CP):
    c12, s12 = np.cos(t12), np.sin(t12)
    c13, s13 = np.cos(t13), np.sin(t13)
    c23, s23 = np.cos(t23), np.sin(t23)
    e_CP = np.exp(-1j * CP)

    return np.array([
        [c12*c13,                     s12*c13,                     s13*e_CP],
        [-s12*c23 - c12*s23*s13*e_CP,  c12*c23 - s12*s23*s13*e_CP,  s23*c13],
        [ s12*s23 - c12*c23*s13*e_CP, -c12*s23 - s12*c23*s13*e_CP,  c23*c13]
    ], dtype=complex)

# Main loop over CP phases
for CP in deltaCP_list:
    U = U_pmns(t12, t13, t23, CP)
    P_ue_vals, P_uu_vals, P_ut_vals = [], [], []

    for Ei in E:
        E_eV = Ei * E_GeV_2_eV
        H_f_vac = U @ np.diag([0, dm21/(2*E_eV), dm31/(2*E_eV)]) @ U.conjugate().T

        # Initialize total propagation matrix for this specific energy point
        S_total = np.identity(3, dtype=complex)

        for seg in segments:
            dx_km = seg["end"] - seg["start"]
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
        A_ue = S_total[0, 1]
        A_uu = S_total[1, 1]
        A_ut = S_total[2, 1]

        P_ue_vals.append(np.abs(A_ue)**2)
        P_uu_vals.append(np.abs(A_uu)**2)
        P_ut_vals.append(np.abs(A_ut)**2)
        
    # Convert list outputs to mathematical NumPy arrays
    P_ue_vals = np.array(P_ue_vals)
    P_uu_vals = np.array(P_uu_vals)
    P_ut_vals = np.array(P_ut_vals)

    # Plotting code execution
    print("Final energy step eigenvalues (lambdas) =", lambdas)
    plt.figure(figsize=(10, 6))
    plt.xscale('log')
    
    # Custom logarithmic axis layout mapping GeV array indices to custom MeV ticks
    ticks = [0.5, 1, 5, 10]
    labels = ['500', '1000', '5000', r'$10^4$']
    plt.xticks(ticks, labels)
    
    # Modified: All three probability channels are now active and plotted
    #plt.plot(E, P_ue_vals, label="$\\nu_{\\mu} \\rightarrow \\ \\nu_{e}$", color='blue', lw=1.5)
    plt.plot(E, P_uu_vals, label="$\\nu_{\\mu} \\rightarrow \\ \\nu_{\\mu}$", color='orange', lw=1.5)
    #plt.plot(E, P_ut_vals, label="$\\nu_{\\mu} \\rightarrow \\ \\nu_{\\tau}$", color='green', lw=1.5)
    
    plt.xlabel(r"$E$ (MeV)")
    plt.ylabel("Oscillation Probability")
    plt.title(f"Tomography Transition Probabilities in Matter ($\\delta$ = {np.rad2deg(CP)}°)")
    plt.legend(loc="upper right")
    plt.grid(True, which="both", ls="--", alpha=0.7)
    plt.ylim(-0.05, 1.05)
    plt.show()
