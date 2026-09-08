import numpy as np
import matplotlib.pyplot as plt

# Oscillation Parameters

dm21 = 7.5e-5      # eV^2
dm31 = 2.5e-3      # eV^2

t12 = np.deg2rad(33.2)
t13 = np.deg2rad(8.6)
t23 = np.deg2rad(46.1)

deltaCP = np.deg2rad(217)  

# Constants

E_GeV_2_eV = 1e9
km_2_eV = 5.06773e9

L = 1300  # km

E = np.logspace(np.log10(0.5), np.log10(10), 1001)  #for smoother plots
Ye = 0.5

# PMNS Matrix (Ahh fuck a long one again)

def U_pmns(t12, t13, t23, CP):

    c12, s12 = np.cos(t12), np.sin(t12)
    c13, s13 = np.cos(t13), np.sin(t13)
    c23, s23 = np.cos(t23), np.sin(t23)

    eCP = np.exp(-1j * CP)

    return np.array([
        [c12*c13,                     s12*c13,                    s13*eCP],
        [-s12*c23 - c12*s23*s13*eCP,  c12*c23 - s12*s23*s13*eCP,  s23*c13],
        [s12*s23 - c12*c23*s13*eCP,   -c12*s23 - s12*c23*s13*eCP, c23*c13]
        ], dtype=complex)

U = U_pmns(t12,t13,t23,deltaCP)

# Constant Density (for DUNE 2.8 g/c.c)

rho_const = 2.8
P_uu_constant = []  #empty

for Ei in E:

    E_eV = Ei * E_GeV_2_eV

    Hvac = U @ np.diag([0, dm21/(2*E_eV), dm31/(2*E_eV)]) @ U.conj().T
    V = 7.56e-14 * rho_const * Ye
    Hmatter = Hvac + np.diag([V,0,0])
    
    evals,evecs = np.linalg.eigh(Hmatter)
    phase = np.exp(-1j * evals * L * km_2_eV)
    S = evecs @ np.diag(phase) @ evecs.conj().T

    A_uu = S[1,1]

    P_uu_constant.append(np.abs(A_uu)**2)

P_uu_constant = np.array(P_uu_constant)


# Tomography Profile according to PREM Model

segments = [

    {"start":0,    "end":226,  "rho":2.6},
    {"start":226,  "end":315,  "rho":2.9},
    {"start":315,  "end":985,  "rho":3.38},
    {"start":985,  "end":1074, "rho":2.9},
    {"start":1074, "end":1300, "rho":2.6}

]

P_uu_tomography = []  #empty

for Ei in E:

    E_eV = Ei * E_GeV_2_eV

    Hvac = U @ np.diag([0, dm21/(2*E_eV), dm31/(2*E_eV)]) @ U.conj().T

    S_total = np.eye(3,dtype=complex)

    for seg in segments:

        dx = seg["end"] - seg["start"]
        dx_eV = dx * km_2_eV

        V = 7.56e-14 * seg["rho"] * Ye
        Hmatter = Hvac + np.diag([V,0,0])

        evals,evecs = np.linalg.eigh(Hmatter)
        phase = np.exp(-1j * evals * dx_eV)

        S_layer = (evecs@ np.diag(phase)@ evecs.conj().T)
        S_total = S_layer @ S_total

    A_uu = S_total[1,1]
    P_uu_tomography.append(np.abs(A_uu)**2)  #values of P_uu are being filled inside

P_uu_tomography = np.array(P_uu_tomography)

# Difference

DeltaP = P_uu_tomography - P_uu_constant


# Plot Probabilities

plt.figure(figsize=(10,6))

plt.xscale('log')

plt.plot(E,P_uu_constant,lw=2,label='Constant Density')

plt.plot(E,P_uu_tomography,'--',lw=2,label='Tomography Profile')

plt.xlabel(r'$E$ (GeV)')
plt.ylabel(r'$P_{\mu \mu}$')
plt.title(r'$\nu_\mu \rightarrow \nu_\mu$')
plt.grid(True,which='both')
plt.legend()

plt.show()


# Plot Difference

plt.figure(figsize=(9,6))

plt.xscale('log')

plt.plot(E, DeltaP, color='red',lw=2,   label=r'$\Delta P_{\mu \mu}$')

plt.axhline(0,color='black',ls='--')

plt.xlabel(r'$E$ (GeV)')
plt.ylabel(r'$P_{\mu \mu}^{\rm tomo}'r'-'r'P_{\mu \mu}^{\rm const}$')
plt.title('Matter Profile Effect')

plt.grid(True,which='both')
plt.legend()

plt.show()

# Maximum Difference

print("Maximum |ΔP| = ",np.max(np.abs(DeltaP)))
