# NeutrinoOsc3Flavor

**[View the project website](https://baktiar238.github.io/NeutrinoOsc3Flavor/)**

A lightweight, transparent Python framework for three-flavor neutrino oscillation probabilities in vacuum, constant-density matter and a layered Earth (PREM), with explicit dependence on the CP phase $\delta_{CP}$.

It is intended for teaching, theoretical cross-checks and benchmarking. It does not replace experiment-grade toolkits such as GLoBES or nuSQuIDS.

## Contents

| Script | Medium | Initial flavor | Output |
|---|---|---|---|
| `NeutrinoOsc3Flavor - Vacuum.py` | Vacuum, $L = 1300$ km | $\nu_e$ | $P_{ee}, P_{e\mu}, P_{e\tau}$ for several $\delta_{CP}$ |
| `NeutrinoOsc3Flavor - Constant Matter.py` | $\rho = 2.8$ g/cm³, $L = 1300$ km | $\nu_\mu$ | $P_{\mu e}, P_{\mu\mu}, P_{\mu\tau}$ for several $\delta_{CP}$ |
| `Varying Matter with PREM.py` | PREM Earth, set by zenith angle | $\nu_\mu$ | $P_{\mu\mu}$ and the density profile |

## Installation and use

Requires Python 3 with NumPy and Matplotlib.

```bash
git clone https://github.com/baktiar238/NeutrinoOsc3Flavor.git
cd NeutrinoOsc3Flavor
pip install numpy matplotlib

python "NeutrinoOsc3Flavor - Vacuum.py"
python "NeutrinoOsc3Flavor - Constant Matter.py"
python "Varying Matter with PREM.py"
```

Parameters are set at the top of each script. The PREM script takes under a minute on a typical machine.

## Method

Flavor and mass states are related by the PMNS matrix, $\nu_\alpha = \sum_i U_{\alpha i}\,\nu_i$, in the standard parametrisation.

**Vacuum.** The analytic expression

$$
P_{\alpha\beta} = \delta_{\alpha\beta}
- 4\sum_{i>j} \mathrm{Re}\left(U^*_{\alpha i}U_{\beta i}U_{\alpha j}U^*_{\beta j}\right)\sin^2\frac{\Delta m^2_{ij}L}{4E}
+ 2\sum_{i>j} \mathrm{Im}\left(U^*_{\alpha i}U_{\beta i}U_{\alpha j}U^*_{\beta j}\right)\sin\frac{\Delta m^2_{ij}L}{2E}
$$

**Constant matter.** The flavor-basis Hamiltonian is

$$
H = \frac{1}{2E}\,U\,\mathrm{diag}\left(0,\ \Delta m^2_{21},\ \Delta m^2_{31}\right)U^\dagger + \mathrm{diag}\left(V_{CC},\ 0,\ 0\right),
\qquad
V_{CC} \simeq 7.56\times10^{-14}\,Y_e\,\rho\ \mathrm{eV}
$$

with $\rho$ in g/cm³ and $Y_e = 0.5$. It is diagonalised numerically to give $S = e^{-iHL}$ and $P_{\alpha\beta} = |S_{\beta\alpha}|^2$. The script also solves the characteristic cubic analytically and prints both sets of eigenvalues (at the last energy point) as a cross-check.

**Varying matter.** The chord through the Earth has length $L = -2R\cos\theta_z$ for $90^\circ < \theta_z \le 180^\circ$. It is divided into 380 equal slices, each with the PREM density at its midpoint, and the evolution operators are multiplied in order:

$$
S = S_N S_{N-1} \cdots S_1
$$

## Example results

### Vacuum, $\delta_{CP} = 45^\circ$
![Vacuum probabilities](Vacuum%20%28cp%20phase%2045%29.png)

### Constant matter, $\delta_{CP} = 217^\circ$
![Constant matter probabilities](Constant%20Matter%20%28cp%20phase%20217%29.png)

### PREM, $\theta_z = 134.8^\circ$, $\delta_{CP} = 217^\circ$
This chord (about 8978 km) stays in the mantle. Core crossing requires $\theta_z \gtrsim 147^\circ$.

![PREM survival probability](PREM%20Model%20Survival%20Plot.png)

### PREM density profile
![PREM density profile](PREM%20model%20variation%20with%20radius.png)

## Limitations

- Neutrinos only. Antineutrinos ($\delta_{CP} \to -\delta_{CP}$, $V_{CC} \to -V_{CC}$) are not yet implemented.
- Normal mass ordering values are used.
- Plane-wave treatment, with no wave-packet decoherence.
- $Y_e = 0.5$ everywhere, and no neutrino production height.

## Roadmap

- Antineutrino and inverted-ordering options
- A shared module for the PMNS matrix, Hamiltonian and parameters
- Automated tests (unitarity, vacuum limit, constant-density limit)
- Layer-boundary-aware slicing and convergence study
- Oscillograms in $(E, \theta_z)$

## Changelog

- Fixed the sign of the CP phase in the $\mu$ and $\tau$ rows of the PMNS matrix in the constant-matter script. Earlier results with $\delta_{CP} \neq 0^\circ, 180^\circ$ used a non-unitary matrix.
- Fixed an undefined variable that stopped the PREM script from running.
- PREM slices now sample density at the midpoint.
- Corrected energy axis units to GeV.

## Citation

> B. W. Farooq, B. S. Koranga, A. Prasad and I. Khan, *NeutrinoOsc3Flavor: CP Phase Dependence in Three-Flavor Neutrino Oscillations: A Numerical Study in Vacuum and Matter*, [arXiv:2602.02578](https://arxiv.org/abs/2602.02578) (2026).

## Contributing and support

Bug reports and suggestions are welcome through GitHub Issues. Pull requests should say what was changed and how it was checked.

## License

MIT. See [LICENSE](LICENSE).
