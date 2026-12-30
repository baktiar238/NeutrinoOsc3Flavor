<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NeutrinoOsc3Flavor</title>
<link href="https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600&family=Source+Serif+4:wght@400;600&display=swap" rel="stylesheet">
<script>window.MathJax={tex:{inlineMath:[['$','$']]}};</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>
<style>
:root{color-scheme:light;--bg:#fbfcfe;--ink:#17202e;--muted:#566176;--line:#d8dfea;--code:#eef2f8;--link:#1f5f99}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#101722;--ink:#e6ebf3;--muted:#a3aec0;--line:#2a3648;--code:#1a2433;--link:#86bdee}}
*{box-sizing:border-box} html{scroll-behavior:smooth}
@media (prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
body{margin:0;background:var(--bg);color:var(--ink);font:1.075rem/1.65 "Source Serif 4",Georgia,serif}
a{color:var(--link)}
header,.wrap,footer{max-width:68rem;margin:auto;padding:0 1.25rem}
header{padding-top:3.5rem;padding-bottom:1.5rem}
h1{font-size:clamp(2rem,6vw,3.4rem);line-height:1.1;margin:0 0 1rem;overflow-wrap:anywhere}
header p{max-width:46rem}
.flavors{height:5px;margin-top:1.5rem;background:linear-gradient(90deg,#1f77b4 0 33.3%,#ff7f0e 0 66.6%,#2ca02c 0)}
h1,h2,h3,nav,th,.button{font-family:"Source Sans 3",system-ui,sans-serif}
.button{display:inline-block;margin-right:1.25rem;font-weight:600}
.wrap{display:grid;grid-template-columns:13rem minmax(0,1fr);gap:3rem}
nav{position:sticky;top:0;align-self:start;padding-top:2rem;max-height:100vh;overflow:auto}
nav a{display:block;padding:.2rem 0;text-decoration:none;color:var(--muted)} nav a:hover{color:var(--link)}
h2{margin:2.5rem 0 .75rem;font-size:1.7rem;border-bottom:1px solid var(--line)}
.scroll,pre,mjx-container[display="true"]{overflow-x:auto;overflow-y:hidden;max-width:100%}
table{border-collapse:collapse;width:100%;font-size:.95rem} th,td{border-bottom:1px solid var(--line);padding:.5rem .6rem;text-align:left}
code{background:var(--code);padding:.1em .3em;border-radius:3px;font-size:.88em;overflow-wrap:anywhere}
pre{background:var(--code);padding:1rem;border-radius:4px} pre code{padding:0;overflow-wrap:normal}
.plot{display:block;background:#fff;border:1px solid var(--line);padding:.5rem} .plot img{display:block;width:100%;height:auto}
blockquote{margin:0;border-left:3px solid var(--line);padding-left:1rem}
footer{padding-top:2rem;padding-bottom:3rem;color:var(--muted)}
@media (max-width:760px){.wrap{display:block} nav{position:static;display:flex;flex-wrap:wrap;gap:0 1rem;padding-top:0}}
</style>
</head>
<body>
<header>
<h1>NeutrinoOsc3Flavor</h1>
<p>A lightweight, transparent Python framework for three-flavor neutrino oscillation probabilities in vacuum, constant-density matter and a layered Earth (PREM), with explicit dependence on the CP phase $\delta_{CP}$.</p>
<p>It is intended for teaching, theoretical cross-checks and benchmarking. It does not replace experiment-grade toolkits such as GLoBES or nuSQuIDS.</p>
<a class="button" href="https://github.com/baktiar238/NeutrinoOsc3Flavor">View the code on GitHub</a>
<a class="button" href="https://arxiv.org/abs/2602.02578">Read the paper</a>
<div class="flavors" aria-hidden="true"></div>
</header>
<div class="wrap">
<nav aria-label="Sections"><a href="#contents">Contents</a><a href="#installation-and-use">Installation and use</a><a href="#method">Method</a><a href="#example-results">Example results</a><a href="#limitations">Limitations</a><a href="#roadmap">Roadmap</a><a href="#changelog">Changelog</a><a href="#citation">Citation</a><a href="#contributing-and-support">Contributing and support</a><a href="#license">License</a></nav>
<main>
<h2 id="contents">Contents</h2>
<div class="scroll"><table>
<thead>
<tr>
<th>Script</th>
<th>Medium</th>
<th>Initial flavor</th>
<th>Output</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>NeutrinoOsc3Flavor - Vacuum.py</code></td>
<td>Vacuum, $L = 1300$ km</td>
<td>$\nu_e$</td>
<td>$P_{ee}, P_{e\mu}, P_{e\tau}$ for several $\delta_{CP}$</td>
</tr>
<tr>
<td><code>NeutrinoOsc3Flavor - Constant Matter.py</code></td>
<td>$\rho = 2.8$ g/cm³, $L = 1300$ km</td>
<td>$\nu_\mu$</td>
<td>$P_{\mu e}, P_{\mu\mu}, P_{\mu\tau}$ for several $\delta_{CP}$</td>
</tr>
<tr>
<td><code>Varying Matter with PREM.py</code></td>
<td>PREM Earth, set by zenith angle</td>
<td>$\nu_\mu$</td>
<td>$P_{\mu\mu}$ and the density profile</td>
</tr>
</tbody>
</table></div>
<h2 id="installation-and-use">Installation and use</h2>
<p>Requires Python 3 with NumPy and Matplotlib.</p>
<pre><code class="language-bash">git clone https://github.com/baktiar238/NeutrinoOsc3Flavor.git
cd NeutrinoOsc3Flavor
pip install numpy matplotlib

python &quot;NeutrinoOsc3Flavor - Vacuum.py&quot;
python &quot;NeutrinoOsc3Flavor - Constant Matter.py&quot;
python &quot;Varying Matter with PREM.py&quot;
</code></pre>
<p>Parameters are set at the top of each script. The PREM script takes under a minute on a typical machine.</p>
<h2 id="method">Method</h2>
<p>Flavor and mass states are related by the PMNS matrix, $\nu_\alpha = \sum_i U_{\alpha i}\,\nu_i$, in the standard parametrisation.</p>
<p><strong>Vacuum.</strong> The analytic expression</p>
<p>$$
P_{\alpha\beta} = \delta_{\alpha\beta}
- 4\sum_{i&gt;j} \mathrm{Re}\left(U^*_{\alpha i}U_{\beta i}U_{\alpha j}U^*_{\beta j}\right)\sin^2\frac{\Delta m^2_{ij}L}{4E}
+ 2\sum_{i&gt;j} \mathrm{Im}\left(U^*_{\alpha i}U_{\beta i}U_{\alpha j}U^*_{\beta j}\right)\sin\frac{\Delta m^2_{ij}L}{2E}
$$</p>
<p><strong>Constant matter.</strong> The flavor-basis Hamiltonian is</p>
<p>$$
H = \frac{1}{2E}\,U\,\mathrm{diag}\left(0,\ \Delta m^2_{21},\ \Delta m^2_{31}\right)U^\dagger + \mathrm{diag}\left(V_{CC},\ 0,\ 0\right),
\qquad
V_{CC} \simeq 7.56\times10^{-14}\,Y_e\,\rho\ \mathrm{eV}
$$</p>
<p>with $\rho$ in g/cm³ and $Y_e = 0.5$. It is diagonalised numerically to give $S = e^{-iHL}$ and $P_{\alpha\beta} = |S_{\beta\alpha}|^2$. The script also solves the characteristic cubic analytically and prints both sets of eigenvalues (at the last energy point) as a cross-check.</p>
<p><strong>Varying matter.</strong> The chord through the Earth has length $L = -2R\cos\theta_z$ for $90^\circ &lt; \theta_z \le 180^\circ$. It is divided into 380 equal slices, each with the PREM density at its midpoint, and the evolution operators are multiplied in order:</p>
<p>$$
S = S_N S_{N-1} \cdots S_1
$$</p>
<h2 id="example-results">Example results</h2>
<h3 id="vacuum-22">Vacuum, $\delta_{CP} = 45^\circ$</h3>
<p><a class="plot" href="Vacuum (cp phase 45).png"><img src="Vacuum (cp phase 45).png" alt="Vacuum probabilities" loading="lazy"></a></p>
<h3 id="constant-matter-23">Constant matter, $\delta_{CP} = 217^\circ$</h3>
<p><a class="plot" href="Constant Matter (cp phase 217).png"><img src="Constant Matter (cp phase 217).png" alt="Constant matter probabilities" loading="lazy"></a></p>
<h3 id="prem-24-25">PREM, $\theta_z = 134.8^\circ$, $\delta_{CP} = 217^\circ$</h3>
<p>This chord (about 8978 km) stays in the mantle. Core crossing requires $\theta_z \gtrsim 147^\circ$.</p>
<p><a class="plot" href="PREM Model Survival Plot.png"><img src="PREM Model Survival Plot.png" alt="PREM survival probability" loading="lazy"></a></p>
<h3 id="prem-density-profile">PREM density profile</h3>
<p><a class="plot" href="PREM model variation with radius.png"><img src="PREM model variation with radius.png" alt="PREM density profile" loading="lazy"></a></p>
<h2 id="limitations">Limitations</h2>
<ul>
<li>Neutrinos only. Antineutrinos ($\delta_{CP} \to -\delta_{CP}$, $V_{CC} \to -V_{CC}$) are not yet implemented.</li>
<li>Normal mass ordering values are used.</li>
<li>Plane-wave treatment, with no wave-packet decoherence.</li>
<li>$Y_e = 0.5$ everywhere, and no neutrino production height.</li>
</ul>
<h2 id="roadmap">Roadmap</h2>
<ul>
<li>Antineutrino and inverted-ordering options</li>
<li>A shared module for the PMNS matrix, Hamiltonian and parameters</li>
<li>Automated tests (unitarity, vacuum limit, constant-density limit)</li>
<li>Layer-boundary-aware slicing and convergence study</li>
<li>Oscillograms in $(E, \theta_z)$</li>
</ul>
<h2 id="changelog">Changelog</h2>
<ul>
<li>Fixed the sign of the CP phase in the $\mu$ and $\tau$ rows of the PMNS matrix in the constant-matter script. Earlier results with $\delta_{CP} \neq 0^\circ, 180^\circ$ used a non-unitary matrix.</li>
<li>Fixed an undefined variable that stopped the PREM script from running.</li>
<li>PREM slices now sample density at the midpoint.</li>
<li>Corrected energy axis units to GeV.</li>
</ul>
<h2 id="citation">Citation</h2>
<blockquote>
<p>B. W. Farooq, B. S. Koranga, A. Prasad and I. Khan, <em>NeutrinoOsc3Flavor: CP Phase Dependence in Three-Flavor Neutrino Oscillations: A Numerical Study in Vacuum and Matter</em>, <a href="https://arxiv.org/abs/2602.02578">arXiv:2602.02578</a> (2026).</p>
</blockquote>
<h2 id="contributing-and-support">Contributing and support</h2>
<p>Bug reports and suggestions are welcome through GitHub Issues. Pull requests should say what was changed and how it was checked.</p>
<h2 id="license">License</h2>
<p>MIT. See <a href="https://github.com/baktiar238/NeutrinoOsc3Flavor/blob/main/LICENSE">LICENSE</a>.</p>
</main>
</div>
<footer>Baktiar Wasir Farooq</footer>
</body>
</html>
