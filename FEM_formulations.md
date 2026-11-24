# Finite Element Formulations Used in This Project

This document collects the formulations behind the transformer model: the 3D NGSolve finite-element solves (`simulation_ngsolve*.py`), the 2D FEMM solves (`femm/`), and how their matrices and losses enter the high-frequency circuit model (`SWF.py`, `HF_model_ui.py`). For each it gives the strong form, the weak or circuit form actually implemented, and the homogenization formulas that turn a stranded winding or a laminated core into a solvable material.

Conventions: phasors $e^{+j\omega t}$, $\omega = 2\pi f$. A lossy permeability is written $\mu = \mu' - j\mu''$ with $\mu'' \ge 0$. Matrices are turn-level: one row/column per ring, primary rings first ($N_1$), then secondary ($N_2$), $N = N_1 + N_2$. Files store capacitance in pF and inductance in nH; they are used as computed, without any correction factor.

---

## Part A — 3D finite elements (NGSolve)

## 1. Electrostatics — Capacitance (`run_capacitance`)

**Strong form** (Laplace equation for the electric scalar potential φ, no free charge):

$$
\nabla\cdot(\varepsilon \nabla \varphi) = 0 \quad \text{in } \Omega
$$

with Dirichlet conditions `φ = 1` on the driven conductor's surface, `φ = 0` on all other conductor surfaces (each conductor solved as its own driven case to build the full capacitance matrix), and $\varepsilon = \varepsilon_0 \varepsilon_r$ piecewise-constant per material (from `config.py`'s `MATERIALS[...]["ngsolve"]["eps_r"]`).

**Weak form** (H¹ Galerkin):

$$
\int_\Omega \varepsilon\, \nabla u \cdot \nabla v \, dV = 0 \qquad \forall v \in H^1_0(\Omega)
$$

Capacitance is extracted from the stored electrostatic energy of the solved field, then reduced (Core folded into the diagonal) to match Q3D's reported convention. The stored matrix is in **branch form**: off-diagonal $C_{ij} \ge 0$ is the capacitance between rings $i$ and $j$, the diagonal is each ring's capacitance to ground/core.

---

## 2. DC Conduction — DC Resistance (`run_dc_resistance`)

**Strong form** (steady-state current conservation, no volumetric source):

$$
\nabla\cdot(\sigma \nabla \varphi) = 0 \quad \text{in } \Omega_\text{ring}
$$

solved **per ring independently** (each ring's own solid, not the full assembly), with Dirichlet `φ=1` on the `_hi` terminal face, `φ=0` on the `_gnd` terminal face. The STEP geometry is loaded once and reused for every ring.

**Weak form**:

$$
\int_{\Omega_\text{ring}} \sigma_\text{eff}\, \nabla u \cdot \nabla v \, dV = 0
$$

Resistance from the dissipated power identity:

$$
R = \frac{V^2}{P}, \qquad P = \int_{\Omega_\text{ring}} \sigma_\text{eff}\, |\nabla \varphi|^2 \, dV, \quad V = 1\text{ V}
$$

$\sigma_\text{eff}$ is either the bulk copper conductivity $\sigma_\text{Cu}$ (solid-conductor assumption, validated against Q3D to <0.2%), or $\sigma_\text{Cu} \cdot k_\text{fill}$ (the litz `fill_factor`) when `config.DC_RESISTANCE_LITZ_AWARE = True` — see §4.

---

## 3. DC Magnetostatics — Self/Mutual Inductance (`run_inductance`)

**Strong form** (Ampère's law, magnetoquasistatic, in terms of the magnetic vector potential **A**, $\mathbf B = \nabla\times\mathbf A$):

$$
\nabla\times\!\big(\nu \,\nabla\times \mathbf A\big) = \mathbf J \quad \text{in } \Omega, \qquad \mathbf A = 0 \text{ on } \partial\Omega_\text{outer}
$$

with $\nu = 1/(\mu_0\mu_r)$ piecewise-constant (Core: $\mu_r\approx 30000$; windings, air gap, air: $\mu_r=1$), and $\mathbf J$ the ring's own current density (built by a separate closed-loop, EMF-driven DC-conduction "battery" sub-solve, normalized to exactly 1 A — see `_solve_ring_current`).

**Weak form**, H(curl) Galerkin, with a small Tikhonov-style regularization to remove the curl-curl operator's null space (gradient fields):

$$
\int_\Omega \nu\, (\nabla\times \mathbf u)\cdot(\nabla\times \mathbf v)\, dV \;+\; \text{reg}\!\int_\Omega \mathbf u\cdot \mathbf v\, dV \;=\; \int_\Omega \mathbf J \cdot \mathbf v\, dV
$$

Self/mutual inductance from the energy identity, for unit-normalized currents:

$$
L_{ij} = \int_\Omega \mathbf A_i \cdot \mathbf J_j \, dV
$$

(the discrete form of $L_{ij} = \Psi_i/I_j$, cross-validated against an independent flux calculation $L = \Phi/I$ through a cut plane, to ~1%).

**Stacking factor**: the core's share of the energy is weighted by the lamination stacking factor (`MATERIALS["Core"]["ac"]["fill_factor"]`). The air gap (`entrefer`) is **not** weighted — it is air, not lamination; weighting it under-estimated $L$ by ~25% (the gap stores ~90% of the magnetizing energy).

---

## 4. Frequency-Domain (Litz) Sweep — AC Inductance & Resistance (`simulation_ngsolve_litz.run_litz_sweep`)

**Strong form** — same Ampère's-law PDE as §3, but $\nu$ is now **complex** and **frequency-dependent** in the winding and core regions, while $\mathbf J$ stays the same real 1 A current distribution (valid because Litz wire keeps each strand's own current uniform well past the frequencies of interest):

$$
\nabla\times\!\big(\nu(\omega) \,\nabla\times \mathbf A(\omega)\big) = \mathbf J, \qquad
\nu(\omega) = \frac{1}{\mu_0\,\mu_\text{complex}(\omega)}
$$

**Weak form** — identical structure to §3 over a **complex** H(curl) space $\mathbf u,\mathbf v \in H(\mathrm{curl};\mathbb C)$.

**Extraction**, for unit currents:

$$
L_\text{complex}(\omega) = \int_\Omega \mathbf A(\omega)\cdot \mathbf J \, dV, \qquad
L(\omega) = \operatorname{Re} L_\text{complex}, \qquad R_\text{ac,added}(\omega) = -\,\omega\,\operatorname{Im} L_\text{complex}
$$

(The minus sign was fixed empirically: it is the sign that gives $R_\text{ac} \ge 0$ at every tested frequency with the code's own complex-permeability sign convention.)

### 4.1 Litz-wire winding model — complex permeability (Bessel formula)

Each winding is a bundle of thin insulated round strands, homogenized into one bulk region whose complex permeability reproduces each strand's own radial skin effect:

$$
k = \frac{1-j}{\delta}, \qquad \delta = \sqrt{\frac{2}{\omega\,\mu_0\,\mu_r\,\sigma}}, \qquad
\boxed{\;\mu_\text{complex}(\omega) = \mu_r \cdot \frac{2}{ka}\cdot\frac{J_1(ka)}{J_0(ka)}\;}
$$

with $a$ the strand radius. Implemented in `complex_mu_litz()`.

**Limitation**: strand skin effect only — no strand-to-strand *proximity* effect. Proximity loss is taken from FEMM (§8) or from the Fr/Gr formula (§10.3) instead.

### 4.2 Core model — complex permeability (lamination formula)

$$
\boxed{\;\mu_\text{complex}(\omega) = \mu_r \cdot \frac{\tanh(kd/2)}{kd/2}\;}, \qquad
\boxed{\;\mu_\text{eff}(\omega) = 1 + f\,\big(\mu_\text{complex}(\omega) - 1\big)\;}
$$

$d$ = lamination thickness, $f$ = stacking factor (`core_mu_effective()`). The NGSolve code writes $k = (1-j)/\delta$; §10.4 writes the same physics with $k=(1+j)/\delta$ so that $\operatorname{Im}\mu<0$ is a loss under $e^{+j\omega t}$. The magnitudes are identical.

Because most of a gapped transformer's inductance is magnetizing, even the core's small loss tangent can dominate the total $R_\text{ac}$ seen this way. The core parameters (`sigma_ac`, `lamination_thickness_m`, `fill_factor`) set that loss directly.

---

## 5. AC/DC Ratio Sweep (`simulation_ngsolve_litz_ratio.run_ratio_sweep`)

Not a new PDE — reuses §4 on a small representative sample of turns near the middle of each winding, solved **together** with **reversed, ampere-turn-balanced** currents ($I_s = -I_p\,n_p/n_s$ over the activated turns: the short-circuit/load condition). Per winding:

$$
\text{ratio}_L(\omega) = \left|\frac{\operatorname{Re} L_\text{series}(\omega)}{L_\text{series}(0)}\right|, \qquad
\text{ratio}_R(\omega) = \left|\frac{R_\text{dc} + R_\text{ac,added}(\omega)}{R_\text{dc}}\right|
$$

$L_\text{series}$ is the sum of the sample's self+mutual submatrix. The absolute value is kept because, under reversed loading, the extracted apparent impedance $j\omega(L_{11} + M I_2/I_1)$ can turn negative at high frequency when the core is lossy. The scalar ratios are broadcast onto every turn of the winding (diagonal per frequency) as `R_ratio_ngsolve.mat` / `L_ratio_ngsolve.mat`.

---

## Part B — 2D finite elements (FEMM)

## 6. Common 2D model

All FEMM scripts cut the same 3D STEP model on the constant-$z$ plane the 2D views use (`cut_plane_z()`), and solve a **planar** problem extruded over the core depth `config.col_depth`. Values are per that depth: they are not a 3D integral over the real turn path, so FEMM results are used as **ratios** (§8–9) or compared in shape, not absolute scale, with the 3D matrices.

**Magnetics** (out-of-plane vector potential $A_z$):

$$
\text{DC: } -\nabla\cdot\big(\nu\,\nabla A_z\big) = J_z, \qquad
\text{AC: } -\nabla\cdot\big(\nu(\omega)\,\nabla A_z\big) + j\omega\sigma A_z = J_{z,\text{src}}
$$

with an asymptotic open boundary (`mi_makeABC`). A ring is a closed loop, so the cut shows **two faces carrying opposite currents**: each ring's left face gets turns $=+1$, its right face $-1$, both in that ring's circuit.

**Materials**:
- Windings: FEMM's Litz-wire material (LamType 5) — FEMM's own homogenization of strand **skin and proximity** effect from strand diameter, strand count, fill factor and conductivity (`MATERIALS[...]["litz"]`). The strand count must fit the conductor ($n\pi d^2/4 \le$ conductor area); otherwise the proximity loss is inflated roughly as $n^2$.
- Core: FEMM **laminated in-plane** material (LamType 0, $\text{Lam}_d>0$) with $\mu_r$, lamination thickness and stacking factor. The laminations stack along $z$, i.e. in the cut plane — the case FEMM homogenizes itself (the edge-on types LamType 1/2 do not match this orientation and crash the solver). Its conductivity is **0 (lossless core) by default**; `--core-losses` sets it to `sigma_ac`.

**Circuit extraction**. For a series circuit carrying $I$, FEMM reports its voltage $V$ and flux linkage $\lambda$. The split used throughout is

$$
L = \frac{\lambda}{I}\ \ (\text{complex}), \qquad R = \frac{\operatorname{Re}\big(V - j\omega\lambda\big)}{I}, \qquad \text{so} \quad \frac{V}{I} = R + j\omega L
$$

$R$ is the conductor's own resistive drop; losses that FEMM computes through a complex permeability — litz proximity, and the core when lossy — appear as $\operatorname{Im} L$ ($j\omega(L'-jL'') = \omega L'' + j\omega L'$), attached to the flux that causes them.

## 7. Electrostatics (`femm/sim_electrostatic.py`)

$$
\nabla\cdot(\varepsilon\,\nabla V) = 0
$$

with the insulators (layer, primary–secondary) and the air gap as their own regions. Conductors are held either at one potential per winding (core at 0 V), or each ring at its own instantaneous voltage taken from an HF time-domain export (`hf_voltages.json`, `--from-hf`), giving the real field distribution at that instant.

Self/mutual inductance (`femm/sim_inductance.py`) uses the same model at DC with one circuit per ring: ring $j$ alone at 1 A gives column $j$, $L_{ij} = \lambda_i / I_j$, symmetrized.

## 8. Litz AC/DC ratio per winding (`femm/sim_litz_ratio.py`)

Whole-winding aggregate values (all turns of a winding in one series circuit), broadcast over that winding's rows. A DC solve gives the reference. Two injections:

**Combined injection (default — load condition).** One solve per frequency with the secondary reversed and ampere-turn balanced, $I_s = -I_p N_1/N_2$, so the windings see the **leakage** field they see in operation. With a lossless core:

$$
\text{ratio}_R(\omega) = \frac{\operatorname{Re}\big(V(\omega)/I\big)}{R_\text{dc}}
$$

per winding — the litz skin and proximity loss as a **series** resistance ($\propto I^2$). Only `R_ratio_femm.mat` is written. (With a lossless core the reflected term $j\omega M I_2/I_1$ is purely reactive, so $\operatorname{Re}(V/I)$ contains only winding loss; the negative values once seen with this injection came from a lossy core.)

**Separate injection.** Each winding driven alone (1 A, the other 0 A), two solves per frequency. With the §6 split, per winding: $\text{ratio}_R = R(\omega)/R(0)$ (real) and the complex $\text{ratio}_L = L(\omega)/L(0)$; the primary–secondary blocks use the **directly extracted mutual**, $M = \lambda_\text{idle}/I_\text{driven}$ averaged over both solves (reciprocity). Both files are written. With this split $R$ stays near its DC value and the AC losses are in $\operatorname{Im} L$ — so the R_ratio file of this mode is **not** a litz-loss ratio on its own, and the HF model, which has no inductance ratio, should use the combined injection's R_ratio instead.

## 9. Per-ring R and complex L ratios (`femm/sim_rl_complex.py`)

One circuit per ring; at DC and at every frequency each ring $j$ is driven alone at 1 A and every ring's $V_i$, $\lambda_i$ are read, giving full matrices with the §6 split:

$$
L_{ij}(\omega) = \lambda_i, \qquad R_{ij}(\omega) = \operatorname{Re}\big(V_i - j\omega\lambda_i\big)
$$

stored as ratios to the DC solve, in the R_ratio/L_ratio layout (`f_<n>kHz` keys, including `f_0kHz` = identity):

$$
R_\text{ratio}(\omega) = \operatorname{diag}\!\left(\frac{R_{ii}(\omega)}{R_{ii}(0)}\right), \qquad
L_{\text{ratio},\,ij}(\omega) = \frac{L_{ij}(\omega)}{L_{ij}(0)}\ \ (\text{complex, full})
$$

Each ring gets its own ratio. Cost: $(F+1)\,N$ solves. The HF model does not read L_ratio files (§10.2); with this split the per-ring R_ratio stays near 1 and the litz/core losses are in the L_ratio file, so these files are a reference, not an input of the HF model.

---

## Part C — High-frequency circuit model (`SWF.py`)

## 10. Turn-level ladder network

### 10.1 Network equations

Unknowns: node voltages $\mathbf v$ ($N-2$; one reference node per winding removed) and branch (turn) currents $\mathbf i$ ($N$). Terminal excitation $\mathbf v_G$ (4 entries: two terminals per winding). With the topology matrices $\mathbf K$ (branches ↔ nodes), $\mathbf H$ (branches ↔ terminals) and the node/terminal capacitance blocks $\mathbf C_K$, $\mathbf C_H$ built from the branch-form capacitance matrix:

$$
\begin{bmatrix} \mathbf K & \mathbf Z(\omega) \\ j\omega\mathbf C_K + \mathbf G_K & -\mathbf K^{\mathsf T} \end{bmatrix}
\begin{bmatrix} \mathbf v \\ \mathbf i \end{bmatrix}
=
\begin{bmatrix} \mathbf H \\ j\omega\mathbf C_H + \mathbf G_H \end{bmatrix} \mathbf v_G
$$

solved per harmonic (`solve_system_spectrum`); time waveforms are rebuilt by summing the harmonics.

**Loaded terminals** (`solve_loaded`): when two terminals carry a load $\mathbf Y_L$ instead of a source, their voltages $\mathbf v_T$ join the unknowns as a bordered system,

$$
\begin{bmatrix} \mathbf M & \mathbf B \\ \mathbf D & \mathbf E \end{bmatrix}
\begin{bmatrix} \mathbf v \\ \mathbf i \\ \mathbf v_T \end{bmatrix} = \mathbf b, \qquad
\mathbf E = \mathbf Y_{C_{GG}}(T,T) + \mathbf Y_L
$$

with $\mathbf M$ the matrix above, $\mathbf B, \mathbf D$ the terminal columns/rows of the source blocks, $\mathbf C_{GG}$ the 4×4 terminal capacitance, and $\mathbf Y_L$ a floating ($\frac{1}{Z_L}\begin{smallmatrix}1&-1\\-1&1\end{smallmatrix}$) or grounded ($1/Z_L$) series R-L-C load, $Z_L = R_L + j\omega L_L + 1/(j\omega C_L)$.

### 10.2 Branch impedance

$$
\boxed{\;\mathbf Z(\omega) = R_\text{ratio}(\omega)\circ\mathbf R_\text{dc} \;+\; j\omega\Big[\mathbf L_\text{dc} \;+\; \Delta\mathbf L(\omega)\Big]\;}
$$

$\circ$ is the element-wise product. $\mathbf R_\text{dc}$ and $\mathbf L_\text{dc}$ are the 3D matrices (§2, §3). R_ratio is interpolated **linearly in frequency** between the file's simulated frequencies and held at the end values outside the range. There is **no inductance ratio**: $\mathbf L_\text{dc}$ is used as computed, and its only frequency dependence is $\Delta\mathbf L$, the analytic core term of §10.4 (0 when off).

### 10.3 Litz (winding) losses

Either from FEMM — `R_ratio_femm.mat` from the **combined injection** (§8), the recommended source — or analytically from Ferreira's skin/proximity factors (`litz_r_ratio`, option "Fr/Gr" in the HF model). With $\xi = d/(\sqrt2\,\delta)$, strand diameter $d$, and Kelvin functions $\text{ber}_n + j\,\text{bei}_n = J_n\!\big(\xi e^{j3\pi/4}\big)$:

$$
F_R = \frac{\xi}{4\sqrt2}\,\frac{\text{ber}_0(\text{bei}_1-\text{ber}_1) - \text{bei}_0(\text{ber}_1+\text{bei}_1)}{\text{ber}_1^2+\text{bei}_1^2}, \qquad
G_R = -\frac{\xi\pi^2 d^2}{2\sqrt2}\,\frac{\text{ber}_2(\text{ber}_1+\text{bei}_1) - \text{bei}_2(\text{ber}_1-\text{bei}_1)}{\text{ber}_0^2+\text{bei}_0^2}
$$

(time-averaged-power convention, $F_R \to 1/2$ at low frequency). For a winding of $N$ turns of $n$ strands in a window of height $h$, with the 1D leakage field of ampere-turn-balanced windings, $\langle \hat H^2\rangle = (N\hat I/h)^2/3$ for any number of layers, so

$$
\boxed{\;\frac{R_\text{ac}}{R_\text{dc}} = 2F_R + \tfrac{2}{3}\,n^2\,G_R\left(\frac{N}{h}\right)^2\;}
$$

applied as a diagonal R_ratio per winding. FEMM (§8) and this formula agree within a factor ~2 on ABB new; FEMM resolves the real 2D field (ends, field direction, gap fringing).

### 10.4 Core losses — complex permeability on the magnetizing inductance

Analytic, applied only to the flux every turn shares (the magnetizing part), so it vanishes under load as the ampere-turns cancel in the core. Use with a **lossless** core in FEMM, so the core loss is not counted twice.

**Lamination material** (`lamination_material_mu`), $\xi = d/\delta$:

$$
\mu_\text{lam}(f) = \mu_r\,\frac{\tanh z}{z},\quad z = \frac{(1+j)}{\delta}\frac{d}{2}
\quad\Longleftrightarrow\quad
\frac{\mu'}{\mu_r} = \frac{1}{\xi}\frac{\sinh\xi + \sin\xi}{\cosh\xi + \cos\xi},\quad
\frac{\mu''}{\mu_r} = \frac{1}{\xi}\frac{\sinh\xi - \sin\xi}{\cosh\xi + \cos\xi}
$$

$\mu'$ falls (eddy currents confine the flux to a skin layer $\delta$) and $\mu''$ is the eddy-current loss — one causal response. Low frequency: $\mu_\text{lam}/\mu_r \approx 1 - \xi^4/30 - j\,\xi^2/6$; high frequency: $\mu'\approx\mu''\approx\mu_r\,\delta/d$.

**Optional scaling of the real part** by a user function $g(f)$ (HF model field "Re(mu_r) scale"), keeping the calculated loss:

$$
\mu_s(f) = g(f)\,\mu'(f) - j\,\mu''(f)
$$

**Stacking factor** $k_f$: $\ \mu_\text{eff}(f) = 1 + k_f\big(\mu_s(f) - 1\big)$.

**Core and air gap in series.** With mean core path $l$, total gap $g_\text{gap}$ and the core's share of the DC magnetizing reluctance

$$
x = \frac{l/\mu_\text{eff}(0)}{l/\mu_\text{eff}(0) + g_\text{gap}},
\qquad
\boxed{\;F(f) = \frac{L_m(f)}{L_m(0)} = \frac{1}{x\,\mu_\text{eff}(0)/\mu_\text{eff}(f) + 1 - x}\;}
$$

**Magnetizing part only.** $A_L$ = mean of the primary–secondary block of $\mathbf L_\text{dc}$ (two turns on different windings share almost only core flux), $\mathbf L_m = A_L\,\mathbf 1\mathbf 1^{\mathsf T}$ — at winding level the T-model split $N_1^2 A_L = (N_1/N_2)M$ — and

$$
\boxed{\;\Delta\mathbf L(f) = \mathbf L_m\big(F(f) - 1\big)\;}, \qquad
j\omega\,\Delta L_{ij} = \underbrace{\omega A_L F''}_{\text{core-loss resistance}} + j\omega A_L(F'-1), \quad F = F' - jF''
$$

Because $\Delta\mathbf L$ is uniform, its voltage on every turn is $\propto\sum_k i_k$, the net (magnetizing) current: full core loss in open circuit, ≈ 0 under load. Not modelled: hysteresis, excess loss, flux-level dependence, saturation; $x$ comes from a geometric estimate and can be calibrated against a lossy FEMM run (x ≈ 0.11 on ABB new).

### 10.5 Dielectric losses

The capacitive blocks carry a conductance proportional to the capacitance (`dielectric_conductances`):

$$
\mathbf G_K = \omega\,\mathbf C_K \tan\delta_d(f), \quad \mathbf G_H = \omega\,\mathbf C_H \tan\delta_d(f), \qquad
\tan\delta_d(f) = 0.005 + \frac{0.060-0.045}{2\times10^{6}-10^{6}}\,f
$$

and the loaded model applies the same factor to its terminal blocks, $\mathbf Y_C = (j\omega + \omega\tan\delta_d)\,\mathbf C$.

### 10.6 Recommended combination

| Loss | Source | Where it enters |
|---|---|---|
| Litz skin + proximity | FEMM combined injection, lossless core (§8) — or Fr/Gr (§10.3) | R_ratio (series, $\propto I^2$) |
| Core (laminations) | Analytic complex permeability (§10.4) | $\Delta\mathbf L$, magnetizing part only |
| Dielectric | Loss tangent $\tan\delta_d(f)$ (§10.5) | $\mathbf G_K$, $\mathbf G_H$ |

Keep the FEMM core **lossless** for the litz R_ratio, so the analytic core term does not count the core loss twice. The HF model has no inductance ratio; frequency dependence of the inductance comes only from the analytic core term.
