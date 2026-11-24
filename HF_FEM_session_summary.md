# HF model & FEM simulations — work summary

Summary of the work done on the transformer **high-frequency (HF) circuit model** and the **FEM simulations** (NGSolve 3D, FEMM 2D) during this working session: what was built, what was decided and why, the validation numbers, and what is still open. The detailed equations are in [FEM_formulations.md](FEM_formulations.md).

## Résumé

The HF ladder model now represents each loss where it physically belongs. The DC matrices come from NGSolve and are used as computed (the 1.5 inductance factor was removed). The **litz losses** come from FEMM as a series `R_ratio`, computed in the load condition (secondary reversed, lossless core), or from the Fr/Gr formula. The **core losses** use an analytic complex permeability of the laminations, applied only to the magnetizing inductance through the core's share of the reluctance (the air gap is in series), so they appear with the secondary open and vanish under load. The real part of μ can be scaled by a user function g(f). **Dielectric losses** use a frequency-dependent loss tangent. There is no L_ratio.

Along the way: a loaded-terminal model (floating or grounded series R-L-C load, source on either winding), new FEMM simulations (inductance matrix, litz ratio, per-ring complex ratios), capacitance and resonance post-processing, NGSolve fixes (air gap no longer weighted by the stacking factor, two crashes), and the finding that the litz strand data in the configs must fit the conductors (primary corrected to 0.1 mm; secondary still inconsistent). The main open points are the secondary litz spec, running the full FEMM sweep, and calibrating the core share x (≈ 0.11).

---

## 1. Final modelling approach (current state)

Turn-level ladder model (`SWF.py`), one branch per ring, with:

$$
\mathbf Z(f) = R_\text{ratio}(f)\circ\mathbf R_\text{dc} + j\omega\big[\mathbf L_\text{dc} + \Delta\mathbf L(f)\big]
$$

| Physical effect | How it is modelled | Source |
|---|---|---|
| DC resistance, DC inductance, capacitance | 3D matrices (`DCR.mat`, `induc*.mat`, `cap_data.mat`) used **as computed** (no correction factor) | NGSolve |
| Litz skin + proximity loss | `R_ratio` (series resistance, ∝ I²), per winding | FEMM litz ratio, **combined injection, lossless core** — or the Fr/Gr formula |
| Core (lamination) loss + permeability drop | Analytic complex permeability applied **only to the magnetizing part** of L (ΔL) | HF model option |
| Dielectric loss | G = ωC·tanδ_d(f), tanδ_d = 0.005 + 1.5·10⁻⁸·f | `SWF.dielectric_loss_factor` |

**No L_ratio**: the inductance matrix is used as computed; its only frequency dependence is the analytic core term.
**Don't double count**: keep the FEMM core lossless when the analytic core-loss option is on.

---

## 2. HF model (`SWF.py`, `HF_model_ui.py`)

### Excitation and display
- Phase shift between primary and secondary sources (frequency-proportional, applied to the vG vector); JSON export stores magnitudes.
- Separate rise time and harmonic count for primary and secondary.
- UI labels Primary/Secondary instead of HV/LV.
- Turn-pair, current and node selectors follow the config turn counts (refreshed on screen switch).
- Plot area scrollable (260 px per panel) and all sections resizable (draggable dividers).

### Loaded MFT model (source on one winding, load on the other)
- Bordered system adding the loaded terminal voltages as unknowns (`solve_loaded`, `make_load_config`, `solve_with_load`), validated by replay through the all-sources solver (~1e-15) and load-law checks.
- Loads: **floating** (ZL across the two terminals) or **grounded**; source on primary **or** secondary.
- **Grounded load grounds the last-turn terminal** (vG node 2 / 4) — the node the model already uses as the 0 V reference — so the last ring is a genuine 0 V and the ramp along the winding is continuous.
- Series **R-L-C load**: ZL = R + jωL + 1/(jωC) (C = 0 → no capacitor).
- Whole loaded sweep in SWF (`solve_loaded_spectrum`), UI only calls it.
- Tabs **Time Response (Load)** and **Flat Response (Load)**: winding terminal voltages (grounded load → ungrounded node only), load current, turn pairs, currents, FEMM voltage export, frequency spectrum normalized to each winding's fundamental.

### Losses and matrices
- Dielectric loss unified in one SWF function used by both solvers.
- **1.5 inductance correction factor removed** (HF_model.py and HF_model_ui.py): the HF model's low-frequency inductance now equals the post-processing summary exactly (ratio 1.0000).
- R_ratio interpolated **linearly in frequency** between the file's own frequencies.
- **Fr/Gr option**: R_ratio from Ferreira's factors, R_ac/R_dc = 2F_R + (2/3)·n²·G_R·(N/h)², with live fill-factor check (red when strands don't fit).
- **Core-loss option** (complex permeability, magnetizing part only):
  - lamination formula μ = μ_r·tanh(kd/2)/(kd/2), k = (1+j)/δ — gives both μ″ (loss) and the μ′ drop;
  - stacking factor; core/gap reluctance share x (from path length and gap; ≈ 0.127 estimated, ≈ 0.11 calibrated against FEMM);
  - L_m = A_L·1·1ᵀ (A_L = mean primary–secondary mutual, = T-model split); ΔL = L_m(F − 1);
  - optional **g(f)** expression scaling Re μ only (Im μ, the calculated loss, kept);
  - behaviour: full core loss in open circuit, ≈ 0 under load; leakage untouched.
- `permeability_vs_frequency.png`: μ′, μ″ of the laminations and the resulting magnetizing factor F.

### Validation highlights
- Option off ⇒ identical results to the previous code (difference 0.0) after every change.
- Core loss, secondary open, 1 kHz: +0.02512 Ω vs formula 0.02511 Ω; secondary shorted: ~0.
- Whole-L × F (no magnetizing/leakage separation) was shown to be wrong under load (short-circuit loss ×7 at 100 kHz) → separation kept.

---

## 3. FEM simulations

### NGSolve (3D)
- DC resistance crash at ring 25 fixed (STEP re-loaded at every ring → loaded once).
- Capacitance crash on compound shapes fixed (`s.mat(name)`).
- `entrefer_solid_from` None-guard.
- **Air gap removed from the stacking-factor weighting** in the inductance stage (CPU, CUDA, litz): L 13.0 → ~16.3 µH, consistent with FEMM 16.7 µH and analytic 15.5–16.2 µH.
- Colab notebooks (CPU and GPU) to run all NGSolve stages remotely.

### FEMM (2D planar cut of the 3D STEP)
- **Electrostatic** (`sim_electrostatic.py`): insulators as regions; ring voltages from an HF time-domain export.
- **Inductance matrix** (`sim_inductance.py`, new): one circuit per ring, L_ij = λ_i/I_j.
- **Litz ratio per winding** (`sim_litz_ratio.py`), evolved during the session:
  - core: FEMM in-plane laminated material (μ_r, thickness, stacking); **lossless by default**, `--core-losses` optional;
  - **combined injection (default, load condition)**: secondary reversed, ampere-turn balanced, R_ratio = Re(V/I)/R_dc → litz loss as series R, R_ratio only;
  - separate injection: complex L = λ/I, R = Re(V − jωλ)/I, direct mutual — reference output;
  - ABB new, combined/lossless: R_ratio = 1.00 / 9.99 / 468 (P) and 1.00 / 8.94 / 492 (S) at 1 kHz / 100 kHz / 1 MHz.
- **Per-ring R_ratio and complex L_ratio** (`sim_rl_complex.py`, new): one solve per ring per frequency, ratio files in the R_ratio/L_ratio layout — reference only (the HF model no longer reads L_ratio).
- FEMM tabs in `simulation_ui.py` for all of the above (injection choice, core-loss checkbox, frequencies, test rings).

### Key findings
- **Core loss is a parallel (flux-driven) loss**: put into a series R it explodes as (ωL)² (R_ratio ~2·10⁵ at 100 kHz), while the equivalent parallel resistance is a near-constant ~40 kΩ. Hence core loss on the magnetizing inductance, not in R_ratio.
- **Litz strand data must fit the conductor**: config's 5350 × 0.2 mm primary strands gave a fill of 1.89 (impossible) and inflated proximity loss ~4×. Primary strands corrected to **0.1 mm** (fill 0.47). FEMM and Fr/Gr then agree within ~1.3–1.4×; the rest is explained by the secondary strands.
- **SAB_TMF**: config still has 0.2 mm primary strands and 445 × 0.2 mm in a 2.1 × 1.2 mm secondary (fill 5.5); its existing R_ratio_femm.mat is inflated ~10× (P) and ~100× (S) at 100 kHz.
- 2D FEMM values are per `col_depth` — used as **ratios** on the 3D matrices, not as absolute values.

---

## 4. Post-processing (`simulation_ui.py` → Post-Processing)
- **Inductance Summary**: L_P, L_S (turns in series = sum of the block), M, k, leakage.
- **Capacitance Summary** (`traitement_capacitance.py`): C_ps (sum of primary–secondary capacitances), series capacitance of each winding by the energy method C = Σ C_ij((i−j)/N)².
- **Inductance | Capacitance** table with units and borders.
- **Resonant Frequencies**: f = 1/(2π√(LC)) for every pair of summary L (L_P, L_S, M, leakages) and C (C_ps, C_P, C_S).

---

## 5. Open points

1. **Secondary litz spec**: 445 × 0.2 mm does not fit the ABB new (17.7 mm²) or SAB_TMF (2.52 mm²) conductor — correct strand count, diameter or fill factor in the configs.
2. **SAB_TMF config**: primary strand diameter still 0.2 mm.
3. **Full FEMM sweeps not run yet**: combined/lossless litz ratio on ABB new (~15–30 min) to produce the R_ratio used by the HF model.
4. **Core share x**: geometric estimate 0.127; calibrate (≈ 0.11 from FEMM) or enter the real core path.
5. **Double-2D FEMM model** (window cut + outside-core cut weighted by turn length) mentioned, not implemented.
6. **OpenBLAS memory crash** (exit 0xC0000409 at NGSolve import): caused by low system commit memory; scripts and UI runner cap `OPENBLAS_NUM_THREADS` at 8 — choose 4, keep only in the runner, or revert after a PC restart.
7. **Grounded/floating last-ring voltage**: correct for the grounded load; for a floating load the last ring is still reported as 0 V (reference node) while its real potential is the solved terminal voltage.

---

## 6. Main files

| File | Role |
|---|---|
| `SWF.py` | HF solvers (all-sources, loaded), ratios, Fr/Gr, core-loss model, dielectric loss |
| `HF_model_ui.py` | HF model UI (4 tabs, Fr/Gr and core-loss options) |
| `simulation_ui.py` | Main app: NGSolve, FEMM and post-processing screens |
| `femm/sim_litz_ratio.py` | FEMM litz R ratio per winding (combined / separate) |
| `femm/sim_rl_complex.py` | FEMM per-ring R and complex L ratios |
| `femm/sim_inductance.py`, `femm/sim_electrostatic.py` | FEMM inductance matrix, electrostatics |
| `traitement_inductance.py`, `traitement_capacitance.py` | Inductance / capacitance summaries |
| `FEM_formulations.md` (.html, .pdf) | Formulations, updated to this approach |
