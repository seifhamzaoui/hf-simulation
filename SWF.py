import numpy as np
import matplotlib.pyplot as plt
from scipy.special import jv
from scipy.io import loadmat
from config import *
import math
import os
import re

def create_km(m):
    """
    Creates the k_m matrix of shape (m, m-1) as defined in Eq. 36.
    It features 1s on the main diagonal and -1s on the sub-diagonal.
    """
    # Create an (m x m-1) matrix with 1s on the main diagonal (k=0)
    main_diag = np.eye(m, m - 1, k=0)
    
    # Create an (m x m-1) matrix with 1s on the sub-diagonal (k=-1)
    sub_diag = np.eye(m, m - 1, k=-1)
    
    # Subtract to get the 1 and -1 pattern
    k_m = main_diag - sub_diag
    return k_m

def create_K(N1, N2):
    
    # Generate the k_m sub-matrices
    k_N1 = create_km(N1)
    k_N2 = create_km(N2)
    
    # Generate the zero-matrices with correct dimensions
    zero_top_right = np.zeros((N1, N2 - 1))
    zero_bottom_left = np.zeros((N2, N1 - 1))
    
    # Assemble the final block matrix K
    K = np.block([
        [k_N1,             zero_top_right],
        [zero_bottom_left, k_N2          ]
    ])
    
    return K

def create_CH(C, N1, N2):
    """
    Constructs the CH matrix from the capacitance matrix C as defined in Eq. 40.
    C is assumed to be an N x N matrix where N = N1 + N2.
    """
    N = N1 + N2
    
    # 1. Identify the rows to extract from C (using 0-based indexing)
    # The image skips row N1 and row N (which are indices N1-1 and N-1)
    all_row_indices = np.arange(N)
    extract_rows = np.delete(all_row_indices, [N1 - 1, N - 1])
    
    # Initialize an (N-2) x 4 matrix with zeros
    CH = np.zeros((N - 2, 4))
    
    # 2. Populate the 2nd column (index 1) 
    # Using the N1-th column of C (index N1 - 1)
    CH[:, 1] = C[extract_rows, N1 - 1]
    
    # 3. Populate the 4th column (index 3)
    # Using the N-th column of C (index N - 1)
    CH[:, 3] = C[extract_rows, N - 1]
    
    # Columns 0 and 2 remain zeros as initialized
    return abs(CH)

def create_H(N1, N2):
    """
    Constructs the sparse matrix H as defined in Eq. 37.
    Assumes total rows N = N1 + N2.
    """
    N = N1 + N2
    
    # Initialize an N x 4 matrix with zeros
    H = np.zeros((N, 4))
    
    # Set the specific nonzero entries using 0-based indexing
    H[0, 0] = 1         # corresponds to row 1
    H[N1 - 1, 1] = -1   # corresponds to row N1
    H[N1, 2] = 1        # corresponds to row N1 + 1
    H[N - 1, 3] = -1    # corresponds to row N
    
    return H

def create_CK(C, N1, N2):
    """
    Constructs the CK matrix from the capacitance matrix C as defined in Eq. 39.
    C is assumed to be an N x N matrix where N = N1 + N2.
    """
    N = N1 + N2
    
    # 1. Identify the row/column indices to retain (0-based indexing)
    # The image skips indices N1-1 and N-1
    keep_indices = np.delete(np.arange(N), [N1 - 1, N - 1])
    
    # 2. Calculate the diagonal values 
    # Sum across all columns (axis=1) of the original C matrix for the kept rows
    diag_values = np.sum(C[keep_indices, :], axis=1)
    
    # 3. Extract the submatrix and negate it for the off-diagonal entries
    # np.ix_ allows us to safely extract a subgrid by retaining specific rows and columns
    CK = -C[np.ix_(keep_indices, keep_indices)]
    
    # 4. Overwrite the main diagonal with the calculated sums
    np.fill_diagonal(CK, diag_values)
    
    return CK


# ==========================================
# Turn-number <-> array-index mapping
# ==========================================
# The N=N1+N2 rows/columns of C/L/R (and the N-length `i` branch-current
# vector solve_system_spectrum returns) are ordered turn-by-turn: primary
# turns 1..N1 first (0-based indices 0..N1-1), then secondary turns
# 1..N2 (0-based indices N1..N-1) -- matching DCR.mat/induc.mat/
# cap_data.mat's own ring ordering. The (N-2)-length `v` node-voltage
# vector is the SAME numbering with exactly two entries removed (see
# create_CK's keep_indices above: original indices N1-1 and N-1, the
# HV,2 and LV,2 terminal nodes, held at this model's reference
# potential rather than solved as unknowns) -- these helpers translate a
# human turn number into the right index for each vector, including that
# shift, instead of hand-picking raw array indices per plot.

def turn_original_index(winding, turn_number, N1, N2):
    """0-based index into the full N=N1+N2 turn numbering for a 1-based
    turn_number within `winding` ('primary' or 'secondary')."""
    if winding == "primary":
        if not (1 <= turn_number <= N1):
            raise ValueError(f"primary turn_number must be in [1,{N1}], got {turn_number}")
        return turn_number - 1
    elif winding == "secondary":
        if not (1 <= turn_number <= N2):
            raise ValueError(f"secondary turn_number must be in [1,{N2}], got {turn_number}")
        return N1 + turn_number - 1
    raise ValueError(f"winding must be 'primary' or 'secondary', got {winding!r}")


def turn_current_index(winding, turn_number, N1, N2):
    """Index into the N-length branch-current vector `i` -- i is NOT
    reduced (create_K/create_H keep all N rows), so this is just the
    plain turn numbering."""
    return turn_original_index(winding, turn_number, N1, N2)


def turn_voltage_index(winding, turn_number, N1, N2):
    """Index into the (N-2)-length node-voltage vector `v`, or None if
    this turn's node is one of the two reference nodes excluded from the
    unknown vector (see module note above) -- callers should treat that
    case as 0V by this model's own convention."""
    N = N1 + N2
    orig = turn_original_index(winding, turn_number, N1, N2)
    removed = (N1 - 1, N - 1)
    if orig in removed:
        return None
    return orig - sum(1 for r in removed if r < orig)


def get_turn_voltage(v_array, winding, turn_number, N1, N2):
    """v_array: an (N-2, ...) array indexable along its first axis, e.g.
    reconstruct_time_domain()'s time-domain output -- returns that turn's
    own trace (all-zero if it's one of the two reference nodes)."""
    idx = turn_voltage_index(winding, turn_number, N1, N2)
    if idx is None:
        return np.zeros_like(np.asarray(v_array[0]))
    return v_array[idx]


def get_turn_voltage_freq(v_freq_list, winding, turn_number, N1, N2):
    """v_freq_list: the list of (N-2,1) complex column vectors
    solve_system_spectrum() returns (one per swept frequency) -- returns
    a 1D complex array of that turn's voltage phasor across the sweep
    (all-zero if it's one of the two reference nodes)."""
    idx = turn_voltage_index(winding, turn_number, N1, N2)
    if idx is None:
        return np.zeros(len(v_freq_list), dtype=complex)
    return np.array([v[idx, 0] for v in v_freq_list])


def build_system_matrix(K, R, L, C, omega,G_K):
    """
    Builds the block matrix:
        [  K        R + jωL ]
        [  jωC      -K.T    ]

    K : (n_branches, n_nodes) topology/incidence matrix
    R, L : (n_branches, n_branches) resistance/inductance matrices
    C : (n_nodes, n_nodes) capacitance matrix
    omega : angular frequency (2*pi*f), in rad/s
    """
    

    top_right = R + 1j * omega * L
    bottom_left = 1j * omega * C + G_K
    bottom_right = -K.T

    M = np.block([
        [K,          top_right],
        [bottom_left, bottom_right]
    ])
    return M
# ==========================================
# 1. System Matrix Construction
# ==========================================

# ==========================================
# 2. Fourier Series & Input Generation
# ==========================================
def get_fourier_components(t, A, T, tr, num_harmonics):
    """Calculates frequencies, amplitudes, and the time-domain waveform of a trapezoidal wave."""
    f0 = 1.0 / T
    omega_0 = 2 * np.pi * f0
    
    # Initialize an array of zeros with the same shape as t
    waveform = np.zeros_like(t) 
    frequencies = []
    amplitudes = []
    
    for n in range(1, num_harmonics * 2, 2):
        fn = n * f0
        ideal_coeff = (4 * A) / (np.pi * n)
        
        attenuation = 1.0
        if tr != 0:
            x = (n * np.pi * tr) / T
            attenuation = np.sin(x) / x
            
        actual_amplitude = ideal_coeff * attenuation
        
        frequencies.append(fn)
        amplitudes.append(actual_amplitude)
        
        # Build the time-domain waveform by accumulating each harmonic
        waveform += actual_amplitude * np.sin(n * omega_0 * t)
        
    return waveform, np.array(frequencies), np.array(amplitudes)

def construct_vg_vectors(amplitudes, excitation_nodes):
    """Maps harmonic amplitudes to the 4x1 vg column vectors."""
    vg_list = []
    exc_vector = np.array(excitation_nodes, dtype=complex).reshape(4, 1)
    for amp in amplitudes:
        vg_list.append(exc_vector * amp)
    return vg_list

# ==========================================
# 3. Frequency Domain Solver
# ==========================================
import project_paths as _pp

DEFAULT_R_RATIO_PATH = _pp.matrix_file("R_ratio_ngsolve.mat")

Resistance_ratio = None


def load_ratio_matrices(r_ratio_path=DEFAULT_R_RATIO_PATH):
    """(Re)loads the AC/DC resistance ratio matrix the solvers read from,
    into this module's global -- call this to point at a different R_ratio
    .mat file (e.g. from a UI file picker) before solving. Runs once at
    import with the default above so existing callers (HF_model.py) keep
    working unmodified. There is no inductance ratio: the solvers use the
    inductance matrix as loaded (plus the optional core-loss term)."""
    global Resistance_ratio
    Resistance_ratio = loadmat(r_ratio_path)
    return Resistance_ratio


try:
    load_ratio_matrices()
except FileNotFoundError:
    # No R_ratio file at the default place (e.g. a project without one yet):
    # importing must not fail -- the HF screen loads the file it is given
    # before every solve, and the Fr/Gr option needs none.
    Resistance_ratio = None


# Dielectric loss factor  tan(delta) = TAN_DELTA_0 + TAN_DELTA_SLOPE * f.
# Both are 0 (lossless dielectric). Values used before:
#   TAN_DELTA_0 = 0.005,  TAN_DELTA_SLOPE = (0.060 - 0.045) / (2e6 - 1e6)
TAN_DELTA_0 = 0.0
TAN_DELTA_SLOPE = 0.0  # 1/Hz


def dielectric_loss_factor(freq):
    """Frequency-dependent dielectric loss factor, linear in f. The ONE
    definition of it: solve_system_spectrum() and solve_loaded_spectrum() both
    take it from here."""
    return TAN_DELTA_0 + TAN_DELTA_SLOPE * freq


def dielectric_conductances(freq, C_K, C_H):
    """(G_K, G_H, loss) at frequency freq: the dielectric conductances
    omega*C*loss added next to jw*C_K and jw*C_H, and the loss factor itself
    (solve_loaded() applies it to the terminal blocks as loss_factor)."""
    omega = 2 * np.pi * freq
    loss = dielectric_loss_factor(freq)
    return omega * C_K * loss, omega * C_H * loss, loss


def solve_system_spectrum(frequencies, vg_list, C_K, K, C_H, H, R,L,G_K=None,G_H=None):
    """Solves the matrix equations iteratively for each harmonic."""
    v_responses = []
    i_responses = []

    for freq, vg in zip(frequencies, vg_list):
        omega = 2 * np.pi * freq
        # The branch R and L at this frequency: R_ratio * R and L (+ the
        # optional core-loss term) -- see branch_RL().
        R_f, L_f = branch_RL(freq, R, L)
        # R = np.array(R)
        # R[:N1] *= calculate_Fr(ds = 0.012,f = freq,sigma = 59e6,mu_r = 1)
        # # 2. Multiply rows FROM N2 to the end (includes row N2)
        # R[N1+1:] *= calculate_Fr(ds = 0.007,f = freq,sigma = 59e6,mu_r = 1)
        # calculate_Fr(ds = 0.007,f = freq,sigma = 59e6,mu_r = 1)*
       
        # calculate_Fr(ds = 0.004,f = freq,sigma = 58e6,mu_r = 1)*
        # Z = R + 1j*L*omega #------------------------------- freq/100*
        # Z_inv = np.linalg.inv(Z)
        
        # Calculate v (N-2 x 1) and i (N x 1) exactly as requested
        # term1 = (1j * omega * C_K) + (K_T @ Z_inv @ K)
        # term2 = (1j * omega * C_H) + (K_T @ Z_inv @ H)
        # v = term1 @ term2 @ vg
        # i = Z_inv @ ((H @ vg) - (K @ v))
        # print(build_system_matrix(K,R,L,C_K,omega))
        
        # solution_vector = np.vstack((v, i))
        # is_verified = np.allclose(calculated_rhs, rhs_vector)
        # calculated_rhs = system_matrix @ solution_vector
        # if G_K == None or G_H == None :
        G_K, G_H, _ = dielectric_conductances(freq, C_K, C_H)

        # G_K=omega*C_K*(0.005)
        # G_H=omega*C_H*(0.005)

        rhs_top = H @ vg
        rhs_bottom = ( 1j * omega * C_H + G_H ) @ vg
        rhs_vector = np.vstack((rhs_top, rhs_bottom))
        
        # calculate_Fr(ds = 0.004,f = freq,sigma = 58e6,mu_r = 1)
        system_matrix = build_system_matrix(K,R_f,L_f,C_K,omega,G_K)
        system_matrix_inv = np.linalg.inv(system_matrix)
        
    
        
        N_v  =len(R[0]) -2
        solution_vector = system_matrix_inv @ rhs_vector

        v = solution_vector[:N_v, :]  # Takes everything from the top down to N_v
        i = solution_vector[N_v:, :]
        v_responses.append(v)
        i_responses.append(i)
    return v_responses, i_responses

# ==========================================
# 4. Time-Domain Reconstruction
# ==========================================
def reconstruct_time_domain(t, frequencies, phasor_responses):
    """Converts frequency-domain complex phasors back to time-domain."""
    num_nodes = phasor_responses[0].shape[0]
    global_time_response = np.zeros((num_nodes, len(t)))
    for freq, phasor in zip(frequencies, phasor_responses):
        omega = 2 * np.pi * freq
        # v(t) = Re(V)*sin(wt) + Im(V)*cos(wt)
        harmonic_time_wave = phasor.real * np.sin(omega * t) + phasor.imag * np.cos(omega * t)
        global_time_response += harmonic_time_wave
    return global_time_response




def plot_vector_ratio(freqs, vec_num, vec_den, title="Frequency Vector Ratio",):
    """
    Calculates and plots the magnitude and phase ratio of two frequency-domain vectors.
    
    Parameters:
    freqs   : 1D array of frequencies (Hz).
    vec_num : 1D array of complex values (Numerator).
    vec_den : 1D array of complex values (Denominator).
    title   : Title for the plot.
    """
    # 1. Ensure inputs are numpy arrays
    f = np.array(freqs)
    num = np.array(vec_num)
    den = np.array(vec_den)
    
    # 2. Prevent division by zero
    epsilon = 1e-15
    den_safe = np.where(den == 0, epsilon, den)
    
    # 3. Calculate complex ratio, magnitude, and phase
    ratio = num / den_safe
    mag = np.abs(ratio)
    phase = np.angle(ratio, deg=True)
    
    # --- 4. Plotting ---
   
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    fig.suptitle(title, fontsize=14)
    
    # Magnitude Subplot (Log frequency scale)
    ax1.loglog(f, mag, color='blue', linewidth=1.5)
    ax1.set_ylabel("Magnitude (|Num / Den|)")
    ax1.set_title("Magnitude Response")
    ax1.grid(False, which="both", ls="--")
    
    # Phase Subplot (Log frequency scale)
    ax2.semilogx(f, phase, color='red', linewidth=1.5)
    ax2.set_ylabel("Phase (Degrees)")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_title("Phase Response")
    ax2.grid(False, which="both", ls="--")
    
    plt.tight_layout()
    # plt.show()
    
    return ratio, mag, phase


def calculate_Fr(ds, f, sigma, mu_r=1.0):
    """
    Calculates the Froude/Resistance factor Fr based on skin depth and Kelvin functions.
    
    Parameters:
    ds    : float - Conductor diameter (m)
    f     : array_like - Frequency or array of frequencies (Hz)
    sigma : float - Electrical conductivity (S/m)
    mu_r  : float - Relative permeability (default is 1.0 for copper)
    
    Returns:
    Fr    : ndarray - Calculated factor (same size as f)
    """
    # 1. Convert input to numpy array for vectorized operations
    f = np.asarray(f)
    
    # Optional: Prevent division by zero warnings if a DC frequency (0 Hz) is passed
    f_safe = np.where(f == 0, 1e-15, f)
    
    # 2. Physical Constants
    mu_0 = 4 * np.pi * 1e-7  # Vacuum permeability (H/m)
    
    # 3. Calculate Skin Depth (delta)
    delta = 1 / np.sqrt(np.pi * mu_0 * mu_r * sigma * f_safe)
    
    # 4. Calculate Xi
    xi = ds / (np.sqrt(2) * delta)
    
    # 5. Calculate Kelvin Functions (ber and bei)
    # Z = xi * exp(j * 3*pi / 4)
    Z = xi * np.exp(1j * 3 * np.pi / 4)
    
    # Calculate Bessel functions of order 0 and 1
    J0 = jv(0, Z)
    J1 = jv(1, Z)
    
    # Extract real (ber) and imaginary (bei) parts
    ber0 = np.real(J0)
    bei0 = np.imag(J0)
    ber1 = np.real(J1)
    bei1 = np.imag(J1)
    
    # 6. Calculate Fr
    # Pre-calculate the common denominator
    denom = ber1**2 + bei1**2
    
    # Calculate the two main terms in the parentheses
    term1 = (ber0 * (bei1 - ber1)) / denom
    term2 = (bei0 * (bei1 + ber1)) / denom
    
    # Final assembly
    Fr = (xi / (4 * np.sqrt(2))) * (term1 - term2)
    
    # Force DC (0 Hz) result to theoretical limit if 0 was in the array
    Fr = np.where(f == 0, 0, Fr)
    
    return Fr

def calculate_Gr(ds, f, sigma, mu_r=1.0):
    """
    Calculates the Gr factor based on skin depth and Kelvin functions.
    
    Parameters:
    ds    : float - Conductor diameter (m)
    f     : array_like - Frequency or array of frequencies (Hz)
    sigma : float - Electrical conductivity (S/m)
    mu_r  : float - Relative permeability (default is 1.0 for copper)
    
    Returns:
    Gr    : ndarray - Calculated factor (same size as f)
    """
    # 1. Convert input to numpy array for vectorized operations
    f = np.asarray(f)
    
    # Optional: Prevent division by zero warnings if a DC frequency (0 Hz) is passed
    f_safe = np.where(f == 0, 1e-15, f)
    
    # 2. Physical Constants
    mu_0 = 4 * np.pi * 1e-7  # Vacuum permeability (H/m)
    
    # 3. Calculate Skin Depth (delta)
    delta = 1 / np.sqrt(np.pi * mu_0 * mu_r * sigma * f_safe)
    
    # 4. Calculate Xi
    xi = ds / (np.sqrt(2) * delta)
    
    # 5. Calculate Kelvin Functions (ber and bei)
    # Z = xi * exp(j * 3*pi / 4)
    Z = xi * np.exp(1j * 3 * np.pi / 4)
    
    # Calculate Bessel functions of order 0, 1, and 2
    J0 = jv(0, Z)
    J1 = jv(1, Z)
    J2 = jv(2, Z)
    
    # Extract real (ber) and imaginary (bei) parts
    ber0 = np.real(J0)
    bei0 = np.imag(J0)
    ber1 = np.real(J1)
    bei1 = np.imag(J1)
    ber2 = np.real(J2)
    bei2 = np.imag(J2)
    
    # 6. Calculate Gr
    # Pre-calculate the common denominator (Note: Gr uses order 0 for the denominator)
    denom = ber0**2 + bei0**2
    
    # Calculate the two main terms in the parentheses
    term1 = (ber2 * (ber1 + bei1)) / denom
    term2 = (bei2 * (ber1 - bei1)) / denom
    
    # Calculate the multiplication coefficient
    coeff = - (xi * np.pi**2 * ds**2) / (2 * np.sqrt(2))
    
    # Final assembly
    Gr = coeff * (term1 - term2)
    
    # Force DC (0 Hz) result to theoretical limit if 0 was in the array
    Gr = np.where(f == 0, 0, Gr)
    
    return Gr

def get_flat_spectrum(A, T, num_harmonics):
    """
    Calculates frequencies and constant amplitudes based on period T.
    """
    f0 = 1.0 / T
    frequencies = []
    amplitudes = []
    
    for n in range(1, num_harmonics + 1):
        fn = n * f0
        frequencies.append(fn)
        amplitudes.append(A)
        
    return np.array(frequencies), np.array(amplitudes)

def multiply_non_diagonal(matrix, multiplier):
    # Create a copy so we don't modify the original matrix
    result = matrix.copy()
    
    # Create a boolean mask where True represents non-diagonal elements
    # np.eye creates a diagonal of 1s (True), and the '~' operator inverts it
    mask = ~np.eye(result.shape[0], result.shape[1], dtype=bool)
    
    # Multiply only the elements located at the True positions in the mask
    result[mask] *= multiplier
    
    return result


_RATIO_FREQ_CACHE = {}


def ratio_frequencies(mats):
    """(frequency_Hz, key) for every 'f_<n>kHz' entry in a ratio .mat, sorted.

    Read from the FILE's own keys rather than from config.sim_frequencies: the
    two do not match (R_ratio_ngsolve.mat carries 27 frequencies while
    sim_frequencies lists 19), so keying off config both throws away real
    simulated points and risks a KeyError the moment someone edits that list."""
    cached = _RATIO_FREQ_CACHE.get(id(mats))
    if cached is not None:
        return cached
    points = []
    for key in mats:
        m = re.fullmatch(r"f_(\d+(?:\.\d+)?)kHz", key)
        if m:
            points.append((float(m.group(1)) * 1e3, key))
    points.sort()
    _RATIO_FREQ_CACHE[id(mats)] = points
    return points


def interpolate_ratio(freq, mats):
    """The ratio matrix at `freq`, linearly interpolated between the two
    simulated frequencies that bracket it.

    Replaces snapping to the nearest simulated frequency, which made the ratio a
    staircase: every harmonic between 20kHz and 50kHz got the same matrix and
    then it jumped. R_ratio moves fast there (diagonal mean 1.44 at 20kHz to
    3.73 at 50kHz), so that step was a large discontinuity mid-sweep.

    Outside the simulated range the endpoint is held flat rather than
    extrapolated -- extrapolating a curve this steep past its last solved point
    would invent numbers no simulation ever produced.

    Interpolation is linear in FREQUENCY. Note the grid is log-spaced
    (1, 2, 5, 10, 20, 50 kHz ...) and the underlying curve is convex, so the
    chord sits above the true curve between points; interpolating against
    log10(f) would track it more closely if that is ever wanted."""
    points = ratio_frequencies(mats)
    if not points:
        raise ValueError("ratio .mat has no 'f_<n>kHz' entries")

    def as_ratio(m):
        # Complex ratios (the FEMM per-ring complex L_ratio) keep their
        # imaginary part -- it is the loss; real files stay float as before.
        m = np.asarray(m)
        return m.astype(complex) if np.iscomplexobj(m) else m.astype(float)

    if freq <= points[0][0]:
        return as_ratio(mats[points[0][1]])
    if freq >= points[-1][0]:
        return as_ratio(mats[points[-1][1]])

    hi = next(i for i, (f, _) in enumerate(points) if f >= freq)
    f_lo, k_lo = points[hi - 1]
    f_hi, k_hi = points[hi]
    if f_hi == f_lo:
        return as_ratio(mats[k_lo])
    t = (freq - f_lo) / (f_hi - f_lo)
    lo = as_ratio(mats[k_lo])
    return lo + t * (as_ratio(mats[k_hi]) - lo)


def nearest_frequency(freq, frequencies):
    return min(frequencies, key=lambda f: abs(f - freq))


# ==========================================
# 5. Terminals connected to a LOAD
# ==========================================
# The solver above assumes all four terminal voltages are KNOWN (vG is a
# source vector). This section adds the case where some terminals feed a
# load instead: their voltages become unknowns, solved together with v and
# i, with the load described by its nodal admittance matrix.
#
# Everything reuses the matrices already built above -- K, Z=R+jwL, CK, CH,
# H and the raw C -- so a loaded solve and an all-sources solve describe the
# same winding; only the boundary condition at the terminals differs.
#
# Terminal numbering follows the existing vG ordering, and the 1-BASED
# convention of the model write-up rather than Python's 0-based one, because
# every formula there is stated that way and silently shifting it is exactly
# how these get mis-transcribed:
#
#   1 = HV,1 (start of turn 1)      3 = LV,1 (start of turn N1+1)
#   2 = HV,2 (node N1)              4 = LV,2 (node N)

def create_CGG(C, N1, N2):
    """4x4 terminal capacitance matrix.

    Only the two terminals that sit ON a node (HV,2 at node N1 and LV,2 at
    node N) carry capacitance; HV,1 and LV,1 are the free starts of turn 1
    and turn N1+1 with nothing attached, so rows/columns 1 and 3 are zero.

    The diagonal uses the same row sum of C that create_CK() puts on its own
    diagonal -- the total capacitance seen at that node, ground capacitance
    included -- so the bordered system stays consistent with the original."""
    C = np.asarray(C)
    N = N1 + N2
    c = C.sum(axis=1)
    CGG = np.zeros((4, 4), dtype=complex)
    CGG[1, 1] = c[N1 - 1]
    CGG[1, 3] = -C[N1 - 1, N - 1]
    CGG[3, 1] = -C[N - 1, N1 - 1]
    CGG[3, 3] = c[N - 1]
    return CGG


def build_M_old(K, Z, C_K, omega, G_K=None):
    """The (2N-2)x(2N-2) system matrix of the all-sources model:

        [ K            Z   ]
        [ jw*CK+G_K   -K'  ]

    G_K is the dielectric-conductance term solve_system_spectrum() adds (a
    frequency-dependent multiple of omega*C_K). Pass it to make a loaded solve
    describe the SAME circuit as the existing sweep; leave it None for the
    lossless-dielectric form the model write-up states and validates."""
    K = np.asarray(K, dtype=complex)
    bottom_left = 1j * omega * np.asarray(C_K, dtype=complex)
    if G_K is not None:
        bottom_left = bottom_left + np.asarray(G_K, dtype=complex)
    return np.block([[K, np.asarray(Z, dtype=complex)],
                     [bottom_left, -K.T]])


def build_G_old(H, C_H, omega, G_H=None):
    """The (2N-2)x4 terminal-source matrix: [H ; jw*CH+G_H]."""
    bottom = 1j * omega * np.asarray(C_H, dtype=complex)
    if G_H is not None:
        bottom = bottom + np.asarray(G_H, dtype=complex)
    return np.vstack([np.asarray(H, dtype=complex), bottom])


def solve_loaded(omega, S, T, vS, YL, Z, C, K, H, C_K, C_H, N1, N2,
                 G_K=None, G_H=None, loss_factor=0.0):
    
    """Solves the winding with terminals `S` driven by sources and terminals
    `T` closed onto a load.
    
    S, T   1-based terminal numbers (see the table above); every terminal
           must appear in exactly one of them.
    vS     source voltages, in the same order as S.
    YL     |T|x|T| nodal admittance of the load: the current flowing FROM the
           terminals INTO the load is YL @ vT. A scalar is accepted for a
           single loaded terminal.
    Z      NxN turn impedance R + jw*L (mutual terms included).

    The bordered system is

        [ M_old   B ] [ v  ]   [  G_old(:,S) vS      ]
        [ D       E ] [ i  ] = [ -jw CGG(T,S) vS     ]
                      [ vT ]

    with B = -G_old(:,T) moving the unknown-terminal terms from the
    right-hand side to the left, and the [D E] rows stating KCL at each
    loaded terminal: winding current in = capacitive current out + load
    current out.

    Returns (v, i, vT) as column vectors: v is the (N-2) node voltages, i the
    N turn currents, vT the |T| solved terminal voltages (ordered like T)."""
    N = N1 + N2
    S0 = np.asarray(S, dtype=int) - 1
    T0 = np.asarray(T, dtype=int) - 1
    if set(S0.tolist()) & set(T0.tolist()):
        raise ValueError(f"a terminal cannot be both source and load: S={S}, T={T}")
    if sorted(S0.tolist() + T0.tolist()) != [0, 1, 2, 3]:
        raise ValueError(f"S and T together must cover terminals 1..4, got S={S}, T={T}")

    vS = np.asarray(vS, dtype=complex).reshape(-1, 1)
    if vS.shape[0] != S0.size:
        raise ValueError(f"vS has {vS.shape[0]} entries but S names {S0.size} terminals")
    YL = np.atleast_2d(np.asarray(YL, dtype=complex))
    if YL.shape != (T0.size, T0.size):
        raise ValueError(f"YL must be {T0.size}x{T0.size} for T={T}, got {YL.shape}")

    jw = 1j * omega
    M_old = build_M_old(K, Z, C_K, omega, G_K)
    G_old = build_G_old(H, C_H, omega, G_H)
    CGG = create_CGG(C, N1, N2)
    C_H = np.asarray(C_H, dtype=complex)
    H = np.asarray(H, dtype=complex)

    # Terminal admittance. loss_factor carries the same dielectric loss the
    # G_K/G_H terms carry (they are omega*C*loss_factor in the existing
    # sweep), applied to CGG so the loaded terminals lose energy the same way
    # the internal nodes do. It is 0 by default: the write-up's validated
    # formulation has a lossless dielectric, and silently adding loss would
    # make this disagree with the reference it was checked against.
    Y_CGG = (jw + omega * loss_factor) * CGG
    Y_CH = (jw + omega * loss_factor) * C_H

    B = -G_old[:, T0]
    D = np.hstack([-Y_CH[:, T0].T, H[:, T0].T])
    E = Y_CGG[np.ix_(T0, T0)] + YL

    M_new = np.block([[M_old, B],
                      [D, E]])
    b_new = np.vstack([G_old[:, S0] @ vS,
                       -Y_CGG[np.ix_(T0, S0)] @ vS])

    x = np.linalg.solve(M_new, b_new)
    return x[:N - 2], x[N - 2:2 * N - 2], x[2 * N - 2:]


def assemble_vG(S, T, vS, vT):
    """The 4x1 terminal vector in the model's own order, from the source
    voltages and the solved load-terminal voltages. Used to replay a loaded
    solution through the ORIGINAL all-sources solver as a cross-check."""
    vG = np.zeros((4, 1), dtype=complex)
    vG[np.asarray(S, dtype=int) - 1] = np.asarray(vS, dtype=complex).reshape(-1, 1)
    vG[np.asarray(T, dtype=int) - 1] = np.asarray(vT, dtype=complex).reshape(-1, 1)
    return vG


def solve_floating_load(omega, vHV1, vHV2, ZL, Z, C, K, H, C_K, C_H, N1, N2,
                        G_K=None, G_H=None, loss_factor=0.0):
    """Case A -- HV driven, a floating load ZL bridging LV,1 and LV,2.

    Returns (v, i, vLV1, vLV2, vout, iload) with vout = vLV2 - vLV1 the
    voltage across the load and iload = i(N1+1) the current through it."""
    G = 1.0 / ZL
    YL = G * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=complex)
    v, i, vT = solve_loaded(omega, [1, 2], [3, 4], [vHV1, vHV2], YL,
                            Z, C, K, H, C_K, C_H, N1, N2, G_K, G_H, loss_factor)
    vLV1, vLV2 = vT[0, 0], vT[1, 0]
    return v, i, vLV1, vLV2, vLV2 - vLV1, i[N1, 0]


def solve_grounded_load(omega, vHV1, vHV2, ZL, Z, C, K, H, C_K, C_H, N1, N2,
                        G_K=None, G_H=None, loss_factor=0.0):
    """Case B -- HV driven, LV,1 grounded, load ZL from LV,2 to ground.

    LV,1 stays a SOURCE terminal held at 0V rather than being dropped: the
    model always has four terminals, and grounding one is a source of value
    zero, not a terminal that ceased to exist.

    Returns (v, i, vLV2, iload)."""
    v, i, vT = solve_loaded(omega, [1, 2, 3], [4], [vHV1, vHV2, 0.0],
                            np.array([[1.0 / ZL]], dtype=complex),
                            Z, C, K, H, C_K, C_H, N1, N2, G_K, G_H, loss_factor)
    vLV2 = vT[0, 0]
    return v, i, vLV2, vLV2 / ZL


TERMINALS = {"primary": (1, 2), "secondary": (3, 4)}


def make_load_config(driven, connection, vS1, vS2, ZL):
    """Builds the (S, T, vS, YL) arguments of solve_loaded() for the usual
    two-terminals-driven / two-terminals-loaded arrangements.

    driven      'primary' (terminals 1,2 driven) or 'secondary' (3,4 driven).
                The OTHER winding carries the load -- the model is symmetric,
                so loading the primary is the same formulation with S and T
                swapped, not a separate derivation.
    connection  'floating' -> ZL bridges the two load terminals, both unknown.
                'grounded' -> the load winding's SECOND terminal (its last turn,
                vG node 2 or 4) is tied to 0V and ZL runs from its
                first terminal to ground. The second terminal is the
                node the model already takes as each winding's 0V
                reference, so the last ring reads 0V and is right.
    vS1, vS2    source voltages at the two driven terminals, in terminal order.

    A grounded terminal stays a SOURCE of value zero rather than being removed:
    the model always has four terminals, and grounding one is a boundary
    condition on it, not its disappearance."""
    if driven not in TERMINALS:
        raise ValueError(f"driven must be 'primary' or 'secondary', got {driven!r}")
    src = list(TERMINALS[driven])
    load = list(TERMINALS["secondary" if driven == "primary" else "primary"])

    if connection == "floating":
        G = 1.0 / ZL
        return src, load, [vS1, vS2], G * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=complex)
    if connection == "grounded":
        return (src + [load[1]], [load[0]], [vS1, vS2, 0.0],
                np.array([[1.0 / ZL]], dtype=complex))
    raise ValueError(f"connection must be 'floating' or 'grounded', got {connection!r}")


def solve_with_load(omega, driven, connection, vS1, vS2, ZL,
                    Z, C, K, H, C_K, C_H, N1, N2,
                    G_K=None, G_H=None, loss_factor=0.0):
    """solve_loaded() for either winding driven and the other loaded.

    Returns (v, i, vT, vload, iload) where vload is the voltage ACROSS the
    load and iload the current THROUGH it.

    iload comes from the load law (vload/ZL) rather than by picking a winding
    current out of `i` by index: the two agree to solver precision (the tests
    check exactly that), but the index of the loaded winding's first turn
    changes with which side is driven, and reading it off the load itself
    cannot get that wrong."""
    S, T, vS, YL = make_load_config(driven, connection, vS1, vS2, ZL)
    v, i, vT = solve_loaded(omega, S, T, vS, YL, Z, C, K, H, C_K, C_H, N1, N2,
                            G_K, G_H, loss_factor)
    vload = (vT[1, 0] - vT[0, 0]) if connection == "floating" else vT[0, 0]
    return v, i, vT, vload, vload / ZL


# The two reference nodes excluded from `v` (the last turn of each winding)
# are the terminals HV,2 and LV,2 -- entries 1 and 3 of vG. get_turn_voltage()
# reports them as 0V, which is right only when those terminals are driven at
# zero. When a terminal is SOLVED (a loaded winding), its real potential is the
# vG entry, and forcing it to 0 puts a false jump of the whole winding voltage
# across its last turn. These variants read that entry instead.
REFERENCE_TERMINAL_ENTRY = {"primary": 1, "secondary": 3}


def get_turn_voltage_with_terminals(v_array, vg_array, winding, turn_number, N1, N2):
    """get_turn_voltage(), except the reference node of each winding returns
    its terminal potential from vg_array (4, ...) instead of zeros."""
    idx = turn_voltage_index(winding, turn_number, N1, N2)
    if idx is None:
        return np.asarray(vg_array[REFERENCE_TERMINAL_ENTRY[winding]])
    return v_array[idx]


def get_turn_voltage_freq_with_terminals(v_freq_list, vg_freq_list, winding,
                                         turn_number, N1, N2):
    """get_turn_voltage_freq(), except the reference node of each winding
    returns its terminal phasor from vg_freq_list (one (4,1) vG per
    frequency) instead of zeros."""
    idx = turn_voltage_index(winding, turn_number, N1, N2)
    if idx is None:
        entry = REFERENCE_TERMINAL_ENTRY[winding]
        return np.array([vg[entry, 0] for vg in vg_freq_list])
    return np.array([v[idx, 0] for v in v_freq_list])


def load_impedance(omega, RL, LL, CL=0.0):
    """Series R-L-C load: ZL = RL + jw*LL + 1/(jw*CL). CL = 0 leaves the
    capacitor out, so RL/LL-only loads are unchanged; RL = LL = 0 with CL > 0
    is a purely capacitive load."""
    ZL = RL + 1j * omega * LL
    if CL:
        ZL = ZL + 1.0 / (1j * omega * CL)
    return ZL


def solve_loaded_spectrum(frequencies, amplitudes, driven, connection, vS1, vS2,
                          RL, LL, C, R, L, K, H, C_K, C_H, N1, N2, CL=0.0):
    """The loaded-model counterpart of solve_system_spectrum(): one
    solve_with_load() per harmonic, driving `driven`'s two terminals with
    (vS1, vS2) * amplitude and loading the other winding with the series
    impedance ZL = RL + jw*LL + 1/(jw*CL). CL = 0 means no capacitor (not an
    open circuit): the load is then just RL + jw*LL.

    Z and the dielectric loss are rebuilt per frequency EXACTLY as
    solve_system_spectrum() builds them -- interpolated R_ratio, the
    optional core-loss term, and dielectric_conductances() -- so any
    difference from the all-sources sweep is the load, not a different
    circuit.

    Returns (v_list, i_list, vload, iload, vT, vG_list):
        v_list, i_list  per-frequency node voltages / branch currents
        vload, iload    1D arrays: voltage across / current through the load
        vT              solved load-terminal voltages, one column per frequency
        vG_list         per-frequency 4x1 terminal vector: applied sources in
                        their slots, SOLVED load-terminal voltages in theirs --
                        what vG would have to be for the all-sources model to
                        reproduce this state."""
    v_list, i_list, vload_list, iload_list, vT_list, vG_list = [], [], [], [], [], []
    for freq, amp in zip(frequencies, amplitudes):
        omega = 2 * np.pi * freq
        R_f, L_f = branch_RL(freq, R, L)
        Z = R_f + 1j * omega * L_f
        G_K, G_H, loss = dielectric_conductances(freq, C_K, C_H)
        ZL = load_impedance(omega, RL, LL, CL)
        if ZL == 0:
            ZL = 1e-12  # a literal short would divide by zero in YL

        v, i, vT, vload, iload = solve_with_load(
            omega, driven, connection, vS1 * amp, vS2 * amp, ZL,
            Z, C, K, H, C_K, C_H, N1, N2, G_K, G_H, loss)
        S, T, vS, _YL = make_load_config(driven, connection, vS1 * amp, vS2 * amp, ZL)
        v_list.append(v)
        i_list.append(i)
        vload_list.append(vload)
        iload_list.append(iload)
        vT_list.append(vT)
        vG_list.append(assemble_vG(S, T, vS, vT))
    return (v_list, i_list, np.array(vload_list), np.array(iload_list),
            np.hstack(vT_list) if vT_list else np.zeros((0, 0)), vG_list)


# ==========================================
# R_ratio source: the R_ratio .mat file (default) or the Fr/Gr formula
# ==========================================
# Both solve_system_spectrum() and solve_loaded_spectrum() take their AC/DC
# resistance ratio from r_ratio_at(). By default that interpolates the loaded
# R_ratio file exactly as before; set_r_ratio_source() swaps in another
# provider (e.g. fr_gr_r_ratio_matrix) without either solver changing.
_r_ratio_source = None


def set_r_ratio_source(source):
    """source: None to use the R_ratio .mat file (interpolate_ratio), or a
    callable freq -> (N, N) R_ratio matrix."""
    global _r_ratio_source
    _r_ratio_source = source


def r_ratio_at(freq):
    """The R_ratio matrix at freq from the active source."""
    if _r_ratio_source is not None:
        return _r_ratio_source(freq)
    return interpolate_ratio(freq, Resistance_ratio)


def litz_r_ratio(freq, strand_diameter_m, n_strands, n_turns, window_height_m, sigma):
    """R_ac/R_dc of one litz winding from Ferreira's F_R (skin) and G_R
    (proximity) factors:

        R_ac/R_dc = 2*F_R + 2 * n^2 * G_R * <H^2>/I^2

    calculate_Fr/Gr follow the time-averaged-power convention (F_R -> 0.5 at
    low frequency), hence the factors 2. The field is Dowell's 1D leakage
    field of ampere-turn-balanced windings in a window of height h: within a
    winding it rises linearly to N*I/h, so <H^2> = (N*I/h)^2 / 3 whatever the
    number of layers. It is the LOADED-transformer field (magnetizing
    ampere-turns cancelled); a winding excited alone also sees the gap's
    fringing field, which this does not include."""
    if freq <= 0:
        return 1.0
    Fr = float(calculate_Fr(strand_diameter_m, freq, sigma))
    Gr = float(calculate_Gr(strand_diameter_m, freq, sigma))
    return 2.0 * Fr + (2.0 / 3.0) * n_strands ** 2 * Gr * (n_turns / window_height_m) ** 2


def fr_gr_r_ratio_matrix(freq, N1, N2, primary, secondary, window_height_m):
    """(N, N) diagonal R_ratio from litz_r_ratio(), in the same form as the
    R_ratio .mat files (primary rows first). primary/secondary: dicts with
    strand_diameter_m, n_strands, sigma."""
    rp = litz_r_ratio(freq, primary["strand_diameter_m"], primary["n_strands"],
                      N1, window_height_m, primary["sigma"])
    rs = litz_r_ratio(freq, secondary["strand_diameter_m"], secondary["n_strands"],
                      N2, window_height_m, secondary["sigma"])
    return np.diag(np.concatenate([np.full(N1, rp), np.full(N2, rs)]))


# ==========================================
# Core loss: complex permeability on the magnetizing inductance
# ==========================================
# Both solvers use  L_eff(f) = L + core_delta_L(f).  core_delta_L is
# zero unless set_core_model() installs a model, so results are unchanged by
# default. The model only touches the MAGNETIZING part of L (the core flux
# every turn links), not the leakage, and only through the core's share of the
# magnetizing reluctance (the air gap is in series and lossless).
MU0_SWF = 4e-7 * np.pi
_core_model = None


def set_core_model(model):
    """model: None (no core loss) or a callable freq -> (N, N) complex dL."""
    global _core_model
    _core_model = model


def core_delta_L(freq):
    """The complex inductance correction at freq from the active core model
    (0 when there is none)."""
    if _core_model is None:
        return 0.0
    return _core_model(freq)


def lamination_material_mu(freq, mu_r, sigma, thickness_m):
    """Complex relative permeability of the lamination MATERIAL (before the
    stacking factor): mu_lam = mu_r * tanh(k d/2)/(k d/2), k = (1+j)/delta
    (e^{jwt} phasors, so Im(mu) < 0 is a LOSS)."""
    if freq <= 0:
        return complex(mu_r)
    delta = np.sqrt(2.0 / (2 * np.pi * freq * MU0_SWF * mu_r * sigma))
    z = (1 + 1j) / delta * thickness_m / 2.0
    return mu_r * np.tanh(z) / z


def lamination_mu(freq, mu_r, sigma, thickness_m, stacking):
    """Effective complex relative permeability of a laminated core:
    lamination_material_mu() then the stacking factor,
    mu_eff = 1 + stacking * (mu_lam - 1)."""
    return 1.0 + stacking * (lamination_material_mu(freq, mu_r, sigma, thickness_m) - 1.0)


# Names a user's mu_r(f) expression may use (no builtins, so nothing else is
# reachable): f in Hz, w = 2*pi*f, j the imaginary unit, plus math functions.
_MU_EXPR_NAMES = {
    "pi": np.pi, "j": 1j, "sqrt": np.sqrt, "exp": np.exp, "log": np.log,
    "log10": np.log10, "tanh": np.tanh, "tan": np.tan, "sin": np.sin, "cos": np.cos,
    "abs": np.abs, "real": np.real, "imag": np.imag, "np": np,
}


def compile_mu_expression(expr, name="mu_r(f)", **constants):
    """A user-written relative permeability mu_r(f) -> callable freq -> complex.

    The expression is Python syntax in the variable f (Hz); w = 2*pi*f, j
    (imaginary unit), pi, sqrt, exp, log, log10, tanh, sin, cos, tan, abs,
    real, imag and np are available, plus any **constants (e.g. mu_r=30000).
    Example: "mu_r / (1 + j*f/200e3)". With e^{jwt} phasors a LOSSY material
    has Im(mu) < 0. Raises ValueError for a syntax error or a value that is
    not a finite number at f = 0 and 1 kHz."""
    try:
        code = compile(expr, f"<{name}>", "eval")
    except SyntaxError as exc:
        raise ValueError(f"{name} syntax error: {exc.msg}") from None

    def mu(freq):
        # f = 0 is evaluated at 1 nHz: the DC value is the reference mu_r(0),
        # and expressions like x*tanh(x)/x are 0/0 at exactly f = 0.
        freq = max(float(freq), 1e-9)
        ns = dict(_MU_EXPR_NAMES, **constants)
        ns.update(f=freq, w=2 * np.pi * freq)
        return complex(eval(code, {"__builtins__": {}}, ns))

    for test_f in (0.0, 1e3):
        try:
            value = mu(test_f)
        except Exception as exc:  # noqa: BLE001 -- any failure is the user's expression
            raise ValueError(f"{name} fails at f={test_f:g} Hz: {exc}") from None
        if not np.isfinite(value):
            raise ValueError(f"{name} is not finite at f={test_f:g} Hz")
    return mu


def scale_real_mu(mu_func, g_func):
    """A permeability whose REAL part is scaled by g(f) while its imaginary
    part (the loss) is kept: mu(f) = g(f)*Re(mu_func(f)) + j*Im(mu_func(f))."""
    def mu(freq):
        m = mu_func(freq)
        return g_func(freq) * m.real + 1j * m.imag
    return mu


def magnetizing_factor_mu(freq, x, mu_func, stacking):
    """L_m(f) / L_m(0) for core and gap in series, for ANY core material
    permeability mu_func(f) (complex): the stacking factor makes
    mu_eff = 1 + stacking*(mu - 1), then 1 / (x * mu_eff(0)/mu_eff(f) + 1 - x)."""
    eff = lambda f: 1.0 + stacking * (mu_func(f) - 1.0)
    return 1.0 / (x * eff(0.0) / eff(freq) + 1.0 - x)


def core_loss_delta_L_mu(freq, L_m, x, mu_func, stacking):
    """L_m * (F(f) - 1) for any material permeability mu_func(f)."""
    return L_m * (magnetizing_factor_mu(freq, x, mu_func, stacking) - 1.0)


def core_reluctance_share(path_m, gap_m, mu_r, stacking):
    """x = R_core / (R_core + R_gap) at DC for a core of mean path length
    path_m in series with an air gap gap_m (same cross-section)."""
    mu_eff = 1.0 + stacking * (mu_r - 1.0)
    r_core = path_m / mu_eff
    return r_core / (r_core + gap_m)


def magnetizing_factor(freq, x, mu_r, sigma, thickness_m, stacking):
    """L_m(f) / L_m(0) for core and gap in series:
    1 / (x * mu_eff(0)/mu_eff(f) + 1 - x). Complex: its imaginary part
    (negative) is the core loss."""
    m = lamination_mu(freq, mu_r, sigma, thickness_m, stacking) / \
        lamination_mu(0.0, mu_r, sigma, thickness_m, stacking)
    return 1.0 / (x / m + 1.0 - x)


def magnetizing_matrix(L, N1, N2):
    """Turn-level magnetizing inductance L_m = A_L * ones(N, N), with A_L the
    mean primary-secondary mutual of L (two turns on different windings share
    almost only core flux). At winding level this is the T-model split:
    N1^2 * A_L = (N1/N2) * M."""
    A_L = float(np.mean(np.asarray(L)[:N1, N1:N1 + N2]))
    return np.full(np.asarray(L).shape, A_L)


def core_loss_delta_L(freq, L_m, x, mu_r, sigma, thickness_m, stacking):
    """L_m * (F(f) - 1): what the core's complex permeability adds to the
    inductance matrix at freq (complex; 0 at DC)."""
    return L_m * (magnetizing_factor(freq, x, mu_r, sigma, thickness_m, stacking) - 1.0)


# ==========================================
# Branch R and L per frequency (both solvers)
# ==========================================
#     R_f = R_ratio(f) * R
#     L_f = L + core_delta_L(f)
# element-wise. There is no inductance ratio: the inductance matrix is used
# as loaded, and its only frequency dependence is the optional analytic core
# term (magnetizing part only).


def branch_RL(freq, R, L):
    """(R_f, L_f) of the turn branches at freq."""
    return r_ratio_at(freq) * R, L + core_delta_L(freq)
