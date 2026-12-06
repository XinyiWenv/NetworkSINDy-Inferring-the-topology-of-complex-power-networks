"""Original synthetic and SimBench simulation functions; no experiments run on import."""
import numpy as np

def coupling_homogeneous(A, B_scale=0.6):
    """All edges get the same weight B_scale. Used for ER."""
    B = B_scale * A
    np.fill_diagonal(B, 0)
    return B

def coupling_heterogeneous_lognormal(A, rng, B_mean=0.6, cv=0.5):
    """
    Log-normal edge weights with prescribed mean and coefficient of variation.
    Used for Schultz to mimic realistic line susceptance spread.

    A log-normal X with mean mu_X and CV = sigma_X/mu_X satisfies:
        sigma_ln = sqrt(log(1 + cv^2))
        mu_ln    = log(mu_X) - sigma_ln^2 / 2
    """
    sigma_ln = np.sqrt(np.log(1 + cv ** 2))
    mu_ln = np.log(B_mean) - 0.5 * sigma_ln ** 2
    n = A.shape[0]
    w_upper = rng.lognormal(mean=mu_ln, sigma=sigma_ln, size=(n, n))
    w_upper = np.triu(w_upper, 1)
    W = w_upper + w_upper.T
    B = A * W
    np.fill_diagonal(B, 0)
    return B

def generate_feasible_P(B, rng, safety=0.4, p_ratio_max=10.0, max_attempts=100):
    n = B.shape[0]
    for _ in range(max_attempts):
        theta_eq = rng.uniform(0, safety * np.pi / 2, size=n)
        delta = theta_eq[None, :] - theta_eq[:, None]
        P_const = -(B * np.sin(delta)).sum(axis=1)
        P_const -= P_const.mean()
        abs_P = np.abs(P_const)
        nonzero = abs_P[abs_P > 1e-12]
        if len(nonzero) == 0:
            continue
        if abs_P.max() / (abs_P.mean() + 1e-12) <= p_ratio_max:
            return (P_const, theta_eq)
    return (P_const, theta_eq)

def simulate_rk4(B, P_const, theta_eq, T, t_end, damping, rng, delta_theta=1.0, delta_omega=0.05):
    n = len(P_const)
    x0 = np.zeros(2 * n)
    x0[0::2] = theta_eq + rng.uniform(-delta_theta, delta_theta, n)
    x0[1::2] = rng.uniform(-delta_omega, delta_omega, n)
    dt = t_end / T
    t = np.linspace(0, t_end, T)
    P = np.tile(P_const[None, :], (T, 1))
    state = x0.copy()
    X = np.zeros((T, 2 * n))
    Xd = np.zeros((T, 2 * n))

    def f(s, Pk):
        th = s[0::2]
        om = s[1::2]
        dlt = th[None, :] - th[:, None]
        c = (B * np.sin(dlt)).sum(1)
        out = np.zeros_like(s)
        out[0::2] = om
        out[1::2] = Pk - damping * om + c
        return out
    for k in range(T):
        th = state[0::2]
        om = state[1::2]
        dlt = th[None, :] - th[:, None]
        c = (B * np.sin(dlt)).sum(1)
        X[k] = state
        Xd[k, 0::2] = om
        Xd[k, 1::2] = P_const - damping * om + c
        k1 = f(state, P[k])
        k2 = f(state + 0.5 * dt * k1, P[k])
        k3 = f(state + 0.5 * dt * k2, P[k])
        k4 = f(state + dt * k3, P[k])
        state = state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return (X, Xd)

def trim_active_window(theta, omega, domega, threshold_frac=0.01, min_rows=300):
    rms = np.sqrt((omega ** 2).mean(axis=1))
    active = rms > max(rms.max() * threshold_frac, 1e-09)
    if active.sum() >= min_rows:
        return (theta[active], omega[active], domega[active])
    idx = np.sort(np.argsort(rms)[-min_rows:])
    return (theta[idx], omega[idx], domega[idx])

def load_simbench_hv(sb_code='1-HV-mixed--0-sw'):
    import simbench as sb
    import pandapower as pp
    net = sb.get_simbench_net(sb_code)
    pp.runpp(net, calculate_voltage_angles=True)
    ppc = net._ppc
    Ybus = ppc['internal']['Ybus'].toarray()
    Vabs = np.abs(ppc['internal']['V'])
    n = Ybus.shape[0]
    B_raw = np.imag(Ybus)
    np.fill_diagonal(B_raw, 0)
    B = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                B[i, j] = Vabs[i] * Vabs[j] * B_raw[i, j]
    adj = B > 0.0001
    bus_lookup = net._pd2ppc_lookups['bus']
    theta_eq = np.zeros(n)
    for i in range(n):
        matches = net.bus.index[bus_lookup == i]
        if len(matches) > 0:
            theta_eq[i] = np.radians(net.res_bus.loc[matches[0], 'va_degree'])
    delta = theta_eq[None, :] - theta_eq[:, None]
    P = -(B * np.sin(delta)).sum(axis=1)
    P -= P.mean()
    B_ref = np.abs(B[adj]).mean() if adj.any() else 1.0
    B_norm = B / B_ref
    P_norm = P / B_ref
    return (B_norm, P_norm, adj, theta_eq, {'n': n, 'n_edges': int(adj.sum()) // 2, 'B_ref': float(B_ref)})

def simulate_from_state(B, P, x0, T, t_end, damping):
    """RK4 integrator."""
    n = len(P)
    dt = t_end / T
    state = x0.copy()
    X = np.zeros((T, 2 * n))
    Xdot = np.zeros((T, 2 * n))

    def rhs(s):
        th = s[0::2]
        om = s[1::2]
        d = th[None, :] - th[:, None]
        c = (B * np.sin(d)).sum(1)
        out = np.zeros_like(s)
        out[0::2] = om
        out[1::2] = P - damping * om + c
        return out
    for k in range(T):
        th = state[0::2]
        om = state[1::2]
        d = th[None, :] - th[:, None]
        c = (B * np.sin(d)).sum(1)
        X[k] = state
        Xdot[k, 0::2] = om
        Xdot[k, 1::2] = P - damping * om + c
        k1 = rhs(state)
        k2 = rhs(state + 0.5 * dt * k1)
        k3 = rhs(state + 0.5 * dt * k2)
        k4 = rhs(state + dt * k3)
        state = state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return (X, Xdot)

def warm_up_simulation(B, P, theta_eq, T_warmup, t_warmup, damping):
    """60s warm-up to true synchronization."""
    n = len(P)
    x0 = np.zeros(2 * n)
    x0[0::2] = theta_eq
    x0[1::2] = 0.0
    X_warmup, _ = simulate_from_state(B, P, x0, T_warmup, t_warmup, damping)
    x0_synchronized = X_warmup[-1].copy()
    return (x0_synchronized, X_warmup)

def perturb_and_simulate(B, P, x0_sync, T, t_end, delta_theta, delta_omega, damping, seed):
    """Apply perturbation and simulate. Returns both clean and noisy trajectories."""
    n = len(P)
    rng = np.random.default_rng(seed)
    x0 = x0_sync.copy()
    x0[0::2] += rng.uniform(-delta_theta, delta_theta, n)
    x0[1::2] += rng.uniform(-delta_omega, delta_omega, n)
    X_clean, Xdot_clean = simulate_from_state(B, P, x0, T, t_end, damping)
    return (X_clean, Xdot_clean)

def add_gaussian_noise(X, noise_amplitude, seed=None):
    """Add Gaussian white noise to trajectory."""
    if noise_amplitude <= 0:
        return X.copy()
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, noise_amplitude, X.shape)
    return X + noise

def check_stability(X, omega_abs_threshold=0.05, phase_spread_threshold=np.pi):
    """Check stability criteria."""
    theta_final = X[-100:, 0::2]
    omega_final = X[-100:, 1::2]
    omega_max_final = np.abs(omega_final).max()
    crit_A = omega_max_final < omega_abs_threshold
    phase_spread = (theta_final.max(axis=1) - theta_final.min(axis=1)).mean()
    crit_B = phase_spread < phase_spread_threshold
    return (bool(crit_A and crit_B), float(omega_max_final), float(phase_spread))

def trim_active(theta, omega, domega, frac=0.01, min_rows=300):
    rms = np.sqrt((omega ** 2).mean(axis=1))
    active = rms > max(rms.max() * frac, 1e-09)
    if active.sum() >= min_rows:
        return (theta[active], omega[active], domega[active])
    idx = np.sort(np.argsort(rms)[-min_rows:])
    return (theta[idx], omega[idx], domega[idx])
