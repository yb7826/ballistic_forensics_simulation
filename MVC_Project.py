import numpy as np
from math import cos, sin, atan2
import matplotlib.pyplot as plt

# ---------------------
# Physics & Integrator
# ---------------------
g = 9.80665
rho = 1.225
Cd = 0.295
r = 0.004
A = np.pi * r * r
k_drag = 0.5 * rho * Cd * A
default_wind = np.array([0.0, 2.0, 0.0])
mass = 0.01
gravity = np.array([0.0, 0.0, -g])

def wind_field(x, y, z):
    return default_wind

def acceleration_from_velocity(v, W):
    v_rel = v - W
    speed = np.linalg.norm(v_rel)
    drag = -k_drag * speed * v_rel if speed > 0 else np.zeros(3)
    return drag / mass + gravity

def verlet_step(state, dt):
    x, y, z, vx, vy, vz = state
    v = np.array([vx, vy, vz])
    W = wind_field(x, y, z)
    a = acceleration_from_velocity(v, W)

    # position update
    x2 = x + vx * dt + 0.5 * a[0] * dt * dt
    y2 = y + vy * dt + 0.5 * a[1] * dt * dt
    z2 = z + vz * dt + 0.5 * a[2] * dt * dt

    # half-step velocity predictor
    v_half = v + 0.5 * a * dt

    # compute new accel using predicted velocity and new position's wind
    W2 = wind_field(x2, y2, z2)
    a2 = acceleration_from_velocity(v_half, W2)

    # complete velocity update
    v2 = v_half + 0.5 * a2 * dt

    return np.array([x2, y2, z2, v2[0], v2[1], v2[2]])

def simulate_trajectory(shooter, muzzle_speed, azimuth, elevation, dt=0.005, max_time=30.0):
    vx = muzzle_speed * cos(elevation) * cos(azimuth)
    vy = muzzle_speed * cos(elevation) * sin(azimuth)
    vz = muzzle_speed * sin(elevation)
    state = np.array([shooter[0], shooter[1], shooter[2], vx, vy, vz], dtype=float)

    traj = [state[:3].copy()]
    t = 0.0
    max_steps = int(max_time / dt) + 2
    for _ in range(max_steps):
        state = verlet_step(state, dt)
        traj.append(state[:3].copy())
        if state[2] <= 0.0:
            break
        t += dt
        if np.linalg.norm(state[:3] - np.array(shooter)) > 10000:
            break
    return np.array(traj)

def impact_point_from_traj(traj):
    for i in range(1, len(traj)):
        z0, z1 = traj[i-1,2], traj[i,2]
        if z1 <= 0.0:
            denom = z0 - z1
            if abs(denom) < 1e-12:
                return traj[i].copy()
            alpha = z0 / denom
            return traj[i-1]*(1-alpha) + traj[i]*alpha
    return traj[-1].copy()

def compute_impact_slope(traj, dt):
    if len(traj) < 2:
        return np.array([0.0, 0.0, -1.0])
    v = (traj[-1] - traj[-2]) / dt
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-12 else np.array([0.0,0.0,-1.0])

# ----------------------
# Elevation Solver (1D)
# ----------------------
def horizontal_error_for_elev(elev, shooter, impact, speed, dt):
    az = atan2(impact["pos"][1]-shooter[1], impact["pos"][0]-shooter[0])
    traj = simulate_trajectory(shooter, speed, az, elev, dt=dt)
    pred = impact_point_from_traj(traj)
    pred_r = np.hypot(pred[0]-shooter[0], pred[1]-shooter[1])
    obs_r = np.hypot(impact["pos"][0]-shooter[0], impact["pos"][1]-shooter[1])
    return pred_r - obs_r

def solve_elevation_bisection(shooter, impact, speed, dt, low=-0.08, high=0.2, iters=14, samples=9):
    f_low = horizontal_error_for_elev(low, shooter, impact, speed, dt)
    f_high = horizontal_error_for_elev(high, shooter, impact, speed, dt)
    if f_low*f_high < 0:
        a, b, fa, fb = low, high, f_low, f_high
        for _ in range(iters):
            m = 0.5*(a+b)
            fm = horizontal_error_for_elev(m, shooter, impact, speed, dt)
            if fa*fm <= 0: b, fb = m, fm
            else: a, fa = m, fm
        return 0.5*(a+b)
    elevs = np.linspace(low, high, samples)
    best_e = elevs[0]; best_err = abs(horizontal_error_for_elev(best_e, shooter, impact, speed, dt))
    for e in elevs[1:]:
        val = abs(horizontal_error_for_elev(e, shooter, impact, speed, dt))
        if val < best_err: best_err, best_e = val, e
    return best_e

# -------------------------------------
# Objective (Single-Shot or Multi-Shot)
# -------------------------------------
def total_error_for_shooter(shooter_xy, impacts, muzzle_speeds, shooter_height=1.6,
                            search_for_height=False, search_for_speed=False,
                            dt=0.01):
    if search_for_height:
        sx, sy, sz = shooter_xy
    else:
        sx, sy = shooter_xy
        sz = shooter_height

    total_err = 0.0
    if np.isscalar(muzzle_speeds):
        muzzle_speeds = [muzzle_speeds]*len(impacts)

    shooter = (sx, sy, sz)
    for impact, speed in zip(impacts, muzzle_speeds):
        elev = solve_elevation_bisection(shooter, impact, speed, dt=dt)
        az = atan2(impact["pos"][1]-sy, impact["pos"][0]-sx)
        traj = simulate_trajectory(shooter, speed, az, elev, dt=dt)
        pred = impact_point_from_traj(traj)

        if "impact_slope" in impact:
            slope_pred = compute_impact_slope(traj, dt)
            slope_obs  = impact["impact_slope"]
            dot = np.clip(np.dot(slope_pred, slope_obs), -1.0, 1.0)
            angle_err = np.arccos(dot)
            total_err += (20.0 * angle_err)**2

        err = np.hypot(pred[0]-impact["pos"][0], pred[1]-impact["pos"][1])
        total_err += err**2
    return total_err

# -------------------
# Coarse Grid Search
# -------------------
def coarse_grid_search(impacts, muzzle_speeds, search_center, radius=30.0, step=2.0,
                       shooter_height=1.6, dt=0.02):
    xs = np.arange(search_center[0]-radius, search_center[0]+radius+1e-9, step)
    ys = np.arange(search_center[1]-radius, search_center[1]+radius+1e-9, step)
    best = {"err":1e99, "xy":None}
    for x in xs:
        for y in ys:
            err = total_error_for_shooter([x,y], impacts, muzzle_speeds, shooter_height=shooter_height, dt=dt)
            if err < best["err"]:
                best.update({"err":err, "xy":np.array([x,y])})
    return best

# --------------------------------
# Local Refinement: Pattern Search
# --------------------------------
def pattern_search(objective, x0, step0=1.0, tol=1e-3, max_iters=200):
    x = np.array(x0, dtype=float)
    f = objective(x)
    step = float(step0)
    iters = 0
    while step > tol and iters < max_iters:
        improved = False
        for i in range(len(x)):
            for direction in (+1,-1):
                x_try = x.copy()
                x_try[i] += direction * step
                f_try = objective(x_try)
                if f_try < f:
                    x, f = x_try, f_try
                    improved = True
                    break
            if improved: break
        if not improved: step *= 0.5
        iters += 1
    return x, f

# -----------------
# High-Level Solver
# -----------------
def reconstruct(impacts, muzzle_speeds, initial_center=None,
                coarse_radius=40.0, coarse_step=3.0,
                refine_step0=1.0, refine_tol=1e-4,
                shooter_height=1.6, dt_coarse=0.01, dt_refine=0.002,
                soft_x_constraint=None, soft_y_constraint=None, lambda_soft=500.0):
    if initial_center is None:
        avg = np.mean(np.array([imp["pos"] for imp in impacts])[:,:2], axis=0)
        initial_center = avg

    coarse = coarse_grid_search(impacts, muzzle_speeds, initial_center, radius=coarse_radius, step=coarse_step, shooter_height=shooter_height, dt=dt_coarse)
    bx, by = coarse["xy"]
    offsets = [(0,0), (coarse_step,0), (-coarse_step,0), (0,coarse_step), (0,-coarse_step),
               (coarse_step,coarse_step), (-coarse_step,-coarse_step)]
    seeds = [np.array([bx+dx, by+dy]) for dx,dy in offsets]

    solutions = []
    for seed in seeds:
        def obj_xy(xy):
            base_err = total_error_for_shooter(xy, impacts, muzzle_speeds, shooter_height=shooter_height, dt=dt_refine)
            penalty = 0.0
            if soft_x_constraint is not None:
                penalty += lambda_soft*(xy[0]-soft_x_constraint)**2
            if soft_y_constraint is not None:
                penalty += lambda_soft*(xy[1]-soft_y_constraint)**2
            return base_err + penalty

        x_best, f_best = pattern_search(obj_xy, seed, step0=refine_step0, tol=refine_tol)
        solutions.append((x_best.copy(), f_best))

    solutions.sort(key=lambda s: s[1])
    best_xy, best_err = solutions[0]

    best_solution = {"xy": best_xy, "err": best_err, "shots":[]}
    shooter = (best_xy[0], best_xy[1], shooter_height)
    for impact, speed in zip(impacts, muzzle_speeds if not np.isscalar(muzzle_speeds) else [muzzle_speeds]*len(impacts)):
        elev = solve_elevation_bisection(shooter, impact, speed, dt_refine)
        az = atan2(impact["pos"][1]-best_xy[1], impact["pos"][0]-best_xy[0])
        traj = simulate_trajectory(shooter, speed, az, elev, dt=dt_refine)
        pred = impact_point_from_traj(traj)
        err_h = np.hypot(pred[0]-impact["pos"][0], pred[1]-impact["pos"][1])
        best_solution["shots"].append({"err": err_h, "elev": elev, "traj": traj, "impact_pred": pred})
    return best_solution

# -----
# Demo
# -----
if __name__ == "__main__":
    true_shooter = np.array([0.0, 0.0, 1.6])
    muzzle_speed = 40.0
    true_az = np.deg2rad(12.0)
    true_elev = np.deg2rad(2.5)

    N = 2
    impacts = []
    for i in range(N):
        az = true_az + np.deg2rad(0.2*i)
        el = true_elev + np.deg2rad(0.05*i)
        traj = simulate_trajectory(true_shooter, muzzle_speed, az, el, dt=0.002)
        impact = impact_point_from_traj(traj)
        impact_slope = compute_impact_slope(traj, dt=0.002)
        impacts.append({"pos": impact, "impact_slope": impact_slope})

    # Add noise while preserving slope
    impacts_noisy = []
    for imp in impacts:
        pos_noisy = imp["pos"] + np.array([np.random.normal(0,0.02), np.random.normal(0,0.02), 0.0])
        impacts_noisy.append({"pos": pos_noisy, "impact_slope": imp["impact_slope"]})

    print("True shooter (x,y,z):", true_shooter)
    print("Observed (noisy) impacts:")
    for im in impacts_noisy:
        print("  ", im["pos"])

    result = reconstruct(impacts_noisy, muzzle_speed, initial_center=None,
                         coarse_radius=30.0, coarse_step=4.0,
                         refine_step0=1.0, refine_tol=1e-4, shooter_height=true_shooter[2],
                         dt_coarse=0.02, dt_refine=0.005,
                         soft_x_constraint=None,
                         soft_y_constraint=None,
                         lambda_soft=500.0)

    print("\nBest-fit shooter (x,y):", result["xy"])
    print("Residual:", np.sqrt(result["err"]), "m")

    # Graph
    fig = plt.figure(figsize=(10,5))
    ax = fig.add_subplot(121, projection='3d')
    for idx, shot in enumerate(result["shots"]):
        traj = shot["traj"]
        ax.plot(traj[:,0], traj[:,1], traj[:,2], linestyle='--', label=f'est traj {idx}')
        if idx == 0:
            ax.scatter([result["xy"][0]], [result["xy"][1]], [true_shooter[2]], marker='o', label='estimated shooter')
        ax.scatter([impacts_noisy[idx]["pos"][0]], [impacts_noisy[idx]["pos"][1]], [impacts_noisy[idx]["pos"][2]], marker='x', color='k', label='observed impact' if idx==0 else "")
    for i in range(N):
        az = true_az + np.deg2rad(0.2*i)
        el = true_elev + np.deg2rad(0.05*i)
        traj_true = simulate_trajectory(true_shooter, muzzle_speed, az, el, dt=0.002)
        ax.plot(traj_true[:,0], traj_true[:,1], traj_true[:,2], label=f'true traj {i}', linewidth=2)
    ax.set_title("3D Trajectories"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
    ax.legend()

    ax2 = fig.add_subplot(122)
    for i, shot in enumerate(result["shots"]):
        traj = shot["traj"]
        ax2.plot(traj[:,0], traj[:,1], linestyle='--', label=f'est top {i}')
        ax2.scatter([impacts_noisy[i]["pos"][0]], [impacts_noisy[i]["pos"][1]], marker='x', color='k')
    for i in range(N):
        az = true_az + np.deg2rad(0.2*i)
        el = true_elev + np.deg2rad(0.05*i)
        traj_true = simulate_trajectory(true_shooter, muzzle_speed, az, el, dt=0.002)
        ax2.plot(traj_true[:,0], traj_true[:,1], label=f'true top {i}', linewidth=2)
    ax2.set_aspect('equal', 'box')
    ax2.set_title("Top-Down"); ax2.set_xlabel("X (m)"); ax2.set_ylabel("Y (m)")
    ax2.legend()
    plt.tight_layout()
    plt.show()