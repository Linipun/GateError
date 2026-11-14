"""Robustness of shiftout vs no-shiftout: randomize the phase-optimizer init K times for EACH
case, optimize each (decay-off), keep the ones that reach a valid CZ, and show the spread of the
motion channel + total.  Same N/T/Omega for both -> only the leak detuning sign/magnitude differs.
"""
import warnings, numpy as np, scipy.optimize as opt
warnings.filterwarnings("ignore")
from budget_monte_carlo import (LeakageHamiltonians, find_blockade_Mrad, sigma_r_um, sigma_z_um,
                                sample_pair_distances, relative_gaussian_beam_intensity)
from budget_1photon_optimize import batch_infidelity_9

# --- d=2.2, n=60 fixed params ---
N, pt, res = 6, 9.17, 200
Omega = 2*np.pi*16.0
atom_d, lam_ryd, w0_ryd = 2.2, 0.319, 7.5
B33 = find_blockade_Mrad("Cs", 60, atom_d)
B31, B11 = 161.86*2*np.pi, 122.53*2*np.pi    # mj-pair (from run logs; avoids the uploaded pkl)
R_life = 151.0
K = 30; nmot = 3000
mjs = {"shiftout(+470)": +470.0*2*np.pi, "no-shift(-18.7)": -18.672678093766276*2*np.pi}

# --- motion samples (position -> blockade dV + Rabi dOmega), standard trap (T=1uK, 1000uK) ---
sr = sigma_r_um(1.0, 1000.0, 1.064); sz = sigma_z_um(1.0, 1000.0, 1.064, 1.064)
ds, c1, c2 = sample_pair_distances(n_samples=nmot, sigma_r=sr, sigma_z=sz, x_offset=atom_d,
                                   rng=np.random.default_rng(7))
r0 = np.sqrt(relative_gaussian_beam_intensity(0,0,0-atom_d/2, w0_ryd, lam_ryd))
rab1 = np.sqrt(relative_gaussian_beam_intensity(c1['x'],c1['z'],c1['y']-atom_d/2,w0_ryd,lam_ryd))/r0
rab2 = np.sqrt(relative_gaussian_beam_intensity(c2['x']-atom_d,c2['z'],c2['y']+atom_d/2,w0_ryd,lam_ryd))/r0
blk  = find_blockade_Mrad("Cs", 60, ds)

def phase(p):
    t = np.linspace(0, pt, res); dt = t[1]-t[0]; ph = p[0]*t
    for k in range(N): ph = ph + p[1+3*k]*np.cos(t*p[2+3*k]-p[3+3*k])
    return ph, dt
def Hleak(mj, rl): return LeakageHamiltonians(Omega_Rabi1=Omega, fidelity_metric="haar",
    blockade_inf=False, blockade=B33, blockade_31=B31, blockade_11=B11, r_lifetime=rl,
    r_lifetime2=rl, Delta1=0, Stark1=0, Stark2=0, resolution=res, pulse_time=pt, mj12_split=mj)
def base_infid(p, mj):   # decay-off nominal infidelity (the optimization objective)
    ph, dt = phase(p); return 1.0 - Hleak(mj, 10e9).return_fidel(phases=ph, dt=dt)[0]

def evaluate(p, mj):
    ph, dt = phase(p)
    fid_off, phi = Hleak(mj, 10e9).return_fidel(phases=ph, dt=dt)
    base = 1.0 - fid_off
    fid_on, _ = Hleak(mj, R_life).return_fidel(phases=ph, dt=dt, phase_corrections=phi)
    decay = fid_off - fid_on
    motion = float(np.mean(batch_infidelity_9(ph, dt, Omega, blk, 0.0, rab1, rab2, mj, 10e9, 10e9,
        blockade_31=B31, blockade_11=B11, metric="haar", phase_corrections=phi))) - base
    return base, motion, decay

results = {}
for label, mj in mjs.items():
    rng = np.random.default_rng(100)
    kept = []
    for _ in range(K):
        g = [rng.uniform(-0.15,0.15)]
        for _ in range(N): g += [rng.uniform(-1.2,1.2), rng.uniform(0.4,2.5), rng.uniform(-np.pi,np.pi)]
        r = opt.minimize(lambda q: base_infid(q, mj), np.array(g), method="BFGS")
        base = r.fun
        if base < 1e-4:                      # converged to a valid CZ gate
            b, mo, dec = evaluate(r.x, mj)
            kept.append((b+mo+dec, mo, b, dec))
    kept = np.array(kept); results[label] = kept
    if len(kept)==0: print(f"{label}: no converged gates"); continue
    tot, mo = kept[:,0], kept[:,1]
    print(f"\n=== {label}: {len(kept)}/{K} random inits reached a valid CZ ===")
    print(f"  TOTAL (base+motion+decay):  min={tot.min():.3e}  median={np.median(tot):.3e}  "
          f"max={tot.max():.3e}  spread(max/min)={tot.max()/tot.min():.2f}x  std={tot.std():.2e}")
    print(f"  MOTION channel:             min={mo.min():.3e}  median={np.median(mo):.3e}  "
          f"max={mo.max():.3e}  spread={mo.max()/max(mo.min(),1e-9):.1f}x")

# --- save the raw per-init data so the figure never needs the 12-min re-run again ---
np.savez("/Users/linipunphuttitarn/.claude/jobs/50a97dff/tmp/robustness_data.npz",
         shiftout=results["shiftout(+470)"], noshift=results["no-shift(-18.7)"], K=K)

# --- plot the spread ---
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
labels=list(mjs.keys()); colors=["#2a9d8f","#e76f51"]
fig,axes=plt.subplots(1,2,figsize=(10,5))
for ax,col,title in zip(axes,(0,1),("TOTAL (base+motion+decay)","MOTION channel")):
    data=[results[l][:,col] for l in labels]
    bp=ax.boxplot(data, widths=0.5, showfliers=False, patch_artist=True)
    ax.set_xticks([1,2]); ax.set_xticklabels([f"{l}\n{len(results[l])}/{K} valid" for l in labels])
    for patch,c in zip(bp['boxes'],colors): patch.set_facecolor(c); patch.set_alpha(0.3)
    for i,l in enumerate(labels):
        y=results[l][:,col]; x=np.random.default_rng(i).normal(i+1,0.06,len(y))
        ax.scatter(x,y,s=28,color=colors[i],edgecolor='k',linewidth=0.4,zorder=3)
    ax.set_yscale("log"); ax.set_ylabel("gate infidelity (haar)"); ax.set_title(title); ax.grid(alpha=0.3,axis='y')
    if col==0: ax.axhline(3.36e-4,ls='--',c='k',lw=1,label='shiftout warm-start 3.36e-4'); ax.legend(fontsize=8)
fig.suptitle("Robustness: 30 random-init optimizations per case (Cs n=60, d=2.2, N=6, T=9.17, Ω=16)")
fig.tight_layout(); fig.savefig("robustness_shiftout_vs_noshift.png",dpi=150)
print("\nwrote robustness_shiftout_vs_noshift.png")
