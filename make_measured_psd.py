"""Final measured PSDs for the budget:
  f-noise: white_Si bounded fit of 638_20MHz -> S_dv_638 (white+bumps) -> x4 -> S_dv_319 [Hz^2/Hz]
  I-noise: measured 319 intensity shape, anchored to 0.5% RMS -> S_RIN(f) [1/Hz]
Saves measured_psd.npz with a dense (f, S) grid for each, for the scan to interpolate."""
import numpy as np, scipy.optimize as opt
import phase_noise as pn

# ---- f-noise ----
raw = pn.readData("638_20MHz-2-2-2026.csv")
pd = pn.makeRelHetData(raw); pd = pn.dBToR(pd); pd = pn.normalizePower(pd)
pk = pn.fitPeak(pd, bw=20e3); pnorm = pk[1]*4/(3*np.pi**4)
pdc = pn.simpleGainTransfer(pd, gain=1/pnorm)
xf = np.array([abs(p[0]) for p in pdc]); yf = np.array([p[1] for p in pdc])
sel = (xf > 1e3) & (xf < 1e6)
NB = 3
def mlog(f,td,nf,h0,*b):
    v = pn.white_Si(f,td,h0)+nf
    for k in range(NB): v = v + pn.bump_Si(f,td,b[3*k],b[3*k+1],b[3*k+2])
    return 10*np.log10(np.abs(v))
p0=[2e-5,yf[sel].min(),8., 7e3,300,3., 60e3,5e3,3., 120e3,2e3,5.]
lo=[1e-6,1e-10,0., 1e3,50,0., 1e3,50,0., 1e3,50,0.]
hi=[1e-4,1e-4,1e3, 5e5,1e5,1e4, 5e5,1e5,1e4, 5e5,1e5,1e4]
popt,_=opt.curve_fit(mlog,xf[sel],10*np.log10(yf[sel]),p0=p0,bounds=(lo,hi),maxfev=40000)
td,nf,h0=popt[0],popt[1],popt[2]; ba=list(popt[3:])
fgrid=np.logspace(2,6.3,600)                               # 100 Hz .. 2 MHz
Sdv638=pn.test_Sdv(fgrid,h0,*ba); Sdv319=4.0*Sdv638
print(f"[f] white_Si fit: td={td*1e6:.1f}us h0={h0:.2f}Hz^2/Hz +{NB} bumps; S_dv_319 median={np.median(Sdv319):.1f}, max={Sdv319.max():.0f} Hz^2/Hz")

# ---- I-noise ----
sig=pn.readData("319_Intensity_0.442VDC.csv"); bg=pn.readData("UV_intensity_background.csv")
fI=np.array([p[0] for p in sig]); PdBm=np.array([p[1] for p in sig])
Pbg=np.array([p[1] for p in bg[:len(fI)]])
shape=np.clip(10**(PdBm/10)-10**(Pbg/10),1e-14,None)
dfI=np.median(np.diff(fI))
S_RIN=shape*(2.5e-5/(np.sum(shape)*dfI))                   # 1/Hz, anchored to 0.5% RMS
print(f"[I] RIN: {len(fI)} pts {fI.min():.0f}..{fI.max()/1e3:.0f}kHz, df={dfI:.0f}, integ RMS={np.sqrt(np.sum(S_RIN)*dfI)*100:.3f}%")

np.savez("measured_psd.npz",
         fdv=fgrid, Sdv319=Sdv319,          # frequency-noise PSD at 319 nm [Hz^2/Hz]
         frin=fI, Srin=S_RIN)               # fractional RIN PSD [1/Hz]
print("wrote measured_psd.npz  (fdv/Sdv319, frin/Srin)")
