import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import least_squares as lsq
from scipy import stats as st
import json

# region Globals
FOLDER_PATH = r"BME7410-FinalProj2"
DESIGNS     = ['B','C'] # compared against reference design A
ORDER       = ['A','B','C']
NOISE_RAW   = np.sqrt(0.45**2 + 0.30**2) # primary noise SD in raw units (AR(1) 0.45 + white 0.30, README)
NOISE_REF   = 0.40 # validation reference noise SD in RU (README)
# endregion

# region Functions
def RK2(kon, koff, rmax, c_arr, h=2.0):
    # slope of ODE:
    def f(r,c):
        return kon*c*(rmax-r) - koff*r

    r_sim = np.zeros(len(c_arr))
    for n in range(len(c_arr)-1):
        c  = c_arr[n]
        k1 = f(r_sim[n],c)
        k2 = f(r_sim[n] + h*k1, c)
        r_sim[n+1] = r_sim[n] + 0.5*h*(k1+k2)

    return r_sim

def print_table(df, w=13, deci=5):
    # df = dataframe, w = table spacing width, deci = decimal places
    for key in df.keys():
        print(f"{key:^{w}}",end='|')
    print()
    for i in range(len(df)):
        for key in df.keys():
            item = df[key].iloc[i]
            if type(item) is str:
                print(f"{item:^{w}}",end='|')
            else:
                print(f"{item:^{w}.{deci}f}",end='|')
        print()
    return

def plot_fit_resid(axes, k, t, r_obs, r_sim, title, obs_lbl='data', sim_lbl='fit'):
    # top row = data + model, bottom row = residual (data - model)
    axes[0,k].plot(t, r_obs, 'k.', ms=3, alpha=0.6, label=obs_lbl)
    axes[0,k].plot(t, r_sim, 'r-', lw=1.5, label=sim_lbl)
    axes[0,k].set_title(title)
    axes[0,k].legend(fontsize=8)
    axes[1,k].plot(t, r_obs - r_sim, '.', ms=3)
    axes[1,k].axhline(0, color='k', lw=0.8)
    axes[1,k].set_xlabel('time (s)')
    return
# endregion

# region Data Import
sensors      = pd.read_csv(FOLDER_PATH + r"\sensors.csv") # 24 sensors
trials       = pd.read_csv(FOLDER_PATH + r"\trials.csv") # 120 runs
protocols    = pd.read_csv(FOLDER_PATH + r"\protocols.csv") # all known concentration segments
calibration  = pd.read_csv(FOLDER_PATH + r"\calibration.csv") # 480 readings [5 stds X 4 replicates X 24 sensors]
response_dev = pd.read_csv(FOLDER_PATH + r"\response_development.csv") # 96 raw primary traces sampled every 2 s; trial_id, time_s, concentration_nM, response_raw
bench        = pd.read_csv(FOLDER_PATH + r"\benchmark.csv") # time_s, concentration_nM, bound_response_RU
validation   = pd.read_csv(FOLDER_PATH + r"\independent_validation.csv") # trial_id, time_s, reference_response_RU
with open(FOLDER_PATH + r"\benchmark_parameters.json") as fp:
    bench_params = json.load(fp)
# endregion

# region Estimating Calibration Coeffs (linear LSQ)
cal_fits = []
for (sensor, replicate), group in calibration.groupby(['sensor_id','replicate']):
    x = group['standard_RU'].astype(float)
    y = group['response_raw'].astype(float)

    m, b = np.polyfit(x,y,1)
    cal_fits.append({
        'sensor_id':  sensor,
        'replicate':  replicate,
        'gain_fit':   m,
        'offset_fit': b
    })

cal_fits = pd.DataFrame(cal_fits)
avg_fits = cal_fits.groupby('sensor_id')[['gain_fit','offset_fit']].mean() # averaging all 4 replicates/sensor
avg_fits = avg_fits.rename(columns={'gain_fit': 'gain_avg', 'offset_fit': 'offset_avg'})
avg_fits = avg_fits.reset_index() # sensor_id back to a normal column
# avg_fits = calibrated response curves/sensor; used for RK2 estimation of coeffs

# response_dev has no sensor_id, so attach it through trials.csv
response_dev = response_dev.merge(trials[['trial_id','sensor_id']], on='trial_id')
response_dev = response_dev.merge(avg_fits, on='sensor_id')

# invert raw = gain*R + offset  ->  R = (raw - offset)/gain
response_dev['bound_response_RU'] = (response_dev['response_raw'] - response_dev['offset_avg'])/response_dev['gain_avg']
# endregion

# region Solver Verification (benchmark)
r_bench = RK2(
    bench_params['kon_nM_inv_s'],bench_params['koff_s_inv'],bench_params['Rmax_RU'],
    bench['concentration_nM'].to_numpy(float), h=bench['time_s'][1] - bench['time_s'][0] # step = benchmark sample spacing
)
max_err = np.max(np.abs(r_bench - bench['bound_response_RU']))

plt.figure(figsize=(7,4),layout='tight')
plt.title(f"Solver verification\nBenchmark max abs error: {max_err:.4f}")
plt.plot(bench['time_s'], bench['bound_response_RU'], 'k.', ms=3, label='benchmark (truth)')
plt.plot(bench['time_s'], r_bench, 'r-', lw=1, label='RK2 simulation')
plt.xlabel('Time (s)')
plt.ylabel('Response (RU)')
plt.legend()
plt.show()
# endregion

# region Q1 Estimating Kinetic Coeffs (nonlinear LSQ)
# fitting across all 4 dev runs/sensor
fits = []
for sensor_id, sensor_rows in response_dev.groupby('sensor_id'):
    runs = []
    for trial_id, run in sensor_rows.groupby('trial_id'):
        run = run.sort_values('time_s')
        runs.append((run['concentration_nM'].to_numpy(float),
                     run['bound_response_RU'].to_numpy(float)))

    # residuals = (simulated R - observed R), stacked over all 4 runs
    def residuals(p):
        kon, koff, rmax = p
        # diffs = [RK2(kon, koff, rmax, c_arr) - r_obs for c_arr, r_obs in runs]
        diffs = []
        for c_arr, r_obs in runs:
            r_sim = RK2(kon, koff, rmax, c_arr)
            diffs.append(r_sim - r_obs)
        return np.concatenate(diffs)

    p0     = [1e-3, 1e-2, 100.0] # starting guess [kon, koff, Rmax]
    bounds = ([0, 0, 0], [np.inf, np.inf, np.inf]) # rates and capacity must be >= 0
    sol    = lsq(residuals, p0, bounds=bounds)
    kon, koff, rmax = sol.x
    gain = sensor_rows['gain_avg'].iloc[0]
    fits.append({
        'sensor_id': sensor_id,
        'kon':       kon,
        'koff':      koff,
        'Rmax':      rmax,
        'KD':        koff/kon, # KD = koff / kon
        'resid_sd':  np.sqrt(np.mean(sol.fun**2)), # sqrt(RSS/N) = residual SD in RU
        'noise_RU':  NOISE_RAW/gain # expected noise SD in RU for this sensor; resid_sd should be close to this
    })

fits = pd.DataFrame(fits)
fits = fits.merge(sensors[['sensor_id','design','batch']], on='sensor_id')
print_table(fits)
# endregion

# region Q1 Representative Fit Check
# overlay fit on data + residuals for one sensor's 4 runs
sid = 'S001'
row = fits[fits['sensor_id'] == sid].iloc[0]
kon, koff, rmax = row['kon'], row['koff'], row['Rmax']

sensor_rows = response_dev[response_dev['sensor_id'] == sid]
run_ids     = sensor_rows['trial_id'].unique()

fig, axes = plt.subplots(2, len(run_ids), figsize=(4*len(run_ids),6), sharex=True, layout='tight')
for k, tid in enumerate(run_ids):
    run   = sensor_rows[sensor_rows['trial_id'] == tid].sort_values('time_s')
    t     = run['time_s'].to_numpy(float)
    r_obs = run['bound_response_RU'].to_numpy(float)
    r_sim = RK2(kon, koff, rmax, run['concentration_nM'].to_numpy(float))
    plot_fit_resid(axes, k, t, r_obs, r_sim, tid, 'calibrated data', 'RK2 fit')
axes[0,0].set_ylabel('R (RU)')
axes[1,0].set_ylabel('residual (RU)')
fig.suptitle(f'{sid}:  kon={kon:.4g}, koff={koff:.4g}, Rmax={rmax:.4g}, KD={row["KD"]:.3g} nM')
plt.show()
# endregion

# region Design Comparison (KD ratios)
# work on log(KD); the endpoint is a ratio, so differences in log space -> ratios
dc = fits[['sensor_id','KD','design','batch']].copy()
dc['logKD'] = np.log(dc['KD'])

ratios = []

    # Method 1: within-batch differences (4 batch-level differences, 3 df)
cell_mean = dc.groupby(['batch','design'])['logKD'].mean().unstack('design') # mean logKD per (batch, design)
for d in DESIGNS:
    d_k    = (cell_mean[d] - cell_mean['A']).to_numpy() # one difference per batch
    mean_d = d_k.mean()
    se_d   = d_k.std(ddof=1)/np.sqrt(len(d_k)) # SE of the mean of 4 batch diffs
    tcrit  = st.t.ppf(0.975, len(d_k)-1) # 3 df
    lo, hi = mean_d - tcrit*se_d, mean_d + tcrit*se_d
    ratios.append({
        'comparison': f'{d}/A',
        'method':     'within-batch',
        'df':         len(d_k)-1,
        'log_diff':   mean_d,
        'SE_log':     se_d,
        'KD_ratio':   np.exp(mean_d),
        'CI_low':     np.exp(lo),
        'CI_high':    np.exp(hi)
    })

    # Method 2: regression logKD ~ design + batch on all 24 surfaces (18 df)
# reference levels: design A and batch F1 are absorbed into the intercept
batches = sorted(dc['batch'].unique()) # ['F1','F2','F3','F4']
y   = dc['logKD'].to_numpy()
des = dc['design'].to_numpy()
bat = dc['batch'].to_numpy()
n   = len(y)

# design matrix columns: [intercept, B, C, F2, F3, F4]
cols = ['intercept'] + DESIGNS + batches[1:]
X = np.zeros((n, len(cols)))
for i in range(n):
    X[i,0] = 1 # intercept
    for j in range(len(DESIGNS)):
        if des[i] == DESIGNS[j]:
            X[i,1+j] = 1 # design indicator
    for j in range(1, len(batches)):
        if bat[i] == batches[j]:
            X[i,len(DESIGNS)+j] = 1 # batch indicator (F1 has none)

# least squares via QR, same as fit_qr in A3
q, r = np.linalg.qr(X, mode='reduced')
beta = np.linalg.solve(r, q.T @ y)

resid  = y - X @ beta
p      = X.shape[1] # 6 parameters
df_reg = n - p # 24 - 6 = 18
s2     = np.sum(resid**2)/df_reg # residual variance, sigma^2 hat
cov    = s2*np.linalg.inv(X.T @ X) # covariance of beta
tcrit  = st.t.ppf(0.975, df_reg)

for j in range(len(DESIGNS)):
    k      = 1 + j # column of this design's coefficient
    b_d    = beta[k]
    se_b   = np.sqrt(cov[k,k])
    lo, hi = b_d - tcrit*se_b, b_d + tcrit*se_b
    ratios.append({
        'comparison': f'{DESIGNS[j]}/A',
        'method':     'regression',
        'df':         df_reg,
        'log_diff':   b_d,
        'SE_log':     se_b,
        'KD_ratio':   np.exp(b_d),
        'CI_low':     np.exp(lo),
        'CI_high':    np.exp(hi)
    })

print('regression coefficients (log scale):')
for j in range(p):
    print(f'{cols[j]:>10}: {beta[j]:>8.4f}  SE {np.sqrt(cov[j,j]):.4f}')
print(f'residual SD (log KD) = {np.sqrt(s2):.4f}\n')

ratio_table = pd.DataFrame(ratios)
print(ratio_table.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
print('\nTarget: ratio < 0.75 meets the 25% KD-reduction goal; CI fully below 1 = real reduction.')

# compare methods
print(f'\n{"comparison":>10} {"ratio diff":>12} {"CI width within":>16} {"CI width regr":>14}')
for d in DESIGNS:
    wb = ratio_table[(ratio_table['comparison'] == f'{d}/A') & (ratio_table['method'] == 'within-batch')]
    rg = ratio_table[(ratio_table['comparison'] == f'{d}/A') & (ratio_table['method'] == 'regression')]
    diff     = wb['KD_ratio'].iloc[0] - rg['KD_ratio'].iloc[0]
    width_wb = wb['CI_high'].iloc[0] - wb['CI_low'].iloc[0]
    width_rg = rg['CI_high'].iloc[0] - rg['CI_low'].iloc[0]
    print(f'{d + "/A":>10} {diff:>12.2e} {width_wb:>16.3f} {width_rg:>14.3f}')

fig, (ax1,ax2) = plt.subplots(1,2,figsize=(12,5),layout='tight')

    # left: forest plot of the KD ratios with 95% CIs, both methods side by side
base    = np.arange(len(DESIGNS))[::-1] # design B on top
offsets = {'within-batch': 0.12, 'regression': -0.12}
colors  = {'within-batch': 'C0', 'regression': 'C2'}
for meth in offsets:
    sub  = ratio_table[ratio_table['method'] == meth]
    ypos = base + offsets[meth]
    xerr = [sub['KD_ratio'] - sub['CI_low'],
            sub['CI_high'] - sub['KD_ratio']]
    ax1.errorbar(sub['KD_ratio'], ypos, xerr=xerr, fmt='o', capsize=4, color=colors[meth],
                 label=f'{meth} ({sub["df"].iloc[0]} df)')
ax1.axvline(1.0, color='k', lw=1, label='no difference (ratio=1)')
ax1.axvline(0.75, color='r', ls='--', lw=1, label='25% reduction target (0.75)')
ax1.set_yticks(base)
ax1.set_yticklabels([d + '/A' for d in DESIGNS], fontsize=11)
ax1.set_ylim(-0.6, len(DESIGNS) - 0.4) # adjust y axis
ax1.set_ylabel('comparison')
ax1.set_xlabel('KD ratio vs design A (95% CI)')
ax1.set_title('Batch-adjusted KD ratios')
ax1.legend(fontsize=8)

    # right: per-design KD distribution (surfaces as points)
data = [fits.loc[fits['design'] == d, 'KD'] for d in ORDER]
ax2.boxplot(data, tick_labels=ORDER, showmeans=True)
for i, kd in enumerate(data, start=1):
    ax2.plot(np.full(len(kd),i), kd, 'o', alpha=0.5, color='C1')
ax2.set_xlabel('design')
ax2.set_ylabel('KD (nM)')
ax2.set_title('Per-surface KD by design (n=8 each)')
plt.show()
# endregion

# region Q3 Validation Prediction
#map each validation trial to its sensor and that sensor's fixed Q1 parameters
val = validation.merge(trials[['trial_id','sensor_id']], on='trial_id', how='left')
val = val.merge(fits[['sensor_id','kon','koff','Rmax','design']], on='sensor_id', how='left')

#reference samples @ 10s intervals, so we integrate @ delta t < 10s then select the 10s interval points
fine_t = np.arange(0, 751, 2.0)

val_fits = []
preds    = {} # sensor_id -> (t, r_ref, r_pred), reused for plots
for sensor_id, g in val.groupby('sensor_id'):
    g     = g.sort_values('time_s')
    tid   = g['trial_id'].iloc[0]
    t     = g['time_s'].to_numpy(float) # 10 s reference grid
    r_ref = g['reference_response_RU'].to_numpy(float)
    kon, koff, rmax = g[['kon','koff','Rmax']].iloc[0]

    # known concentration c(t) on the fine grid, built from this trial's protocol segments
    segs   = protocols[protocols['trial_id'] == tid]
    starts = segs['start_s'].to_numpy(float)
    ends   = segs['end_s'].to_numpy(float)
    concs  = segs['concentration_nM'].to_numpy(float)

    c_fine = np.zeros(len(fine_t)) # buffer (0 nM) unless inside a segment
    for i in range(len(fine_t)):
        for j in range(len(starts)):
            if starts[j] <= fine_t[i] < ends[j]:
                c_fine[i] = concs[j]
#c[(times >= s['start_s']) & (times < s['end_s'])] = s['concentration_nM']

    r_fine = RK2(kon, koff, rmax, c_fine)
    r_pred = np.interp(t, fine_t, r_fine) # sample prediction at the 10 s points
    preds[sensor_id] = (t, r_ref, r_pred)
    val_fits.append({
        'sensor_id': sensor_id,
        'rmse':      np.sqrt(np.mean((r_ref - r_pred)**2)),
        'bias':      np.mean(r_pred - r_ref)
    })

val_fits = pd.DataFrame(val_fits).merge(fits[['sensor_id','design','batch']], on='sensor_id')
print(val_fits.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
print(f'\nMean RMSE = {val_fits.rmse.mean():.3f} RU  (reference-noise floor = {NOISE_REF:.2f} RU)')

# prediction vs held-out reference for a few representative surfaces
show = ['S001','S002','S003'] # one each of A, B, C
fig, axes = plt.subplots(2, len(show), figsize=(4*len(show),6), sharex=True, layout='tight')
for k, sid in enumerate(show):
    t, r_ref, r_pred = preds[sid]
    des = fits.loc[fits['sensor_id'] == sid, 'design'].to_numpy()[0] # design letter for this sensor
    plot_fit_resid(axes, k, t, r_ref, r_pred, f'{sid} (design {des})', 'held-out reference', 'Q1-param prediction')
axes[0,0].set_ylabel('R (RU)')
axes[1,0].set_ylabel('residual (RU)')
fig.suptitle('Q3: held-out prediction (fixed Q1 parameters, new input schedule)')
plt.show()
# endregion
