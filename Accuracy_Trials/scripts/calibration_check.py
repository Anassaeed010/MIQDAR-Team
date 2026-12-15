"""Experimental company calibration, not a change to the production estimator.
Synthetic scenarios only: no organisation identifiers or verified company histories supplied.
"""
import json, csv, math
from pathlib import Path
import numpy as np
A=25.8347006787376; B=.7856285157693862

def baseline(size):
    if not math.isfinite(size) or size<=0: raise ValueError('positive finite size required')
    return A*size**B

def factor(history, strength=0):
    if not math.isfinite(strength) or strength<0: raise ValueError('nonnegative finite strength required')
    if not history: return 1.0
    logs=[]
    for s,h in history:
        if not math.isfinite(h) or h<=0: raise ValueError('positive finite hours required')
        logs.append(math.log(h/baseline(s)))
    return math.exp(sum(logs)/(len(logs)+strength))

def predict(size, history, strength=0): return baseline(size)*factor(history,strength)

def score(rows, key):
    act=np.array([r['actual_hours'] for r in rows]); p=np.array([r[key] for r in rows]); e=abs(p-act)
    return {'PRED25_pct':round(float(100*np.mean(e<=.25*act)),3),'MAE_h':round(float(e.mean()),3),'n':len(rows)}

def main():
    assert factor([])==1
    for k in [.5,1,2]:
        h=[(s,k*baseline(s)) for s in [60,90,120,150]]
        assert math.isclose(factor(h),k)
        assert math.isclose(factor(h,3),k**(4/7))
        assert predict(90,h)>predict(74,h)
    try: factor([(100,0)])
    except ValueError: pass
    else: raise AssertionError('invalid hours accepted')
    rng=np.random.default_rng(42); rows=[]
    # 30 synthetic organisations per scenario. Known company effect and lognormal noise.
    # At every step only preceding projects from that organisation are available.
    for sigma in [.0,.35,.93]:
        for k in [.5,1.,2.]:
            for org in range(30):
                history=[]
                for t in range(20):
                    s=int(rng.integers(60,301)); actual=baseline(s)*k*math.exp(float(rng.normal(0,sigma)))
                    rows.append({'noise_sd':sigma,'true_factor':k,'org':org,'project_index':t+1,'prior_n':len(history),'size':s,'actual_hours':actual,'default':baseline(s),'geometric':predict(s,history),'shrink3':predict(s,history,3)})
                    history.append((s,actual))
    results=[]
    for sig in [.0,.35,.93]:
        for k in [.5,1.,2.]:
            r=[v for v in rows if v['noise_sd']==sig and v['true_factor']==k and v['prior_n']>=5]
            results.append({'noise_sd':sig,'true_factor':k,**{m:score(r,m) for m in ['default','geometric','shrink3']}})
    # Mixed-project diagnostic only; these are not a company's historical records.
    recent=[('Nakhla',127,1850),('Rawasi (EFP proxy)',90,760),('Masar',134,4300)]
    diagnostic=[]
    for idx,(name,s,h) in enumerate(recent):
        history=[(ss,hh) for j,(_,ss,hh) in enumerate(recent) if j!=idx]
        diagnostic.append({'case':name,'baseline_APE_pct':round(100*abs(baseline(s)-h)/h,2),'geometric_APE_pct':round(100*abs(predict(s,history)-h)/h,2),'shrink3_APE_pct':round(100*abs(predict(s,history,3)-h)/h,2)})
    out=Path(__file__).resolve().parent.parent/'results'; out.mkdir(exist_ok=True)
    with (out/'calibration_synthetic_rows.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    obj={'scope':'synthetic only; no measured local-company improvement','seed':42,'synthetic_rows':len(rows),'scoring':'projects 6–20 only; history from earlier projects; each scenario n=450','scenarios':results,'mixed_project_diagnostic':diagnostic,'checks':'passed: fallback, exact factor, shrinkage, increasing estimate, invalid input rejection'}
    (out/'calibration_check.json').write_text(json.dumps(obj,indent=2)); print(json.dumps(obj,indent=2))
if __name__=='__main__': main()
