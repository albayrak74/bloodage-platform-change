# G5 v4 data build: NHANES 1999-2018 (10 cycles), 2019 public-use linked mortality, + comorbidity, medication, function, BP, cognition
import pandas as pd, numpy as np, os, json, pyreadstat
r = lambda f: pd.read_sas('data/' + f + '.xpt', format='xport') if os.path.exists('data/' + f + '.xpt') else None
YR = {'A':'1999_2000','B':'2001_2002','C':'2003_2004','D':'2005_2006','E':'2007_2008','F':'2009_2010','G':'2011_2012','H':'2013_2014','I':'2015_2016','J':'2017_2018'}
def nm(base, k):
    special = {('BIOPRO','A'):'LAB18',('BIOPRO','B'):'L40_B',('BIOPRO','C'):'L40_C',('CBC','A'):'LAB25',('CBC','B'):'L25_B',('CBC','C'):'L25_C',
               ('CRP','A'):'LAB11',('CRP','B'):'L11_B',('CRP','C'):'L11_C',('ALB_CR','A'):'LAB16',('ALB_CR','B'):'L16_B',('ALB_CR','C'):'L16_C',
               ('KIQ_U','A'):'KIQ',('CRP','I'):'HSCRP_I',('CRP','J'):'HSCRP_J'}
    if (base,k) in special: return special[(base,k)]
    return base if k == 'A' else f'{base}_{k}'
BIO = ['LBXSAL','LBXSCR','LBXSGL','LBXSAPSI','LBXSUA','LBXSBU','LBXSTP','LBXSCH','LBXSTR','LBXSGTSI','LBXSATSI','LBXSASSI','LBXSLDSI','LBXSTB','LBXSCA','LBXSPH','LBXSNASI','LBXSKSI','LBXSCLSI','LBXSC3SI','LBXSIR']
CBC = ['LBXWBCSI','LBXLYPCT','LBXMOPCT','LBXNEPCT','LBXEOPCT','LBXBAPCT','LBXRBCSI','LBXHGB','LBXHCT','LBXMCVSI','LBXMCHSI','LBXMC','LBXRDW','LBXPLTSI','LBXMPSI']
REN = {'LBDSAPSI':'LBXSAPSI','LBDSLDSI':'LBXSLDSI','LBDSPH':'LBXSPH','LBDSTB':'LBXSTB','LBDSCR':'LBXSCR'}
DIUR = 'FUROSEMIDE|HYDROCHLOROTHIAZIDE|CHLORTHALIDONE|TORSEMIDE|BUMETANIDE|SPIRONOLACTONE|TRIAMTERENE|INDAPAMIDE|METOLAZONE|AMILORIDE|EPLERENONE|CHLOROTHIAZIDE'
STAT = 'ATORVASTATIN|SIMVASTATIN|ROSUVASTATIN|PRAVASTATIN|LOVASTATIN|FLUVASTATIN|PITAVASTATIN|CERIVASTATIN'
def mort(y):
    rows = []
    for line in open(f'data/NHANES_{y}_MORT_2019_PUBLIC.dat', encoding='latin1'):
        line = line.rstrip('\r\n').ljust(48)
        g = lambda a, b: (lambda s: np.nan if s in ('', '.') else float(s))(line[a-1:b].strip())
        rows.append(dict(SEQN=g(1,14), ELIG=g(15,15), dead=g(16,16), ucod=g(17,19), fu_m=g(46,48)))
    return pd.DataFrame(rows)
def yes(s): return np.where(s == 1, 1, np.where(s == 2, 0, np.nan))
out, flow = [], {}
for k, y in YR.items():
    demo = r(nm('DEMO', k)); bio = r(nm('BIOPRO', k)).rename(columns=REN); cbc = r(nm('CBC', k))
    keep = ['SEQN','RIDAGEYR','RIAGENDR','RIDRETH1','INDFMPIR','SDMVPSU','SDMVSTRA','RIDEXPRG','WTMEC2YR','WTMEC4YR','DMDEDUC2']
    d = demo[[c for c in keep if c in demo]].copy(); d['cycle'] = k; f = {'all': len(d)}
    d = d.merge(bio[['SEQN'] + [c for c in BIO if c in bio]], on='SEQN', how='left').merge(cbc[['SEQN'] + [c for c in CBC if c in cbc]], on='SEQN', how='left')
    crp = r(nm('CRP', k))
    if crp is not None:
        crp = crp.assign(CRP=crp.LBXHSCRP / 10) if 'LBXHSCRP' in crp else crp.assign(CRP=crp.LBXCRP)
        d = d.merge(crp[['SEQN','CRP']], on='SEQN', how='left')
    else: d['CRP'] = np.nan
    d = d.merge(mort(y), on='SEQN', how='left')
    s, b = r(nm('SMQ', k)), r(nm('BMX', k))
    d = d.merge(s[['SEQN','SMQ020','SMQ040']], on='SEQN', how='left').merge(b[['SEQN','BMXBMI']], on='SEQN', how='left')
    # comorbidity (self-report)
    m = r(nm('MCQ', k)); mm = pd.DataFrame({'SEQN': m.SEQN})
    for c in ['MCQ160B','MCQ160C','MCQ160D','MCQ160E','MCQ160F','MCQ220','MCQ160L','MCQ160G','MCQ160K','MCQ160O']:
        mm[c] = yes(m[c]) if c in m else np.nan
    mm['cvd'] = mm[['MCQ160B','MCQ160C','MCQ160D','MCQ160E','MCQ160F']].max(axis=1, skipna=True)
    mm['cancer'] = mm.MCQ220; mm['liver'] = mm.MCQ160L; mm['copd'] = mm[['MCQ160G','MCQ160K','MCQ160O']].max(axis=1, skipna=True)
    d = d.merge(mm[['SEQN','cvd','cancer','liver','copd']], on='SEQN', how='left')
    di = r(nm('DIQ', k)); d = d.merge(pd.DataFrame({'SEQN': di.SEQN, 'diab_sr': np.where(di.DIQ010 == 1, 1, np.where(di.DIQ010.isin([2, 3]), 0, np.nan))}), on='SEQN', how='left')
    ki = r(nm('KIQ_U', k)); kc = 'KIQ022' if 'KIQ022' in ki else 'KIQ020'
    d = d.merge(pd.DataFrame({'SEQN': ki.SEQN, 'kidney_sr': yes(ki[kc])}), on='SEQN', how='left')
    bp = r(nm('BPQ', k)); d = d.merge(pd.DataFrame({'SEQN': bp.SEQN, 'htn_sr': yes(bp.BPQ020)}), on='SEQN', how='left')
    ac = r(nm('ALB_CR', k)); d = d.merge(pd.DataFrame({'SEQN': ac.SEQN, 'ACR': ac.URXUMA / ac.URXUCR * 100}), on='SEQN', how='left')
    # medications
    rx = r(nm('RXQ_RX', k))
    if 'RXDDRUG' in rx: name, use, cnt = 'RXDDRUG', 'RXDUSE', 'RXDCOUNT'
    else: name, use, cnt = 'RXD240B', 'RXD030', 'RXD295'
    rx[name] = rx[name].apply(lambda v: v.decode('latin1') if isinstance(v, bytes) else str(v)).str.upper()
    g = rx.groupby('SEQN')
    med = pd.DataFrame({'n_rx': g[cnt].max().fillna(0), 'rx_use': g[use].max(),
                        'diuretic': g[name].apply(lambda s: int(s.str.contains(DIUR).any())), 'statin': g[name].apply(lambda s: int(s.str.contains(STAT).any()))}).reset_index()
    med.loc[med.rx_use == 2, 'n_rx'] = 0; med.loc[~med.rx_use.isin([1, 2]), ['n_rx','diuretic','statin']] = np.nan
    d = d.merge(med.drop(columns='rx_use'), on='SEQN', how='left')
    # physical function (ADL / mobility), self-rated health
    pf = r(nm('PFQ', k)); pre = 'PFQ060' if k in 'AB' else 'PFQ061'
    def diff(it): x = pf[pre + it]; return np.where(x.isin([2, 3, 4]), 1, np.where(x == 1, 0, np.nan))
    pp = pd.DataFrame({'SEQN': pf.SEQN})
    adl = np.column_stack([diff(i) for i in 'HIJKL']); mob = np.column_stack([diff(i) for i in 'BC'])
    pp['adl_diff'] = np.where(np.isnan(adl).all(1), np.nan, np.nanmax(np.where(np.isnan(adl), -1, adl), 1)); pp.loc[pp.adl_diff < 0, 'adl_diff'] = np.nan
    pp['mob_diff'] = np.where(np.isnan(mob).all(1), np.nan, np.nanmax(np.where(np.isnan(mob), -1, mob), 1)); pp.loc[pp.mob_diff < 0, 'mob_diff'] = np.nan
    d = d.merge(pp, on='SEQN', how='left')
    hu = r(nm('HUQ', k)); d = d.merge(pd.DataFrame({'SEQN': hu.SEQN, 'srh_poor': np.where(hu.HUQ010.isin([4, 5]), 1, np.where(hu.HUQ010.isin([1, 2, 3]), 0, np.nan))}), on='SEQN', how='left')
    bx = r(nm('BPX', k))
    bpx = pd.DataFrame({'SEQN': bx.SEQN, 'SBP': bx[[c for c in ['BPXSY1','BPXSY2','BPXSY3','BPXSY4'] if c in bx]].replace(0, np.nan).mean(1),
                        'DBP': bx[[c for c in ['BPXDI1','BPXDI2','BPXDI3','BPXDI4'] if c in bx]].replace(0, np.nan).mean(1), 'pulse': bx.BPXPLS})
    d = d.merge(bpx, on='SEQN', how='left')
    cf = r(nm('CFQ', k))
    if cf is not None:
        c = 'CFDDS' if 'CFDDS' in cf else 'CFDRIGHT'; d = d.merge(pd.DataFrame({'SEQN': cf.SEQN, 'DSST': cf[c]}), on='SEQN', how='left')
    else: d['DSST'] = np.nan
    d20 = d[d.RIDAGEYR >= 20]; f['age20'] = len(d20)
    d20 = d20[d20.RIDEXPRG != 1]; f['not_pregnant'] = len(d20)
    d20 = d20[d20.ELIG == 1]; f['eligible_mort'] = len(d20)
    d20 = d20[d20.fu_m.notna()]; f['followup'] = len(d20)
    flow[k] = f; out.append(d20)
D = pd.concat(out, ignore_index=True)
D['age_raw'] = D.RIDAGEYR; D['RIDAGEYR'] = D.RIDAGEYR.clip(upper=80)
D['cr_raw'] = D.LBXSCR
D.loc[D.cycle == 'A', 'LBXSCR'] = 1.013 * D.loc[D.cycle == 'A', 'cr_raw'] + 0.147
D.loc[D.cycle == 'D', 'LBXSCR'] = -0.016 + 0.978 * D.loc[D.cycle == 'D', 'cr_raw']
D['logCRP'] = np.log(D.CRP.clip(lower=0.01)); D['female'] = (D.RIAGENDR == 2).astype(int)
# eGFR CKD-EPI 2021 (race-free), creatinine mg/dL
scr = D.LBXSCR; kap = np.where(D.female == 1, 0.7, 0.9); al = np.where(D.female == 1, -0.241, -0.302)
D['eGFR'] = 142 * np.minimum(scr / kap, 1) ** al * np.maximum(scr / kap, 1) ** -1.2 * 0.9938 ** D.RIDAGEYR * np.where(D.female == 1, 1.012, 1)
D['ckd'] = np.where((D.eGFR < 60) | (D.ACR >= 30) | (D.kidney_sr == 1), 1, np.where(D.eGFR.notna(), 0, np.nan))
D['diabetes'] = np.where((D.diab_sr == 1), 1, np.where(D.diab_sr.notna(), 0, np.nan))
D['smoke'] = np.where(D.SMQ020 == 2, 0, np.where(D.SMQ040.isin([1, 2]), 2, np.where(D.SMQ020 == 1, 1, np.nan)))
D['dead'] = D.dead.fillna(0).astype(int); D['fu_y'] = D.fu_m / 12
D['death_heart'] = ((D.dead == 1) & (D.ucod == 1)).astype(int); D['death_cancer'] = ((D.dead == 1) & (D.ucod == 2)).astype(int)
D.to_pickle('out/p7.pkl'); json.dump(flow, open('out/flow7.json', 'w'), indent=1)
MK = BIO + CBC
D['n_mark'] = D[MK].notna().sum(1)
print(D.groupby('cycle').agg(n=('SEQN','size'), allmk=('n_mark', lambda s: (s == 36).sum()), ge30=('n_mark', lambda s: (s >= 30).sum()), dead=('dead','sum'), fu=('fu_y','median'), crp=('CRP', lambda s: s.notna().sum())))
print(D[['cvd','cancer','liver','copd','diabetes','ckd','htn_sr','n_rx','diuretic','statin','adl_diff','mob_diff','srh_poor','SBP','DSST']].notna().groupby(D.cycle).mean().round(2))
print(D.groupby('cycle')[['cvd','cancer','diabetes','ckd','diuretic','statin','adl_diff']].mean().round(3))
