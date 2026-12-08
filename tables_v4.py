import pandas as pd, numpy as np, json
from sksurv.metrics import concordance_index_ipcw
from sksurv.util import Surv
O = 'out/'; f2 = lambda x: f'{x:.2f}'; f3 = lambda x: f'{x:.3f}'; f1 = lambda x: f'{x:.1f}'
ci3 = lambda e, l, h: f'{e:.3f} ({l:.3f}–{h:.3f})'; ci2 = lambda e, l, h: f'{e:.2f} ({l:.2f}–{h:.2f})'
T = {}
t1 = pd.read_csv(O + 't_table1.csv', index_col=0); c = ['0', '1', '2']
g = lambda r: [t1.loc[r, k] for k in c]
def fmtn(x): return f'{int(float(x)):,}'
rows = [['Participants, n'] + [fmtn(x) for x in g('n')],
        ['Deaths, n (heart disease; cancer)'] + [f"{fmtn(a)} ({fmtn(b)}; {fmtn(cc)})" for a, b, cc in zip(g('deaths'), g('heart deaths'), g('cancer deaths'))],
        ['Follow-up, years, median (IQR)'] + [f"{float(a):.1f} ({b.replace('-', '–')})" for a, b in zip(g('median follow-up, y'), g('follow-up IQR'))],
        ['Age, years, mean (SD)a'] + [f"{float(a):.1f} ({float(b):.1f})" for a, b in zip(g('age mean (unw)'), g('age sd'))],
        ['Aged ≥65 years, %a'] + [f1(float(x)) for x in g('aged>=65 % (unw)')],
        ['Coded as 80 years or older, %a'] + [f1(float(x)) for x in g('aged>=80 % (unw)')],
        ['Women, %'] + [f1(float(x)) for x in g('women % (w)')],
        ['Non-Hispanic White, %'] + [f1(float(x)) for x in g('NH white % (w)')],
        ['Non-Hispanic Black, %'] + [f1(float(x)) for x in g('NH black % (w)')],
        ['Mexican American, %'] + [f1(float(x)) for x in g('Mexican American % (w)')],
        ['Current smoking, %'] + [f1(float(x)) for x in g('current smoker % (w)')],
        ['Body mass index, kg/m², mean'] + [f1(float(x)) for x in g('BMI (w)')],
        ['Cardiovascular disease, %'] + [f1(float(x)) for x in g('CVD % (w)')],
        ['Cancer, %'] + [f1(float(x)) for x in g('cancer % (w)')],
        ['Diabetes, %'] + [f1(float(x)) for x in g('diabetes % (w)')],
        ['Chronic kidney disease, %'] + [f1(float(x)) for x in g('CKD % (w)')],
        ['Statin use, %'] + [f1(float(x)) for x in g('statin % (w)')],
        ['FI-Lab, mean'] + [f'{float(x):.3f}' for x in g('FI-Lab mean (w)')],
        ['Albumin, g/L, medianb'] + [f'{float(x) * 10:.0f}' for x in g('Albumin median')],
        ['Lactate dehydrogenase, U/L, medianb'] + [f'{float(x):.0f}' for x in g('LDH median')],
        ['Alanine aminotransferase, U/L, medianb'] + [f'{float(x):.0f}' for x in g('ALT median')],
        ['Red cell distribution width, %, medianb'] + [f1(float(x)) for x in g('RDW median')]]
T['Table 1'] = dict(title='Characteristics of the derivation and validation samples, NHANES 1999–2018.', header=['Characteristic', 'Derivation, 1999–2010', 'Validation 1, 2011–2014', 'Validation 2, 2015–2018'], rows=rows,
    foot='Percentages and means are survey-weighted unless marked. aUnweighted. bAs measured, without harmonization. Disease status is self-reported; chronic kidney disease also includes estimated glomerular filtration rate <60 mL/min/1.73 m² or urine albumin-to-creatinine ratio ≥30 mg/g. FI-Lab, laboratory frailty index; IQR, interquartile range; NHANES, National Health and Nutrition Examination Survey; SD, standard deviation.')
# Table 2
disc = pd.read_csv(O + 't_discrimination.csv'); ud = pd.read_csv(O + 't_uno_der.csv').set_index('measure'); bands = pd.read_csv(O + 't_agebands.csv'); pa = pd.read_csv(O + 't_phenoage.csv').set_index('set')
S = pd.read_pickle(O + 'scores.pkl'); d = S[(S.set == 'DER') & S.PhenoAge.notna()]
y = Surv.from_arrays(d.dead.astype(bool).values, d.fu_y.values); pa_der_uno = concordance_index_ipcw(y, y, d.PhenoAge.values, tau=10.0)[0]
order = ['Chronological age', 'Age and sex (Cox)', 'KDM, 8 markers', 'Linear Cox, 8 PhenoAge markers', 'Gradient-boosted Cox, 36 markers', 'Elastic-net Cox, 36 markers (BloodAge-EN)']
lab = {'Chronological age': 'Chronological age', 'Age and sex (Cox)': 'Cox model, age and sex', 'KDM, 8 markers': 'Klemera–Doubal biological age', 'Linear Cox, 8 PhenoAge markers': 'Linear Cox, 8 PhenoAge analytesa',
       'Gradient-boosted Cox, 36 markers': 'Gradient-boosted Cox, 36 analytes', 'Elastic-net Cox, 36 markers (BloodAge-EN)': 'BloodAge-EN (elastic-net Cox, 36 analytes)'}
rows = []
for m in order:
    r = [lab[m], ci3(ud.loc[m, 'uno'], ud.loc[m, 'lo'], ud.loc[m, 'hi'])]
    for s_ in ['V1', 'V2']:
        x = disc[(disc.set == s_) & (disc.measure == m)].iloc[0]; r.append(ci3(x.uno, x.lo, x.hi))
    for s_ in ['V1', 'V2']:
        x = bands[(bands.set == s_) & (bands.band == '65-79') & (bands.measure == m)].iloc[0]; r.append(ci3(x.uno, x.lo, x.hi))
    rows.append(r)
rows.append(['PhenoAge, published coefficientsb', f3(pa_der_uno), 'Not available', ci3(pa.loc['V2', 'PhenoAge'], pa.loc['V2', 'PA_lo'], pa.loc['V2', 'PA_hi']), '—', '—'])
for s_ in ['V1', 'V2']:
    pass
fi = [bands[(bands.set == s_) & (bands.band == '65-79') & (bands.measure == 'FI-Lab')].iloc[0].uno for s_ in ['V1', 'V2']]
rows.append(['FI-Lab', '—', '—', '—', f3(fi[0]), f3(fi[1])])
cal = pd.read_csv(O + 't_calibration.csv'); sl = pd.read_csv(O + 't_slopes.csv')
rows.append(['Calibration', 'O/E at 10 years; slope', 'O/E at 5 years; slope', 'O/E at 2 years; slope', '', ''])
for mk, l, k2 in [('Age and sex', 'Cox model, age and sex', 'agesex'), ('Linear Cox, 8 PhenoAge markers', 'Linear Cox, 8 PhenoAge analytesa', 'p8lin'),
                  ('Gradient-boosted Cox', 'Gradient-boosted Cox, 36 analytes', 'gb'), ('BloodAge-EN', 'BloodAge-EN (elastic-net Cox, 36 analytes)', 'en')]:
    r = [l]
    for s_ in ['DER', 'V1', 'V2']:
        x = cal[(cal.set == s_) & (cal.model == mk) & (cal.group == 'all')].iloc[0]; z = sl[(sl.set == s_) & (sl.model == k2)].iloc[0]
        r.append(f'{ci2(x.OE_weighted, x.OE_w_lo, x.OE_w_hi)}; {z.slope:.2f}')
    rows.append(r + ['', ''])
T['Table 2'] = dict(title='Discrimination (Uno’s C) and calibration of mortality prediction in the derivation and two temporal validation samples.',
    header=['Measure', 'Derivation, 1999–2010 (CV), 10 years', 'Validation 1, 2011–2014, 5 years', 'Validation 2, 2015–2018, 3 years', 'Validation 1, aged 65–79 years', 'Validation 2, aged 65–79 years'], rows=rows,
    foot='Values are Uno’s C (95% bootstrap CI) truncated at the stated horizon; derivation values are out-of-fold estimates from five-fold cross-validation, and final models were applied unchanged to the validation samples. Calibration: survey-weighted ratio of observed (Kaplan–Meier) to mean predicted risk (95% CI) and calibration slope. aAge, sex and the PhenoAge analytes other than C-reactive protein, refitted in the derivation data. bComputed where C-reactive protein was measured (derivation n=27,425; validation 2 n=9,845); C-reactive protein was not measured in 2011–2014. CV, cross-validation; FI-Lab, laboratory frailty index; O/E, observed/expected.')
# Table 3
H = pd.read_csv(O + 't_harmonisation.csv')
SCN = [('Measured', 'As measured'), ('NCHS bridging equations (2017-2018 chemistry)', 'NCHS bridging equations'),
       ('Bridging + boundary-step correction (documented CBC indices, 2013-2018; non-bridged chemistry, 2017-2018)', 'Bridging + boundary-step correctiona'),
       ('Boundary-step correction only (no bridging equations)', 'Boundary-step correction onlyb'), ('Quantile mapping of all markers to 2005-2010 (upper bound)', 'Quantile mapping to 2005–2010 (upper bound)c')]
calg = {('2013-2014'): ('V1', 'cycle H'), '2017-2018': ('V2', 'cycle J')}
rows = []
for k, l in SCN:
    h1 = H[(H.scenario == k) & (H.group == '2013-2014')].iloc[0]; h2 = H[(H.scenario == k) & (H.group == '2017-2018')].iloc[0]; h3 = H[(H.scenario == k) & (H.group == '2015-2018')].iloc[0]
    if k == 'Measured':
        c1 = cal[(cal.set == 'V1') & (cal.model == 'BloodAge-EN') & (cal.group == 'cycle H')].iloc[0]; c2 = cal[(cal.set == 'V2') & (cal.model == 'BloodAge-EN') & (cal.group == 'cycle J')].iloc[0]
        o1 = ci2(c1.OE_weighted, c1.OE_w_lo, c1.OE_w_hi); o2 = ci2(c2.OE_weighted, c2.OE_w_lo, c2.OE_w_hi)
    else: o1 = ci2(h1.OE_w, h1.OE_lo, h1.OE_hi); o2 = ci2(h2.OE_w, h2.OE_lo, h2.OE_hi)
    rows.append([l, f1(h1.BAgap_w), o1, f1(h2.BAgap_w), o2, f'{h3.OE_w_women:.2f}; {h3.OE_w_men:.2f}', f3(h2.uno)])
ca1 = cal[(cal.set == 'V1') & (cal.model == 'Age and sex') & (cal.group == 'cycle H')].iloc[0]; ca2 = cal[(cal.set == 'V2') & (cal.model == 'Age and sex') & (cal.group == 'cycle J')].iloc[0]
ca3 = cal[(cal.set == 'V2') & (cal.model == 'Age and sex')]
rows.append(['Reference: Cox model with age and sex only', '—', ci2(ca1.OE_weighted, ca1.OE_w_lo, ca1.OE_w_hi), '—', ci2(ca2.OE_weighted, ca2.OE_w_lo, ca2.OE_w_hi),
             f"{ca3[ca3.group == 'women'].OE_weighted.iloc[0]:.2f}; {ca3[ca3.group == 'men'].OE_weighted.iloc[0]:.2f}", '—'])
T['Table 3'] = dict(title='Effect of outcome-free harmonization on mean biological age gap and calibration of BloodAge-EN after the two documented platform changes.',
    header=['Scenario', '2013–2014: BloodAge-EN − age, years', '2013–2014: O/E at 5 years (95% CI)', '2017–2018: BloodAge-EN − age, years', '2017–2018: O/E at 2 years (95% CI)', '2015–2018: O/E, women; men', '2017–2018: Uno’s C at 3 years'], rows=rows,
    foot='Mean differences are survey-weighted, in participants aged 20–79 years. For comparison, the mean difference was −2.4 years in 2011–2012 and −0.9 years in 2015–2016 as measured. aNCHS bridging equations for 12 chemistry analytes in 2017–2018; sex-specific, age-standardized step at the documented boundary subtracted from documented CBC indices (red cell distribution width, white cell count, haematocrit, mean cell haemoglobin and its concentration) from 2013–2014 onwards and from the nine non-bridged chemistry analytes in 2017–2018. bSteps subtracted for all CBC indices from 2013–2014 and all chemistry analytes in 2017–2018, without bridging equations. cRemoves real population change as well as measurement change. CBC, complete blood count; NCHS, National Center for Health Statistics; O/E, observed/expected.')
json.dump(T, open('ms/tables.json', 'w'), ensure_ascii=False, indent=1)
for k, v in T.items():
    print(k); [print('  ', r) for r in v['rows']]
