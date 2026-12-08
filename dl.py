import os, subprocess, sys
Y={'A':'1999-2000','B':'2001-2002','C':'2003-2004','D':'2005-2006','E':'2007-2008','F':'2009-2010','G':'2011-2012','H':'2013-2014','I':'2015-2016','J':'2017-2018'}
F={'A':['DEMO','LAB18','LAB25','LAB11','SMQ','BMX','MCQ','DIQ','KIQ_U','BPQ','RXQ_RX','PFQ','HUQ','BPX','LAB16','CFQ'],
   'B':['DEMO_B','L40_B','L25_B','L11_B','SMQ_B','BMX_B','MCQ_B','DIQ_B','KIQ_U_B','BPQ_B','RXQ_RX_B','PFQ_B','HUQ_B','BPX_B','L16_B','CFQ_B'],
   'C':['DEMO_C','L40_C','L25_C','L11_C','SMQ_C','BMX_C','MCQ_C','DIQ_C','KIQ_U_C','BPQ_C','RXQ_RX_C','PFQ_C','HUQ_C','BPX_C','L16_C']}
for k in 'DEFGHIJ':
    F[k]=[f'{b}_{k}' for b in ['DEMO','BIOPRO','CBC','SMQ','BMX','MCQ','DIQ','KIQ_U','BPQ','RXQ_RX','PFQ','HUQ','BPX','ALB_CR']]
    if k in 'DEF': F[k].append(f'CRP_{k}')
    if k in 'IJ': F[k].append(f'HSCRP_{k}')
    if k in 'GH': F[k].append(f'CFQ_{k}')
for k,fs in F.items():
    for f in fs:
        p=f'{f}.xpt'
        if os.path.exists(p) and os.path.getsize(p)>10000: continue
        u=f'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{Y[k][:4]}/DataFiles/{f}.xpt'
        r=subprocess.run(['curl','-sSL','--max-time','300','-o',p,u])
        ok=open(p,'rb').read(6)==b'HEADER'
        print(k,f,os.path.getsize(p),'OK' if ok else 'BAD',flush=True)
for k,y in Y.items():
    p=f'NHANES_{y.replace("-","_")}_MORT_2019_PUBLIC.dat'
    if not os.path.exists(p): subprocess.run(['curl','-sS','-o',p,'https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/'+p]); print(p,os.path.getsize(p))
