# file-name helpers of build_v4.py, importable without running the build
def nm(base, k):
    special = {('BIOPRO','A'):'LAB18',('BIOPRO','B'):'L40_B',('BIOPRO','C'):'L40_C',('CBC','A'):'LAB25',('CBC','B'):'L25_B',('CBC','C'):'L25_C',
               ('CRP','A'):'LAB11',('CRP','B'):'L11_B',('CRP','C'):'L11_C',('ALB_CR','A'):'LAB16',('ALB_CR','B'):'L16_B',('ALB_CR','C'):'L16_C',
               ('KIQ_U','A'):'KIQ',('CRP','I'):'HSCRP_I',('CRP','J'):'HSCRP_J'}
    if (base,k) in special: return special[(base,k)]
    return base if k == 'A' else f'{base}_{k}'
REN = {'LBDSAPSI':'LBXSAPSI','LBDSLDSI':'LBXSLDSI','LBDSPH':'LBXSPH','LBDSTB':'LBXSTB','LBDSCR':'LBXSCR'}
