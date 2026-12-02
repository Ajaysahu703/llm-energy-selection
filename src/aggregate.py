import pandas as pd, glob, numpy as np, sys
def load(scen):
    return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'results/runs/{scen}/s*_d*.parquet'))])
def table(df):
    g=df.groupby('policy').agg(n=('n','sum'),E=('E','sum'),C=('C','sum'),Cemb=('Cemb','sum'),tok=('tok','sum'),slo=('slo','sum'),Q=('Q','sum'),
        x_e=('n_edge','sum'),x_f=('n_fog','sum'),x_c=('n_cloud','sum'),trunc=('trunc','sum'))
    return pd.DataFrame({'E_req_J':g.E/g.n,'C_req_mg':1e3*g.C/g.n,'SCI_mg_1k':1e6*(g.C+g.Cemb)/g.tok,'SLO':g.slo/g.n,'Q':g.Q/g.n,
                         'edge':g.x_e/g.n,'fog':g.x_f/g.n,'cloud':g.x_c/g.n,'trunc':g.trunc/g.n})
if __name__=='__main__':
    pd.set_option('display.width',200); print(table(load(sys.argv[1])).round(4).sort_values('E_req_J'))
