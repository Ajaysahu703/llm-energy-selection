"""S3 symbolic checks for the mathematical model (equations numbered as in S3_mathematical_model.md)."""
import sympy as sp
ok = []
def check(name, cond):
    cond = bool(cond); ok.append((name, cond)); print(("PASS " if cond else "FAIL ") + name)

# (1) linear power model: P(0)=P_idle, P(1)=P_max
u, Pi, Pm = sp.symbols('u P_idle P_max', positive=True)
P = Pi + (Pm - Pi)*u
check("Eq1 P(0)=P_idle and P(1)=P_max", sp.simplify(P.subs(u,0)-Pi)==0 and sp.simplify(P.subs(u,1)-Pm)==0)

# (3) per-token decode energy under batching: e_d(b) = P(u(b)) * tau(b) / b,
#     u(b)=b/(b+h) (saturating utilisation), tau(b)=tau0*(1+k*(b-1)) (TPOT grows linearly with batch)
b, h, t0, k = sp.symbols('b h tau0 kappa', positive=True)
ub = b/(b+h); tau = t0*(1+k*(b-1)); ed = (Pi + (Pm-Pi)*ub)*tau/b
lim = sp.limit(ed, b, sp.oo)
check("Eq3 lim_{b->inf} e_d(b) = P_max*tau0*kappa", sp.simplify(lim - Pm*t0*k)==0)
ed1 = sp.simplify(ed.subs(b,1))
check("Eq3 e_d(1) = (P_idle+(P_max-P_idle)/(1+h))*tau0", sp.simplify(ed1 - (Pi+(Pm-Pi)/(1+h))*t0)==0)
# numeric illustration that e_d decreases from b=1 to b=16 for kappa<1 (sign of finite difference)
num = {Pi:60, Pm:300, h:4, t0:0.03, k:0.08}
vals=[float(ed.subs(num).subs(b,bb)) for bb in (1,4,8,16,64)]
check("Eq3 e_d decreasing over b in {1,4,8,16,64} for illustrative parameters", all(x>y for x,y in zip(vals,vals[1:])))
print("   illustrative e_d(b) [J/token]:", [round(v,3) for v in vals])

# (5)-(8) carbon and SCI: SCI = (PUE*E_req*I + E_net*I + M*t/T)/R ; check linearity in E and units
E, Enet, PUE, I, M, t, T, R = sp.symbols('E_req E_net PUE I M t_r T_life R', positive=True)
Cop = (PUE*E + Enet)*I; Cemb = M*t/T; SCI = (Cop + Cemb)/R
check("Eq8 dSCI/dE_req = PUE*I/R", sp.simplify(sp.diff(SCI,E) - PUE*I/R)==0)
from sympy.physics import units as U
kWh = U.kilo*U.watt*U.hour; g = U.gram
unit_C = U.convert_to((1*kWh)*(1*g/kWh), g)
check("Eq6 units: kWh x gCO2e/kWh = gCO2e", unit_C == 1*g)

# (9) Pollaczek-Khinchine M/G/1 waiting time reduces to M/M/1 when E[S^2]=2/mu^2
lam, mu, ES, ES2 = sp.symbols('lambda mu E_S E_S2', positive=True)
Wq = lam*ES2/(2*(1-lam*ES))
Wq_mm1 = Wq.subs({ES:1/mu, ES2:2/mu**2})
check("Eq9 P-K formula -> M/M/1: W_q = rho/(mu-lambda)", sp.simplify(Wq_mm1 - (lam/mu)/(mu-lam))==0)

# (25) SLO feasibility: W_q <= B  <=>  lambda <= 2B/(E[S^2] + 2B E[S])  (for lambda*E[S]<1)
B = sp.symbols('B', positive=True)
lam_max = 2*B/(ES2 + 2*B*ES)
check("Eq25 W_q(lambda_max) = B", sp.simplify(Wq.subs(lam, lam_max) - B)==0)
check("Eq25 lambda_max*E[S] < 1 (stability holds at the bound)", sp.simplify(1 - lam_max*ES - ES2/(ES2+2*B*ES))==0)

# (14) Lagrangian separability: sum over requests of per-request terms (2 requests, 2 options, symbolic)
x11,x12,x21,x22 = sp.symbols('x11 x12 x21 x22'); c = sp.symbols('c11 c12 c21 c22'); l = sp.symbols('l11 l12 l21 l22')
lamL, SLO = sp.symbols('lambda_L SLO')
Lag = sum(xi*(ci + lamL*(li-SLO)) for xi,ci,li in zip((x11,x12,x21,x22),c,l))
part1 = x11*(c[0]+lamL*(l[0]-SLO)) + x12*(c[1]+lamL*(l[1]-SLO))
part2 = x21*(c[2]+lamL*(l[2]-SLO)) + x22*(c[3]+lamL*(l[3]-SLO))
check("Eq14 Lagrangian separates into per-request terms", sp.expand(Lag-(part1+part2))==0)

# (17) carbon saving under deferral for diurnal intensity I(t)=Ibar*(1+a*sin(2*pi*t/24))
a, Ib, tt, s = sp.symbols('a Ibar t s', positive=True)
It = Ib*(1+a*sp.sin(2*sp.pi*tt/24))
# window >= 24 h: min over window = Ibar*(1-a); expected I(t) over a day = Ibar -> expected fractional saving = a
meanI = sp.integrate(It,(tt,0,24))/24
check("Eq17 mean of I(t) over a day = Ibar", sp.simplify(meanI-Ib)==0)
check("Eq17 W>=24h: expected fractional saving = a", sp.simplify((meanI - Ib*(1-a))/Ib - a)==0)
# finite window: numeric expected saving fraction for a=0.3, W in {0,2,6,12,24}
import numpy as np
def exp_saving(aa,W,n=2880):
    ts=np.linspace(0,24,n,endpoint=False); I=lambda x:1+aa*np.sin(2*np.pi*x/24)
    out=[]
    for t0 in ts:
        ss=np.linspace(0,W,max(2,int(W*60)+1)); out.append(I(t0)-I(t0+ss).min())
    return float(np.mean(out))
sv=[exp_saving(0.3,W) for W in (0,2,6,12,24)]
print("   expected fractional saving, a=0.3, W=0,2,6,12,24 h:", [round(v,4) for v in sv])
check("Eq17 saving non-decreasing in window W and equals a at W=24", all(x<=y+1e-9 for x,y in zip(sv,sv[1:])) and abs(sv[-1]-0.3)<2e-3)
check("Eq17 saving proportional to amplitude a (W=6 h)", abs(exp_saving(0.4,6)/exp_saving(0.2,6)-2)<1e-6)

# (18) pinball loss minimiser is the tau-quantile (Y ~ Uniform(0,1))
q, y, tq = sp.symbols('q y tau', positive=True)
risk = sp.integrate((y-q)*tq, (y,q,1)) + sp.integrate((y-q)*(tq-1),(y,0,q))
check("Eq18 argmin_q E[rho_tau(Y-q)] = tau for U(0,1)", sp.simplify(sp.solve(sp.diff(risk,q),q)[0]-tq)==0)

# (22) delta method for relative saving S = 1 - E_P/E_B
EP, EB, sP, sB, rho = sp.symbols('E_P E_B sigma_P sigma_B rho', positive=True)
S = 1 - EP/EB; g = sp.Matrix([sp.diff(S,EP), sp.diff(S,EB)])
Sig = sp.Matrix([[sP**2, rho*sP*sB],[rho*sP*sB, sB**2]])
varS = sp.simplify((g.T*Sig*g)[0])
target = (sP**2/EB**2) + (EP**2*sB**2/EB**4) - 2*rho*EP*sP*sB/EB**3
check("Eq22 Var(S) by delta method", sp.simplify(varS-target)==0)

# (24) oracle bound: if (1-eps)E <= Ehat <= (1+eps)E for all options, choosing argmin Ehat gives E_chosen <= (1+eps)/(1-eps) E*
eps, Ech, Est = sp.symbols('epsilon E_chosen E_star', positive=True)
# chain: (1-eps)E_ch <= Ehat_ch <= Ehat_star <= (1+eps)E_star
bound = sp.solve(sp.Eq((1-eps)*Ech, (1+eps)*Est), Ech)[0]
check("Eq24 E_chosen <= (1+eps)/(1-eps) * E_star", sp.simplify(bound - (1+eps)/(1-eps)*Est)==0)
gap = sp.series((1+eps)/(1-eps)-1, eps, 0, 3).removeO()
check("Eq24 relative gap ~ 2*eps + 2*eps^2 for small eps", sp.simplify(gap-(2*eps+2*eps**2))==0)
print(f"\n{sum(c for _,c in ok)}/{len(ok)} checks passed")
