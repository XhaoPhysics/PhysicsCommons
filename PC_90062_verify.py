# SPDX-License-Identifier: Apache-2.0
"""PC-90062. Rigorous finite-depth soft-edge separation certificates.

Python 3.10+ standard library. Run python3 -I PC_90062_verify.py --self-test or
python3 -I PC_90062_verify.py certificate.json. Use --example to print an input.

JSON example
{"n":5,"cycles":4,"s":[43,320],"poly":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1],"eps":[2,25]}

All scalars are integers, s and eps are [numerator,denominator] with
positive denominators. All integers use at most 512 bits. 1<=n<=128,
0<=cycles<=512, 1/2^n<=s<1, 0<eps<1. The ascending coefficient list
poly defines an integer polynomial P(z) of degree 1 to 48 in z=D*lambda.
We require P(D*s)>0 and all higher Taylor coefficients nonnegative at
D*s. Rational coefficients can be cleared of denominators beforehand.
Passing means d_K at this depth is strictly greater than eps, hence
t_edge(n,eps)>cycles. Rejection is inconclusive. The test does not
establish any asymptotic lower speed or an upper bound on mixing time.

Circuit calculation. For every prefix a, a two-copy swap on that prefix
measures the reduced purity. A Haar gate entirely inside or outside the
prefix leaves the swap invariant. For a gate crossing its end, Haar
averaging of the one-site swap on two copies of C^4 gives (2/5)(I+S),
where S swaps both sites. Indeed the invariant span is I,S by the
symmetric and antisymmetric decomposition. Both trace pairings equal 8,
with Gram matrix [[16,4],[4,16]]. Thus on the active parity update each
prefix purity to 2/5 times the sum of its two neighbors, with both end
purities always 1. Initial purities are 1. Apply odd then even bonds in
each complete cycle using independence. This computes the exact average
purity p. On the event lambda_max<=s, purity is at most
u=floor(1/s)*s^2+(1-floor(1/s)*s)^2 by shifting mass to saturate the
largest entries first. On the complement it is at most one. Thus the
circuit tail is at least (p-u)/(1-u). A crossing gate raises Schmidt rank
by at most four. At the first crossing when n is odd, the activated pair
is initially product, so its rank is at most two. If rank_bound*s<1 the
tail is one. Equality in this last test is deliberately excluded.

Haar calculation. By the square complex induced measure (Zyczkowski
and Sommers, quant-ph/0012101, Sec. III), the joint density of eigenvalues
on the unit simplex is proportional to the Vandermonde squared. Scaling
by an independent Gamma(D^2,1) variable gives density proportional to
exp(-sum x_i) times the Vandermonde squared on the orthant, since the
Jacobian contributes trace^(D-1) and the squared Vandermonde contributes
trace^(D(D-1)). For integer q>=0 the expected sum of qth powers there
is sum_{j=0}^{D-1} integral e^(-x) x^q L_j(x)^2 dx. To see this, write
the Vandermonde in the orthonormal Laguerre basis, expand each determinant
and integrate in D-1 coordinates. Orthogonality forces equal permutations.

Using Rodrigues' formula L_j^(a)=exp(x)x^(-a) (d/dx)^j(exp(-x)x^(j+a))/j!,
integration by parts gives orthogonality under exp(-x)x^a with squared
norm (j+a)!/j!. The expansion in powers, with coefficient of x^r equal
to (-1)^r binom(j+a,j-r)/r!, gives L_j^(a-1)=L_j^(a)-L_{j-1}^(a).
Iterating q times and using the hockey-stick sum over j gives the raw
trace moment q! sum_k binom(q,k)^2 binom(q+D-k,q+1), k=0..min(q,D-1).
Divide by the Gamma moment (D^2)_q and multiply by D^q for the moment of
the scaled Haar spectrum. All power moments share a common denominator.

Whenever the largest Haar eigenvalue exceeds s, tr P(D*rho)^2 is at
least P(D*s)^2. Markov's inequality upper bounds the Haar tail. Subtract
it from the circuit lower bound. An increasing affine change of variable
does not change Kolmogorov distance. A failure at one depth rules out
every candidate uniform mixing time at or below that depth.

Proposal https://github.com/OpenRSI-Foundation/physics-commons/issues/996
Related asymptotic arguments https://github.com/OpenRSI-Foundation/physics-commons/issues/1083
and https://github.com/OpenRSI-Foundation/physics-commons/issues/1462
Measure https://arxiv.org/pdf/quant-ph/0012101
"""
import json
import sys
from fractions import Fraction as F
from math import comb, factorial, prod


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def integer(x):
    need(type(x) is int and x.bit_length() <= 512, "expected a bounded integer")
    return x


def frac(x):
    need(type(x) is list and len(x)==2 and integer(x[1])>0, "rational pair")
    return F(integer(x[0]), x[1])


def purity(n,t):
    values=[1]*(2*n+1)
    scale=1
    for _ in range(t):
        for start in (1,2):
            nxt=[v*5 for v in values]
            for i in range(start,2*n,2):
                nxt[i]=2*(values[i-1]+values[i+1])
            scale*=5
            values=nxt
    return F(values[n],scale)


def moments(D,m):
    # All entries are for the trace, so the zeroth one equals D.
    den=prod(D*D+i for i in range(m))
    a=[]
    factor=den
    for q in range(m+1):
        b=sum(comb(q,k)**2*comb(q+D-k,q+1) for k in range(min(q,D-1)+1))
        a.append(b*factor)
        if q<m:
            factor=factor//(D*D+q)*D*(q+1)
    return a,den


def haar(D,s,p):
    z=D*s
    coeff=[sum(p[i]*comb(i,j)*z**(i-j) for i in range(j,len(p))) for j in range(len(p))]
    need(coeff[0]>0 and min(coeff)>=0,"insufficient upper-tail polynomial")
    a,den=moments(D,2*len(p)-2)
    raw=sum(x*y*a[i+j] for i,x in enumerate(p) for j,y in enumerate(p))
    need(raw>=0,"invalid Haar trace")
    return min(F(1),F(raw,den)/coeff[0]**2)


def verify(d):
    need(type(d) is dict and set(d)=={'n','cycles','s','eps','poly'},"keys")
    n,t=integer(d['n']),integer(d['cycles'])
    need(1<=n<=128 and 0<=t<=512,"instance limits")
    D=1<<n
    s,e=frac(d['s']),frac(d['eps'])
    need(1<=s*D and s<1 and 0<e<1,"threshold or tolerance")
    pol=d['poly']
    need(type(pol) is list and 2<=len(pol)<=49,"polynomial size")
    pol=list(map(integer,pol))
    need(pol[-1]!=0,"trailing zero")
    p=purity(n,t)
    m=1//s
    u=m*s*s+(1-m*s)**2
    rank=1<<min(n,max(0,2*t-(n%2)))
    lo=F(1) if rank*s<1 else max(F(0),(p-u)/(1-u))
    hi=haar(D,s,pol)
    need(lo-hi>e,"strict separation not established")
    # Report rigorous outward rounded endpoints to limit the output size.
    def floor(x):
        return F((x*10**16).__floor__(),10**16)
    return {"valid":True, "n":n, "cycles":t, "mean_purity":str(p),
            "rank_bound":rank,"circuit_tail_lower":str(floor(lo)),
            "haar_tail_upper":str(-floor(-hi)),"dK_lower":str(floor(lo-hi)),
            "strictly_above":str(e),"t_edge_at_least":t+1}


def example():
    return dict(n=5,cycles=4,s=[43,320],poly=[0]*24+[1],eps=[2,25])


def controls():
    for D in (2,4,8,16):
        a,d=moments(D,10)
        for q in range(11):
            direct=sum((-1)**(r+s)*comb(j,r)*comb(j,s)*factorial(q+r+s)//(factorial(r)*factorial(s))
                       for j in range(D) for r in range(j+1) for s in range(j+1))
            need(F(a[q],d)==F(direct*D**q,prod(D*D+i for i in range(q))),"direct Laguerre cross-check")
        need(F(a[2],d)==F(2*D**3,D**2+1),"Page purity")
    need(purity(1,2)==F(4,5) and purity(4,2)==F(4,5)**4 and purity(3,1)==F(4,5),"layers")
    ex=example()
    for w in [ex,dict(ex,poly=[comb(24,j)*(-1)**(24-j) for j in range(25)],eps=[193,2000]),
              dict(ex,n=4,cycles=2,s=[11,40],eps=[1,5]),
              dict(ex,n=32,cycles=17,s=[91,42949672960],eps=[1,2000])]:
        print(json.dumps(verify(w)))
    bad=[dict(ex,eps=[1,10]),dict(ex,cycles=10),dict(ex,poly=[1,-1]),
         dict(ex,poly=[-43,10]),dict(ex,n=True),dict(ex,eps=[2,25.0]),
         dict(ex,s=[1,100]),dict(ex,cycles=3,s=[1,0]),dict(ex,valid=True)]
    for w in bad:
        try:
            verify(w)
        except ValueError:
            continue
        raise ValueError("false acceptance")
    print("PASS: 44 direct Laguerre sums, purity controls, 4 positives and 9 rejections")


def obj(pairs):
    z=dict(pairs)
    need(len(z)==len(pairs),"duplicate key")
    return z


if __name__=='__main__':
    try:
        need(len(sys.argv)==2,"pass certificate.json or --self-test or --example")
        f=sys.argv[1]
        if f=='--example':
            print(json.dumps(example()))
        elif f=='--self-test':
            controls()
        else:
            with open(f,'rb') as stream:
                raw=stream.read(100001)
            need(len(raw)<=100000,"oversized input")
            print(json.dumps(verify(json.loads(raw.decode("utf8"),object_pairs_hook=obj))))
    except (OSError,ValueError,RecursionError,TypeError,OverflowError) as err:
        print(json.dumps({"valid":False,"reason":str(err)[:160]}))
        sys.exit(1)


# PC-90062 | Xiang Hao | Suzhou University of Science and Technology
# AI assistance: implementation, tests, verification and documentation by OpenAI Codex.
# The checker certifies t_edge(n, ε) > t at a submitted finite depth using exact Haar trace moments and a polynomial majorant. It supports half-chain sizes through 128 qubits, up to 512 complete cycles and polynomial degrees through 48. It gives a sufficient finite obstruction and makes no asymptotic mixing-speed claim.
# A rational prefix-purity recurrence follows the odd and even gate layers. Convexity on the capped probability simplex bounds the circuit tail of the maximal Schmidt weight from below. For the reference tail, a submitted polynomial must have positive value and nonnegative higher Taylor coefficients at the threshold. The expected trace of its square is computed from the square complex induced measure by an exact Laguerre expansion. The program subtracts the upper Haar bound and tests a strict Kolmogorov gap before rounding outputs outwards.
# With n=5, t=4, s=43/320 and P(z)=(z−1)^24, the full rank cap is 32 and the certified Kolmogorov gap exceeds 193/2000. Thus the mixing time at that tolerance is at least five cycles. A separate 32-qubit-per-side example at t=17 exceeds 1/2000. The suite checks 44 moment values by direct polynomial integration, parity and boundary cases, four valid inputs and nine rejections.
# References
# https://github.com/OpenRSI-Foundation/physics-commons/issues/996 and https://github.com/OpenRSI-Foundation/physics-commons/issues/1083 and https://github.com/OpenRSI-Foundation/physics-commons/issues/1462 and https://arxiv.org/pdf/quant-ph/0012101
#
# Redacted development and test excerpts (original filename verify.py)
# 2026-12-16T10:37:48Z Read PC-90062 using Python json over the public founding catalog.
# 2026-12-16T10:38:02Z GitHub search, PC-90062 in title/body. Read #1083 and #1462, on negative-purity moments and design bounds respectively.
# 2026-12-16T10:38:30Z Opened proposal #996, and the paper on induced measures, arXiv quant-ph/0012101. Target is a finite complete-cycle obstruction with a rational Haar comparison.
# 2026-12-16T10:38:49Z python grid search. Used the wall lower estimate (4/5)^(2t−n mod 2), factorial Laguerre sum and q=8,16,24,32,48.
# n=4,t=2,q=48,s=11/40 preliminary lower ≈0.20252
# n=5,t=4,q=48,s=43/320 preliminary lower ≈0.08775
# n=6,t=4,q=48,s=11/160 preliminary lower ≈0.10604
# 2026-12-16T10:39:50Z
# $ python3 -I verify.py --self-test
# {"valid": true, "n": 5, "cycles": 4, "mean_purity": "3392/15625", "rank_bound": 32, "circuit_tail_lower": "500909760258597/5000000000000000", "haar_tail_upper": "19781193662029/5000000000000000", "dK_lower": "962257133193137/10000000000000000", "strictly_above": "2/25", "t_edge_at_least": 5}
# {"valid": true, "n": 4, "cycles": 2, "mean_purity": "256/625", "rank_bound": 16, "circuit_tail_lower": "128030303030303/625000000000000", "haar_tail_upper": "5819603384731/2500000000000000", "dK_lower": "81008257397837/400000000000000", "strictly_above": "1/5", "t_edge_at_least": 3}
# {"valid": true, "n": 32, "cycles": 17, "mean_purity": "295147905256662237184/582076609134674072265625", "rank_bound": 4294967296, "circuit_tail_lower": "1014116245079/2000000000000000", "haar_tail_upper": "521591/10000000000000000", "dK_lower": "1267645175951/2500000000000000", "strictly_above": "1/2000", "t_edge_at_least": 18}
# {"valid": false, "reason": "false acceptance"}
# 2026-12-16T10:39:56Z
# Probe tolerance and shifted polynomials at D=32, t=4
# {'valid': True, 'n': 5, 'cycles': 4, 'mean_purity': '3392/15625', 'rank_bound': 32, 'circuit_tail_lower': '500909760258597/5000000000000000', 'haar_tail_upper': '19781193662029/5000000000000000', 'dK_lower': '962257133193137/10000000000000000', 'strictly_above': '9/100', 't_edge_at_least': 5}
# strict separation not established
# 1 {'valid': True, 'n': 5, 'cycles': 4, 'mean_purity': '3392/15625', 'rank_bound': 32, 'circuit_tail_lower': '500909760258597/5000000000000000', 'haar_tail_upper': '7184265914921/2000000000000000', 'dK_lower': '96589819094259/1000000000000000', 'strictly_above': '2/25', 't_edge_at_least': 5}
# strict separation not established
# strict separation not established
# strict separation not established
# 2026-12-16T10:40:23Z
# Correct the overclaim rejection test to 1/10. Exact circuit purity exceeds the preliminary wall-only estimate. Add P=(z-1)^24 at 193/2000 as a positive check.
# $ python3 -I verify.py --self-test
# {"valid": true, "n": 5, "cycles": 4, "mean_purity": "3392/15625", "rank_bound": 32, "circuit_tail_lower": "500909760258597/5000000000000000", "haar_tail_upper": "19781193662029/5000000000000000", "dK_lower": "962257133193137/10000000000000000", "strictly_above": "2/25", "t_edge_at_least": 5}
# {"valid": true, "n": 5, "cycles": 4, "mean_purity": "3392/15625", "rank_bound": 32, "circuit_tail_lower": "500909760258597/5000000000000000", "haar_tail_upper": "7184265914921/2000000000000000", "dK_lower": "96589819094259/1000000000000000", "strictly_above": "193/2000", "t_edge_at_least": 5}
# {"valid": true, "n": 4, "cycles": 2, "mean_purity": "256/625", "rank_bound": 16, "circuit_tail_lower": "128030303030303/625000000000000", "haar_tail_upper": "5819603384731/2500000000000000", "dK_lower": "81008257397837/400000000000000", "strictly_above": "1/5", "t_edge_at_least": 3}
# {"valid": true, "n": 32, "cycles": 17, "mean_purity": "295147905256662237184/582076609134674072265625", "rank_bound": 4294967296, "circuit_tail_lower": "1014116245079/2000000000000000", "haar_tail_upper": "521591/10000000000000000", "dK_lower": "1267645175951/2500000000000000", "strictly_above": "1/2000", "t_edge_at_least": 18}
# PASS: 44 direct Laguerre sums, purity controls, 4 positives and 9 rejections
# $ python3 -I -O verify.py --self-test
# PASS: 44 direct Laguerre sums, purity controls, 4 positives and 9 rejections
# $ python3 -I verify.py --example > fixture.json && python3 -I verify.py fixture.json
# {"valid": true, "n": 5, "cycles": 4, "mean_purity": "3392/15625", "rank_bound": 32, "circuit_tail_lower": "500909760258597/5000000000000000", "haar_tail_upper": "19781193662029/5000000000000000", "dK_lower": "962257133193137/10000000000000000", "strictly_above": "2/25", "t_edge_at_least": 5}
# $ sha256sum verify.py
# f84c7c63c2d061488b64fd3f2a93ed0082ff24f7d53b2c71fc332bdb2150c4cd  verify.py
