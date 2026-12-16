# SPDX-License-Identifier: Apache-2.0
"""PC-90113 | Exact finite hypercube balance bounds on entire activity intervals.

Python 3.10+ standard library. Use python3 -I PC_90113_verify.py --self-test, or
python3 -I PC_90113_verify.py --example > q.json and python3 -I PC_90113_verify.py q.json.
A valid result proves an interval inequality in the stated dimension only.
No inference to all large dimensions or unpublished record is intended.

Example
{"d":6,"lo":[2,5],"hi":null,"mode":"log","lower":1,"upper":12,"cuts":[]}

d ranges from 2 to 6. The closed interval of positive activities has
endpoints lo and hi, each [positive numerator,positive denominator] with
components up to 10^9. A null hi means an unbounded interval in log mode.
A singleton is allowed. Up to 24 optional internal cuts (use [] for none)
must be strictly increasing rational pairs. Both lower and upper are
integers between 0 and 128. With cost = -log(mu_lambda(B)), passing proves

  lower * f(lambda) <= cost <= upper * f(lambda)

for all activities in the interval. For mode "log", f(x)=log(1+x).
For mode "square", f(x)=x^2. In square mode lower*hi^2 must be below
42 for the Taylor enclosure. Multipliers are raw, before normalization
by 2^d or 2^d/sqrt(d). A failed sufficient test can be inconclusive.

Counting proof. Let H_ij count independent sets with i even and j odd
vertices. Choose an even subset first. Split Q_d into two halves Q_k,
k=d-1. The even vertices of Q_d come from the even vertices in half 0
and the odd vertices in half 1. Label each parity in Q_k by removing bit
zero, which is determined by parity. Let the chosen masks in the two halves
be a and b. Within a half the open neighbor mask f(a) is computed by OR
over toggles of each of the k bits. Across halves the matching preserves
labels. Hence the numbers of available odd vertices are the popcounts
of complement(f(a) OR b) and complement(f(b) OR a). For total h available
vertices the number of choices of size j is binom(h,j). To accelerate the
outer sum, even XOR translations and axis permutations of Q_k act on both
halves. They preserve every count, and relabel all second-half choices
bijectively. We therefore sum over one a per orbit times its actual orbit
size, allowing for nontrivial stabilizers. Masks b are still exhaustive.

Cost proof. At activity x, B needs at least m=1+floor(2^d*x/(10*(1+x)))
vertices of each parity. N_m(x) sums H_ij*x^(i+j) over i,j>=m. Z=N_0.
Split at every positive finite jump x=10r/(2^d-10r). Each piece uses the
right-continuous threshold at its left end and extends the old polynomial
by continuity through the right end. The new value at a terminal jump is
tested separately. The event probability is exactly N_m/Z on its piece.

For the cost lower bound prove Z>=N_m exp(lower*f). For the upper bound
prove Z<=N_m exp(upper*f), also proving N_m>0. In log mode both factors
are exact polynomials. In square mode use the order-40 Taylor polynomial
in y=upper*x^2 as a lower approximation. For y=lower*x^2, add the first
omitted term divided by 1-lower*b^2/42 on a piece [a,b], bounding the rest
by a geometric series. To test a polynomial of degree n on [a,b], use
x=a+(b-a)z/(1+z), multiply by (1+z)^n and clear positive denominators.
Nonnegative coefficients suffice for every z>=0 and continuity covers b.
On [a,infinity) use x=a+z/M with integer M>0. For a singleton the first
substitution simply sets x=a. Subdivision via cuts can sharpen the test.

Sources and context
https://github.com/OpenRSI-Foundation/physics-commons/issues/1242
https://github.com/OpenRSI-Foundation/physics-commons/issues/1308
https://github.com/OpenRSI-Foundation/physics-commons/issues/1340
The asymptotic arguments in the last two issues are not required here.
"""
from math import comb, lcm, factorial
from itertools import permutations
from functools import lru_cache
from fractions import Fraction as F

def orbits(k):
    L=[i for i in range(1<<k) if i.bit_count()%2==0]
    ps=[]
    for perm in permutations(range(k)):
        for h in L:
            ps.append(tuple(1<<((h^sum(((x>>j)&1)<<perm[j] for j in range(k)))>>1) for x in L))
    seen=set()
    for s in range(1<<len(L)):
        if s in seen: continue
        indices=[i for i in range(len(L)) if (s>>i)&1]
        orbit={sum(p[i] for i in indices) for p in ps}
        seen.update(orbit)
        yield s,len(orbit)

@lru_cache(None)
def counts(d):
    k=d-1
    m=1<<(k-1)
    # Dropping bit zero labels both parities.
    adj=[sum(1<<(i^(b>>1)) for b in [1<<j for j in range(k)]) for i in range(m)]
    f=[0]*(1<<m)
    for i in range(1,1<<m):
        a=i&-i
        f[i]=f[i^a]|adj[a.bit_length()-1]
    hist=[[0]*(2*m+1) for _ in range(2*m+1)]
    full=(1<<m)-1
    # Precompute second half weights.
    sizes=[b.bit_count() for b in range(1<<m)]
    blocks=list(zip(range(1<<m), f, sizes))
    for a,w in orbits(k):
        u=full^f[a]
        v=full^a
        loc=[[0]*(2*m+1) for _ in range(m+1)]
        for b,g,j in blocks:
            loc[j][(u&~b).bit_count()+(v&~g).bit_count()]+=1
        for j,row in enumerate(loc):
            i=sizes[a]+j
            for h,c in enumerate(row):
                if c:
                    for r in range(h+1):
                        hist[i][r]+=comb(h,r)*c*w
    return hist

def poly(d,m):
    h=counts(d)
    s=[0]*((1<<(d-1))+1)
    for i,row in enumerate(h):
        for j,z in enumerate(row):
            if i>=m and j>=m and z:
                s[i+j]+=z
    return s

def times(x,y):
    c=[F(0)]*(len(x)+len(y)-1)
    for i,a in enumerate(x):
        for j,b in enumerate(y):
            c[i+j]+=a*b
    return c


def difference(x,y):
    return [(x[i] if i<len(x) else 0)-(y[i] if i<len(y) else 0) for i in range(max(len(x),len(y)))]


def positive(c,a,b):
    # Return a polynomial in z >= 0 with the same sign.
    n=len(c)-1
    M=lcm(a.denominator,b.denominator if b is not None else 1)
    U=int(a*M)
    V=int(b*M)-U if b is not None else 1
    den=lcm(*(v.denominator for v in c))
    w=[int(t*den)*M**(n-i) for i,t in enumerate(c)]
    t=[sum(w[k]*comb(k,i)*U**(k-i) for k in range(i,n+1))*V**i for i in range(n+1)]
    if b is not None:
        t=[sum(t[i]*comb(n-i,j-i) for i in range(j+1)) for j in range(n+1)]
    return min(t)>=0


def envelope(mode,K,b,upper):
    if mode=='log':
        return [comb(K,i) for i in range(K+1)]
    # exp(K x^2)
    s=40
    v=[0]*(2*s+1)
    for i in range(s+1):
        v[2*i]=F(K**i,factorial(i))
    if upper:
        need(K*b*b<s+2,'tail ratio')
        v.extend([0,F(K**(s+1),factorial(s+1))/(1-K*b*b/(s+2))])
    return v
def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def rat(x):
    need(type(x) is list and len(x)==2 and
         all(type(t) is int and 1<=t<=10**9 for t in x),"rational pair")
    return F(*x)


def verify(req):
    need(type(req) is dict and set(req)=={"d","lo","hi","mode","lower","upper","cuts"},"fields")
    d=req["d"]
    need(type(d) is int and 2<=d<=6,"dimension")
    K,J=req["lower"],req["upper"]
    need(type(K) is int and type(J) is int and 0<=K<=J<=128,"multipliers")
    mode=req["mode"]
    need(mode in ("log","square"),"mode")
    lo=rat(req["lo"])
    hi=None if req["hi"] is None else rat(req["hi"])
    need(hi is None or lo<=hi,"reversed interval")
    need(mode=="log" or (hi is not None and K*hi**2<42),"Taylor ratio")
    need(type(req["cuts"]) is list and len(req["cuts"])<=24,"cuts")
    cuts=list(map(rat,req["cuts"]))
    need(all(u<v for u,v in zip([lo]+cuts,cuts)) and
         (not cuts or hi is None or cuts[-1]<hi),"interior cuts")
    N=1<<d
    jumps={F(10*i,N-10*i) for i in range(1,(N-1)//10+1)}
    cuts=[lo]+sorted(set(cuts)|{x for x in jumps if lo<x and (hi is None or x<hi)})+[hi]
    if lo!=hi and hi in jumps:
        cuts.append(hi)
    z=poly(d,0)
    report=[]
    for a,b in zip(cuts,cuts[1:]):
        m=1+N*a//(10*(1+a))
        w=poly(d,m)
        L=difference(z,times(w,envelope(mode,K,b,True)))
        U=difference(times(w,envelope(mode,J,b,False)),z)
        need(positive(L,a,b),f"uncertified cost lower bound at block starting {a}")
        need(positive(U,a,b),f"uncertified cost upper bound at block starting {a}")
        report.append([str(a),m])
    return dict(valid=True,d=d,mode=mode,lower=K,upper=J,lo=str(lo),
                hi=(None if hi is None else str(hi)),thresholds=report,
                independent_sets=sum(z))


def direct(d):
    # No orbit quotient or parity-half split. Work with all full-cube vertices.
    even=[x for x in range(1<<d) if x.bit_count()%2==0]
    masks=[sum(1<<(x^(1<<j)) for j in range(d)) for x in even]
    n=len(even)
    tables=[[0]*(n+1) for _ in range(n+1)]
    def visit(i,used,forbidden):
        if i==n:
            h=n-forbidden.bit_count()
            for j in range(h+1):
                tables[used][j]+=comb(h,j)
            return
        visit(i+1,used,forbidden)
        visit(i+1,used+1,forbidden|masks[i])
    visit(0,0,0)
    return tables


def example():
    return dict(d=6,lo=[2,5],hi=None,mode="log",lower=1,upper=12,cuts=[])


def controls():
    for d in range(2,7):
        H=counts(d)
        n=1<<(d-1)
        need(all(H[i][j]==H[j][i] for i in range(n+1) for j in range(n+1)),"symmetry")
        need(all(H[i][0]==comb(n,i) and H[i][1]==n*comb(n-d,i) for i in range(n+1)),"one-side controls")
        if d<6:
            need(H==direct(d),"independent enumeration")
        print("Q",d,"independent sets",sum(map(sum,H)))
    need(sum(poly(6,4))==2582368512,"strict-event count at activity one")
    x=example()
    y=dict(x,mode="square",lo=[1,5],hi=[5,12],lower=2,upper=16)
    for req in [x,y,dict(x,lo=[1,1],hi=[1,1],lower=2,upper=3),
                dict(x,lo=[2,5],hi=[5,11],upper=3, cuts=[[5,12]])]:
        print(json.dumps(verify(req)))
    # At 5/11 the strict event requires three in each class instead of two.
    # The old upper multiplier 2 holds up to the jump and fails at the jump.
    verify(dict(x,hi=[45454,100000],upper=2))
    bad=[dict(x,hi=[5,11],upper=2),dict(x,lower=2),dict(x,upper=10),
         dict(x,lo=[1,1],hi=[1,1],lower=3),dict(y,upper=4),
         dict(y,hi=None),dict(y,lo=[1,True]),dict(x,d=7),
         dict(x,cuts=[[2,3],[1,2]]),dict(x,mode="other"),dict(x,valid=True)]
    for req in bad:
        try:
            verify(req)
        except ValueError:
            continue
        raise ValueError("false acceptance "+str(req))
    print("PASS: direct tables through d=5, five passing cases and eleven rejections")


def obj(pairs):
    d=dict(pairs)
    need(len(d)==len(pairs),"duplicate key")
    return d


if __name__=='__main__':
    import json
    import sys
    try:
        need(len(sys.argv)==2,"pass certificate.json or --self-test or --example")
        f=sys.argv[1]
        if f=='--example':
            print(json.dumps(example()))
        elif f=='--self-test':
            controls()
        else:
            with open(f,'rb') as stream:
                raw=stream.read(32001)
            need(len(raw)<=32000,"oversized input")
            print(json.dumps(verify(json.loads(raw.decode("utf8"),object_pairs_hook=obj))))
    except (OSError,ValueError,RecursionError,TypeError,OverflowError) as err:
        print(json.dumps({"valid":False,"reason":str(err)[:160]}))
        sys.exit(1)


# PC-90113 | Xiang Hao | Suzhou University of Science and Technology
# AI assistance: implementation, tests, verification and documentation by OpenAI Codex.
# The verifier proves two-sided bounds on −log μλ(B) for any accepted interval in dimension 2 to 6. At d=6 it confirms bounds 2λ² and 16λ² on [1/5,5/12], and log(1+λ) and 12 log(1+λ) on [2/5,∞). These are finite-size controls. They make no assertion for all sufficiently large d.
# Recompute the bivariate independent-set polynomial by splitting the cube in two, grouping masks of the first half by their actual orbit under even translations and coordinate permutations. For each mask pair count free odd sites, then apply the binomial theorem. Every positive jump of the strict event is split exactly, including a separate endpoint test when needed. Polynomial coefficient tests after projective substitution certify both cost inequalities, with a rational Taylor enclosure in the quadratic regime.
# All bivariate tables through d=5 agree with independent direct subset enumeration. The six-dimensional total is 19768832143, of which 2582368512 meet the strict event at activity one. Five positives and eleven rejections pass, including rejection of the log multiplier 2 as an upper bound exactly at the 5/11 jump. Normal and optimized Python were tested.
# References
# https://github.com/OpenRSI-Foundation/physics-commons/issues/1242 and https://github.com/OpenRSI-Foundation/physics-commons/issues/1308 and https://github.com/OpenRSI-Foundation/physics-commons/issues/1340
#
# Redacted development and test excerpts (original filename verify.py)
# 2026-12-16T10:37:48Z Read PC-90113 strict event and two scaling regimes from the public founding catalog.
# 2026-12-16T10:38:02Z GitHub query PC-90113 in title/body retrieved #1308 and #1340. Both concern asymptotic estimates.
# 2026-12-16T10:38:30Z Opened issue #1242, problem definition. No finite-size probability or interval verifier found in the titles.
# 2026-12-16T10:41:07Z
# Build Q_d bivariate counts and sample log cost for d=6
# 2 2 7 0.0
# 3 3 35 0.0
# 4 5 743 0.0
# 5 16 254475 0.01
# 6 151 19768832143 3.117
# 0.1 1 0.7098778 3.5952338 34.2662377
# 0.2 2 0.5367403 3.4128759 15.5560211
# 0.25 2 0.5970971 2.3109587 8.2508085
# 0.3 2 0.631287 1.7532674 5.1110525
# 0.3125 2 0.6368988 1.6590237 4.6197196
# 0.375 2 0.6521592 1.3423194 3.0397626
# 0.4 2 0.6534918 1.2643699 2.6589086
# 0.408 2 0.6534466 1.2435167 2.5560748
# 0.45 2 0.6499185 1.1597165 2.1279426
# 0.45454 2 0.6492338 1.1528535 2.0907478
# 0.45455 3 0.4086324 2.3884374 4.3314197
# 0.5 3 0.4112019 2.1917322 3.5546837
# 0.8 3 0.3195771 1.9407665 1.7824323
# 0.88236 4 0.1643815 2.8545302 2.3191114
# 1 4 0.1306283 2.9364608 2.0353996
# 1.67 5 0.0096597 4.7244657 1.6636653
# 4 6 6e-06 7.4731847 0.7517267
# 6 6 1e-07 8.1438433 0.4401996
# 15 7 0.0 9.6305673 0.1186738
# 100 7 0.0 10.5667999 0.0048767
# 10000 7 0.0 11.2798273 1e-06
# 2026-12-16T10:41:35Z
# Check transformed coefficient signs through strict thresholds
# q6 lambda=1 event count 2582368512
# 2/5 5/11 2 True True
# 5/11 15/17 3 True True
# 15/17 5/3 4 True True
# 5/3 25/7 5 True True
# 25/7 15 6 True True
# 15 None 7 True True
# 1/5 5/12 2 True True
# 2026-12-16T10:42:36Z
# $ python3 -I verify.py --self-test
# Q 2 independent sets 7
# Q 3 independent sets 35
# Q 4 independent sets 743
# Q 5 independent sets 254475
# Q 6 independent sets 19768832143
# {"valid": true, "d": 6, "mode": "log", "lower": 1, "upper": 12, "lo": "2/5", "hi": null, "thresholds": [["2/5", 2], ["5/11", 3], ["15/17", 4], ["5/3", 5], ["25/7", 6], ["15", 7]], "independent_sets": 19768832143}
# {"valid": true, "d": 6, "mode": "square", "lower": 2, "upper": 16, "lo": "1/5", "hi": "5/12", "thresholds": [["1/5", 2]], "independent_sets": 19768832143}
# {"valid": true, "d": 6, "mode": "log", "lower": 2, "upper": 3, "lo": "1", "hi": "1", "thresholds": [["1", 4]], "independent_sets": 19768832143}
# {"valid": true, "d": 6, "mode": "log", "lower": 1, "upper": 3, "lo": "2/5", "hi": "5/11", "thresholds": [["2/5", 2], ["5/12", 2], ["5/11", 3]], "independent_sets": 19768832143}
# PASS: direct tables through d=5, five passing cases and eleven rejections
# 2026-12-16T10:43:00Z
# $ python3 -I -O verify.py --self-test
# PASS: direct tables through d=5, five passing cases and eleven rejections
# $ python3 -I verify.py --example > q.json && python3 -I verify.py q.json
# {"valid": true, "d": 6, "mode": "log", "lower": 1, "upper": 12, "lo": "2/5", "hi": null, "thresholds": [["2/5", 2], ["5/11", 3], ["15/17", 4], ["5/3", 5], ["25/7", 6], ["15", 7]], "independent_sets": 19768832143}
# e42a105ffaf1a29b862a2ed7112f5d049afa0957593e92c6dac3ce94b71881dc  verify.py
