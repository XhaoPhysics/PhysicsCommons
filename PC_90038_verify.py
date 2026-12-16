# SPDX-License-Identifier: Apache-2.0
"""PC-90038. Exact integrated tests on submitted finite Fock mixtures.

Python 3.11+, offline. Run python3 -I PC_90038_verify.py --self-test or
python3 -I PC_90038_verify.py --example > certificate.json
python3 -I PC_90038_verify.py certificate.json

Input keys: rows, radius, half_grid, claim. Each row c represents the
unnormalized vector sum_n c[n] sqrt(n!) |n>. Add their outer products
and normalize by N=sum n! |c[n]|^2 over rows and n. This allows
coherence and mixing. Use 1..8 rows, 1..7 entries per row, each an
integer or [real,imag] integer pair, components <=10^6 in magnitude.
radius R is an integer from 3 to 8, half_grid h from 4 to 64. Use claim
"holds" for a strict direct inequality or "violation" for a strict
reversal in this particular state. Ambiguous enclosures are rejected.
No conclusion follows about equality, the universal inequality or
other states. Bounds are returned as rational pairs [numerator,denominator].

Reduction. Write P_j(z)=sum c_j[n] z^n and H²=sum |P_j|². Let X,Y be
independent standard real normals, z=X+iY, and put
F=sum_{j,k} (-1)^k |P_j^(k)(z)|^2/k!.
The Wigner L1 norm in the question is E|F|/N, and the proposed upper
bound is (E H)^2/N. To see this, use unnormalized coherent vectors
|t))=exp(t a†)|0>. Their displaced parity matrix element between ((s|
and |t)) at alpha=(x+ip)/sqrt(2) is
 exp(-2|alpha|^2 + 2 alpha conjugate(s) + 2 conjugate(alpha)t
                  - conjugate(s)t).
Applying P_j derivatives on the ket and conjugated derivatives on
the bra at zero generates F(2 conjugate(alpha)). The measure
exp(-x²-p²) dx dp/pi gives the standard normal pair at that argument.
The coherent-state overlap is exp(-|alpha|²/2)P_j(conjugate(alpha)).
For the square-root Husimi integral, exp(-(x²+p²)/4) dx dp/(4 pi)
gives the same pair at conjugate(alpha). Squaring with the question's
normalization gives (EH)^2/N. Signs matter for complex coefficients.

Verification. Partition [-R,R]^2 into (2h)^2 boxes. On each box lower
bound the integral of |F| by the absolute integral of F, and that of
H by the Euclidean norm of all integrated real and imaginary components
of P. Upper bound both by Cauchy-Schwarz using the mass and integrals
of F² or H². Outside the square use the same upper bound on the whole
complement, subtracting interior lower bounds from exact Gaussian
moments. Every dot product encloses the Gaussian moments using integer
interval endpoints. Only directed integer roots are used.

One-dimensional integrals of t^m exp(-t²/2) from 0 to x>=0 are
bracketed by integrating Taylor polynomials of degrees 199 and 200 in
t²/2. Taylor remainders have the sign of the next term everywhere on
this ray. Reflection handles negative x. The overall normalizer comes
from pi=16 atan(1/5)-4 atan(1/239), with alternating-series brackets.
The final strict comparisons use unrounded integers.

Problem and normalization https://github.com/OpenRSI-Foundation/physics-commons/issues/826
Prior results https://github.com/OpenRSI-Foundation/physics-commons/issues/940
and https://github.com/OpenRSI-Foundation/physics-commons/issues/1209
"""
from fractions import Fraction as Q
from math import comb, factorial, isqrt, lcm, prod
from functools import lru_cache
import json
import sys


def need(v,s):
    if not v:
        raise ValueError(s)


def ceilroot(n):
    x=isqrt(n)
    return x+(x*x<n)


def floorq(x):
    return x.numerator//x.denominator


def pi_interval():
    def bracket(d):
        a=sum(Q((-1)**k,(2*k+1)*d**(2*k+1)) for k in range(48))
        return a,a+Q(1,97*d**97)
    a,b=bracket(5)
    c,d=bracket(239)
    return 16*a-4*d,16*b-4*c


SCALE=10**40
T=SCALE*SCALE


@lru_cache(None)
def cells(R,h,mmax):
    pl,pu=pi_interval()
    c0=isqrt(floorq(T/(2*pu)))
    c1=isqrt(floorq(T/(2*pl)))+1
    # Horner evaluation of the two polynomials at integer x_n².
    intervals=[]
    n=200
    a=2*h*h
    for m in range(mmax+1):
        odds=[m+2*k+1 for k in range(n+1)]
        common=lcm(*odds)
        denominator=common*factorial(n)*a**n*h**(m+1)
        coeff=[]
        factor=1
        for k in range(n,-1,-1):
            coeff.append(factor*(common//odds[k]))
            factor*=(-a)*k
        p=[(0,0)]
        for j in range(1,h+1):
            b=R*j
            x=b*b
            acc=0
            for y in coeff:
                acc=acc*x+y
            odd=acc-coeff[0]*x**n
            power=b**(m+1)
            need(0<=odd<=acc,'Taylor precision')
            p.append((odd*power*c0//denominator,
                      -(-acc*power*c1//denominator)))
        right=[(v[0]-u[1],v[1]-u[0]) for u,v in zip(p,p[1:])]
        left=[(-b,-a) if m%2 else (a,b) for a,b in reversed(right)]
        intervals.append(left+right)
    return tuple(zip(*intervals))


def plus(p,q):
    p=p.copy()
    for k,v in q.items():
        p[k]=p.get(k,0)+v
    return {k:v for k,v in p.items() if v}


def mul(p,q):
    r={}
    for (i,j),v in p.items():
        for (a,b),u in q.items():
            k=i+a,j+b
            r[k]=r.get(k,0)+u*v
    return {k:v for k,v in r.items() if v}


def polynomials(rows):
    parts=[]
    F={}
    H2={}
    norm=0
    for row in rows:
        for k in range(len(row)):
            A,B={},{}
            for i in range(k,len(row)):
                a,b=row[i]
                if k==0:
                    norm+=factorial(i)*(a*a+b*b)
                for j in range(i-k+1):
                    # P^(k)/k!, expanded in real monomials
                    f=comb(i,k)*comb(i-k,j)*(-1)**(j//2)
                    x,y=(a,b) if not j%2 else (-b,a)
                    if x:
                        A[i-k-j,j]=f*x
                    if y:
                        B[i-k-j,j]=f*y
            sq=plus(mul(A,A),mul(B,B))
            if k==0:
                parts.extend([A,B])
                H2=plus(H2,sq)
            F=plus(F,{t:(-1)**k*factorial(k)*v for t,v in sq.items()})
    need(norm>0,'zero state')
    return norm,[p for p in parts if p],F,H2


def moment(k):
    return 0 if k%2 else prod(range(1,k,2))


def mean(p):
    return sum(v*moment(i)*moment(j) for (i,j),v in p.items())


def contract(p,x):
    partial={}
    for (i,j),v in p.items():
        a,b=partial.get(j,(0,0))
        lo,hi=x[i]
        if v<0:
            lo,hi=hi,lo
        partial[j]=a+v*lo,b+v*hi
    return [(j,a,b) for j,(a,b) in partial.items()]


def apply(line,y):
    lo=hi=0
    for j,a,b in line:
        t,u=y[j]
        p,q,r,s=a*t,a*u,b*t,b*u
        lo+=min(p,q,r,s)
        hi+=max(p,q,r,s)
    return lo,hi


def dist(x):
    a,b=x
    return max(0,a,-b)


def interval(rows,R,h):
    norm,parts,F,H2=polynomials(rows)
    F2=mul(F,F)
    need(mean(F)==norm and mean(H2)==sum(2**k*factorial(k)*(r*r+i*i) for row in rows for k,(r,i) in enumerate(row)),'normalization identities')
    boxes=cells(R,h,max(max(ij) for p in [F2,H2,F,*parts] for ij in p))
    fm,fp,hm,hp=0,0,0,0
    rem,rf,rh=T,T*mean(F2),T*mean(H2)
    for x in boxes:
        v,s,t,*a=[contract(p,x) for p in (F,F2,H2,*parts)]
        for y in boxes:
            l0,u0=x[0][0]*y[0][0],x[0][1]*y[0][1]
            l1,u1=apply(s,y)
            l2,u2=apply(t,y)
            rem-=l0
            rf-=max(l1,0)
            rh-=max(l2,0)
            fm+=dist(apply(v,y))
            hm+=isqrt(sum(dist(apply(p,y))**2 for p in a))
            fp+=ceilroot(u0*u1)
            hp+=ceilroot(u0*u2)
    need(min(rem,rf,rh)>=0,'tail bookkeeping')
    fp+=ceilroot(rem*rf)
    hp+=ceilroot(rem*rh)
    return (Q(max(fm,T*norm),T*norm), Q(fp,T*norm),
            Q(hm**2,T*T*norm), Q(hp**2,T*T*norm))


def check(d):
    need(type(d) is dict and set(d)=={'rows','radius','half_grid','claim'},'keys')
    rows,R,h,claim=[d[k] for k in ['rows','radius','half_grid','claim']]
    need(type(R) is type(h) is int and 3<=R<=8 and 4<=h<=64,'grid')
    need(type(rows) is list and 1<=len(rows)<=8,'rows')
    need(claim in ('holds','violation'),'direction')
    def pair(z):
        if type(z) is int:
            z=[z,0]
        need(type(z) is list and len(z)==2 and all(type(a) is int and abs(a)<=10**6 for a in z),'coefficient')
        return z
    parsed=[]
    for row in rows:
        need(type(row) is list and 1<=len(row)<=7,'row size')
        parsed.append([pair(z) for z in row])
    l,u,a,b=interval(parsed,R,h)
    need(1<=l<=u and 0<=a<=b,'enclosure')
    need((u<a if claim=='holds' else l>b),'not certified at supplied grid')
    def rat(x):
        return [x.numerator,x.denominator]
    return dict(valid=True,claim=claim,W=[rat(l),rat(u)],Husimi=[rat(a),rat(b)])


def example():
    return dict(rows=[[1,[1,1],0,1]],radius=6,half_grid=16,claim='holds')


def report(v):
    for k in ['W','Husimi']:
        a,b=(Q(*r) for r in v[k])
        print(k, floorq(a*10**5), -floorq(-b*10**5),'in units of 1e-5')


def unique(items):
    d=dict(items)
    need(len(d)==len(items),'duplicate')
    return d


def selftest():
    d=example()
    for r in [d['rows'], [[1,0,1],[1,1]], [[1,1,1,[0,1],1]]]:
        print('rows',r)
        report(check(dict(d,rows=r)))
    one=check(dict(d,rows=[[0,1]]))
    # In |1> the squared radius is exponential with mean 2. Hence
    # E|r²-1| = 4 exp(-1/2)-1 and (E r)² = pi/2.
    lo=sum(Q((-1)**j,2**j*factorial(j)) for j in range(20))
    hi=lo+Q(1,2**20*factorial(20))
    u,v=pi_interval()
    for k,l,g in [('W',4*lo-1,4*hi-1),('Husimi',u/2,v/2)]:
        x,y=map(lambda a:Q(*a),one[k])
        need(x<=l<=g<=y,'one-photon analytic check')
    print('one-photon analytic comparisons passed')
    report(one)
    vac=interval([[(1,0)]],6,16)
    need(vac[0]<=1<=vac[1] and vac[2]<=1<=vac[3],'vacuum equality')
    # A complex phase rotation multiplies c[n] by i^n and permutes boxes.
    r=check(dict(d,rows=[[1,[-1,1],0,[0,-1]]]))
    # The order of nested interval contractions can change enclosure width.
    original=check(d)
    for k in ['W','Husimi']:
        a,b=(Q(*x) for x in r[k])
        c,e=(Q(*x) for x in original[k])
        need(max(a,c)<=min(b,e),'quarter-turn')
    same=check(dict(d,rows=[[[0,1],[-1,1],0,[0,1]]]))
    need(same==original,'global phase')
    bad=[dict(d,rows=[[1]]),dict(d,rows=[[1]],claim='violation'),
         dict(d,claim='violation'),dict(d,half_grid=8),dict(d,rows=[[0]]),
         dict(d,radius=True),dict(d,claim='unknown'),dict(d,rows=[[0.1]]),
         dict(d,rows=[[1]*8]),dict(d,rows=[[False]]),dict(d,score=0)]
    for v in bad:
        try:
            check(v)
        except ValueError as e:
            print('reject',e)
            continue
        raise ValueError('false acceptance')
    print('PASS 6 positive, vacuum equality and',len(bad),'negative cases')


if __name__=='__main__':
    try:
        need(len(sys.argv)==2,'use --self-test, --example or file')
        if sys.argv[1]=='--example':
            print(json.dumps(example()))
        elif sys.argv[1]=='--self-test':
            selftest()
        else:
            with open(sys.argv[1],'rb') as f:
                b=f.read(100001)
            need(len(b)<=100000,'file size')
            print(json.dumps(check(json.loads(b,object_pairs_hook=unique))))
    except (ValueError,TypeError,OverflowError,RecursionError,OSError) as e:
        print(json.dumps({'valid':False,'reason':str(e)[:200]}))
        sys.exit(1)


# PC-90038 | Xiang Hao | Suzhou University of Science and Technology
# AI assistance: implementation, tests, verification and documentation by OpenAI Codex.
# Given one or more unnormalized finite Fock vectors in the stated integer parametrization, the program tests either strict direction of the proposed inequality and returns rational integral enclosures. It includes the complement of the integration square. No reversal, equality classification or universal bound is claimed.
# Generating functions for displaced parity and coherent-state overlaps reduce both sides to expectations under the same standard normal pair. On each box the norm of the integrated vector bounds the integral of its norm below. Cauchy–Schwarz and polynomial second moments give upper bounds on each box and on the entire exterior. Directed Taylor, Machin and integer-square-root bounds make the final comparison rational. The proof, input limits and conventions are in the module docstring.
# For Bargmann coefficients (1,1+i,0,1), the normalized Wigner norm lies in [1.71655,1.86344] and the proposed right side in [2.09133,2.20939]. A mixed example, five-level example, global phase, quarter turn and exact one-photon comparisons pass. Eleven rejected cases include both strict directions on the vacuum, the opposite direction on the example and an inconclusive coarse grid.
# References
# https://github.com/OpenRSI-Foundation/physics-commons/issues/826 and https://github.com/OpenRSI-Foundation/physics-commons/issues/940 and https://github.com/OpenRSI-Foundation/physics-commons/issues/1209
#
# Redacted development and test excerpts (original filename verify.py)
# UTC 2026-12-16
# 10:37:31 Read Commons public catalog, PC-90038, research_frontier.
# 10:37:31–10:38:02 Queried GitHub issues for PC-90038 in titles
# #940 [PC-90038] Partial result: sharp Wigner–Husimi inequality for Fock-diagonal states
# #1209 [PC-90038] Solution: Universal Wigner–Husimi factor sqrt(243/184) and additive excess below 3/4
# 10:38:02 Retrieved problem #826 from GitHub. Use ℏ=1 and [x̂,p̂]=i. For a state ρ on one bosonic mode let r=(x,p), |r⟩ be the coherent state of amplitude (x+ip)/√2, and D(r) t…
# 2026-12-16T10:43:04Z
# $ python3 - <<'PY'
# import verify as v
# for r in [[[1,[1,1],0,1]],[[0,1]],[[0,0,1]],[[1,0,1],[1,1]],[[1,1,1,[0,1],1]]]:
#  for h in (8,16):
#   x=v.interval([[(a,0) if type(a)==int else tuple(a) for a in row] for row in r],6,h)
#   print(r,h,[round(float(t),7) for t in x])
# PY
#
# Traceback (most recent call last):
#   File "<stdin>", line 4, in <module>
#   File "verify.py", line 207, in interval
#     need(mean(F)==mean(H2)==norm,'normalization identities')
#   File "verify.py", line 64, in need
#     raise ValueError(s)
# ValueError: normalization identities
# Exit 1
# 2026-12-16T10:43:13Z Corrected the whole-space H squared moment to its Gaussian value with factors 2^n, including the tail residual.
# 2026-12-16T10:43:13Z
# $ python3 - <<'PY'
# import verify as v
# for r in [[[1,[1,1],0,1]],[[0,1]],[[0,0,1]],[[1,0,1],[1,1]],[[1,1,1,[0,1],1]]]:
#  for h in (8,16):
#   x=v.interval([[(a,0) if type(a)==int else tuple(a) for a in row] for row in r],6,h)
#   print(r,h,[round(float(t),7) for t in x])
# PY
#
# [[1, [1, 1], 0, 1]] 8 [1.6254544, 2.0676387, 1.9300237, 2.3644968]
# [[1, [1, 1], 0, 1]] 16 [1.716557, 1.8634333, 2.0913351, 2.2093814]
# [[0, 1]] 8 [1.3900119, 1.5312816, 1.5106596, 1.6281226]
# [[0, 1]] 16 [1.4089008, 1.4587522, 1.5539517, 1.5869566]
# [[0, 0, 1]] 8 [1.6191023, 1.970956, 1.8226672, 2.1661502]
# [[0, 0, 1]] 16 [1.7009283, 1.8105908, 1.9537772, 2.0447438]
# [[1, 0, 1], [1, 1]] 8 [1.1020414, 1.2462378, 1.5913914, 1.735334]
# [[1, 0, 1], [1, 1]] 16 [1.1315362, 1.1750949, 1.6607929, 1.6982729]
# [[1, 1, 1, [0, 1], 1]] 8 [1.7288703, 2.4500255, 2.1172801, 2.8712009]
# [[1, 1, 1, [0, 1], 1]] 16 [1.8920168, 2.1177896, 2.3896872, 2.5900934]
# Exit 0
# 2026-12-16T10:43:31Z
# $ python3 -I verify.py --self-test && python3 -I verify.py --example > sample.json && python3 -I -O verify.py sample.json
# rows [[1, [1, 1], 0, 1]]
# W 171655 186344 in units of 1e-5
# Husimi 209133 220939 in units of 1e-5
# rows [[1, 0, 1], [1, 1]]
# W 113153 117510 in units of 1e-5
# Husimi 166079 169828 in units of 1e-5
# rows [[1, 1, 1, [0, 1], 1]]
# W 189201 211779 in units of 1e-5
# Husimi 238968 259010 in units of 1e-5
# one-photon analytic comparisons passed
# W 140890 145876 in units of 1e-5
# Husimi 155395 158696 in units of 1e-5
# {"valid": false, "reason": "quarter-turn"}
# Exit 1
# 2026-12-16T10:43:40Z Corrected rotation self-test. Swapping interval contraction order can change enclosure widths, so require overlap for rotated state and exact equality for global phase.
# 2026-12-16T10:43:40Z
# $ python3 -I verify.py --self-test && python3 -I verify.py --example > sample.json && python3 -I -O verify.py sample.json
# rows [[1, [1, 1], 0, 1]]
# W 171655 186344 in units of 1e-5
# Husimi 209133 220939 in units of 1e-5
# rows [[1, 0, 1], [1, 1]]
# W 113153 117510 in units of 1e-5
# Husimi 166079 169828 in units of 1e-5
# rows [[1, 1, 1, [0, 1], 1]]
# W 189201 211779 in units of 1e-5
# Husimi 238968 259010 in units of 1e-5
# one-photon analytic comparisons passed
# W 140890 145876 in units of 1e-5
# Husimi 155395 158696 in units of 1e-5
# reject not certified at supplied grid
# reject not certified at supplied grid
# reject not certified at supplied grid
# reject not certified at supplied grid
# reject zero state
# reject grid
# reject direction
# reject coefficient
# reject row size
# reject coefficient
# reject keys
# PASS 6 positive, vacuum equality and 11 negative cases
# {"valid": true, "claim": "holds", "W": [[1544901342323109881556653522895564546197014373622784011737295325350714259719343397, 900000000000000000000000000000000000000000000000000000000000000000000000000000000], [1677089989106507017661333677099365533123227397944809573737116456070558317131387917, 900000000000000000000000000000000000000000000000000000000000000000000000000000000]], "Husimi": [[188220163026955749954527016497458825443570205015269022752167950058480671044362318618528205920491912385197936626419775229760433956274819527947475321668909949806129, 90000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000], [49711081255128131863152009218543091449905721712713980547595536607564529782730802876985824708959063595428982158215136180599046086676514062000316552145688994578009, 22500000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000]]}
# Exit 0
