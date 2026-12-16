# SPDX-License-Identifier: Apache-2.0
"""PC-90047. Exact upper certificates against every qutrit projective simulator.

Python 3.11+ standard library. Run python3 -I PC_90047_verify.py --self-test or
python3 -I PC_90047_verify.py --example > certificate.json
python3 -I PC_90047_verify.py certificate.json

JSON keys: E, W, dual, upper. E and W have the same length n from 3
through 18. E is any submitted qutrit POVM, W a list of Hermitian scores.
dual contains one Hermitian envelope per three-element set of outcomes
in lexicographic order (0,1,2),(0,1,3),... . Each matrix is a list of
three rows of three entries. An entry [a,b] means a + b sqrt(-3), or
supply a for b=0. Scalars are integers or strings "p/q" with positive
denominators, up to 80 digits per integer. upper is a rational in [0,1).
Files are limited to 5 MB. Arithmetic uses only exact fractions.
The example is an upper enclosure for the known Hesse benchmark. It is
NOT a counterexample. A true beats_Hesse flag, in contrast, would prove
a strict improvement over the proposed Hesse threshold.

Why the test works. Write B(E)=sum tr(W_i E_i). Each deterministic
qutrit PVM has at most three nonzero projections. Extend their labels to
a triple T, allowing zero projections. If Y_T >= W_i for i in T, then
B(P) <= tr(Y_T), by positivity of tr((Y_T-W_i)P_i) termwise. Taking
the largest such trace handles the convex hull of PVMs, also stochastic
postprocessings by convexity. No common envelope across all labels is
needed. B(D_v(E)) = b0 + v (b1-b0). Check b1 > cap >= b0, and require
(cap-b0)/(b1-b0) <= upper. This proves v*(E) <= upper. It also gives
v_3 <= upper. Failure of this sufficient SDP-style dual test gives no
converse. Compare the derived rational bound with the proposed value by
x=3v-1/2. The unique root above 1 of x^3-3x-1 is 2 cos(pi/9).

The positive control constructs all 84 envelopes algebraically. For
linearly dependent Hesse triples, 2S/3 is a projector, S=sum W_i on T.
For other triples the quadratic in S approximates a scaled square root.
Its quality and the special Hesse geometry are never assumed. All 252
semidefinite inequalities, including null pivots, are tested directly.

Problem, normalization and known benchmark:
https://github.com/OpenRSI-Foundation/physics-commons/issues/824
Related lower bounds and reducible case:
https://github.com/OpenRSI-Foundation/physics-commons/issues/1215
https://github.com/OpenRSI-Foundation/physics-commons/issues/1221
"""
from fractions import Fraction as Q
from itertools import combinations
import json
import re
import sys


def need(p,s):
    if not p:
        raise ValueError(s)


def rational(x):
    need(type(x) in (int,str) and
         re.fullmatch(r'-?[0-9]{1,80}(/[1-9][0-9]{0,79})?', str(x)), 'rational')
    return Q(x)


def scalar(x):
    if type(x) is list:
        need(len(x)==2,'entry')
        return rational(x[0]),rational(x[1])
    return rational(x),Q(0)


def dim(x,n):
    need(type(x) is list and len(x)==n,'array length')
    return x


def add(x,y):
    return x[0]+y[0], x[1]+y[1]


def mul(x,y):
    a,b=x
    c,d=y
    return a*c-3*b*d,a*d+b*c


def bar(x):
    return x[0],-x[1]


def herm(M):
    A=[[scalar(k) for k in dim(row,3)] for row in dim(M,3)]
    need(all(A[i][j]==bar(A[j][i]) for i in R for j in R),'non-Hermitian')
    return A


R=range(3)
I=[[(Q(i==j),Q(0)) for j in R] for i in R]


def scale(s,A):
    return [[(s*a,s*b) for a,b in row] for row in A]


def plus(A,B):
    return [[add(A[i][j],B[i][j]) for j in R] for i in R]


def tr(A):
    return sum(A[i][i][0] for i in R)


def matrix_product(A,B):
    C=scale(0,I)
    for k in R:
        for i in R:
            for j in R:
                C[i][j]=add(C[i][j],mul(A[i][k],B[k][j]))
    return C


def psd(A, message):
    # The matrix is already known Hermitian. Fraction pivots on the real axis.
    H=[r.copy() for r in A]
    for i in R:
        d=H[i][i][0]
        need(d>=0,message)
        if not d:
            need(all(v==(0,0) for v in H[i][i:]),message)
            continue
        for j in range(i+1,3):
            for k in range(i+1,3):
                a,b=mul(H[j][i],H[i][k])
                H[j][k]=add(H[j][k],(-a/d,-b/d))


def below_hesse(v):
    x=3*v-Q(1,2)
    return x<=1 or x**3-3*x-1<0


def check(d):
    need(type(d) is dict and set(d)=={'E','W','dual','upper'},'keys')
    need(type(d['E']) is list and 3<=len(d['E'])<=18,'outcomes')
    n=len(d['E'])
    upper=rational(d['upper'])
    need(0<=upper<1,'claimed threshold')
    E=list(map(herm,d['E']))
    W=list(map(herm,dim(d['W'],n)))
    total=scale(0,I)
    for F in E:
        psd(F,'negative effect')
        total=plus(total,F)
    need(total==I,'normalization')
    cap=None
    count=n*(n-1)*(n-2)//6
    for triple,raw in zip(combinations(range(n),3),dim(d['dual'],count)):
        Y=herm(raw)
        for j in triple:
            psd(plus(Y,scale(-1,W[j])),'dual infeasible')
        cap=tr(Y) if cap is None else max(cap,tr(Y))
    b0=sum(tr(F)*tr(H)/3 for F,H in zip(E,W))
    b1=sum(tr(matrix_product(F,H)) for F,H in zip(E,W))
    need(b1>cap>=b0,'no strict separation at v=1')
    v=(cap-b0)/(b1-b0)
    need(v<=upper,'overstated exclusion')
    return {'valid':True,'triples':count,'noise_score':str(b0),'POVM_score':str(b1),
            'PVM_cap':str(cap),'visibility_upper':str(v),'beats_Hesse':below_hesse(v)}


def out(A):
    return [[[str(a),str(b)] for a,b in row] for row in A]


def example():
    omega=(Q(-1,2),Q(1,2))
    one=(Q(1),Q(0))
    W=[]
    for j in R:
        for w in [one,omega,bar(omega)]:
            v=[(Q(0),Q(0)),one,(-w[0],-w[1])]
            v=v[-j:]+v[:-j]
            W.append(scale(Q(1,2),[[mul(u,bar(t)) for t in v] for u in v]))
    Y=[]
    a,b,c=[Q(i,10**24) for i in (263287229089798971711512,
                                  830329283704289664114926,
                                 -154353935703938087868193)]
    for X,U,V in combinations(W,3):
        S=plus(plus(X,U),V)
        T=matrix_product(S,S)
        if T==scale(Q(3,2),S):
            Y.append(scale(Q(2,3),S))
        else:
            Y.append(plus(scale(a,I),plus(scale(b,S),scale(c,T))))
    return dict(E=[out(scale(Q(1,3),P)) for P in W], W=list(map(out,W)),
                dual=list(map(out,Y)),upper='793128413857272256037/1000000000000000000000')


def test():
    from copy import deepcopy
    d=example()
    r=check(d)
    print(r)
    need(r['noise_score']=='1' and r['POVM_score']=='3'
         and not r['beats_Hesse'],'calibration')
    need(below_hesse(Q(793128413857272256036,10**21)), 'lower side')
    x=deepcopy(d)
    x['E']=[out(plus(scale(Q(99,100),herm(F)),scale(Q(1,900),I))) for F in d['E']]
    x['upper']='81/100'
    print('noisy fixture',check(x))
    y=deepcopy(d)
    # A duplicate label has half the old effect. Old duals apply to any
    # triple with the corresponding original labels (padded if needed).
    N=dict(zip(combinations(range(9),3),d['dual']))
    y['E'][0]=out(scale(Q(1,2),herm(y['E'][0])))
    y['E'].append(y['E'][0])
    y['W'].append(y['W'][0])
    y['dual']=[]
    for t in combinations(range(10),3):
        orig={j%9 for j in t}
        p=next(k for k in N if orig.issubset(k))
        y['dual'].append(N[p])
    need(check(y)['visibility_upper']==r['visibility_upper'],'split')
    bad=[dict(d,upper='793128413857272256036/1000000000000000000000'),
         dict(d,upper=0.9),dict(d,upper=True),dict(d,dual=d['dual'][:-1]),
         dict(d,W=d['W'][:-1]),dict(d,W=[out(scale(0,I))]*9)]
    def replace(key,i,v):
        old=deepcopy(d)
        old[key][i]=v
        bad.append(old)
    replace('dual',0,out(scale(0,I)))
    replace('dual',1,out(plus(herm(d['dual'][1]),scale(-Q(1,10**20),I))))
    replace('E',0,out(scale(-1,herm(d['E'][0]))))
    replace('E',0,out(scale(0,I)))
    h=deepcopy(d['W'][0])
    h[0][1]=[0,1]
    replace('W',0,h)
    a=deepcopy(d['E'][0])
    a[0][1]=a[1][0]='1/10000000000000000000000000'
    replace('E',0,a)
    for x in bad:
        try:
            check(x)
        except ValueError as e:
            print('reject',e)
            continue
        raise ValueError('false acceptance')
    print('PASS 3 positives,',len(bad),'negatives')


def unique(p):
    d=dict(p)
    need(len(p)==len(d),'duplicate key')
    return d


if __name__=='__main__':
    try:
        need(len(sys.argv)==2,'use --self-test, --example or file')
        if sys.argv[1]=='--example':
            print(json.dumps(example()))
        elif sys.argv[1]=='--self-test':
            test()
        else:
            with open(sys.argv[1],'rb') as f:
                b=f.read(5000001)
            need(len(b)<=5000000,'file limit')
            print(json.dumps(check(json.loads(b,object_pairs_hook=unique))))
    except (TypeError,ValueError,RecursionError,OSError,OverflowError) as e:
        print(json.dumps(dict(valid=False,reason=str(e)[:200])))
        sys.exit(1)


# PC-90047 | Xiang Hao | Suzhou University of Science and Technology
# AI assistance: implementation, tests, verification and documentation by OpenAI Codex.
# An exact upper-bound checker for arbitrary submitted qutrit POVMs with 3 to 18 outputs over Q(√−3). It bounds the individual visibility and v₃, and uses a cubic sign test to decide whether the certified upper bound would refute the proposed Hesse threshold. The Hesse regression encloses the known threshold from above to within 10^−21. No strict improvement or new record is claimed.
# Assign a Hermitian score to each label and a separate matrix envelope to every triple of labels. Each deterministic PVM is supported on at most three labels, so domination in semidefinite order bounds its score by the maximum envelope trace, also after convex mixing and postprocessing. The program certifies every comparison and the affine noisy score by rational field arithmetic. A rejected witness does not establish simulability.
# The Hesse control yields 84 triples, 252 exact PSD comparisons, noise score 1, POVM score 3 and visibility upper bound 3172513655429089024144891/4000000000000000000000000. The exact cubic test places it above the candidate. A noisy POVM and a ten-label split also pass. Twelve negatives include omission of one triple, a slightly undercut envelope, a null-pivot perturbation, a non-Hermitian score and a threshold overclaim.
# References
# https://github.com/OpenRSI-Foundation/physics-commons/issues/824 and https://github.com/OpenRSI-Foundation/physics-commons/issues/1215 and https://github.com/OpenRSI-Foundation/physics-commons/issues/1221
#
# Redacted development and test excerpts (original filename verify.py)
# UTC 2026-12-16
# 10:37:31 Read Commons public catalog, PC-90047, research_frontier.
# 10:37:31–10:38:02 Queried GitHub issues for PC-90047 in titles
# #1379 [Challenge] PC-90047: Restore the qutrit-only title agreed during the Hesse SIC split
# #1215 [PC-90047] Solution: Unrestricted qutrit projective simulability lower bound v_3 >= 179/250 (0.716)
# #1221 [PC-90047] Solution: Exact worst-case visibility and equality classification for all reducible qutrit POVMs
# 10:38:02 Retrieved problem #824 from GitHub. A finite POVM on ℂᵈ is a tuple E=(E₁,…,Eₙ) of positive semidefinite operators with ∑ₐEₐ=I_d. It is projective-simulable without an…
# 2026-12-16T10:40:19Z
# $ python3 - <<'PY'
# import sympy as s
# w=(-1+s.I*s.sqrt(3))/2
# vv=[s.Matrix([0,1,-1]),s.Matrix([-1,0,1]),s.Matrix([-w,0,1])]
# S=s.simplify(sum([a*a.H/2 for a in vv],s.zeros(3)))
# x=s.Symbol('x')
# g=s.simplify(S.charpoly(x).as_expr())
# print(g);r=s.nroots(g,n=35)
# print(r);c=sum(a**s.Rational(1,2) for a in r)/3
# print(c,3*c*c)
# a=s.Matrix([[1,t,t*t] for t in r]).inv()*s.Matrix([c*t**s.Rational(1,2) for t in r])
# print(a)
# PY
#
# x**3 - 3*x**2 + 9*x/4 - 3/8
# [0.23395555688102196479760734944458333, 0.82635182233306965114828337323068520, 1.9396926207859083840541092773247315]
# 0.92848565376002525719501353249533420 2.5862568277145445120721457030996420
# Matrix([[0.26328722908979897171141156612715639], [0.83032928370428966411492583726514399], [-0.15435393570393808786819255712827982]])
# Exit 0
# 2026-12-16T10:41:22Z
# $ python3 -I verify.py --self-test
# {'valid': True, 'triples': 84, 'noise_score': '1', 'POVM_score': '3', 'PVM_cap': '5172513655429089024144891/2000000000000000000000000', 'visibility_upper': '3172513655429089024144891/4000000000000000000000000', 'beats_Hesse': False}
# noisy fixture {'valid': True, 'triples': 84, 'noise_score': '1', 'POVM_score': '149/50', 'PVM_cap': '5172513655429089024144891/2000000000000000000000000', 'visibility_upper': '3172513655429089024144891/3960000000000000000000000', 'beats_Hesse': False}
# reject overstated exclusion
# reject rational
# reject rational
# reject array length
# reject array length
# reject no strict separation at v=1
# reject dual infeasible
# reject dual infeasible
# reject negative effect
# reject normalization
# reject non-Hermitian
# reject negative effect
# PASS 3 positives, 12 negatives
# Exit 0
# 2026-12-16T10:41:37Z
# $ python3 -I verify.py --example > sample.json && python3 -I -O verify.py sample.json
# {"valid": true, "triples": 84, "noise_score": "1", "POVM_score": "3", "PVM_cap": "5172513655429089024144891/2000000000000000000000000", "visibility_upper": "3172513655429089024144891/4000000000000000000000000", "beats_Hesse": false}
# Exit 0
