# SPDX-License-Identifier: Apache-2.0
"""PC-90036. All-sky squared-sensitivity brackets and calibration guarantees.

Python 3.10+, standard library. Run python3 -I PC_90036_verify.py --self-test,
python3 -I PC_90036_verify.py --example > input.json, python3 -I PC_90036_verify.py input.json.
JSON input <=500000 bytes. Exact numbers are integers or "p/q", up to
32 digits in each part. D lists four physical detector tensors, each
packed as [xx,yy,zz,xy,xz,yz]. nominal = [l,u] and robust = [r,s] are
bounds on m^2, not m. sky is a nonzero rational triple giving a direction
for the nominal upper witness. errors lists four nonnegative rational
bounds on Frobenius perturbations of D. depth = 0..16. A failed test can
mean only that the polynomial test or resources (40000 boxes) fell short.

A symmetric trace-zero singular tensor of squared norm 1/2 has eigenvalues
1/2,0,-1/2. Thus its two nonzero eigendirections give actual orthogonal
arms, including when the arms need irrational coordinates. For unit n,
projecting a tensor onto the polarization plane means projecting both
indices perpendicular to n and removing the transverse trace. The row
Gram entries are tr(Di Dj) - 2 (Di n).(Dj n) + (n.Di n)(n.Dj n)/2.
This matrix has two potentially nonzero eigenvalues. Their sum is the
trace t and product is the sum e of principal two-minors. The smaller
is >= l iff t-2l >= 0 and e-l t+l^2 >= 0. To certify <= u in one
direction it suffices that t <= 2u or e-u t+u^2 <= 0.

Choose the largest coordinate and flip n overall so it is positive.
The other ratios range over signed unit squares. Clearing the positive
denominators gives bidegrees <=4 and <=8. Tensor Lagrange interpolation
on each exact grid recovers Bernstein coefficients with a common positive
scale. Nonnegative coefficients imply nonnegativity everywhere, including
equality on whole faces. Split boxes by de Casteljau at 1/2 as needed.
For any perturbed physical network, pointwise singular values and hence
the sky minimum move at most sqrt(sum(errors_i^2)) by orthogonal projection,
Cauchy-Schwarz and the reverse triangle inequality. The robust interval
checks this bound without floating-point roots. No optimality claim.

Problem and calibration context
https://github.com/OpenRSI-Foundation/physics-commons/issues/726
https://github.com/OpenRSI-Foundation/physics-commons/issues/877
The example below uses the four orthogonal frame tensors orthogonal to
diag(1,1,-2), reproducing the baseline value in #726.
"""
from itertools import product
from math import comb, lcm
from functools import lru_cache

import json
import re
import sys
from fractions import Fraction as F
from copy import deepcopy


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def rat(z):
    need(type(z) in (str, int) and re.fullmatch(r"-?[0-9]{1,32}(/[1-9][0-9]{0,31})?", str(z)), "rational")
    return F(z)


def vector(v, n):
    need(type(v) is list and len(v) == n, "array size")
    return list(map(rat, v))


def reject(d):
    try:
        check(d)
    except ValueError:
        return
    raise RuntimeError("unexpected acceptance")


def dot(v, w):
    return sum(a*b for a,b in zip(v,w))


def physical(v):
    x,y,z,a,b,c = v
    need(x+y+z == 0 and x*y*z + 2*a*b*c - x*c*c - y*b*b - z*a*a == 0,
         "not a trace-free singular tensor")
    need(x*x+y*y+z*z+2*(a*a+b*b+c*c) == F(1,2), "tensor norm")


@lru_cache(None)
def basis(n):
    # j-th cardinal polynomial as product of linear Bernstein factors.
    B = []
    for j in range(n+1):
        p = [F(1)]
        for i in range(n+1):
            if i == j:
                continue
            r = [F(0)]*(len(p)+1)
            for k,v in enumerate(p):
                r[k] -= v * F(i,j-i)
                r[k+1] += v * F(n-i,j-i)
            p = r
        B.append([x/comb(n,k) for k,x in enumerate(p)])
    scale = lcm(*(z.denominator for row in B for z in row))
    return [[int(v*scale) for v in col] for col in zip(*B)]


def transform(a):
    return [[dot(row,b) for b in basis(len(row)-1)] for row in zip(*a)]


def split(a):
    left,right = [],[]
    for col in zip(*a):
        v = list(col)
        p,q = [],[]
        for i in range(len(col)-1,-1,-1):
            p.append(v[0]<<i)
            q.append(v[-1]<<i)
            v = [x+y for x,y in zip(v,v[1:])]
        left.append(p)
        right.append(q[::-1])
    return left,right


def check(d):
    need(type(d) is dict and set(d)=={"D","nominal","robust","sky","errors","depth"}, "keys")
    depth = d["depth"]
    need(type(depth) is int and 0<=depth<=16, "depth")
    l,u = vector(d["nominal"],2)
    r,s = vector(d["robust"],2)
    errors = vector(d["errors"],4)
    need(0<=l<=u and 0<=r<=s and min(errors)>=0, "bound signs")
    e = dot(errors, errors)
    need(r==0 or (l>=e+r and (l-e-r)**2>=4*e*r), "lower calibration")
    need(s>=u+e and (s-u-e)**2>=4*u*e, "upper calibration")
    sky = vector(d["sky"],3)
    need(any(sky),"sky direction")
    need(type(d["D"]) is list and len(d["D"])==4, "four detectors")
    D = [vector(v,6) for v in d["D"]]
    for v in D:
        physical(v)
    scale = lcm(*(x.denominator for v in D for x in v))
    M = [[[x,a,b],[a,y,c],[b,c,z]] for x,y,z,a,b,c in
         ([int(w*scale) for w in v] for v in D)]
    H = [[dot(sum(A,[]),sum(B,[])) for B in M] for A in M]

    def signs(v,z):
        N = dot(v,v)
        w = [[dot(row,v) for row in A] for A in M]
        p = [dot(a,v) for a in w]
        den = 2*N*N*scale**2
        def g(i,j):
            return 2*N*N*H[i][j] - 4*N*dot(w[i],w[j]) + p[i]*p[j]
        b = [g(i,i) for i in range(4)]
        t = sum(b)
        e2 = sum(b[i]*b[j]-g(i,j)**2 for i in range(4) for j in range(i))
        h,k = z.numerator*den,z.denominator
        return k*t-2*h, k*k*e2-h*k*t+h*h

    need(min(signs(sky,u))<=0, "upper witness")
    boxes = 0
    def prove(a,k):
        nonlocal boxes
        boxes += 1
        need(boxes<=40000, "box budget")
        if all(min(row)>=0 for row in a):
            return
        need(min(a[i][j] for i in (0,-1) for j in (0,-1))>=0, "violating direction")
        need(k>0, "subdivision inconclusive")
        for b in split(a):
            for c in split(b):
                prove(c,k-1)

    for axis,a,b in product(range(3),(-1,1),(-1,1)):
        for idx,n in enumerate((4,8)):
            grid = []
            for i in range(n+1):
                row = []
                for j in range(n+1):
                    v = [a*i,b*j]
                    v.insert(axis,n)
                    row.append(signs(v,l)[idx])
                grid.append(row)
            prove(transform(transform(grid)),depth)
    return dict(valid=True, nominal_squared=[str(l),str(u)], robust_squared=[str(r),str(s)], boxes=boxes)


def example():
    h = "1/2"
    return dict(D=[[h,"-1/2",0,0,0,0],[0,0,0,h,0,0],[0,0,0,0,h,0],[0,0,0,0,0,h]],
                nominal=["1/8","1/8"],robust=["3/25","13/100"],
                errors=["1/400"]*4,sky=[1,0,0],depth=10)


def self_test():
    d = example()
    print(check(d))
    a = deepcopy(d)
    # Exact rational rotation in xy by (3,4)/5, and a sign flip on detector 3.
    a["D"] = [["-7/50","7/50",0,"12/25",0,0],["-12/25","12/25",0,"-7/50",0,0],
              [0,0,0,0,"-3/10","-2/5"],[0,0,0,0,"-2/5","3/10"]]
    print(check(a))
    for patch in [dict(sky=[0,0,1]),dict(nominal=["1/8","124999/1000000"]),
                  dict(nominal=["126/1000","127/1000"]),dict(errors=["1/100"]*4),
                  dict(robust=["1219/10000","1/5"]),dict(robust=[0,"128/1000"]),
                  dict(D=[d["D"][0]]*4),dict(sky=[0,0,0]),dict(depth=True),
                  dict(D=[[1,-1,0,0,0,0]]*4),dict(depth=0.5)]:
        reject(dict(d,**patch))
    print("2 networks and 11 rejection tests passed")

def unique(pairs):
    d = dict(pairs)
    need(len(d) == len(pairs), "duplicate key")
    return d


if __name__ == "__main__":
    try:
        need(len(sys.argv) == 2, "expected --example, --self-test or a JSON file")
        path = sys.argv[1]
        if path == "--self-test":
            self_test()
        elif path == "--example":
            print(json.dumps(example()))
        else:
            with open(path, "rb") as f:
                raw = f.read(500001)
            need(len(raw) <= 500000, "size limit")
            print(json.dumps(check(json.loads(raw, object_pairs_hook=unique))))
    except (OSError, ArithmeticError, TypeError, ValueError, RecursionError) as exc:
        print(json.dumps(dict(valid=False, reason=str(exc)[:140])))
        sys.exit(1)


# PC-90036 | Xiang Hao | Suzhou University of Science and Technology
# AI assistance: implementation, tests, verification and documentation by OpenAI Codex.
# For arbitrary submitted physical tensor quadruples, the checker certifies lower and upper bounds on squared sensitivity over the full sky and a uniform calibration envelope. In a replay on the published #877 network it verifies 0.406951 ≤ m ≤ 0.4069514. Independent detector-tensor Frobenius errors ≤ 1/10000 give 0.406751 ≤ m ≤ 0.4071514. These bounds are network-specific and make no global optimality claim.
# The trace, determinant and squared norm certify the physical tensor spectrum. A polarization-basis-free projected Gram formula reduces the lower bound to two homogeneous inequalities on twelve signed sky charts. Exact Bernstein subdivision proves nonnegativity. A submitted ray witnesses the upper bound. A projection and singular-value estimate propagates four independent calibration tolerances. Inconclusive subdivisions reject the certificate.
# The self-test establishes the exact squared baseline 1/8, a rationally rotated frame, and eleven rejection controls. To reproduce the additional 2272-box test, pack each detectors_rational D in #877 in xx, yy, zz, xy, xz, yz order. Use sky [124531589,286110306,102165218], depth 16, and the squared endpoints of the stated bounds, with errors 1/10000 each. SciPy was used only to suggest a trial direction. All certification uses standard-library integer and rational arithmetic.
# References
# https://github.com/OpenRSI-Foundation/physics-commons/issues/726
# https://github.com/OpenRSI-Foundation/physics-commons/issues/877
# https://github.com/xiaohuang-6/pc-90036-four-detector-maximin/blob/e406edb939eb7031239597d9db28e30fd7d2036e/submission/certificate.json
#
# Redacted development and test excerpts (original filename verify.py)
# 2026-12-16T10:37:42Z Read public PC-90036 statement in the Physics Commons catalogue, confirming unit-Frobenius polarization normalization for four detectors.
# 2026-12-16T10:37Z GitHub issue search "PC-90036" in titles returned #1172, #932, #960 and #877.
# 2026-12-16T10:38:09Z Retrieved proposal #726 and #877. The former gives the 1/(2 sqrt(2)) control. The latter includes Bernstein tests on a symmetric network.
# 2026-12-16T10:38Z Checked #877's certificate format at e406edb939eb7031239597d9db28e30fd7d2036e. The new implementation uses arbitrary physical tensor quadruples, independent calibration error bounds, a pointwise upper witness and a candidate lower bound including equality.
# 2026-12-16T10:39:42Z
# $ python3 -I verify.py --self-test
# {'valid': True, 'nominal_squared': ['1/8', '1/8'], 'robust_squared': ['3/25', '13/100'], 'boxes': 24}
# {'valid': True, 'nominal_squared': ['1/8', '1/8'], 'robust_squared': ['3/25', '13/100'], 'boxes': 24}
# 2 networks and 11 rejection tests passed
# exit 0
# 2026-12-16T10:40:00Z
# Mapped D in certificate.json from #877 to xx, yy, zz, xy, xz, yz. Test l=(406951/10^6)^2, u=1 and depth=16, zero perturbations.
# $ python3 -I verify.py control.json
# {"valid": true, "nominal_squared": ["165609116401/1000000000000", "1"], "robust_squared": ["0", "1"], "boxes": 2272}
# 2026-12-16T10:40:38Z
# Trial using scipy.optimize.minimize with 36 seeded starting positions (seed 43) for #877, rounded sky [124531589,286110306,102165218]. Best heuristic among these runs 0.40695136546539484. Adjacent 1e-7 candidate brackets failed to certify.
# At upper end 4069514/10^7 and zero errors, lower 4069512/10^7 passed 2728 boxes, 4069513/10^7 rejected. Rechecked with published lower only and nonzero calibration bounds:
# $ python3 -I verify.py bracket.json
# {"valid": true, "nominal_squared": ["165609116401/1000000000000", "4140236049049/25000000000000"], "robust_squared": ["165446376001/1000000000000", "4144306563049/25000000000000"], "boxes": 2272}
# 2026-12-16T10:40:50Z
# $ python3 -I verify.py --example > example.json && python3 -I verify.py example.json
# {"valid": true, "nominal_squared": ["1/8", "1/8"], "robust_squared": ["3/25", "13/100"], "boxes": 24}
# $ python3 -IO verify.py --self-test
# {'valid': True, 'nominal_squared': ['1/8', '1/8'], 'robust_squared': ['3/25', '13/100'], 'boxes': 24}
# {'valid': True, 'nominal_squared': ['1/8', '1/8'], 'robust_squared': ['3/25', '13/100'], 'boxes': 24}
# 2 networks and 11 rejection tests passed
