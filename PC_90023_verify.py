# SPDX-License-Identifier: Apache-2.0
"""PC-90023, polynomial support functions for width-one bodies in R^3.

Python 3.10+ standard library. Run python3 -I PC_90023_verify.py --self-test, or
python3 -I PC_90023_verify.py --example > input.json and python3 -I PC_90023_verify.py input.json.

Input <=500000 bytes. Exact scalars are integers or strings "p/q", up to
32 digits in each part. Keys:
  terms: list of [i,j,k,c] for the monomials c x^i y^j z^k in f.
         Distinct exponent triples, nonnegative integer powers of total
         degree 1, 3 or 5. h(n) = 1/2 + f(n) on the unit sphere.
  depth: integer from 0 to 10. 12000 Bernstein boxes maximum.
  volume_over_pi: exact claimed V/pi.
  below_meissner: boolean. True additionally requires V < V_M certified
         by rational comparisons. False skips the strict test.

Proof. Odd parity gives the width. The Hessian of the positive-homogeneous
extension of h has radial direction in its kernel and at unit n its
tangential block is the restriction of
 B = Hess f + (1/2 + f - n.grad f) I.
We prove this block PSD by checking tr B - n.Bn >= 0 and n.adj(B)n >= 0.
This proves convexity off the origin along lines. Lines through the origin
have derivative jump h(n)+h(-n)=1, so the extension is convex everywhere.
A finite continuous sublinear function is a compact body's support function.
Positive width excludes a lower-dimensional body.

Use n=p/N with p=(2u,2v,+/-(1-u^2-v^2)), N=1+u^2+v^2. Two unit disks
cover the sphere, and the surrounding squares [-1,1]^2 stay on it.
If d is the maximum input degree, multiply B by C N^d for a common
positive denominator C. Every entry has bidegree <= 2d by Euler's
identity on each monomial. Clear another N^2 from the trace and determinant
tests. The resulting bidegrees are <= 2d+4 and <= 4d+4. Exact tensor
interpolation in Bernstein form, then subdivision, proves both signs
on the squares. Rejection can be inconclusive.

Surface area is the integral of det(Hess_S h + h I) on the sphere, by
the inverse Gauss parametrization h n + grad_S h. The integrated
determinant of Hess_S h equals half the integrated squared gradient:
in two dimensions 2 det = trace^2 - squared Frobenius norm, and integration
by parts commutes the derivatives with Ricci tensor I on the unit sphere.
The cross term integrates to minus the integrated squared gradient.
Hence area = integral(h^2 - |grad_S h|^2/2). For semidefinite cases use
h+epsilon (outer parallel bodies) and continuity as epsilon decreases.
With the width-one Blaschke identity in #561, this gives
 V/pi = 1/6 + 2 E[f^2] - E[|grad f|^2] + E[(n.grad f)^2].
Uniform spherical moments are computed exactly by separating the radial
part of a standard Gaussian. To require V < V_M, use
 V_M/pi = 2/3 - sqrt(3/8) sum_j (-1/2)^j/(2j+1)
from arccos(1/3)=2 atan(1/sqrt(2)). The even partial sum is an upper
bound for the series. Compare squares with the required positive sign.

This is an instance verifier, not a global extremality test.
Problem and identities https://github.com/OpenRSI-Foundation/physics-commons/issues/561
Related lower-bound work https://github.com/OpenRSI-Foundation/physics-commons/issues/1371
"""
from math import comb, lcm, prod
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


def dot(v,w):
    return sum(a*b for a,b in zip(v,w))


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



def moment(e):
    if any(i%2 for i in e):
        return F(0)
    return F(prod(prod(range(1,i,2)) for i in e),prod(range(1,sum(e)+2,2)))


def volume(terms):
    total = F(1,6)
    for e,x in terms.items():
        for f,y in terms.items():
            g = tuple(a+b for a,b in zip(e,f))
            t = moment(g)*(2+sum(e)*sum(f))
            for i in range(3):
                if e[i] and f[i]:
                    t -= e[i]*f[i]*moment(g[:i]+(g[i]-2,)+g[i+1:])
            total += x*y*t
    return total


def signed_tests(terms,d,C,X,Y,K,sign):
    # Chart evaluated at (X/K,Y/K). Use integer p,N with n=p/N.
    p = (2*X*K,2*Y*K,sign*(K*K-X*X-Y*Y))
    N = K*K+X*X+Y*Y
    h = C//2*N**d
    B = [[0]*3 for _ in range(3)]
    for e,c in terms.items():
        D = sum(e)
        if D==1:
            continue
        h += (1-D)*c*N**(d-D)*prod(x**k for x,k in zip(p,e))
        for i in range(3):
            for j in range(i,3):
                mult = e[i]*(e[j]-(i==j))
                if mult:
                    B[i][j] += c*mult*N**(d-D+2)*prod(
                        p[t]**(e[t]-(i==t)-(j==t)) for t in range(3))
    a,b,c = (B[i][i]+h for i in range(3))
    x,y,z = B[0][1], B[0][2], B[1][2]
    u,v,w = p
    tr = N*N*(a+b+c)-a*u*u-b*v*v-c*w*w-2*(x*u*v+y*u*w+z*v*w)
    det = ((b*c-z*z)*u*u+(a*c-y*y)*v*v+(a*b-x*x)*w*w
           +2*((y*z-x*c)*u*v+(x*z-y*b)*u*w+(x*y-z*a)*v*w))
    return tr,det


def check(o):
    need(type(o) is dict and set(o)=={"terms","depth","volume_over_pi","below_meissner"},"fields")
    depth = o['depth']
    need(type(depth) is int and 0<=depth<=10, "depth")
    need(type(o["below_meissner"]) is bool, "comparison flag")
    need(type(o['terms']) is list and len(o['terms'])<=34, "terms")
    terms = {}
    for item in o['terms']:
        need(type(item) is list and len(item)==4, "monomial")
        e = tuple(item[:3])
        need(all(type(q) is int and q>=0 for q in e) and sum(e) in (1,3,5), "odd powers")
        need(e not in terms, "repeated term")
        terms[e] = rat(item[3])
    expected = rat(o["volume_over_pi"])
    v = volume(terms)
    need(v==expected and v>0, "volume mismatch")
    if o["below_meissner"]:
        series = sum(F(-1,2)**j/(2*j+1) for j in range(161))
        need(v<F(2,3) and (F(2,3)-v)**2>F(3,8)*series**2, "no certified improvement")
    C = lcm(2,*(x.denominator for x in terms.values()))
    t = {e:int(C*x) for e,x in terms.items()}
    d = max(map(sum,t),default=1)
    boxes = 0
    def prove(a,k):
        nonlocal boxes
        boxes += 1
        need(boxes<=12000,"resource cap")
        if all(min(row)>=0 for row in a):
            return
        need(min(a[i][j] for i in (0,-1) for j in (0,-1))>=0, "negative curvature")
        need(k>0,"inconclusive subdivision")
        for b in split(a):
            for c in split(b):
                prove(c,k-1)

    for sign in (-1,1):
        for idx,n in enumerate((2*d+4,4*d+4)):
            grid = [[signed_tests(t,d,C,2*i-n,2*j-n,n,sign)[idx]
                     for j in range(n+1)] for i in range(n+1)]
            prove(transform(transform(grid)),depth)
    return dict(valid=True,width=1,volume_over_pi=str(v),boxes=boxes,
                below_meissner_certified=o["below_meissner"])


def example():
    return dict(terms=[[0,0,3,"1/5"]],depth=6,volume_over_pi="827/5250",below_meissner=False)


def self_test():
    d = example()
    print(check(d))
    print(check(dict(d, terms=[[1,0,0,7]],volume_over_pi="1/6")))
    print(check(dict(d, terms=d["terms"]+[[1,0,0,"-12/5"]])))
    print(check(dict(d, terms=[[1,1,1,"1/8"],[0,0,5,"1/25"]],volume_over_pi="2282207/13860000")))
    for patch in [dict(terms=[[0,0,2,1]]),dict(volume_over_pi="1/6"),dict(below_meissner=True),
                  dict(terms=d["terms"]*2),dict(depth=True),dict(below_meissner=1),
                  dict(terms=[[0,0,3,"3/10"]],volume_over_pi="767/5250")]:
        reject(dict(d,**patch))
    print("four controls and seven rejections passed")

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


# PC-90023 | Xiang Hao | Suzhou University of Science and Technology
# AI assistance: implementation, tests, verification and documentation by OpenAI Codex.
# A checker for the counterexample route of PC-90023. It accepts odd polynomial perturbations of the constant support 1/2 through degree five, establishes convexity everywhere and recovers the exact volume divided by π. A separate strict flag requires a volume provably below the Meissner value. No such improvement is claimed.
# Odd parity gives the width. For the homogeneous extension, test the trace and determinant of the tangent Hessian on two stereographic charts. Exact tensor Bernstein subdivision certifies their nonnegativity. The integrated Hessian identity on S² and the width-one Blaschke formula reduce volume to rational spherical moments. The optional strict test compares squares against an alternating enclosure for arccos(1/3).
# The program certifies V/π = 827/5250 for h=1/2+z³/5, an arbitrary translation of that fixture, a translated sphere and a mixed cubic/quintic example. For the first body, directly integrating the product of the two radii 1/2−2z³/5 and 1/2+(6z−8z³)/5 also gives 827/5250. Seven negatives include a nonconvex support supplied with its correct formal volume, a false improvement flag and a wrong volume.
# References
# https://github.com/OpenRSI-Foundation/physics-commons/issues/561
# https://github.com/OpenRSI-Foundation/physics-commons/issues/1371
#
# Redacted development and test excerpts (original filename verify.py)
# 2026-12-16T10:37:42Z Read PC-90023 statement from the public Physics Commons catalogue. Part (c) asks for a constant-width competitor with certified volume below the Meissner value.
# 2026-12-16T10:37Z GitHub issue search "PC-90023" located #1371, a general lower-bound submission.
# 2026-12-16T10:38:17Z Read #561, including the volume and area normalization and three branches.
# 2026-12-16T10:41:59Z
# $ python3 -I verify.py --self-test
# Traceback (most recent call last):
#   File "verify.py", line 242, in <module>
#     self_test()
#   File "verify.py", line 221, in self_test
#     print(check(d))
#           ^^^^^^^^
#   File "verify.py", line 210, in check
#     prove(transform(transform(grid)),depth)
#                     ^^^^^^^^^^^^^^^
#   File "verify.py", line 108, in transform
#     return [[dot(row,b) for b in basis(len(row)-1)] for row in zip(*a)]
#              ^^^
# NameError: name 'dot' is not defined
# exit 1
# Added integer dot helper to the interpolation routine.
# 2026-12-16T10:42:10Z
# $ python3 -I verify.py --self-test
# {'valid': True, 'width': 1, 'volume_over_pi': '827/5250', 'boxes': 20, 'below_meissner_certified': False}
# {'valid': True, 'width': 1, 'volume_over_pi': '1/6', 'boxes': 20, 'below_meissner_certified': False}
# {'valid': True, 'width': 1, 'volume_over_pi': '827/5250', 'boxes': 20, 'below_meissner_certified': False}
# {'valid': True, 'width': 1, 'volume_over_pi': '2282207/13860000', 'boxes': 20, 'below_meissner_certified': False}
# four controls and seven rejections passed
# exit 0
# 2026-12-16T10:42:25Z
# $ python3 -c "from fractions import Fraction as F;print(2*(F(1,4)-12*F(1,5)**2*F(1,5)+16*F(1,5)**2*F(1,7))-F(1,3))"
# 827/5250
# 2026-12-16T10:42:25Z
# $ python3 -I verify.py --example > example.json && python3 -I verify.py example.json
# {"valid": true, "width": 1, "volume_over_pi": "827/5250", "boxes": 20, "below_meissner_certified": false}
# $ python3 -IO verify.py --self-test
# {'valid': True, 'width': 1, 'volume_over_pi': '827/5250', 'boxes': 20, 'below_meissner_certified': False}
# {'valid': True, 'width': 1, 'volume_over_pi': '1/6', 'boxes': 20, 'below_meissner_certified': False}
# {'valid': True, 'width': 1, 'volume_over_pi': '827/5250', 'boxes': 20, 'below_meissner_certified': False}
# {'valid': True, 'width': 1, 'volume_over_pi': '2282207/13860000', 'boxes': 20, 'below_meissner_certified': False}
# four controls and seven rejections passed
