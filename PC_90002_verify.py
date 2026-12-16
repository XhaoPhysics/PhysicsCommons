# SPDX-License-Identifier: Apache-2.0
"""PC-90002 | Exact SIC lines with optional displaced Zauner symmetry.

python3 -I PC_90002_verify.py --self-test
python3 -I PC_90002_verify.py --example > certificate.json
python3 -I PC_90002_verify.py certificate.json
Python 3.11+, no dependencies. Exit 0 for acceptance, 1 for rejection.
Rejection is inconclusive. Only the given dimension is certified. This
does not establish novelty, infinitely many dimensions or a global proof.

JSON schema. Common fields are d (2..96), f (ascending integer coefficients
of a monic polynomial of degree n=1..128), bracket [L,R] (integer endpoints
with L<R and strict sign change). Choose any real root t in this interval.
Reducible f is allowed. All checks must hold modulo the full polynomial.
Each complex entry is a pair [A,B] representing A(t)+i B(t), with A,B
integer polynomials of degree <n in ascending order, padded implicitly,
each with at least one coefficient. An integer abbreviates a constant
polynomial or a purely real constant entry. Every length-d vector must
have a real or imaginary component that is a nonzero constant. Rescale
projectively to enforce this and clear denominators. No unit norm needed.

Supply exactly one of
  lines: list of d^2 vectors, no covariance required (d<=16), or
  fiducial: one vector v, specifying the Weyl-Heisenberg orbit.
Only the second mode may add an optional object zauner with fields
  tau: complex numerator, denominator: positive integer, shift: [a,b]
where tau/denominator denotes a unit phase u for which u^2 is a primitive
dth root and u^(d^2)=1. Both shifts are in 0..d-1. The requested symmetry
is X^a Z^b U, U[j,k] = u^(j*j+2*j*k)/sqrt(d), X|k>=|k+1 mod d>,
Z|k>=u^(2k)|k>. The eigenvalue is free. Without this option no Clifford
symmetry is certified. Additional input limits are 4 MB, integers of at
most 128 bits, d^3 n^2 <= 150000000 in orbit mode or d^5 n^2 <= 40000000
in line mode. Powers of the phase numerator have a 4096-bit coefficient
cap. These size checks are not a resource sandbox.

Justification. Evaluation at a real root gives a conjugation-preserving
map from Z[i,t]/(f) to C. No division by polynomial classes is used.
For an arbitrary list we check (d+1)|<v,w>|^2 = ||v||^2 ||w||^2 directly.
For an orbit, set s_j = conj(v[j+h]) v[j] and C_l = sum_j conj(s_j)s[j+l]
with indices modulo d. Its discrete Fourier transform is the squared
modulus of the transform of s, hence the squared displacement overlaps
for shift h. The latter must equal ||v||^4 at (h,k)=(0,0) and ||v||^4/(d+1)
elsewhere. Fourier inversion gives the equivalent identities
    (d+1) C_l = ||v||^4 ([l=0]+[h=0]).
Every pair of distinct orbit labels differs by a nonidentity displacement
up to phase. In both modes this proves there are d^2 equivalent-norm
lines after normalization with the required angles. Their unit projectors
sum to d I since the squared Hilbert-Schmidt distance to d I is then zero.

The optional symmetry is checked independently of the overlaps. Exact
sums of all nonconstant characters enforce primitivity. The rows of U are
orthonormal by Fourier orthogonality. The chirp is periodic by u^(d^2)=1
and u^(2d)=1. Direct substitution gives U X U*=Z and U Z U*=u X^-1 Z^-1.
Thus conjugation cycles X, Z and u X^-1 Z^-1. U^3 commutes with both X,Z
so is scalar (diagonal and shift invariant). Displacement conjugation adds
only phases to Weyl operators. On labels U acts by F=((0,-1),(1,-1)), so
I+F+F^2=0 implies (X^a Z^b U)^3 is also scalar. F is nonidentity for d>=2.
A global rephasing therefore gives order exactly three. Collinearity is
tested at a nonzero pivot. Unitarity guarantees a nonzero eigenvalue.
"""
import copy
import json
import sys


def need(condition, error):
    if not condition:
        raise ValueError(error)


def num(x):
    need(type(x) is int and abs(x).bit_length() <= 128, "bounded integer")
    return x


def seq(x, count):
    need(type(x) is list and len(x) == count, "array size")
    return x


def keys(x, names):
    need(type(x) is dict and set(x) == set(names.split()), "fields")


def distinct(pairs):
    need(len(dict(pairs)) == len(pairs), "duplicate field")
    return dict(pairs)


def decode(raw):
    need(len(raw) <= 4_000_000, "size")
    return json.loads(raw, object_pairs_hook=distinct)


def verify(cert):
    need(type(cert) is dict, "object")
    direct = "lines" in cert
    symmetry = "zauner" in cert
    keys(cert, "d f bracket " + ("lines" if direct else
         "fiducial zauner" if symmetry else "fiducial"))
    d = num(cert["d"])
    need(2 <= d <= (16 if direct else 96), "dimension")
    f = cert["f"]
    need(type(f) is list and 2 <= len(f) <= 129, "degree")
    f = tuple(map(num, f))
    n = len(f)-1
    need(f[-1] == 1, "monic polynomial")
    need((d**5*n*n <= 40_000_000 if direct else d**3*n*n <= 150_000_000),
         "work bound")

    def eval_f(t):
        val = 0
        for c in reversed(f):
            val = t*val+c
        return val

    L, R = map(num, seq(cert["bracket"], 2))
    need(L < R and eval_f(L)*eval_f(R) < 0, "real root bracket")
    zero = (0,)*n
    nonzero = [(i,c) for i,c in enumerate(f[:-1]) if c]

    def poly(a):
        if type(a) is int:
            a = [a]
        need(type(a) is list and 1 <= len(a) <= n, "polynomial")
        return tuple(map(num,a)) + (0,)*(n-len(a))

    def scalar(z):
        if type(z) is int:
            z = [z,0]
        return tuple(map(poly,seq(z,2)))

    def plus(x,y):
        return tuple(a+b for a,b in zip(x,y))

    def minus(x,y):
        return tuple(a-b for a,b in zip(x,y))

    def prod(x,y):
        if x == zero or y == zero:
            return zero
        z = [0]*(2*n-1)
        for j,b in enumerate(y):
            if b:
                for k,a in enumerate(x):
                    z[j+k] += b*a
        for m in range(2*n-2,n-1,-1):
            if z[m]:
                for j,b in nonzero:
                    z[m-n+j] -= z[m]*b
        return tuple(z[:n])

    def scale(x,k):
        return tuple(tuple(k*a for a in row) for row in x)

    def mul(x,y):
        r,i = x
        s,j = y
        return minus(prod(r,s),prod(i,j)), plus(prod(r,j),prod(i,s))

    def bar(x):
        return x[0],tuple(-a for a in x[1])

    def total(it):
        r = i = zero
        for s,j in it:
            r,i = plus(r,s),plus(i,j)
        return r,i

    def inner(x,y):
        return total(mul(bar(a),b) for a,b in zip(x,y))

    def vector(row):
        v = list(map(scalar,seq(row,d)))
        for i,x in enumerate(v):
            if any(r[0] and not any(r[1:]) for r in x):
                return v,i
        raise ValueError("no constant pivot")

    if direct:
        rows = [vector(row)[0] for row in seq(cert["lines"],d*d)]
        norms = [inner(row,row) for row in rows]
        for i,v in enumerate(rows):
            for j in range(i):
                h = inner(v,rows[j])
                need(scale(mul(bar(h),h),d+1) == mul(norms[i],norms[j]),
                     "pairwise overlap")
        return dict(valid=True,d=d,mode="lines",pairs=d*d*(d*d-1)//2)

    v,pivot = vector(cert["fiducial"])
    norm = inner(v,v)
    square = mul(norm,norm)
    for h in range(d):
        s = [mul(bar(v[(j+h)%d]),v[j]) for j in range(d)]
        for ell in range(d):
            C = inner(s,s[ell:]+s[:ell])
            need(scale(C,d+1) == scale(square,(ell == 0)+(h == 0)),
                 "orbit autocorrelation")
    if symmetry:
        opt = cert["zauner"]
        keys(opt,"tau denominator shift")
        P,D = scalar(opt["tau"]),num(opt["denominator"])
        a,b = map(num,seq(opt["shift"],2))
        need(0 <= a < d and 0 <= b < d, "shift")
        one, nil = scalar(1),scalar(0)
        need(D > 0 and mul(P,bar(P)) == scale(one,D*D), "unit phase")
        # Common denominator D^(2d) for all powers, including u^0 and u^(2d).
        powers = [one]
        for k in range(2*d):
            t = mul(powers[-1],P)
            need(all(abs(c).bit_length() <= 4096 for row in t for c in row),
                 "power size")
            powers.append(t)
        z = [scale(p,D**(2*d-k)) for k,p in enumerate(powers)]
        need(z[-1] == z[0] and z[d*d % (2*d)] == z[0], "phase periodicity")
        for h in range(1,d):
            need(total(z[2*(j*h % d)] for j in range(d)) == nil,
                 "nonprimitive phase square")
        out = []
        for j in range(d):
            r = (j-a) % d
            out.append(total(mul(z[(r*r + 2*r*(k+b)) % (2*d)],v[k])
                             for k in range(d)))
        need(all(mul(out[j],v[pivot]) == mul(v[j],out[pivot])
                 for j in range(d)), "not an eigenline")
    return dict(valid=True,d=d,mode="orbit",displacements=d*d-1,
                order_three_certified=symmetry)


def example():
    # t=sqrt(2)+2*sqrt(1+sqrt(5)/2). With a=1+sqrt(2), B=-(a+i)/2
    # and z=B*(1+i)*sqrt(1+sqrt(5)/2), the vector is 256*(1,B+z,i*a,B-z).
    # The verifier uses only the polynomial data below.
    u = [0,-192,0,160,0,-64,0,3]
    return dict(d=4, f=[256,0,-256,0,112,0,-24,0,1],bracket=[4,5],
                fiducial=[256,
                          [[384,192,-288,-160,88,64,-4,-3],
                           [384,-320,-288,160,88,-64,-4,3]],
                          [0,[256,-384,0,320,0,-128,0,6]],
                          [[-640,192,288,-160,-88,64,4,-3],
                           [-640,320,288,-160,-88,64,4,-3]]],
                zauner=dict(tau=[u,u],denominator=256,shift=[0,0]))


def tests():
    def check(c):
        res = verify(decode(json.dumps(c)))
        print(res)
        return res

    v = example()
    check(v)
    p = dict(d=2,f=[-3,0,1],bracket=[1,2],
             fiducial=[[[1,1],0],[1,1]],
             zauner=dict(tau=[0,1],denominator=1,shift=[0,0]))
    check(p)
    q = dict(d=3,f=[-3,0,1],bracket=[1,2],fiducial=[0,1,-1],
             zauner=dict(tau=[-1,[0,-1]],denominator=2,shift=[0,0]))
    check(q)
    # An X translation conjugates U to X Z^-1 U.
    check(dict(q,fiducial=[-1,0,1],zauner=dict(q["zauner"],shift=[1,2])))
    k = dict(q)
    del k["zauner"]
    k.update(f=[0,1],bracket=[-1,1])
    need(not check(k)["order_three_certified"], "unrequested symmetry")
    # Nine qutrit lines with arbitrary independent projective scales.
    lines = []
    for z in [-2,[1,[0,1]],[1,[0,-1]]]:
        for j in range(3):
            row = [0,2,z]
            lines.append(row[j:]+row[:j])
    lines[0] = [0,-5,5]
    H = dict(d=3,f=q["f"],bracket=q["bracket"],lines=lines)
    need(check(H)["pairs"] == 36, "pair count")
    # A reducible polynomial and no explicit cyclotomic coordinates.
    check(dict(k,f=[0,1,0,1]))

    def reject(c, reason):
        try:
            verify(c)
        except ValueError as e:
            need(str(e) == reason, "unexpected rejection: "+str(e))
            print("reject",e)
        else:
            raise RuntimeError("missed: "+reason)

    t = copy.deepcopy(v)
    t["fiducial"][1][0][5] += 1
    reject(t,"orbit autocorrelation")
    reject(dict(v,zauner=dict(v["zauner"],shift=[1,0])),"not an eigenline")
    reject(dict(q,zauner=dict(q["zauner"],tau=[1,[0,1]])),"phase periodicity")
    reject(dict(q,zauner=dict(q["zauner"],tau=2)),"nonprimitive phase square")
    reject(dict(v,zauner=dict(v["zauner"],denominator=255)),"unit phase")
    reject(dict(p,zauner=dict(p["zauner"],shift=[2,0])),"shift")
    reject(dict(q,bracket=[-2,2]),"real root bracket")
    reject(dict(q,f=[1,0,1]),"real root bracket")
    reject(dict(k,f=[0,2]),"monic polynomial")
    reject(dict(k,fiducial=[0,0,0]),"no constant pivot")
    reject(dict(k,fiducial=[True,1,-1]),"array size")
    reject(dict(k,fiducial=[[[0,1],0],1,-1]),"polynomial")
    reject(dict(H,lines=lines[:-1]+lines[:1]),"pairwise overlap")
    reject(dict(H,lines=lines[:-1]),"array size")
    reject(dict(H,zauner=q["zauner"]),"fields")
    try:
        decode('{"d":2,"d":3}')
    except ValueError as e:
        need(str(e) == "duplicate field","unexpected parser failure")
        print("reject",e)
    else:
        raise RuntimeError("duplicate")
    print("PASS 7 positives, 16 negatives")


def main(arg):
    if arg == "--self-test":
        tests()
    elif arg == "--example":
        print(json.dumps(example()))
    else:
        with open(arg,"rb") as stream:
            data = decode(stream.read(4_000_001))
        print(json.dumps(verify(data)))


if __name__ == "__main__":
    try:
        need(len(sys.argv) == 2, "expected --self-test, --example, or certificate.json")
        main(sys.argv[1])
    except (OSError,ValueError,RecursionError) as e:
        print(json.dumps(dict(valid=False,error=str(e))))
        sys.exit(1)


# PC-90002 | Xiang Hao | Suzhou University of Science and Technology
# AI assistance: implementation, tests, verification and documentation by OpenAI Codex.
# Checks a Weyl–Heisenberg fiducial with an optional displaced Zauner eigenline claim or a full list of d² algebraic lines without assuming covariance. Acceptance certifies one dimension. The examples are calibrations only. No new dimension, infinite family or general proof is claimed.
# A sign change supplies a real specialization of a monic polynomial quotient. Integer polynomial identities and constant pivots suffice even when the polynomial is reducible. Cyclic autocorrelation certifies every displacement overlap by Fourier inversion. A separate character-sum check enforces the primitive phase and a periodic chirp constructs the Clifford matrix, whose cube is scalar. The checker tests collinearity including the specified displacement. Direct mode compares all distinct pairs. The header gives the proof and size limits.
# Seven positive and sixteen adverse tests pass with and without Python optimization. The degree-eight d=4 fixture certifies all 15 nonidentity displacements and its order-three eigenline. A wrong shift on the same vector, nonprimitive phase, wrong periodicity, duplicate lines and a one-coefficient perturbation are rejected. A translated qutrit fiducial and all 36 pairs of a nine-line list pass.
# References
# https://github.com/OpenRSI-Foundation/physics-commons/issues/246 and https://github.com/OpenRSI-Foundation/physics-commons/issues/694
#
# Redacted development and test excerpts (original filename verify.py)
# UTC 2026-12-16 (selected public tool calls and outputs)
# 10:47:21  GitHub title queries in OpenRSI-Foundation/physics-commons
# "090002" -> []
# "Zauner" in:title -> [New problem] Zauner's conjecture: SIC-POVMs in every dimension
# "SIC-POVM" in:title -> [New problem] Zauner's conjecture: SIC-POVMs in every dimension
# 2026-12-16T10:47:43Z
# $ python3 - <<'PY'
# import numpy as np
# a=1+np.sqrt(2)
# B=-(a+1j)/2
# for f in (1,-1):
#  z=B*np.sqrt(1+np.sqrt(5)/2)*(1+f*1j)
#  w=np.array([1,B+z,1j*a,B-z])
#  w/=np.linalg.norm(w)
#  print(w)
#  print(np.around([[abs(np.vdot(w,np.roll(w*1j**(i*np.arange(4)),k)))**2 for i in range(4)] for k in range(4)],10))
# PY
# [ 0.20118859+0.j         -0.44989637-0.6004337j   0.        +0.48571221j
#  -0.03581585+0.39924511j]
# [[1.  0.2 0.2 0.2]
#  [0.2 0.2 0.2 0.2]
#  [0.2 0.2 0.2 0.2]
#  [0.2 0.2 0.2 0.2]]
# [ 0.20118859+0.j         -0.74269551+0.10644597j  0.        +0.48571221j
#   0.2569833 -0.30763455j]
# [[1.  0.2 0.2 0.2]
#  [0.2 0.2 0.2 0.2]
#  [0.2 0.2 0.2 0.2]
#  [0.2 0.2 0.2 0.2]]
# Exit 0
# 2026-12-16T10:47:52Z
# $ python3 - <<'PY'
# import sympy as s
# t=s.Symbol('t')
# A=t**4+4*t**2-16
# B=-4*t**3+8*t
# f=s.expand(A**2-2*B**2)
# r=s.rem(-A*s.invert(B,f),f)
# x=(t-r)/2
# print(f,s.nroots(f),r,x,sep='\n')
# for v in (r/2,1+r, -1-r-r*x,-1-(2+r)*x, -1-r+r*x, -1+(2+r)*x):
#  print(s.rem(v,f))
# PY
# t**8 - 24*t**6 + 112*t**4 - 256*t**2 + 256
# [-4.32490694282380, -1.49647981807761, 1.49647981807761, 4.32490694282380, -1.4142135623731 - 0.687121499445025*I, -1.4142135623731 + 0.687121499445025*I, 1.4142135623731 - 0.687121499445025*I, 1.4142135623731 + 0.687121499445025*I]
# 3*t**7/128 - t**5/2 + 5*t**3/4 - 3*t/2
# -3*t**7/256 + t**5/4 - 5*t**3/8 + 5*t/4
# 3*t**7/256 - t**5/4 + 5*t**3/8 - 3*t/4
# 3*t**7/128 - t**5/2 + 5*t**3/4 - 3*t/2 + 1
# -3*t**7/128 - t**6/32 + t**5/2 + 11*t**4/16 - 5*t**3/4 - 9*t**2/4 + 3*t/2 + 3
# 3*t**7/128 - t**6/32 - t**5/2 + 11*t**4/16 + 5*t**3/4 - 9*t**2/4 - 5*t/2 + 3
# -3*t**7/128 + t**6/32 + t**5/2 - 11*t**4/16 - 5*t**3/4 + 9*t**2/4 + 3*t/2 - 5
# -3*t**7/128 + t**6/32 + t**5/2 - 11*t**4/16 - 5*t**3/4 + 9*t**2/4 + 5*t/2 - 5
# Exit 0
# 2026-12-16T10:49:30Z
# $ python3 -I verify.py --self-test
# {'valid': True, 'd': 4, 'mode': 'orbit', 'displacements': 15, 'order_three_certified': True}
# {'valid': True, 'd': 2, 'mode': 'orbit', 'displacements': 3, 'order_three_certified': True}
# {'valid': True, 'd': 3, 'mode': 'orbit', 'displacements': 8, 'order_three_certified': True}
# {'valid': True, 'd': 3, 'mode': 'orbit', 'displacements': 8, 'order_three_certified': True}
# {'valid': True, 'd': 3, 'mode': 'orbit', 'displacements': 8, 'order_three_certified': False}
# {'valid': True, 'd': 3, 'mode': 'lines', 'pairs': 36}
# {'valid': True, 'd': 3, 'mode': 'orbit', 'displacements': 8, 'order_three_certified': False}
# reject orbit autocorrelation
# reject not an eigenline
# reject phase periodicity
# reject nonprimitive phase square
# reject unit phase
# reject shift
# reject real root bracket
# reject real root bracket
# reject monic polynomial
# reject no constant pivot
# reject array size
# reject polynomial
# reject pairwise overlap
# reject array size
# reject fields
# reject duplicate field
# PASS 7 positives, 16 negatives
# Exit 0
# 2026-12-16T10:49:37Z
# $ python3 -I verify.py --example > sample.json && python3 -I -O verify.py sample.json
# {"valid": true, "d": 4, "mode": "orbit", "displacements": 15, "order_three_certified": true}
# Exit 0
# 2026-12-16T10:49:37Z
# $ python3 -I -O verify.py --self-test
# {'valid': True, 'd': 4, 'mode': 'orbit', 'displacements': 15, 'order_three_certified': True}
# {'valid': True, 'd': 2, 'mode': 'orbit', 'displacements': 3, 'order_three_certified': True}
# {'valid': True, 'd': 3, 'mode': 'orbit', 'displacements': 8, 'order_three_certified': True}
# {'valid': True, 'd': 3, 'mode': 'orbit', 'displacements': 8, 'order_three_certified': True}
# {'valid': True, 'd': 3, 'mode': 'orbit', 'displacements': 8, 'order_three_certified': False}
# {'valid': True, 'd': 3, 'mode': 'lines', 'pairs': 36}
# {'valid': True, 'd': 3, 'mode': 'orbit', 'displacements': 8, 'order_three_certified': False}
# reject orbit autocorrelation
# reject not an eigenline
# reject phase periodicity
# reject nonprimitive phase square
# reject unit phase
# reject shift
# reject real root bracket
# reject real root bracket
# reject monic polynomial
# reject no constant pivot
# reject array size
# reject polynomial
# reject pairwise overlap
# reject array size
# reject fields
# reject duplicate field
# PASS 7 positives, 16 negatives
# Exit 0
# 2026-12-16T10:49:38Z
# $ python3 -I verify.py --example | sed 's/"shift": \[0, 0\]/"shift": [0, 1]/' > wrong_shift.json && python3 -I verify.py wrong_shift.json
# {"valid": false, "error": "not an eigenline"}
# Exit 1
