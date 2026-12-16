# SPDX-License-Identifier: Apache-2.0
"""PC-1735: exact photon-loss order of finite fixed-excitation bosonic codes.

Usage with standard-library Python 3.10+
 python3 -I PC_1735_verify.py --self-test
 python3 -I PC_1735_verify.py --example > code.json
 python3 -I PC_1735_verify.py code.json

The input is one JSON object, <=500000 bytes, with these seven keys:
 modes (2..16), photons (2..64), t (1..5 and < photons), and
 words, an array of 2, 4 or 8 logical words, each a nonempty list of
 [occupations,a,b,w]. Occupations are nonnegative integers, one per mode,
 summing to photons, distinct within a word. This term contributes the
 Fock amplitude (a+i b)*sqrt(w), with a,b integers of magnitude <=10^6,
 not both zero, and integer w in 1..128. Normalize each word separately.
 The total term limit is 96. The checker accepts at most 20000 nonzero
 branches and 120000 ordered branch overlaps per loss order.
 energy_cap is the maximum allowed mean photon number of each mode for
 every encoded state. loss is the common independent per-photon loss
 probability 0 < p < 1. success is a lower bound on the probability that
 at most t photons are lost. These last three fields are integers or
 quoted reduced or unreduced p/q with up to 32 digits per part.

The claim is EXACT order t: correct every loss of <=t photons, and show
that the full set through t+1 is uncorrectable on this code. The output
includes a failing Knill-Laflamme matrix entry at order t+1. The checker
does not infer a fault-tolerant circuit, a growing family, a threshold,
or a guarantee for unequal transmissivities, dephasing or photon gain.

Derivation. At fixed total N, losing occupation vector e of weight k
maps |n> to |n-e> times sqrt(prod_i binom(n_i,e_i)) times the common
positive factor sqrt(p^k (1-p)^(N-k)). Strip this common factor. Distinct
k have orthogonal output sectors. At each k including zero, group terms
by residual Fock state, and sum EVERY ordered pair in each group into
the corresponding matrix element <E_e word_i | E_f word_j>. Absent
pairs contribute zero. Knill-Laflamme requires zero off-diagonals and
identical diagonals after dividing by individual word squared norms,
for every e,f, even when e differs from f. Order zero ensures orthogonality.
The normalized error images then have the Gram matrix of a logical basis
tensored with syndrome vectors, so an isometry recovers the logical state
even for degenerate syndromes. A failed entry forbids perfect recovery
for the larger set. Radical parts have only primes <=128. Distinct positive
squarefree radicals are linearly independent over Q by the sign-change
automorphisms in the multiquadratic field. Thus complex integer coefficient
tests are necessary and sufficient, with no tolerance.

At k=1 the diagonal error pairs are precisely the number operators. Their
compressions are scalar, giving each mean for arbitrary logical mixtures
and superpositions. Total photon count heralds k<=t without resolving
the logical state. Summing squared loss amplitudes at fixed k gives
binom(N,k) by coefficient extraction in prod_i (1+x)^n_i. Thus the
binomial tail complement is the exact correctable-event probability,
not a claimed optimal fidelity including the uncorrected branches.
"""
from collections import defaultdict
from math import comb, gcd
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


def reject(d):
    try:
        check(d)
    except ValueError:
        return
    raise RuntimeError("unexpected acceptance")


def natural(v, lo, hi):
    need(type(v) is int and lo <= v <= hi, "integer range")
    return v


@lru_cache(maxsize=10000)
def split_radical(w):
    q = 1
    for b in range(2,129):
        while w % (b*b) == 0:
            w //= b*b
            q *= b
    return q,w


def read_words(words, m, N):
    need(type(words) is list and len(words) in (2,4,8), "logical dimension")
    terms, norms = [], []
    for j,word in enumerate(words):
        need(type(word) is list and 1 <= len(word) <= 96-len(terms), "term budget")
        seen = set()
        H = 0
        for t in word:
            need(type(t) is list and len(t) == 4, "term")
            n,a,b,w = t
            need(type(n) is list and len(n)==m, "mode count")
            n = tuple(natural(u,0,N) for u in n)
            need(sum(n)==N and n not in seen, "occupation")
            seen.add(n)
            natural(a,-10**6,10**6)
            natural(b,-10**6,10**6)
            natural(w,1,128)
            need(a or b, "zero term")
            H += (a*a+b*b)*w
            terms.append((n,j,a,b,w))
        norms.append(H)
    return terms,norms


def losses(n, k):
    # Enumerate the bounded compositions of k without expanding the Hilbert space.
    if not k:
        yield (0,)*len(n), 1
    elif n and sum(n)>=k:
        for h in range(min(n[0],k)+1):
            for e,c in losses(n[1:],k-h):
                yield (h,)+e, comb(n[0],h)*c


def sector(terms, norms, k):
    rows = defaultdict(list)
    count = cost = 0
    for n,j,a,b,w in terms:
        for e,c in losses(n,k):
            v = tuple(x-y for x,y in zip(n,e))
            count += 1
            cost += 2*len(rows[v])+1
            need(count<=20000 and cost<=120000,"overlap budget")
            q,r = split_radical(c*w)
            rows[v].append((e,j,a*q,b*q,r))
    gram = defaultdict(lambda: [0,0])
    for row in rows.values():
        for e,i,a,b,r in row:
            for f,j,c,d,s in row:
                g = gcd(r,s)
                rad = (r//g)*(s//g)
                u = gram[e,f,rad,i,j]
                u[0] += (a*c+b*d)*g
                u[1] += (a*d-b*c)*g
    for (e,f,rad,i,j),v in gram.items():
        if i != j:
            if v != [0,0]:
                return dict(kind="off_diagonal",e=e,f=f,radical=rad,indices=[i,j],
                            coefficient=v),cost
        else:
            # Iterate over every stored diagonal as a reference, including
            # cases in which another word's diagonal is absent altogether.
            for h,H in enumerate(norms):
                u = gram.get((e,f,rad,h,h),(0,0))
                z = [x*H-y*norms[i] for x,y in zip(v,u)]
                if z != [0,0]:
                    return dict(kind="diagonal_difference",e=e,f=f,radical=rad,
                                indices=[i,h],coefficient=z),cost
    return None,cost


def check(d):
    keys = {"modes","photons","words","energy_cap","loss","success","t"}
    need(type(d) is dict and set(d)==keys, "fields")
    m,N = natural(d["modes"],2,16),natural(d["photons"],2,64)
    t = natural(d["t"],1,min(5,N-1))
    cap,p,s = (rat(d[name]) for name in ("energy_cap","loss","success"))
    need(0<p<1 and 0<=s<=1 and cap>=0,"probability or energy")
    terms,H = read_words(d["words"],m,N)
    counts = []
    for k in range(t+2):
        failure,c = sector(terms,H,k)
        counts.append(c)
        if k<=t:
            need(failure is None, "Knill-Laflamme fails at order "+str(k))
        else:
            need(failure is not None, "order is not tight")
    means = [F(sum((a*a+b*b)*w*n[u] for n,j,a,b,w in terms if j==0),H[0])
             for u in range(m)]
    need(max(means)<=cap,"energy cap")
    pp = sum(comb(N,k)*p**k*(1-p)**(N-k) for k in range(t+1))
    need(pp>=s,"success claim")
    return dict(valid=True,exact_order=t,logical_dimension=len(H),
                means=list(map(str,means)),success=str(pp),overlaps=counts,
                next_order_failure=failure)


def binomial(t):
    # Two-mode fixed-total binomial family. At total loss <= t the spacing
    # prevents overlaps, and parity binomial sums agree through degree t.
    s = t+1
    N = s*s
    words = [[[[i*s,N-i*s],1,0,comb(s,i)] for i in range(b,s+1,2)] for b in (0,1)]
    return dict(modes=2,photons=N,t=t,words=words,energy_cap=str(F(N,2)),
                loss="1/10",success=0)


def example():
    # Split the third mode of (|300>+|030>+|003>, |111>) with vacuum,
    # using the creation-operator substitution a3* -> (a3* + i a4*)/sqrt(2).
    return dict(modes=4,photons=3,t=1,energy_cap=1,loss="1/10",success="243/250",
                words=[[[[3,0,0,0],1,0,8], [[0,3,0,0],1,0,8],
                        [[0,0,3,0],1,0,1], [[0,0,2,1],0,1,3],
                        [[0,0,1,2],-1,0,3], [[0,0,0,3],0,-1,1]],
                       [[[1,1,1,0],1,0,1], [[1,1,0,1],0,1,1]]])


def self_test():
    d = example()
    res = check(d)
    need(res["means"]==["1","1","1/2","1/2"] and res["success"]=="243/250",
         "four-mode check")
    print("PASS complex split-mode code",res)
    for t in range(1,6):
        v = check(binomial(t))
        need(v["exact_order"]==t and len(v["overlaps"])==t+2, "order")
        print("PASS two-mode order",t,"ordered overlaps",v["overlaps"])
    # Independent product blocks exercise four logical words.
    words = binomial(1)["words"]
    product_words = [[[u[0]+v[0],1,0,u[3]*v[3]] for u in A for v in B]
                     for A in words for B in words]
    p = dict(d,words=product_words,photons=8,energy_cap=2,success=0)
    need(check(p)["means"] == ["2"]*4, "two logical qubits")
    print("PASS four logical words in four modes")
    # All individual one-loss E_e^*E_e matrices are scalar in this code.
    # Only cross-pattern tests reveal the defect.
    c = binomial(1)
    c.update(photons=2,words=[[[[2,0],1,0,1],[[0,2],1,0,1]],[[[1,1],1,0,1]]])
    fail,_ = sector(*read_words(c["words"],2,2),1)
    need(fail and fail["e"]!=fail["f"] and fail["kind"]=="off_diagonal",
         "cross-pattern control")
    reject(c)
    bad = deepcopy(d)
    bad["words"][1][1][2] = -1
    reject(bad)
    unequal = deepcopy(binomial(1))
    unequal["words"][0][0][3] = 2
    reject(unequal)
    reject(dict(binomial(2),t=1))
    for mod in [dict(t=2),dict(energy_cap="999/1000"),dict(success="973/1000"),
                dict(photons=4),dict(t=True),dict(modes=5),dict(loss=1),
                dict(words=[d["words"][0]]*2),dict(extra=0)]:
        reject(dict(d,**mod))
    print("PASS 13 rejection controls including cross-pattern and phase errors")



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


# PC-1735 | Xiang Hao | Suzhou University of Science and Technology
# AI assistance: implementation, tests, verification and documentation by OpenAI Codex.
# For a submitted fixed-photon code the checker establishes correction of every loss pattern through t, exhibits failure at t+1, and checks the per-mode mean photon cap for all logical states. The four-mode complex example has exact order one, means (1,1,1/2,1/2), and probability 243/250 of the correctable event at common independent photon loss 1/10. This is a finite memory milestone. Circuit fault tolerance, a growing bounded-energy family and a threshold remain open.
# At fixed total excitation, loss orders have orthogonal images. Within an order the checker collects every ordered pair of image terms sharing a residual Fock occupation. It tests all Knill–Laflamme matrix elements, including cross-pattern phases and degenerate syndromes, by exact complex integer coefficients in squarefree radical classes. First-order diagonal pairs give the compressed number operators. The binomial law gives the probability of the heralded correctable sector.
# Seven positive fixtures cover two-mode binomial codes at orders 1 through 5, a complex four-mode code with a split mode, and a four-word product code. Thirteen negative controls include a two-photon example passing every same-pattern test but failing cross-pattern orthogonality, a phase error, and an understated correction order.
# References
# https://arxiv.org/abs/quant-ph/9604034
# https://arxiv.org/abs/quant-ph/9610043
# https://arxiv.org/abs/2411.09668
# https://arxiv.org/abs/2210.15844
#
# Redacted development and test excerpts (original filename verify.py)
# 2026-12-16T10:46:38Z Read PC-1735 in the Physics Commons public catalogue. Verification field expert. The scope here is the independent photon loss component of the question.
# 2026-12-16T10:46:38Z GitHub issue search in OpenRSI-Foundation/physics-commons for "PC-1735" OR "PC-001735" OR "multi-mode bosonic" returned no matches.
# 2026-12-16T10:47:23Z Opened arXiv abstracts quant-ph/9604034, quant-ph/9610043, 2210.15844 and 2411.09668.
# 2026-12-16T10:48:20Z
# $ python3 -I verify.py --self-test
# PASS complex split-mode code {'valid': True, 'exact_order': 1, 'logical_dimension': 2, 'means': ['1', '1', '1/2', '1/2'], 'success': '243/250', 'overlaps': [8, 22, 50], 'next_order_failure': {'kind': 'diagonal_difference', 'e': (2, 0, 0, 0), 'f': (2, 0, 0, 0), 'radical': 1, 'indices': [0, 1], 'coefficient': [48, 0]}}
# PASS two-mode order 1 ordered overlaps [3, 4, 9]
# PASS two-mode order 2 ordered overlaps [4, 6, 8, 16]
# PASS two-mode order 3 ordered overlaps [5, 8, 11, 14, 25]
# PASS two-mode order 4 ordered overlaps [6, 10, 14, 18, 22, 36]
# PASS two-mode order 5 ordered overlaps [7, 12, 17, 22, 27, 32, 49]
# PASS 13 rejection controls including cross-pattern and phase errors
# exit 0
# 2026-12-16T10:48:28Z
# $ python3 -I verify.py --self-test
# PASS complex split-mode code {'valid': True, 'exact_order': 1, 'logical_dimension': 2, 'means': ['1', '1', '1/2', '1/2'], 'success': '243/250', 'overlaps': [8, 22, 50], 'next_order_failure': {'kind': 'diagonal_difference', 'e': (2, 0, 0, 0), 'f': (2, 0, 0, 0), 'radical': 1, 'indices': [0, 1], 'coefficient': [48, 0]}}
# PASS two-mode order 1 ordered overlaps [3, 4, 9]
# PASS two-mode order 2 ordered overlaps [4, 6, 8, 16]
# PASS two-mode order 3 ordered overlaps [5, 8, 11, 14, 25]
# PASS two-mode order 4 ordered overlaps [6, 10, 14, 18, 22, 36]
# PASS two-mode order 5 ordered overlaps [7, 12, 17, 22, 27, 32, 49]
# PASS four logical words in four modes
# PASS 13 rejection controls including cross-pattern and phase errors
# exit 0
# 2026-12-16T10:48:39Z
# $ python3 -I verify.py --example > example.json && python3 -I verify.py example.json
# {"valid": true, "exact_order": 1, "logical_dimension": 2, "means": ["1", "1", "1/2", "1/2"], "success": "243/250", "overlaps": [8, 22, 50], "next_order_failure": {"kind": "diagonal_difference", "e": [2, 0, 0, 0], "f": [2, 0, 0, 0], "radical": 1, "indices": [0, 1], "coefficient": [48, 0]}}
# $ python3 -IO verify.py --self-test
# PASS complex split-mode code {'valid': True, 'exact_order': 1, 'logical_dimension': 2, 'means': ['1', '1', '1/2', '1/2'], 'success': '243/250', 'overlaps': [8, 22, 50], 'next_order_failure': {'kind': 'diagonal_difference', 'e': (2, 0, 0, 0), 'f': (2, 0, 0, 0), 'radical': 1, 'indices': [0, 1], 'coefficient': [48, 0]}}
# PASS two-mode order 1 ordered overlaps [3, 4, 9]
# PASS two-mode order 2 ordered overlaps [4, 6, 8, 16]
# PASS two-mode order 3 ordered overlaps [5, 8, 11, 14, 25]
# PASS two-mode order 4 ordered overlaps [6, 10, 14, 18, 22, 36]
# PASS two-mode order 5 ordered overlaps [7, 12, 17, 22, 27, 32, 49]
# PASS four logical words in four modes
# PASS 13 rejection controls including cross-pattern and phase errors
