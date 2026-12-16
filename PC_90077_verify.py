# SPDX-License-Identifier: Apache-2.0
"""PC-90077 | Exact distance profiles for small occupancy of one bicycle block.

Run on CPython 3.10+ with no packages or network.
  python3 -I PC_90077_verify.py --self-test
  python3 -I PC_90077_verify.py --example > certificate.json
  python3 -I PC_90077_verify.py certificate.json

Certificate format (all fields required, no extras)
  sector    "X" or "Z" for the unrestricted upper witness
  support   nonempty list of distinct physical qubit indices 0..557
  sparse    integer k in 0..4
  thresholds  [t0,t1] integers in 1..76
  attainers   [L0,L1], where Li is null or an X support of weight ti
              having at most k occupied qubits in block i

Use block 0 = [0,279), block 1 = [279,558), physical order 9i+j
within a block. Success certifies an unrestricted upper bound given by
the support size. For each i, every X logical using at most k qubits
in block i has TOTAL weight at least ti. A supplied attainer proves
equality for that restricted minimum. For Z the bounds and equalities
are reversed. In particular, the global lower bound obtained here is
min(t0,t1,2k+2). A vector outside both restrictions needs k+1 qubits
on each side. The stronger reported QEDist lower bound is neither assumed
nor reproduced. This partial checker leaves the global
minimum open. A discovered counterexample refutes the submitted cutoff.

Proof of coverage
* Regenerate all rows from the two shift polynomials and compare their
  packed hash against the fixed challenge instance. Check CSS orthogonality
  and ranks. Inverting both torus coordinates and swapping blocks maps
  the entire X row set onto the Z rows. This permutation is an involution,
  hence exchanges logical sectors and preserves total cardinality.
* For X it suffices to fix the sparse physical support U up to translating
  both blocks together. Translations permute the check rows within each
  type. The generator (1,1) has order 279 by coprimality, identifying each
  block with a cycle. For nonempty U cyclically order its points. Its
  positive gaps sum to 279 and determine the translation orbit up to
  rotation. Choose the least gap rotation lexicographically, starting
  the support at point zero. For two gaps the first is the smaller.
  For three gaps a,b,c require a<=b,c and exclude c=a<b because
  (a,a,b) is smaller. For four gaps enforce a<=b,c,d, then compare
  all rotations on ties. As a cross-check, the number of orbits for
  size j=1..4 is binom(279,j)/279 except that for j=3 the two translations
  of order three each fix 93 triples and contribute 186/279 more.
* The syndrome columns for the two physical blocks are translates of
  B and A, respectively, because H_Z=[B^T|A^T]. Solve the other block's
  syndrome equation for every unit column of the sparse block by binary
  elimination. XOR the resulting lifts for U to obtain a particular
  solution v. On a dependent column, elimination gives a relation with
  its latest bit at that column, so these relations form a kernel basis.
  The full affine fiber is v + K, with all 64 kernel elements verified.
* Each kernel word is checked fixed by the shift S along y. Consequently
  (1+S^h)(v+e)=(1+S^h)v for every e in K. Its weight is at most twice
  the weight of v+e since the shift is a permutation. If any of h=1..4
  gives weight greater than 2*(ti-1-|U|), the entire fiber is impossible
  below the cutoff. Every remaining completion below ti undergoes exact
  row-space membership testing, including the empty sparse support.
  No floating-point comparisons or external solver outcomes are used.

Resources. Input at most 32768 bytes of UTF-8 JSON. At most 898545
orbits per block, four difference tests per orbit and 64 completions
per surviving orbit. Enumeration is streamed. A timeout is inconclusive.
Exit 0 means success. Rejections give a nonzero exit code.

Sources
https://github.com/OpenRSI-Foundation/physics-commons/issues/1146
https://github.com/unitaryfoundation/qldpc-challenge/blob/9b3dbb293c4bb3af66eb51905a1c63b3833f20ea/codes/558-12-40.json
https://github.com/yeon-lee/QEDist/blob/dd6a78c85ea3f3bf9f79601f990e2f3371fbbdc0/rust/benchmarks/qedist_50code_paired.md
"""
from hashlib import sha256
from functools import lru_cache
from math import comb
import json
import sys

N = 279
A = [(0,0),(4,2),(18,5),(30,1)]
B = [(0,0),(3,4),(19,0),(23,6)]
# Public upper bounds in the challenge JSON, by @vprusso and @brunosag.
UPPER = {"X": [18,26,59,60,69,102,134,136,152,164,166,177,185,189,211,218,241,242,289,297,299,323,336,339,344,352,386,394,402,423,428,443,461,482,486,490,511,532,540,552],
         "Z": [2,22,26,52,60,68,93,101,109,115,131,146,148,156,172,184,192,222,234,238,251,263,279,281,302,309,320,343,385,394,395,427,428,491,492,506,513,535,548,556]}
PIN = "0d6b1b00290aa6dfd38a1ac580d6642a388bf459e0b2632976a17fe1ee39b5d1"

def require(test, reason):
    if not test:
        raise ValueError(reason)

def bits(word):
    while word:
        v = word & -word
        yield v.bit_length()-1
        word ^= v

def row(poly, q, sign=1):
    i, j = divmod(q, 9)
    return sum(1 << (9*((i+sign*a)%31)+(j+sign*b)%9) for a, b in poly)

def elimination(columns):
    pivots, kernel = {}, [0]
    for j, v in enumerate(columns):
        x = 1<<j
        while v:
            key = v.bit_length()
            if key not in pivots:
                pivots[key] = (v, x)
                break
            c, y = pivots[key]
            v ^= c
            x ^= y
        if not v:
            kernel.extend([k^x for k in kernel])
    return pivots, kernel

def solve(pivots, v):
    x = 0
    while v:
        if v.bit_length() not in pivots:
            return None
        c, y = pivots[v.bit_length()]
        v ^= c
        x ^= y
    return x

def exchange(x):
    def image(q):
        block, local = divmod(q, N)
        a, b = divmod(local, 9)
        return (1-block)*N + 9*((-a)%31) + (-b)%9
    return sum(1<<image(j) for j in bits(x))

def delta(x,h=1):
    edge = ((1<<N)-1)//511 * ((1<<h)-1) << (9-h)
    return x ^ ((x & edge)>>(9-h)) ^ ((x & ~edge)<<h)

@lru_cache(None)
def code():
    hx = [row(A,q) | (row(B,q)<<N) for q in range(N)]
    hz = [row(B,q,-1) | (row(A,q,-1)<<N) for q in range(N)]
    digest = sha256(b''.join(r.to_bytes(70, 'little') for r in hx+hz)).hexdigest()
    require(digest==PIN, 'wrong instance')
    require(set(map(exchange, hx))==set(hz), 'sector map')
    px, pz = elimination(hx)[0], elimination(hz)[0]
    require(len(px)==len(pz)==273, 'rank')
    require(all((x&z).bit_count()%2==0 for x in hx for z in hz), 'CSS orthogonality')
    return hx, hz, px, pz

def logical(x, sector):
    hx, hz, px, pz = code()
    checks, pivots = (hz, px) if sector=='X' else (hx, pz)
    return all((x&z).bit_count()%2==0 for z in checks) and solve(pivots,x) is None

def orbits(k):
    if k==0:
        yield ()
        return
    if k==1:
        yield (0,)
        return
    if k==2:
        for a in range(1, N//2+1):
            yield (0,a)
        return
    if k==3:
        for a in range(1, N//3+1):
            for b in range(a, N-2*a+1):
                if N-2*a==b and b!=a:
                    continue
                yield (0,a,a+b)
        return
    require(k==4, 'orbit size')
    for a in range(1, N//4+1):
        for b in range(a, N-3*a+1):
            for c in range(a, N-2*a-b+1):
                d = N-a-b-c
                if a==b or a==c or a==d:
                    w = (a,b,c,d)
                    if any(w[i:]+w[:i] < w for i in (1,2,3)):
                        continue
                yield (0,a,a+b,a+b+c)

def population(k):
    if k==0:
        return 1
    return (comb(N,k)+(2*N//3 if k==3 else 0))//N

def section(block):
    fixed, free = (B,A) if block==0 else (A,B)
    pivots, ker = elimination([row(free,q) for q in range(N)])
    require(len(ker)==64 and all(delta(x)==0 for x in ker), 'free kernel')
    order = [9*(i%31)+i%9 for i in range(N)]
    lifts = [solve(pivots,row(fixed,q)) for q in order]
    require(None not in lifts, 'no section')
    return order, lifts, ker

def pack(block, u, v):
    return (u | v<<N) if block==0 else (v | u<<N)

def scan(block, k, t):
    order, lifts, ker = section(block)
    dx = [[delta(x,h) for x in lifts] for h in range(1,5)]
    px = code()[2]
    n = passed = 0
    for j in range(k+1):
        count = 0
        cutoff = 2*(t-1-j)
        for points in orbits(j):
            count += 1
            for table in dx:
                d = 0
                for q in points:
                    d ^= table[q]
                if d.bit_count()>cutoff:
                    break
            else:
                passed += 1
                v = 0
                for q in points:
                    v ^= lifts[q]
                u = sum(1<<order[q] for q in points)
                for extra in ker:
                    z = v ^ extra
                    w = j + z.bit_count()
                    if w>=t:
                        continue
                    x = pack(block,u,z)
                    if solve(px,x) is None:
                        require(logical(x,'X'), 'internal syndrome error')
                        raise ValueError(f'counterexample at weight {w}, X support {list(bits(x))}')
        require(count==population(j), 'orbit count')
        n += count
    return {'block':block,'orbits':n,'difference_pruned':n-passed,'completions':64*passed}

# Restricted X attainers computed by lowering the incumbent during the sweep.
RESTRICTED = [
    [0,30,143,255,279,280,293,297,302,322,323,325,326,338,339,343,355,360,
     368,372,384,385,389,401,405,406,418,431,434,435,442,446,447,450,451,
     464,476,480,481,484,493,496,497,510,513,526,527,539,543,550,556],
    [0,1,2,8,9,13,22,23,24,32,33,35,41,42,43,52,55,56,66,68,75,77,84,88,
     96,98,99,105,108,109,115,117,118,125,130,138,139,141,143,149,152,153,
     158,159,161,162,163,164,165,173,183,191,192,196,213,214,215,217,218,
     228,235,237,245,247,249,255,256,266,267,272,278,279,325,408,430]
]
EXAMPLE = dict(sector='X',support=UPPER['X'],sparse=4,
               thresholds=[51,75],attainers=RESTRICTED)

def witness(s, sector):
    require(type(s) is list and 1<=len(s)<=2*N, 'support size')
    require(all(type(i) is int and 0<=i<2*N for i in s), 'index')
    require(len(s)==len(set(s)), 'repeated index')
    x = sum(1<<i for i in s)
    require(logical(x,sector), 'support is not a logical in the requested sector')
    require(logical(exchange(x),'Z' if sector=='X' else 'X'), 'sector exchange')
    return x

def verify(r):
    require(type(r) is dict and r.keys()==EXAMPLE.keys(), 'fields')
    require(r['sector'] in ('X','Z'), 'sector')
    k, T, L = r['sparse'],r['thresholds'],r['attainers']
    require(type(k) is int and 0<=k<=4, 'sparse range')
    require(all(type(a) is list and len(a)==2 for a in [T,L]), 'pair')
    require(all(type(t) is int and 1<=t<=76 for t in T), 'threshold')
    upper = witness(r['support'],r['sector']).bit_count()
    for i in range(2):
        if L[i] is not None:
            witness(L[i],'X')
            require(len(L[i])==T[i], 'attainer weight')
            require(sum(q//N==i for q in L[i])<=k, 'wrong sparse block')
            upper=min(upper,T[i])
    stats = [scan(i,k,T[i]) for i in range(2)]
    return dict(valid=True, sparse=k, global_interval=[min(*T,2*k+2),upper],
                X_lower=T, Z_lower=T[::-1], X_exact=[x is not None for x in L],
                Z_exact=[x is not None for x in reversed(L)], stats=stats)

def unique(pairs):
    d=dict(pairs)
    require(len(d)==len(pairs), 'duplicate key')
    return d

def deserialize(data):
    require(len(data)<=32768, 'file too large')
    return json.loads(data.decode('utf-8'),object_pairs_hook=unique)

def self_test():
    from itertools import combinations
    # Cross-check all 1- and 2-point supports without using gap canonicalization.
    for j in (1,2):
        all_sets=set(combinations(range(N), j))
        got={tuple(sorted((i+a)%N for i in p)) for p in orbits(j) for a in range(N)}
        require(all_sets==got, 'orbit coverage')
    require((0,93,186) in set(orbits(3)), 'periodic support lost')
    for h in range(1,5):
        for q in range(N):
            i,j=divmod(q,9)
            require(delta(1<<q,h)==((1<<q)^(1<<(9*i+(j+h)%9))), 'cyclic shift')
    for b in (0,1):
        order,lifts,ker=section(b)
        for q in (0,1,123):
            for v in ker:
                x=pack(b,1<<order[q],lifts[q]^v)
                require(all((x&z).bit_count()%2==0 for z in code()[1]), 'completion')
    print(json.dumps(verify(EXAMPLE)))
    zcase=dict(EXAMPLE,sector='Z',support=UPPER['Z'],sparse=2,
               thresholds=[40,40],attainers=[None,None])
    print(json.dumps(verify(zcase)))
    negatives=[
        dict(zcase,support=list(bits(code()[1][0]))),
        dict(zcase,support=[0]),
        dict(zcase,support=[0,0]),
        dict(zcase,support=[-1]),
        dict(zcase,support=[2*N]),
        dict(zcase,support=[True]),
        dict(zcase,sparse=False),
        dict(zcase,sparse=5),
        dict(zcase,extra=[]),
        dict(zcase,sector='Y'),
        dict(zcase,thresholds=[0,2]),
        dict(zcase,thresholds=[1,77]),
        dict(EXAMPLE,thresholds=[50,75]),
        dict(EXAMPLE,thresholds=[75,51],attainers=RESTRICTED[::-1]),
        dict(EXAMPLE,thresholds=[52,1],attainers=[None,None])
    ]
    for n,r in enumerate(negatives):
        try:
            verify(r)
        except ValueError as e:
            if n==len(negatives)-1:
                require('counterexample at weight 51' in str(e),'wrong counterexample')
            continue
        raise ValueError('false acceptance')
    for raw in [b'{"sector":"X","sector":"Z"}', b' '*32769]:
        try:
            deserialize(raw)
        except ValueError:
            continue
        raise ValueError('parser accepted malformed input')
    print('PASS orbit, shift and syndrome controls, 2 positives, 17 negatives')

if __name__=='__main__':
    try:
        require(len(sys.argv)==2, 'supply --self-test, --example or a JSON file')
        arg=sys.argv[1]
        if arg=='--self-test':
            self_test()
        elif arg=='--example':
            print(json.dumps(EXAMPLE))
        else:
            with open(arg,'rb') as f:
                print(json.dumps(verify(deserialize(f.read(32769)))))
    except (ValueError,RecursionError,OSError) as e:
        print(json.dumps(dict(valid=False,reason=str(e))))
        sys.exit(1)


# PC-90077 | Xiang Hao | Suzhou University of Science and Technology
# AI assistance: implementation, tests, verification and documentation by OpenAI Codex.
# For X logicals with at most four occupied qubits in block 0 the exact minimum total weight is 51. With the restriction on block 1 it is 75. For Z these minima reverse. Thus a witness of weight 40 or less must occupy at least five qubits in each block. These are restricted minima. The verifier leaves the reported unrestricted interval 38 to 40 open.
# Regenerate and hash both check matrices, verify the inversion and block-swap map, then enumerate cyclic gap representatives of the sparse support. Each block has rank 273. A particular linear lift and all 64 kernel words describe every completion in the opposite block. Four cyclic y differences eliminate entire sets of completions using a Hamming-weight inequality. Binary elimination distinguishes stabilizers from logicals. Each restricted minimum has a matching explicit X witness and an automatically checked Z partner.
# The default certificate covers 250,693,591 sparse subsets per block in 898,545 translation orbits each, including the exceptional period-93 triple. The two sweeps inspect 448 and 6,755,008 completions after pruning. Controls include direct coverage through two points, every unit shift, affine syndrome checks and both public weight-40 witnesses. Seventeen negative tests include a stabilizer, a wrong sparse side and a claimed lower bound of 52 refuted by a weight-51 logical.
# References
# https://github.com/OpenRSI-Foundation/physics-commons/issues/1146 and https://github.com/unitaryfoundation/qldpc-challenge/blob/9b3dbb293c4bb3af66eb51905a1c63b3833f20ea/codes/558-12-40.json and https://github.com/yeon-lee/QEDist/blob/dd6a78c85ea3f3bf9f79601f990e2f3371fbbdc0/rust/benchmarks/qedist_50code_paired.md
#
# Redacted development and test excerpts (original filename verify.py)
# 2026-12-16T10:46:07Z  Read the public catalog entry PC-090077 with Python json.
# 2026-12-16T10:46Z  GitHub plugin. Read proposal #1146, challenge codes/558-12-40.json at 9b3dbb29 and the QEDist paired benchmark at dd6a78c8. The benchmark lists 38..40. Search for "PC-90077", "PC-090077" and "558,12" in the Commons repository returned the original proposal only.
# 2026-12-16T10:46:35Z  Python binary elimination. rank(A), rank(B), rank([A^T|B^T]) = 273 273 273.
# 2026-12-16T10:47:18Z  SHA256 over 70-byte little-endian packed challenge rows X then Z.
# 0d6b1b00290aa6dfd38a1ac580d6642a388bf459e0b2632976a17fe1ee39b5d1
# 2026-12-16T10:47:54Z  Python prototype with a single y difference. Representative counts for sizes 0 through 4.
# [1, 1, 139, 12835, 885569]
# scan(0,4,51) -> 898509 pruned, 2304 completions.
# scan(1,4,51) -> 898529 pruned, 1024 completions.
# 2026-12-16T10:48:04Z  Python prototype with scan(0,4,72), updating the incumbent threshold upon each logical witness.
# Observed incumbent weights 61, 55, 51.
# 2026-12-16T10:48:17Z  Python prototype with scan(1,4,90), same update procedure.
# Observed incumbent weights 88, 84, 80, 75.
# 2026-12-16T10:48:44Z  Four-shift scan prototype. scan(0,4,51) retained 7 orbits. scan(1,4,75) retained 105547 orbits.
# 2026-12-16T10:49:52Z
# $ python3 -I verify.py --self-test
# {"valid": true, "sparse": 4, "global_interval": [10, 40], "X_lower": [51, 75], "Z_lower": [75, 51], "X_exact": [true, true], "Z_exact": [true, true], "stats": [{"block": 0, "orbits": 898545, "difference_pruned": 898538, "completions": 448}, {"block": 1, "orbits": 898545, "difference_pruned": 792998, "completions": 6755008}]}
# {"valid": true, "sparse": 2, "global_interval": [6, 40], "X_lower": [40, 40], "Z_lower": [40, 40], "X_exact": [false, false], "Z_exact": [false, false], "stats": [{"block": 0, "orbits": 141, "difference_pruned": 140, "completions": 64}, {"block": 1, "orbits": 141, "difference_pruned": 140, "completions": 64}]}
# PASS orbit, shift and syndrome controls, 2 positives, 17 negatives
# 2026-12-16T10:50:10Z
# $ python3 -I -O verify.py --self-test
# {"valid": true, "sparse": 4, "global_interval": [10, 40], "X_lower": [51, 75], "Z_lower": [75, 51], "X_exact": [true, true], "Z_exact": [true, true], "stats": [{"block": 0, "orbits": 898545, "difference_pruned": 898538, "completions": 448}, {"block": 1, "orbits": 898545, "difference_pruned": 792998, "completions": 6755008}]}
# {"valid": true, "sparse": 2, "global_interval": [6, 40], "X_lower": [40, 40], "Z_lower": [40, 40], "X_exact": [false, false], "Z_exact": [false, false], "stats": [{"block": 0, "orbits": 141, "difference_pruned": 140, "completions": 64}, {"block": 1, "orbits": 141, "difference_pruned": 140, "completions": 64}]}
# PASS orbit, shift and syndrome controls, 2 positives, 17 negatives
# $ python3 -I verify.py --example > pc90077-certificate.json && python3 -I verify.py pc90077-certificate.json
# {"valid": true, "sparse": 4, "global_interval": [10, 40], "X_lower": [51, 75], "Z_lower": [75, 51], "X_exact": [true, true], "Z_exact": [true, true], "stats": [{"block": 0, "orbits": 898545, "difference_pruned": 898538, "completions": 448}, {"block": 1, "orbits": 898545, "difference_pruned": 792998, "completions": 6755008}]}
# $ sha256sum verify.py
# dfd6d1ae6a20dab48f857868dbdaee608f114a274773ab3c0163382ee7bc4f2b  verify.py
