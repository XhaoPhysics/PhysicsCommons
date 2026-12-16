# SPDX-License-Identifier: Apache-2.0
"""PC-90045. Lower bounds from exact, heralded two-way local protocols.

Python 3.11+, offline. Run python3 -I PC_90045_verify.py --self-test or
python3 -I PC_90045_verify.py --example > certificate.json
python3 -I PC_90045_verify.py certificate.json

Input is one JSON object with keys d, copies, tree, lower. The last is a
positive rational (integer or "signed_numerator/positive_denominator")
claimed lower bound on L, NOT on the probability of success. The local
input space is (C^d)^tensor copies in lexicographic order. A tree is
"fail", "keep", or {"party":"A" or "B", "out":[[w,K,subtree], ...]}.
Each classical outcome transmits its index and applies sqrt(w)*K to that
party. K is a rectangular nonempty list of rows. Entries are rationals or
[real,imaginary] pairs. Each w is a strictly positive rational. Columns
index the incoming basis and rows the new basis. Failures may abandon
residual entanglement. A keep leaf must have equal local dimensions 2^e
(e>=1), with a pure maximally entangled conditional state or zero mass.
A transcript-specific local unitary can then recover e ebits. Limits are
2<=d<=12, 1..4 copies, input and all local dimensions <=36, 1500 nodes,
depth <=14, <=96 outcomes per instrument, integers and rational parts
<=36 digits, and 3 MB. This is a sufficient witness with no completeness
or record claim.

Proof. Use all unordered pairs i<j as antisymmetric basis columns
|i,j> - |j,i>, unnormalized. The tensor products of these columns with
common density coefficient [d(d-1)]^(-copies) give the input exactly.
For each transcript maintain both local Kraus products A,B and the
common squared scalar u. The image of each bipartite coefficient matrix
M is A M B^T, with plain transpose. Its squared Frobenius norm times
u/[d(d-1)]^copies contributes to the branch probability. At a successful
leaf all nonzero images must be proportional, and one such image times
its conjugate transpose must be a positive multiple of I. This excludes
mistaking an ensemble of different Bell states for a recoverable ebit.
Failures are included in normalization.

Repeat the block independently. The bounded i.i.d. ebit yields have
positive mean Y if certified. For each fixed slack, keep a deterministic
target number of ebits just below that mean rate, discarding excess and
outputting a dummy state on shortfall. The shortfall probability tends
to zero, giving E_D(rho_d)>=Y/copies. For D>=d, Alice measures all d-site
coordinate subsets with projectors scaled by 1/sqrt(C(D-1,d-1)). Bob
projects onto her subset. Joint success has probability (d-1)/(D-1)
and yields rho_d after relabeling. The same concentration argument gives
(D-1)E_D(rho_D)>=(d-1)Y/copies. Thus L is at least the output bound.

Sources: problem and normalization, Physics Commons #845
https://github.com/OpenRSI-Foundation/physics-commons/issues/845
Dimension monotonicity and the matched-plane construction in #1279
https://github.com/OpenRSI-Foundation/physics-commons/issues/1279
"""
from fractions import Fraction as F
from itertools import combinations, product
import json
import re
import sys


def need(c, why):
    if not c:
        raise ValueError(why)


def q(x):
    need(type(x) in (int, str) and
         re.fullmatch(r'-?[0-9]{1,36}(/[1-9][0-9]{0,35})?', str(x)), 'rational')
    return F(x)


def z(x):
    if type(x) is list:
        need(len(x) == 2, 'complex pair')
        return tuple(map(q, x))
    return q(x), 0


def mul(a, b):
    x, y = a
    u, v = b
    return x*u-y*v, x*v+y*u


def adj(A):
    return [[(r, -i) for r, i in row] for row in zip(*A)]


def plus(A, B, w=1):
    return [[(x+w*r, y+w*i) for (x, y), (r, i) in zip(a, b)]
            for a, b in zip(A, B)]


def mat(A, B):
    C = [[(0,0)]*len(B[0]) for _ in A]
    for i, row in enumerate(A):
        for k, x in enumerate(row):
            if x == (0,0):
                continue
            for j, y in enumerate(B[k]):
                if y != (0,0):
                    u, v = mul(x, y)
                    r, s = C[i][j]
                    C[i][j] = r+u, s+v
    return C


def eye(d, scale=1):
    return [[(scale*(i==j), 0) for i in range(d)] for j in range(d)]


def antisymmetric(d, n):
    def pack(idx):
        return sum(v*d**i for i, v in enumerate(reversed(idx)))
    for pairs in product(combinations(range(d), 2), repeat=n):
        M = eye(d**n, 0)
        for b in product((0,1), repeat=n):
            i = pack([p[s] for p, s in zip(pairs, b)])
            j = pack([p[1-s] for p, s in zip(pairs, b)])
            M[i][j] = (-1)**sum(b), 0
        yield M


def branch(mats, A, B, keep):
    size = len(A)
    if keep:
        need(size == len(B) and size >= 2 and not size & (size-1), 'ebit dimension')
    prev = None
    mass = 0
    T = list(zip(*B))
    for M in mats:
        D = mat(mat(A, M), T)
        flat = [x for row in D for x in row]
        p = sum(r*r+i*i for r,i in flat)
        mass += p
        if keep and p:
            if prev is None:
                need(mat(D, adj(D)) == eye(size, F(p)/size), 'unequal Schmidt values')
                j = next(i for i,x in enumerate(flat) if x != (0,0))
                prev = flat
            else:
                need(all(mul(prev[j],x) == mul(flat[j],y)
                         for x,y in zip(flat,prev)), 'mixed output')
    return mass


def check(data):
    need(type(data) is dict and set(data)=={'d','copies','tree','lower'}, 'keys')
    d, n = data['d'], data['copies']
    need(type(d) is type(n) is int and 2<=d<=12 and 1<=n<=4 and d**n<=36, 'size')
    lower=q(data['lower'])
    need(lower>0, 'positive bound')
    mats=list(antisymmetric(d,n))
    visits=0
    hist={}

    def visit(node, A, B, u, depth):
        nonlocal visits
        visits+=1
        need(visits<=1500 and depth<=14, 'tree limit')
        if node in ('keep','fail'):
            keep=node=='keep'
            k=len(A).bit_length()-1 if keep else 0
            hist[k]=hist.get(k,0)+u*branch(mats,A,B,keep)
            return
        need(type(node) is dict and set(node)=={'party','out'}
             and node['party'] in ('A','B'), 'instrument')
        act=node['party']=='A'
        m=len(A if act else B)
        out=node['out']
        need(type(out) is list and 1<=len(out)<=96,'outcomes')
        total=eye(m,0)
        parsed=[]
        for item in out:
            need(type(item) is list and len(item)==3, 'branch')
            w,K,nextnode=item
            w=q(w)
            need(w>0 and type(K) is list and 1<=len(K)<=36 and
                 all(type(row) is list and len(row)==m for row in K), 'Kraus shape/weight')
            K=[list(map(z,r)) for r in K]
            total=plus(total,mat(adj(K),K),w)
            parsed.append((w,K,nextnode))
        need(total==eye(m), 'non-TP instrument')
        for w,K,nextnode in parsed:
            if act:
                visit(nextnode,mat(K,A),B,u*w,depth+1)
            else:
                visit(nextnode,A,mat(K,B),u*w,depth+1)
    visit(data['tree'],eye(d**n),eye(d**n),F(1,(d*(d-1))**n),0)
    need(sum(hist.values())==1,'probability mass')
    yield_=sum(k*p for k,p in hist.items())
    bound=(d-1)*yield_/n
    need(bound>=lower,'overclaim')
    return {'valid':True,'probability_by_ebits':{str(k):str(v) for k,v in sorted(hist.items())},
            'ebits_per_copy':str(yield_/n),'L_lower':str(bound),'nodes':visits}


def planes(d,n):
    # Alice selects n planes. Bob checks each, then Alice drops failed factors.
    def project(m, indices):
        return [[int(i==j) for j in range(m)] for i in indices]
    a=[]
    for choices in product(combinations(range(d),2),repeat=n):
        idx=lambda t:sum(v*d**i for i,v in enumerate(reversed(t)))
        A=project(d**n,[idx(t) for t in product(*choices)])
        b=[]
        for seen in product((0,1),repeat=n):
            lost=[i for i,x in enumerate(seen) if not x]
            misses=[[j for j in range(d) if j not in choices[i]] for i in lost]
            for values in product(*misses):
                cols=[p if seen[i] else [values[lost.index(i)]] for i,p in enumerate(choices)]
                B=project(d**n,[idx(t) for t in product(*cols)])
                child='keep' if all(seen) else 'fail'
                if lost and any(seen):
                    outs=[]
                    for fixed in product((0,1),repeat=len(lost)):
                        rows=[j for j,v in enumerate(product((0,1), repeat=n))
                              if tuple(v[i] for i in lost)==fixed]
                        outs.append([1,project(2**n,rows),'keep'])
                    child={'party':'A','out':outs}
                b.append([1,B,child])
        a.append([f'1/{(d-1)**n}',A,{'party':'B','out':b}])
    return {'d':d,'copies':n,'tree':{'party':'A','out':a},'lower':1}


def selftest():
    from copy import deepcopy
    for d,n in [(3,1),(5,1),(3,2)]:
        x=check(planes(d,n))
        need(x['L_lower']=='1','matched planes')
        if n==2:
            need(x['probability_by_ebits']=={'0':'1/4','1':'1/2','2':'1/4'},'histogram')
        print(d,n,x)
    phase={'d':2,'copies':1,'lower':1,'tree':{'party':'B',
            'out':[[1, [[[0,1],0],[0,1]],'keep']]}}
    need(check(phase)['L_lower']=='1','phase')
    m=planes(3,1)
    bad=[dict(m,lower='100000000000000000001/100000000000000000000'),
         dict(m,d=True),dict(m,lower=0.1),dict(m,copies=3),
         dict(m,tree='keep'),dict(m,tree='fail')]
    a=deepcopy(m)
    a['tree']['out'][0][0]='1/3'
    bad.append(a)
    a=deepcopy(m)
    a['tree']['out'][0][2]['out'].pop()
    bad.append(a)
    a=deepcopy(phase)
    a['tree']['out'][0][1][1][0]=[0,1]
    bad.append(a)
    # |01-10> filtered by Alice's two-outcome diagonal POVM.
    bad.append(dict(phase,tree={'party':'A','out':[
        ['1/5', [[2,0],[0,1]],'keep'], ['1/5',[[1,0],[0,2]],'fail']]}))
    # A full Bell component followed by a nonproportional component.
    a=planes(4,1)
    a['tree']['out'][0][2]={'party':'B','out':[
        ['1/2',[[1,0,1,0],[0,1,0,1]],'keep'],
        ['1/2',[[1,0,-1,0],[0,1,0,-1]],'fail']]}
    bad.append(a)
    for v in bad:
        try:
            check(v)
        except ValueError as e:
            print('reject',e)
            continue
        raise ValueError('false acceptance')
    print('PASS 4 positive,',len(bad),'negative')


def unique(pairs):
    o=dict(pairs)
    need(len(o)==len(pairs),'duplicate')
    return o


if __name__=='__main__':
    try:
        need(len(sys.argv)==2,'supply --self-test, --example or file')
        if sys.argv[1]=='--self-test':
            selftest()
        elif sys.argv[1]=='--example':
            print(json.dumps(planes(3,1)))
        else:
            with open(sys.argv[1],'rb') as f:
                raw=f.read(3000001)
            need(len(raw)<=3000000,'size')
            print(json.dumps(check(json.loads(raw,object_pairs_hook=unique))))
    except (TypeError,ValueError,OverflowError,RecursionError,OSError) as e:
        print(json.dumps({'valid':False,'reason':str(e)[:200]}))
        sys.exit(1)


# PC-90045 | Xiang Hao | Suzhou University of Science and Technology
# AI assistance: implementation, tests, verification and documentation by OpenAI Codex.
# The checker verifies positive lower bounds on L from explicit finite adaptive block protocols. It accepts joint local operations across copies, transcript-dependent dimensions, discarded outcomes and variable numbers of exact ebits. This is a sufficient test. The controls recover the known L ≥ 1 and make no record or optimality claim.
# Rebuild the tensor-power input from every antisymmetric basis column, verify each local instrument exactly and propagate branch amplitudes over Gaussian rationals with squared scale factors. Successful leaves require proportional surviving images and a flat Schmidt spectrum, followed by a total probability audit. Independent repetition and the subset-projection dimension comparison turn the expected yield into an asymptotic lower bound. The proof in the program explains both steps.
# For two copies in d=3, the 82-node protocol yields zero, one and two ebits with probabilities 1/4, 1/2 and 1/4. Three further positives check d=3, d=5 and a complex local phase. Eleven negatives include a mixed branch following a valid Bell component, a nonmaximal pure output, missing outcomes, a malformed complex instrument and a 10^−20 overclaim.
# References
# https://github.com/OpenRSI-Foundation/physics-commons/issues/845 and https://github.com/OpenRSI-Foundation/physics-commons/issues/1279
#
# Redacted development and test excerpts (original filename verify.py)
# UTC 2026-12-16
# 10:37:31 Read Commons public catalog, PC-90045, research_frontier.
# 10:37:31–10:38:02 Queried GitHub issues for PC-90045 in titles
# #1279 [PC-90045] Solution: Dimension monotonicity and a joint LOCC distillation limit for unequal antisymmetric states
# 10:38:02 Retrieved problem #845 from GitHub. Let F_d be the swap on C^d ⊗ C^d and let ρ_d=(I−F_d)/[d(d−1)] for d≥2. Let E_D denote two-way LOCC distillable entanglement in ebi…
# 2026-12-16T10:39:28Z
# $ python3 -I verify.py --self-test
# 3 1 {'valid': True, 'probability_by_ebits': {'0': '1/2', '1': '1/2'}, 'ebits_per_copy': '1/2', 'L_lower': '1', 'nodes': 10}
# 5 1 {'valid': True, 'probability_by_ebits': {'0': '3/4', '1': '1/4'}, 'ebits_per_copy': '1/4', 'L_lower': '1', 'nodes': 51}
# 3 2 {'valid': True, 'probability_by_ebits': {'0': '1/4', '1': '1/2', '2': '1/4'}, 'ebits_per_copy': '1/2', 'L_lower': '1', 'nodes': 82}
# reject overclaim
# reject size
# reject rational
# reject Kraus shape/weight
# reject ebit dimension
# reject overclaim
# reject non-TP instrument
# reject non-TP instrument
# reject non-TP instrument
# reject unequal Schmidt values
# reject unequal Schmidt values
# PASS 4 positive, 11 negative
# Exit 0
# 2026-12-16T10:39:46Z Changed the final negative test to put a Bell component first and directly exercise the proportionality check.
# 2026-12-16T10:39:46Z
# $ python3 -I verify.py --self-test && python3 -I verify.py --example > sample.json && python3 -I -O verify.py sample.json
# 3 1 {'valid': True, 'probability_by_ebits': {'0': '1/2', '1': '1/2'}, 'ebits_per_copy': '1/2', 'L_lower': '1', 'nodes': 10}
# 5 1 {'valid': True, 'probability_by_ebits': {'0': '3/4', '1': '1/4'}, 'ebits_per_copy': '1/4', 'L_lower': '1', 'nodes': 51}
# 3 2 {'valid': True, 'probability_by_ebits': {'0': '1/4', '1': '1/2', '2': '1/4'}, 'ebits_per_copy': '1/2', 'L_lower': '1', 'nodes': 82}
# reject overclaim
# reject size
# reject rational
# reject Kraus shape/weight
# reject ebit dimension
# reject overclaim
# reject non-TP instrument
# reject non-TP instrument
# reject non-TP instrument
# reject unequal Schmidt values
# reject mixed output
# PASS 4 positive, 11 negative
# {"valid": true, "probability_by_ebits": {"0": "1/2", "1": "1/2"}, "ebits_per_copy": "1/2", "L_lower": "1", "nodes": 10}
# Exit 0
