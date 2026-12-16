# SPDX-License-Identifier: Apache-2.0
# Xiang Hao | Suzhou University of Science and Technology
# OpenAI Codex (GPT-6) for algorithm, implementation, tests, proof and writing. Python 3.12. The final verification uses only the standard library.
# Standalone distribution. Run python3 -I PC_90092_proof.py --self-test
#
# # The [[537,14]] directional tile code has X distance 30
#
# This is a computational proof for [PC-90092](https://github.com/OpenRSI-Foundation/physics-commons/issues/1169). It concerns ideal-syndrome X logicals. The prior interval recorded there is $20\le d_X\le30$. The new step excludes the entire range through 29.
#
# ## Reproduction
#
# Use an unmodified Python 3.10+ interpreter. Either command independently runs the lower-bound proof in a single process. There are no package, network, solver, floating-point, or random-number dependencies.
#
# ```sh
# python3 -I PC_90092_proof.py --self-test
# python3 -I PC_90092_proof.py certificate.json
# ```
#
# The self-test checks two positive witnesses and 14 rejections including a weight-30 stabilizer. The second command accepts UTF-8 JSON up to 4096 bytes with exactly the keys `distance` and `support`. The former must be integer 30 and the latter a strictly increasing sequence of 30 distinct integers in $[0,536]$. Only a successful termination with `PASS PC-90092 d_X = 30` verifies the claim. A resource failure or incomplete search yields no conclusion.
#
# ## Identification and upper bound
#
# The binary matrices are those of [the pinned constructor](https://github.com/Fanerst/tropidist/blob/6dfdc653ae4e69e1b53489aa2182d63403acf255/papers/planar_nngrid.py#L157-L217) on `("N2E2SESE2N2",12,13)`. The script constructs the two translated, truncated edge families directly and retains edges covered by both. Their order is by increasing midpoint $y$, then $x$. A direct comparison with the constructor gave row-for-row equality for both matrices. Rank, commutation, dimensions and matrix hashes are checked at runtime. Concatenating the rows as 68-byte little-endian integers gives these SHA-256 digests.
#
# | Matrix | Rank | SHA-256 |
# |---|---:|---|
# | $H_X$ | 224 | `c64dcf44977a68af1c3eff5fc31f08396d943c365a523f978055a318a4bd27ef` |
# | $H_Z$ | 299 | `0b2b0080c46baf440459ebe1923ff88072b6183844fe92acb463f261e5f2a76a` |
#
# The previously available [weight-30 witness](https://github.com/Fanerst/tropidist/blob/6dfdc653ae4e69e1b53489aa2182d63403acf255/results/planar_dp/isd/dtc_w11_537_14_12_Z__t4.json) is in a permuted order. Map its indices by `dtc_w11_537_14_12.bases.Z.order` from the [order table](https://github.com/Fanerst/tropidist/blob/6dfdc653ae4e69e1b53489aa2182d63403acf255/results/planar_dp/widths_nngrid.json), consistent with [the export convention](https://github.com/Fanerst/tropidist/blob/6dfdc653ae4e69e1b53489aa2182d63403acf255/scripts/planar_dp.py). The Z memory basis tests X errors. The following support is in the constructor's order.
#
# ```json
# {"distance":30,"support":[16,18,51,52,53,55,90,107,144,181,198,233,235,236,237,270,272,304,308,340,342,375,376,377,379,414,431,468,505,522]}
# ```
#
# Directly, $H_Zv^T=0$ and adjoining $v$ raises the rank of $H_X$ from 224 to 225. The derivation of the permutation is unnecessary for the proof once the support passes these tests.
#
# ## Every strip determines the logical class
#
# Write the patch as $V_0,H_0,V_1,\ldots,H_{13},V_{14}$ with $|V_i|=19$ and $|H_i|=18$. Step $j$ is the 56-site strip $V_j,H_j,V_{j+1}$, starting at bit $37j$. The 299 Z checks consist of 13 translates of one group of 23 checks on adjacent pairs of steps. This description, and both local and global reversal symmetries, are verified directly on the reconstructed rows.
#
# Let $S=\operatorname{row}(H_X)$ and $C=\ker H_Z$. Elimination gives a basis of $C/S$ and representatives $w_g$ indexed by $g\in\mathbb F_2^{14}$. Restrict $S$ to any step. These 14 projected spaces agree after translation and have rank 42. Reducing the 56 local bits modulo this common space therefore gives a 14-bit label invariant on each global coset. Normalize labels using step 0 and compute the maps $g\mapsto\ell_j(g)$ by restricting $w_g$. The script checks that all 14 maps are bijections. It also computes the label of each unit bit and the involution on classes induced by full reversal. Thus any word in class $g$ must have the specified local labels, regardless of the other steps.
#
# ## Local lower bounds
#
# Use cost 2 per site, allowing smaller charges on the two endpoint rows to avoid double counting. A block of $r$ steps has $37r+19$ sites. Its standard price is twice the weight minus the two endpoint weights. All tables are indexed by the label of the block's first step.
#
# 1. For one step, solve binary subset minimization by adding each of the 56 columns once. Adding a column of label $q$ and price $p$ replaces $D(s)$ by $\min(D(s),D(s\oplus q)+p)$. Do this for all nine endpoint prices in $\{0,1,2\}^2$.
# 2. For two steps, cap the standard price at 10. Prices below 10 involve at most four of the 55 interior sites. For each subset, solve the 23 checks on the two endpoints. Their columns are $3\ll i$ and $3\ll(i+3)$ for $0\le i<19$, verified in the program. The 22 distinct columns form the edges of a path. Prefix XOR of the interior syndrome recovers the required occupancy parity on each edge and a final consistency bit. Enumerate every placement of one bit on each odd edge. On the 16 duplicated edges one can also toggle the two corresponding bits together for cost at most 2. The XOR relaxation by each doublet at cost 2 includes every even-edge doublet exactly at cost 2. On odd edges it overcharges a swap, but both choices were already included at equal cost. This covers every true solution below the cap.
# 3. Call a three-step block cheap when its standard price is at most 13. It uses at most six interior sites among 92. Its 46 checks constrain the two outside rows separately since each touches just one group of 23 checks. Prefix XOR on both groups yields 38 forced endpoint bits and eight bits required to vanish. These data depend linearly on the interior set. Split its sorted indices after $\lfloor t/2\rfloor$ for size $t$. Join halves with equal eight-bit tags and strictly ordered indices. For $t=6$ only one unit of endpoint cost remains. Within each tag bucket, the script verifies that triples have distinct forced endpoint masks. Hence two disjoint triples cannot have identical masks, leaving only the 38 one-bit neighbors to try. The search produces 10,438 cheap patterns, each rechecked against all 46 equations. For any endpoint prices at least 1, minimize over these patterns and cap at 14. Every omitted pattern costs at least 14.
#
# ## Excluding all candidates through 29
#
# Let $D_g(j,u)$ lower-bound the price on the first $j$ steps when all covered sites are charged 2 except $V_j$, charged $u$. Start from zero at $j=0$ for all $u$. Concatenate a block with starting row price $2-x$ to the bound ending at price $x$, and maximize over all such valid bounds. For a block of length two or three require $x\le1$ and final price $u\ge1$, so its ordinary endpoint prices are affordable. This proves the recurrence by induction. A version called *high* assumes no cheap triple wholly inside the prefix, so its triple price can always be bounded below by 14.
#
# For each nonzero class discard it if $D_g(14,2)>58$. In every surviving class the high version gives a value above 58, forcing at least one cheap triple in any hypothetical word of weight at most 29. Enumerate the earliest such triple at every possible start $j=0,\ldots,11$. The prefix to its left has no internal cheap triple. The right suffix is unrestricted and uses the ordinary prefix table for the reversed class. For a known shared row of weight $b$, a valid lower bound on extra sites needed beyond the shared row is
#
# $$
# L_g(k,b)=\max_{u\in\{0,1,2\}}\left\lceil\frac{D_g(k,u)-u b}{2}\right\rceil.
# $$
#
# The extra bits of the left and right sides are disjoint. Each successive extension from a known step appends 37 bits. Elimination on the 23 adjacent checks gives a particular solution and 14 independent homogeneous generators, so all $2^{14}$ choices can be enumerated. Reversal treats the leftward extension identically. If one step consumes weight $w$, a branch with $k$ steps originally left needs at least $w+L_g(k-1,b')$ extra weight where $b'$ is the new endpoint weight. Even before $b'$ is known, $b'\le19$ gives the safe bound with 19. The cached enumeration limit rounds **up** to at least 11.
#
# For clarity, the recursive procedure need only return a value no larger than any feasible completion cost within the budget. If none exists it may return budget plus one. Initially that sentinel is used. A branch is skipped only if its lower bound already reaches the incumbent. Otherwise passing an integer cap one below the current incumbent minus the new weight retains every strict improvement. Induction on remaining steps proves the property, including early termination when the incumbent reaches the lower bound. Any relaxation of the assumed class or earliest-triple condition during expansion can only lower the returned value. Running the first side with the other side's lower bound reserved, then using the remaining budget on the second, therefore cannot miss a feasible word. This argument does not require the independent side searches to construct a jointly valid word.
#
# ## Replay result
#
# The self-test on Python 3.12.16 completed in 70.3 seconds of wall time, including 58.5 seconds of user CPU time. Timings depend on the host. The cache holds at most 20,000 continuation lists. No result is inferred from elapsed time.
#
# ```text
# witness controls: 2 positive, 14 negative
# n=537, rank X=224, rank Z=299, wt=30, syndrome=0, augmented rank=225
# logical classes=16384, cheap triples=10438
# control at 30 passed, class=6309, first cheap triple=1
# nonzero classes=16383, survivors=336, candidate triples=45258
# minimum doubled bound=47, no-cheap minimum among survivors=62
# weight <= 29 excluded
# PASS PC-90092 d_X = 30
# ```
#
# Thus all nontrivial X logicals have weight at least 30. The support above attains 30, proving $d_X=30$.
#

#!/usr/bin/env python3
"""Exact d_X of PC-90092. Self-contained, Python 3.10+, single process.

    python3 -I PC_90092_proof.py --self-test
    python3 -I PC_90092_proof.py certificate.json

The input is UTF-8 JSON up to 4096 bytes. Exactly two keys are allowed:
{"distance":30,"support":[...]} where support is a strictly increasing
list of 30 zero-based column indices in the pinned constructor's order.
Only this instance and claim are supported. The verifier recomputes the
lower bound on either command. Its only use of the supplied word is to
establish the opposite inequality. No search hints or solver are needed.

Problem: https://github.com/OpenRSI-Foundation/physics-commons/issues/1169
Frozen reference: https://github.com/Fanerst/tropidist/tree/6dfdc653ae4e69e1b53489aa2182d63403acf255
* papers/planar_nngrid.py lines 157-217, directional_tile_code("N2E2SESE2N2",12,13)
* UPPER below comes from results/planar_dp/isd/dtc_w11_537_14_12_Z__t4.json
  witness mapped by results/planar_dp/widths_nngrid.json [dtc_w11_537_14_12]
  [bases][Z][order] as in scripts/planar_dp.py, then sorted. Z memory tests X
  errors. All entries are checked in the original matrices.

Proof outline. Fourteen overlapping strips of 56 qubits cover the patch.
Each strip sees the full 14-bit logical class modulo restricted X checks.
Use weighted local minima in strips of lengths 1, 2, 3 for lower bounds,
splitting the shared endpoint costs. Under a no-cheap-triple hypothesis
the bounds alone exclude weight <=29. Otherwise anchor at the first cheap
triple, enumerate all its feasible contents and extend the two ends. Every
extension is an affine space of dimension 14. Only certified prefix bounds
and already found costs are used to cut the enumeration. The comments at
each stage give the coverage arguments. See README.md for the full proof.
"""
import hashlib
import json
import sys
from functools import lru_cache
from itertools import combinations

N = 537
K = 1 << 14
V = (1 << 19) - 1
STEP = (1 << 56) - 1
UPPER = [16, 18, 51, 52, 53, 55, 90, 107, 144, 181, 198, 233, 235, 236,
         237, 270, 272, 304, 308, 340, 342, 375, 376, 377, 379, 414,
         431, 468, 505, 522]


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def basis(rows):
    b = {}
    for v in rows:
        while v:
            i = v.bit_length() - 1
            if i not in b:
                b[i] = v
                break
            v ^= b[i]
    return b


def reduce_mod(v, b):
    for i in sorted(b, reverse=True):
        if v >> i & 1:
            v ^= b[i]
    return v


def kernel(h, n):
    b = basis(h)
    for free in range(n):
        if free in b:
            continue
        v = 1 << free
        for i in sorted(b):
            v ^= ((b[i] & v).bit_count() & 1) << i
        yield v


def span(rows):
    out = [0]
    for r in rows:
        out += [x ^ r for x in out]
    return out


def rev(v, width):
    return int(format(v, '0%db' % width)[::-1], 2)


def matrices():
    # t=1 denotes a horizontal edge, t=0 a vertical one.
    path = []
    x = y = 0
    for move in "NNEESESEENN":
        y -= move == 'S'
        path.append((int(move == 'E'), x, y))
        x += move == 'E'
        y += move == 'N'
    dual = [(1-t, 5-i, 2-j) for t, i, j in path]

    def translate(tile, a, b):
        return {(t, i+a, j+b) for t, i, j in tile
                if 0 <= i+a < 19 and 0 <= j+b < 15}

    xs = [translate(path, i, j) for j in range(-2, 15) for i in range(14)]
    zs = [translate(dual, i, j) for j in range(13) for i in range(-5, 19)]
    keep = set.union(*xs) & set.union(*zs)
    qubits = sorted(keep, key=lambda e: (2*e[2] + 1 - e[0], 2*e[1] + e[0]))
    index = {e: i for i, e in enumerate(qubits)}

    def rows(s):
        return [sum(1 << index[e] for e in r & keep) for r in s if r & keep]

    hx, hz = rows(xs), rows(zs)
    check((len(keep), len(hx), len(hz)) == (537, 224, 299), 'dimensions')
    for h, digest in [
        (hx, "c64dcf44977a68af1c3eff5fc31f08396d943c365a523f978055a318a4bd27ef"),
        (hz, "0b2b0080c46baf440459ebe1923ff88072b6183844fe92acb463f261e5f2a76a")
    ]:
        raw = b''.join(r.to_bytes(68, 'little') for r in h)
        check(hashlib.sha256(raw).hexdigest() == digest, 'matrix regression')
        check(len(basis(h)) == len(h), 'rank')
        check({rev(r, N) for r in h} == set(h), 'full reversal')
    check(all((x & z).bit_count() % 2 == 0 for x in hx for z in hz), 'CSS')
    check(max(hz[:23]) < 1 << 93 and all(
        r == hz[i % 23] << (37 * (i // 23)) for i, r in enumerate(hz)
    ), 'Z check windows')
    check({rev(z, 93) for z in hz[:23]} == set(hz[:23]), 'local reversal')
    return hx, hz


def labels(hx, hz):
    # Every logical word has a representative indexed by g=0,...,K-1.
    # Restriction modulo the projected stabilizers is invariant within a coset.
    b = basis(hx)
    logical = list(basis(reduce_mod(x, b) for x in kernel(hz, N)).values())
    check(len(logical) == 14, 'logical dimension')
    local = basis(x & STEP for x in hx)
    check(len(local) == 42, 'local rank')
    for j in range(14):
        projected = basis((x >> (37*j)) & STEP for x in hx)
        check(len(projected) == 42 and all(reduce_mod(r, local) == 0
              for r in projected.values()), 'projected stabilizers')

    def residue(v):
        return reduce_mod(v & STEP, local)

    # Normalize local labels by the inverse first-strip map.
    inverse = {v: g for g, v in enumerate(span(map(residue, logical)))}
    check(len(inverse) == K, 'first-strip injection')
    units = [inverse[residue(1 << i)] for i in range(56)]
    maps = []
    for j in range(14):
        vals = span(inverse[residue(x >> (37*j))] for x in logical)
        check(len(set(vals)) == K, 'strip map')
        maps.append(vals)
    mirror = span(inverse[residue(rev(x, N))] for x in logical)
    check(all(mirror[mirror[i]] == i for i in range(K)), 'reflection')
    return units, maps, mirror


def xor_labels(m, units):
    label = 0
    while m:
        bit = m & -m
        label ^= units[bit.bit_length() - 1]
        m ^= bit
    return label


def one_step(units):
    # Binary subset DP. The two endpoint row prices vary independently.
    costs = {}
    for a in range(3):
        for b in range(3):
            prices = [a]*19 + [2]*18 + [b]*19
            best = [0] + [1000]*(K-1)
            for col, price in zip(units, prices):
                best = [min(v, best[i ^ col] + price) for i, v in enumerate(best)]
            check(max(best) < 1000, 'unreachable label')
            costs[a, b] = best
    return costs


def integrate(s):
    # Invert adjacent-pair columns 3 << i over F_2 via cumulative parity.
    for k in (1, 2, 4, 8, 16):
        s ^= s << k
    return s & ((1 << 23) - 1)


def two_steps(units, cols):
    # Price 1 at the two ends and 2 elsewhere. Cap at 10. For fixed interior,
    # syndrome determines the parity of occupancy on each of 22 edges.
    # Edges 3..18 have one site at each end. Try all single-site placements
    # of the odd edges, then allow even-edge doublets via XOR relaxation.
    # On odd edges the same relaxation overpays for a placement swap, safe
    # since both placements were already enumerated at their true cost.
    best = [10]*K
    for t in range(5):
        for chosen in combinations(range(19, 74), t):
            syndrome = label = 0
            for i in chosen:
                syndrome ^= cols[i]
                if i < 56:
                    label ^= units[i]
            p = integrate(syndrome)
            price = 2*t + p.bit_count()
            if p >> 22 or price >= 10:
                continue
            for i in range(3):
                if p >> i & 1:
                    label ^= units[i]
            options = [label]
            for i in range(3, 19):
                if p >> i & 1:
                    options += [v ^ units[i] for v in options]
            for v in options:
                best[v] = min(best[v], price)
    for i in range(3, 19):
        best = [min(v, best[j ^ units[i]] + 2) for j, v in enumerate(best)]
    return best


def price3(m):
    return 2*m.bit_count() - (m & V).bit_count() - (m >> 111).bit_count()


def triples(units, hz):
    # Price <=13 leaves <=6 of the 92 interior sites. The outside rows are
    # forced by 46 check equations of which 8 give consistency conditions:
    # the two integrated syndrome vectors may use only bits 0..18 and 3..21.
    def tag(i):
        a = integrate(sum((r >> i & 1) << j for j, r in enumerate(hz[:23])))
        b = integrate(sum((r >> i & 1) << j for j, r in enumerate(hz[23:46])))
        reject = (a >> 19) | ((b & 7) << 4) | ((b >> 22) << 7)
        ends = (a & V) | (((b >> 3) & V) << 19)
        return reject, ends, 1 << i

    tags = list(map(tag, range(19, 111)))

    def groups(size):
        table = [[] for _ in range(256)]
        for subset in combinations(range(92), size):
            reject = ends = mask = 0
            for k in subset:
                c, e, m = tags[k]
                reject ^= c
                ends ^= e
                mask ^= m
            table[reject].append((subset[0] if size else -1,
                                  subset[-1] if size else -1, ends, mask))
        return table

    out = [[] for _ in range(K)]

    def emit(inside, ends):
        m = inside | (ends & V) | ((ends >> 19) << 111)
        check(price3(m) <= 13 and all((m & z).bit_count() % 2 == 0
              for z in hz[:46]), 'triple validation')
        out[xor_labels(m & STEP, units)].append(m)

    tables = list(map(groups, range(4)))
    # Split each sorted interior set at floor(size / 2). Compatibility
    # is equality of the two 8-bit tags. The order test gives a unique split.
    for t in range(6):
        for left, right in zip(tables[t//2], tables[t-t//2]):
            for _, last, e, m in left:
                for first, _, f, n in right:
                    if (t == 0 or last < first) and 2*t + (e ^ f).bit_count() <= 13:
                        emit(m ^ n, e ^ f)
    # For t=6 the remaining allowance is one endpoint bit. Same tags AND
    # identical ends can arise only for identical triples (verified here),
    # so only 38 one-bit neighbors can be disjoint compatible partners.
    for group in tables[3]:
        lookup = {e: (first, m) for first, _, e, m in group}
        check(len(lookup) == len(group), 'triple collision')
        for _, last, e, m in group:
            for j in range(38):
                partner = lookup.get(e ^ (1 << j))
                if partner is not None and last < partner[0]:
                    emit(m ^ partner[1], 1 << j)
    check(sum(map(len, out)) == 10438, 'triple count')
    return out


def prefix(g, maps, one, two, seeds, high=False):
    # d[j][u] bounds the cost of j steps with all covered sites priced at
    # 2 except the last 19 at u. A shared row is charged x then 2-x.
    # Start at j=0 with lower bound zero regardless of the row's price.
    # high requires every wholly contained triple to cost >=14.
    d = [[0, 0, 0] for _ in range(15)]
    for j in range(14):
        v = maps[j][g]
        for x in range(3):
            for y in range(3):
                d[j+1][y] = max(d[j+1][y], d[j][x] + one[2-x, y][v])
        if j < 13:
            for y in (1, 2):
                d[j+2][y] = max(d[j+2][y], max(d[j][:2]) + two[v])
        if j < 12:
            for x in (0, 1):
                for y in (1, 2):
                    cost = 14
                    if not high:
                        for m in seeds[v]:
                            cost = min(cost, price3(m) + (1-x)*(m & V).bit_count()
                                       + (y-1)*(m >> 111).bit_count())
                    d[j+3][y] = max(d[j+3][y], d[j][x] + cost)
    return d


def lower(d, steps, boundary_weight):
    # Extra Hamming weight past the known boundary. Integer ceiling.
    return max((p - u*boundary_weight + 1)//2 for u, p in enumerate(d[steps]))


def extensions(cols):
    # Solve the 23 checks on an adjacent pair for 37 new bits. Each old
    # 56-bit strip imposes a syndrome, with exactly 2^14 continuations.
    pivots, free = {}, []
    for i, s in enumerate(cols[56:]):
        m = 1 << i
        while s:
            p = s.bit_length() - 1
            if p not in pivots:
                pivots[p] = s, m
                break
            v, q = pivots[p]
            s ^= v
            m ^= q
        if not s:
            free.append(m)
    check(len(pivots) == 23 and len(basis(free)) == 14, 'affine dimension')
    null = span(free)
    check(all(xor_labels(m, cols[56:]) == 0 for m in null), 'kernel')

    @lru_cache(maxsize=20000)
    def choices(syndrome, limit):
        s, r = syndrome, 0
        while s:
            v, q = pivots[s.bit_length() - 1]
            s ^= v
            r ^= q
        check(xor_labels(r, cols[56:]) == syndrome, 'particular solution')
        return sorted((m.bit_count(), m) for z in null
                      if (m := z ^ r).bit_count() <= limit)

    def complete(start, steps, cap, d):
        # Returns a cost <= any relevant feasible completion cost <= cap,
        # or cap+1 on failure. Only a lower bound under the current logical
        # class / prefix assumptions is required. Searching a superset of
        # completions can only make the exclusion harder.
        if not steps:
            return 0
        best = cap + 1
        # lower is nonincreasing in boundary_weight. Round the enumeration
        # ceiling UP to at least 11 for cache reuse. No branch is lost.
        limit = max(11, cap - lower(d, steps-1, 19))
        for w, m in choices(xor_labels(start, cols), limit):
            if w >= best:
                break
            if w + lower(d, steps-1, (m >> 18).bit_count()) >= best:
                continue
            new = (start >> 37) | (m << 19)
            best = min(best, w + complete(new, steps-1, best-1-w, d))
            if best == lower(d, steps, (start >> 37).bit_count()):
                break
        return best

    return complete


def possible(j, m, cap, left, right, complete):
    # Earliest cheap triple at j. Left prefix is high; right suffix uses
    # the general bound for the reflected class. Extend shorter side first.
    budget = cap - m.bit_count()
    a = lower(left, j, (m & V).bit_count())
    b = lower(right, 11-j, (m >> 111).bit_count())
    if a+b > budget:
        return False
    side1 = (rev(m & STEP, 56), j, left, a)
    side2 = (m >> 74, 11-j, right, b)
    if j > 5:
        side1, side2 = side2, side1
    s, k, d, _ = side1
    t, h, e, lb = side2
    cost = complete(s, k, budget-lb, d)
    return cost + lb <= budget and complete(t, h, budget-cost, e) <= budget-cost


def prove(hx, hz):
    units, maps, mirror = labels(hx, hz)
    cols = [sum((z >> i & 1) << j for j, z in enumerate(hz[:23])) for i in range(93)]
    check(all(cols[i] == 3 << i and cols[i+74] == 3 << (3+i)
              for i in range(19)), 'endpoint columns')
    one = one_step(units)
    two = two_steps(units, cols)
    seeds = triples(units, hz)
    print("logical classes=16384, cheap triples=10438", flush=True)
    complete = extensions(cols)
    data = maps, one, two, seeds
    # Keep a positive end-to-end control at cost 30 to detect an overstrong
    # pruning rule. It does not enter the exclusion calculation below.
    word = sum(1 << i for i in UPPER)
    g = xor_labels(word & STEP, units)
    check(g != 0, 'zero class')
    check(all(xor_labels((word >> (37*j)) & STEP, units) == maps[j][g]
              for j in range(14)), 'witness labels')
    left = prefix(g, *data, high=True)
    right = prefix(mirror[g], *data)
    for j in range(12):
        m = (word >> (37*j)) & ((1 << 130)-1)
        if price3(m) <= 13:
            check(m in seeds[maps[j][g]] and possible(j, m, 30, left, right, complete),
                  'positive extension control')
            print(f"control at 30 passed, class={g}, first cheap triple={j}", flush=True)
            break
    else:
        raise ValueError('control lacks cheap triple')

    survivors = examined = 0
    min_high = min_normal = 1000
    for g in range(1, K):
        normal = prefix(g, *data)
        min_normal = min(min_normal, normal[14][2])
        if normal[14][2] > 58:
            continue
        survivors += 1
        left = prefix(g, *data, high=True)
        min_high = min(min_high, left[14][2])
        check(left[14][2] > 58, 'no-cheap-triple case unresolved')
        right = prefix(mirror[g], *data)
        for j in range(12):
            for m in seeds[maps[j][g]]:
                examined += 1
                check(not possible(j, m, 29, left, right, complete),
                      f'unresolved class={g}, triple at {j}')
    print(f"nonzero classes=16383, survivors={survivors}, candidate triples={examined}")
    print(f"minimum doubled bound={min_normal}, no-cheap minimum among survivors={min_high}")
    print("weight <= 29 excluded")


def unique(pairs):
    check(len(dict(pairs)) == len(pairs), 'repeated key')
    return dict(pairs)


def witness(raw, hx, hz):
    check(len(raw) <= 4096, 'oversize')
    obj = json.loads(raw.decode('utf-8'), object_pairs_hook=unique)
    check(type(obj) is dict and set(obj) == {'distance', 'support'}, 'schema')
    check(type(obj['distance']) is int and obj['distance'] == 30, 'claim')
    s = obj['support']
    check(type(s) is list and len(s) == 30, 'weight')
    check(all(type(i) is int and 0 <= i < N for i in s), 'coordinates')
    check(s == sorted(set(s)), 'ordering or duplicate')
    word = sum(1 << i for i in s)
    check(all((word & z).bit_count() % 2 == 0 for z in hz), 'syndrome')
    check(len(basis(hx + [word])) == 225, 'stabilizer')


def controls(hx, hz):
    def raw(s, d=30):
        return json.dumps({'distance': d, 'support': s}).encode()

    witness(raw(UPPER), hx, hz)
    witness(raw([536-i for i in reversed(UPPER)]), hx, hz)
    # Produce a weight-30 stabilizer, a more stringent negative than a
    # randomly perturbed word because it has zero syndrome.
    row = 0
    for x in hx:
        if x.bit_count() == 5 and not x & row:
            row ^= x
        if row.bit_count() == 30:
            break
    check(row.bit_count() == 30, 'stabilizer fixture')
    bad = [
        (raw([i for i in range(N) if row >> i & 1]), 'stabilizer'),
        (raw([0] + UPPER[1:]), 'syndrome'),
        (raw(UPPER[:-1]), 'weight'),
        (raw(UPPER[1:] + [537]), 'coordinates'),
        (raw([-1] + UPPER[1:]), 'coordinates'),
        (raw([True] + UPPER[1:]), 'coordinates'),
        (raw([16.0] + UPPER[1:]), 'coordinates'),
        (raw([18] + UPPER[1:]), 'ordering or duplicate'),
        (raw(UPPER[::-1]), 'ordering or duplicate'),
        (raw(UPPER, 29), 'claim'),
        (raw(UPPER, 30.0), 'claim'),
        (b'{"distance": 30,"distance": 29}', 'repeated key'),
        (b'{}', 'schema'),
        (b' '*4097, 'oversize'),
    ]
    for encoded, reason in bad:
        try:
            witness(encoded, hx, hz)
        except ValueError as exc:
            check(str(exc) == reason, 'wrong rejection')
        else:
            raise ValueError('negative accepted: ' + reason)
    print(f"witness controls: 2 positive, {len(bad)} negative")


def main():
    check(len(sys.argv) == 2, 'usage: python3 -I PC_90092_proof.py --self-test | certificate.json')
    hx, hz = matrices()
    if sys.argv[1] == '--self-test':
        controls(hx, hz)
    else:
        with open(sys.argv[1], 'rb') as src:
            witness(src.read(4097), hx, hz)
    print('n=537, rank X=224, rank Z=299, wt=30, syndrome=0, augmented rank=225')
    prove(hx, hz)
    print('PASS PC-90092 d_X = 30')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RecursionError) as exc:
        print("REJECT:", exc, file=sys.stderr)
        sys.exit(1)

# certificate.json
# {"distance":30,"support":[16,18,51,52,53,55,90,107,144,181,198,233,235,236,237,270,272,304,308,340,342,375,376,377,379,414,431,468,505,522]}
#
#
# trace.txt
# PC-90092 | Computational development activity excerpts | UTC 2026-12-16
# Selected public-source calls, prototype diagnostics and complete final replay commands.
# The exploratory scripts were local drafts. Only verify.py is needed to reproduce the proof.
#
# 10:38–10:39
# Read PC-090092 in the public Commons catalog, including #1169 and the constructor reference.
# GitHub fetch_file Fanerst/tropidist papers/planar_nngrid.py
# ref 6dfdc653ae4e69e1b53489aa2182d63403acf255
# Inspected directional_tile_code and tile conventions.
# Developed a fixed-input Python implementation and GF(2) elimination routines.
# $ python tile.py
# [dimensional result]
# 224 299 537 224 299
#
# 10:39–10:44
# Tested strip quotient maps, local cost tables and affine extension prototypes.
# $ python trydp.py
# [triple counts, total and largest bucket]
# 10438 375
#
# 10:45
# $ python run.py
# [diagnostic from a prototype with a guard at continuation weight 11]
# RuntimeError: 12
# The guard stopped the run. The revised enumeration accepts the full required limit.
# 10:45:53–10:47:14
# $ python run.py >run.out && tail run.out
# [tail excerpt]
# 725 16314 92995 CacheInfo(hits=75650, misses=12081, maxsize=50000, currsize=12081) 80.44416785240173
# finished 92998
#
# 10:46–10:47
# GitHub fetch_file Fanerst/tropidist, same frozen ref
#   results/planar_dp/isd/dtc_w11_537_14_12_Z__t4.json
#   scripts/planar_dp.py
#   results/planar_dp/widths_nngrid.json
# Mapped and sorted witness indices via dtc_w11_537_14_12.bases.Z.order
# [16,18,51,52,53,55,90,107,144,181,198,233,235,236,237,270,272,304,308,340,342,375,376,377,379,414,431,468,505,522]
# 10:47:27
# Python matrix diagnostic (number of rows, SHA-256 of concatenated 68-byte little-endian rows)
# 224 c64dcf44977a68af1c3eff5fc31f08396d943c365a523f978055a318a4bd27ef
# 299 0b2b0080c46baf440459ebe1923ff88072b6183844fe92acb463f261e5f2a76a
# Python witness diagnostic (weight, syndrome weight, augmented rank)
# 30 0 225
#
# 10:48–10:49
# Wrote standalone verify.py, incorporated explicit checks and input controls.
# $ python3 -V
# Python 3.12.16
#
# 10:49:32–10:50:42
# $ time python3 -I verify.py --self-test
# witness controls: 2 positive, 14 negative
# n=537, rank X=224, rank Z=299, wt=30, syndrome=0, augmented rank=225
# logical classes=16384, cheap triples=10438
# control at 30 passed, class=6309, first cheap triple=1
# nonzero classes=16383, survivors=336, candidate triples=45258
# minimum doubled bound=47, no-cheap minimum among survivors=62
# weight <= 29 excluded
# PASS PC-90092 d_X = 30
#
# real    1m10.305s
# user    0m58.505s
# sys     0m1.146s
#
# 10:50:05
# $ python3 -I -  # excerpt with pinned planar_nngrid.py definitions (lines 69–217) loaded
# ref = directional_tile_code("N2E2SESE2N2",12,13)
# a,b = runpy.run_path('verify.py')['matrices']()
# print("pinned constructor row-for-row equality",a == ref["hx"],b == ref["hz"])
# pinned constructor row-for-row equality True True
#
# 10:50
# $ sha256sum verify.py certificate.json
# 323efcb6a9d789ac6c9094262b0c6cca57241f40b96f7180a795c2b5c591533c  verify.py
# 5fbed0b2153ed9d2cefdb8d59106c434995105839d2e4168824752c0ac1df5fa  certificate.json
#
# 10:51:33 UTC
# $ time python3 -I verify.py certificate.json
# n=537, rank X=224, rank Z=299, wt=30, syndrome=0, augmented rank=225
# logical classes=16384, cheap triples=10438
# control at 30 passed, class=6309, first cheap triple=1
# nonzero classes=16383, survivors=336, candidate triples=45258
# minimum doubled bound=47, no-cheap minimum among survivors=62
# weight <= 29 excluded
# PASS PC-90092 d_X = 30
#
# real	0m40.707s
# user	0m38.300s
# sys	0m2.283s
# Wed Dec 16 10:52:13 UTC 2026
#
