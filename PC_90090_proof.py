# SPDX-License-Identifier: Apache-2.0
# Xiang Hao | Suzhou University of Science and Technology
# OpenAI Codex (GPT-6) for algorithm, code, tests, proof and writing. Python 3.12.16 and GCC 14.2.0 with OpenMP.
# Standalone distribution. The text sections below correspond to the named files in the original working directory. The C++ source is embedded. Use the command in this header.
# OMP_NUM_THREADS=3 python3 -IS PC_90090_proof.py
#
# # PC-90090 | The 684-qubit Tanner code has distance 29
#
# For the frozen `TN_684_2_25to29` instance, the result is **d = 29**. The computation excludes nontrivial X and Z words through weight 28. The published DistQLDPC Z witness attains 29. This determines the requested minimum without determining the separate X minimum above the cutoff.
#
# The method projects the 684 physical bits to 228 parities that retain both logical tests. A finite search over cyclic support orbits followed by local compatibility checks excludes every projection of a lighter logical word. The search does not rely on the previously reported lower bound of 25.
#
# - [Proof and coverage argument](proof.md)
# - [Python reconstruction, rank checks and launcher](PC_90090_proof.py) and [C++ search](search.cpp)
# - [Three-thread run](run.log), [single-thread replay](replay.log) and [work log](log.md)
# - [Activity summary and execution output](trace/activity.jsonl)
#
# ## Offline replay
#
# Use Python 3.10 or later, GCC with C++20 and OpenMP, and a writable temporary directory. No Python dependencies are needed. From the directory containing these files, run
#
# ```sh
# python3 -IS PC_90090_proof.py --quick
# OMP_NUM_THREADS=3 python3 -IS PC_90090_proof.py
# ```
#
# The first command checks the reconstruction, hashes, CSS relations, logical tests and the upper witness. The second command also compiles the search in a temporary directory and checks both sectors. It should end with `PASS d_X >= 29, d_Z = 29, d = 29`. The `--sector X` and `--sector Z` options run just one sector. A single-sector invocation cannot establish the overall distance. To compare directly with downloaded originals, add `--compare /path/to/tier5`, pointing at a directory containing both named matrix files.
#
# ## Inputs and acknowledgments
#
# The [problem](https://openrsi.foundation/openrsi-physics/#commons/p/PC-90090) was proposed by Qingyun Qian in [issue 1166](https://github.com/OpenRSI-Foundation/physics-commons/issues/1166). The supplied problem record specifies expert verification. The software here is an independent computational proof, with no official checker verdict.
#
# The frozen [Hx](https://github.com/guluchen/DistQLDPC/blob/fae495bce77d6fff2cbb308aaca0676b45c8e98e/data/matrices/tier5/TN_684_2_25to29_Hx.txt), [Hz](https://github.com/guluchen/DistQLDPC/blob/fae495bce77d6fff2cbb308aaca0676b45c8e98e/data/matrices/tier5/TN_684_2_25to29_Hz.txt) and [weight-29 witness](https://github.com/guluchen/DistQLDPC/blob/fae495bce77d6fff2cbb308aaca0676b45c8e98e/optimization/experiments/GH-146/witnesses/renamed-2026-11-07/TN_684_2_25to29.Z.w29.txt) are from guluchen/DistQLDPC commit `fae495bce77d6fff2cbb308aaca0676b45c8e98e`. The upper witness is credited to the GH-146 search.
#
# Qingyun Qian's [PC-90089 Tanner calculation](https://github.com/QingyunQian/OpenProblemHunter/tree/3e80e2e84bff1e3fdecffd7d87fcd48363341655/problems/PC-090089-tanner-distance) was consulted for the bipartite local-label viewpoint and the use of logical tests. The projection, restricted local cost tables, support elimination and compatibility calculation here are specific to the 684-qubit instance. This package was developed and run with OpenAI Codex, Python and GCC/OpenMP. No claim of independent human verification is made.

#!/usr/bin/env python3
"""Offline checker for PC-090090. Only Python >=3.10, GCC and OpenMP needed."""
import argparse
from hashlib import sha256
from math import comb
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

# The two hashes refer to DistQLDPC at fae495bce77d6fff2cbb308aaca0676b45c8e98e.
SHA = {
    'x': 'f5340a01b17f7ec1d259b85530511b9432e27343ba41f2cc7e5c08e9880b6bf0',
    'z': 'b66a218847dddedd263a8691b34090dd6a39f70556b16697edaa7c6d20fe7770',
}
# Published DistQLDPC GH-146 Z witness, zero-based positions.
W = [0, 5, 6, 15, 48, 104, 228, 233, 234, 243, 276, 332, 342, 347, 348,
     357, 390, 446, 575, 579, 585, 595, 608, 617, 618, 636, 646, 652, 671]
A = [0, 0, 0, 0, 0, 10]
B = [0, 1, 4, 4, 7, 8]
LABELS = {
    'x': [([3,5,6,1,2,4], [1,2,4,3,5,6]), ([3,5,4,6,2,1], [1,2,5,3,6,4])],
    'z': [([1,2,4,3,5,6], [3,5,2,1,4,6]), ([1,2,6,4,5,3], [3,5,6,1,2,4])],
}
TAG = {'x': (1, 52), 'z': (4, 11)}

def rank(rows):
    pivots = {}
    for v in rows:
        while v:
            i = v.bit_length() - 1
            if i not in pivots:
                pivots[i] = v
                break
            v ^= pivots[i]
    return len(pivots)

def pair(u, v):
    return (u & v).bit_count() & 1

def instance(h, compare):
    rows = [0] * 342
    edges = []
    tags = [0, 0]
    for i in range(6):
        for j in range(6):
            labs = []
            for u, v in LABELS[h]:
                label = sum(v[j] << (3*k) for k in range(3) if u[i] >> k & 1)
                assert ((label ^ (label >> 6)) & 7) == (v[j] if (45 >> i & 1) else 0)
                labs.append(label)
            for g in range(19):
                e = 114*i + 19*j + g
                a, b = (g, g+A[i]+B[j]) if h == 'x' else (g+B[j], g+A[i])
                a, b = a % 19, b % 19
                edges.append((a, b, *labs))
                for s, p in enumerate([a, b]):
                    for k in range(9):
                        if labs[s] >> k & 1:
                            rows[171*s + 19*k + p] |= 1 << e
                if (45 >> i & 1) and (TAG[h][0] >> j & 1):
                    tags[0] |= 1 << e
                if i == 5 and (TAG[h][1] >> j & 1):
                    tags[1] |= 1 << e
    for s in (0, 1):
        for p in range(19):
            seq = [e[s+2] for e in edges if e[s] == p]
            assert len(seq) == len(set(seq)) == 36 and min(seq) > 0
    data = ''.join(' '.join(f'{r:0684b}'[::-1]) + '\n' for r in rows).encode('ascii')
    assert sha256(data).hexdigest() == SHA[h]
    if compare is not None:
        assert (compare / f'TN_684_2_25to29_H{h}.txt').read_bytes() == data
    assert rank(rows) == 341 and rank(rows + tags) == 343
    print(f'H{h} 342x684 rank=341 augmented=343 sha256={SHA[h]}')
    return rows, edges, tags

def audit(compare):
    records = {h: instance(h, compare) for h in 'xz'}
    for h, other in [('x', 'z'), ('z', 'x')]:
        r, _, t = records[h]
        assert all(pair(u, v) == 0 for u in r + t for v in records[other][0])
    print('CSS orthogonality and both two-bit quotient tests passed')
    w = sum(1 << k for k in W)
    assert len(W) == len(set(W)) == w.bit_count() == 29
    assert not any(pair(w, r) for r in records['x'][0])
    assert rank(records['z'][0] + [w]) == 342
    tag = [pair(w, t) for t in records['x'][2]]
    assert any(tag)
    print(f'GH-146 Z witness weight=29 syndrome=0 rank(Hz + witness)=342 tag={tag}')
    return records

def run(compiled, h, edges):
    sector = 'X' if h == 'z' else 'Z'
    data = [f'{a} {b} {x} {y}' for a, b, x, y in edges]
    data += [' '.join(map(str, W))]
    output = subprocess.check_output([str(compiled), sector], text=True,
                                     input='\n'.join(data) + '\n')
    print(output, end='', flush=True)
    rows = [x.split() for x in output.splitlines() if x.startswith('support ')]
    assert len(rows) == 9
    for t, row in enumerate(rows, start=1):
        assert int(row[1]) == t and int(row[2]) * 19 == comb(19, t)
        assert int(row[-1]) == 0
    assert output.endswith(f'{sector} PASS\n')

def main():
    if not __debug__:
        raise SystemExit('Run with Python assertions enabled.')
    ap = argparse.ArgumentParser()
    ap.add_argument('--compare', type=Path, help='optional local directory with both frozen matrices')
    ap.add_argument('--quick', action='store_true', help='matrix checks and witness only')
    ap.add_argument('--sector', choices=['X','Z','both'], default='both')
    args = ap.parse_args()
    records = audit(args.compare)
    if args.quick:
        return
    os.environ.setdefault('OMP_NUM_THREADS', '3')
    with TemporaryDirectory() as tmp:
        binary = Path(tmp) / 'search'
        cpp = Path(tmp) / 'search.cpp'
        cpp.write_text(SEARCH,encoding='utf8')
        command = ['g++','-std=c++20','-O3','-fopenmp','-Wall','-Wextra',
                   str(cpp), '-o', str(binary)]
        subprocess.run(command, check=True)
        for h in 'zx':
            if args.sector in ('both', 'X' if h == 'z' else 'Z'):
                run(binary, h, records[h][1])
    if args.sector == 'both':
        print('PASS d_X >= 29, d_Z = 29, d = 29')

SEARCH = r'''// Offline exact lower-bound calculation for PC-090090. Run via PC_90090_proof.py.
// X is checked against Hz. Z is checked against Hx. All arithmetic is integral.
#ifdef NDEBUG
#error Assertions are part of this calculation.
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>
using namespace std;
using U = uint64_t;
using Mask = array<int,19>;
constexpr int INF = 1000;
struct Column { int a,b,left,right; };
Column edge[684];
int first(U x) { assert(x); return __builtin_ctzll(x); }
int wt(unsigned x) { return __builtin_popcount(x); }
int contract(int y) { return (y ^ (y >> 6)) & 7; }
int coord(int i, int j) { return i==5 ? 64<<j : ((45>>i)&1)<<j; }

// At each vertex, tile j groups edges i=0,...,4. The sixth edge is fixed by V.
// cost[s][a][u][y] minimizes weight on allowed tiles a with parity u and syndrome y.
int cost[2][64][64][512];
int tile[2][6][32], sixth[2][64], shift_by[12];
int minimum_wt[2][4096], logical[4096], basis[9];
U effect[19][4096];
struct Local { int weight, mask; };
vector<Local> feasible;

void initialize(bool sectorZ) {
    for (int s=0; s<2; ++s) {
        int label[6][6];
        for (int i=0; i<6; ++i) for (int j=0; j<6; ++j) {
            auto e=edge[114*i+19*j];
            label[i][j]=s?e.right:e.left;
            for (int g=0; g<19; ++g) {
                auto c=edge[114*i+19*j+g];
                assert(c.a==(e.a+g)%19 && c.b==(e.b+g)%19);
                assert(c.left==e.left && c.right==e.right);
            }
            int h=j+6*(i==5);
            if (i==0 || i==5) shift_by[h]=(19+e.b-e.a)%19;
            assert((19+e.b-e.a)%19==shift_by[h]);
            assert(contract(label[i][j])==(coord(i,j)?contract(label[0][j]):0));
        }
        for (int j=0; j<6; ++j) for (int z=1; z<32; ++z)
            tile[s][j][z]=tile[s][j][z&(z-1)] ^ label[first(z)][j];
        for (int v=1; v<64; ++v)
            sixth[s][v]=sixth[s][v&(v-1)] ^ label[5][first(v)];
        for (int a=0; a<64; ++a) {
            auto &d=cost[s][a];
            for (auto &row:d) fill_n(row,512,INF);
            d[0][0]=0;
            for (int j=0; j<6; ++j) if ((a>>j)&1) for (int i=0; i<5; ++i) {
                int delta=coord(i,j), lab=label[i][j];
                // In-place update on disjoint pairs of states related by XOR.
                for (int u=0; u<64; ++u) for (int y=0; y<512; ++y)
                    d[u][y]=min(d[u][y],1+d[u^delta][y^lab]);
            }
        }
        for (int r=0; r<4096; ++r) {
            int v=r>>6, u=r&63;
            minimum_wt[s][r]=wt(v)+cost[s][63][u][sixth[s][v]];
        }
    }
    for (int r=1; r<4096; ++r) {
        if (minimum_wt[0][r]<INF) feasible.push_back({minimum_wt[0][r],r});
        logical[r]=__builtin_parity((r^(r>>6))&(sectorZ?1:4))
                 + 2*__builtin_parity((r>>6)&(sectorZ?52:11));
    }
    sort(feasible.begin(),feasible.end(),[](Local a, Local b) {
        return a.weight==b.weight ? a.mask<b.mask : a.weight<b.weight;
    });
    assert(feasible.size()==511 && feasible.front().weight==3);
    int piv[12]{}, k=0;
    for (auto [weight,r]:feasible) {
        int v=r;
        while (v && piv[first(v)]) v^=piv[first(v)];
        if (v) {
            assert(k<9);
            piv[first(v)]=v;
            basis[k++]=r;
        }
    }
    assert(k==9);
    for (int a=0; a<19; ++a) {
        for (int j=0; j<12; ++j) {
            int b=(a+shift_by[j])%19;
            effect[a][1<<j]=U(contract(edge[19*(j%6)].right))<<(3*b);
        }
        for (int r=1; r<4096; ++r)
            effect[a][r]=effect[a][r&(r-1)] ^ effect[a][r&-r];
    }
}

Mask opposite(const Mask &left) {
    Mask right{};
    for (int i=0; i<19; ++i) for (int r=left[i]; r; r&=r-1) {
        int j=first(r);
        right[(i+shift_by[j])%19]|=1<<j;
    }
    return right;
}

// Fix both exact physical vertex supports. Enumerate locally closed patterns
// consistent with the projection, available tiles and remaining weight budget.
struct Pattern { unsigned tiles; int weight; };
struct Link { int left,right,j; };
struct Lift {
    vector<Pattern> options[38];
    vector<int> sites;
    vector<Link> links;
    void generate(int s,int i,int available,int u,int y,
                  int budget,int weight,unsigned assignment) {
        if (!available) {
            assert(!u && !y && budget>=0);
            if (weight>0) options[19*s+i].push_back({assignment,weight});
            return;
        }
        int j=first(available);
        available^=1<<j;
        int parity=(u>>j)&1;
        u^=parity<<j;
        for (int z=0; z<32; ++z) if (__builtin_parity(z&13)==parity) {
            int rem=budget-wt(z), next=y^tile[s][j][z];
            if (rem>=cost[s][available][u][next])
                generate(s,i,available,u,next,rem,weight+wt(z),assignment|(unsigned(z)<<(j*5)));
        }
    }
    // Repeatedly delete incompatible assignments. Any unresolved support
    // remains a candidate and causes the theorem check to fail.
    bool consistent(int bound) {
        for (;;) {
            bool changed=false;
            for (auto [a,b,j]:links) {
                unsigned possible[2]{};
                for (auto x:options[a]) possible[0]|=1u<<((x.tiles>>(5*j))&31);
                for (auto x:options[b]) possible[1]|=1u<<((x.tiles>>(5*j))&31);
                if (!(possible[0]&possible[1])) return false;
                for (int s=0; s<2; ++s) if (possible[s]&~possible[1-s]) {
                    auto &v=options[s?b:a];
                    changed=true;
                    erase_if(v,[&](Pattern x) {
                        return !(possible[1-s]>>((x.tiles>>(5*j))&31)&1);
                    });
                }
            }
            int low[38]{}, sum[2]{};
            for (int x:sites) {
                if (options[x].empty()) return false;
                low[x]=INF;
                for (auto v:options[x]) low[x]=min(low[x],v.weight);
                sum[x/19]+=low[x];
                if (sum[x/19]>bound) return false;
            }
            for (int x:sites) {
                int limit=low[x]+bound-sum[x/19];
                if (erase_if(options[x],[&](Pattern z) { return z.weight>limit; }))
                    changed=true;
            }
            if (!changed) return true;
        }
    }
    bool test(const Mask p[2],int A,int B,int bound,U &passedCost) {
        int allowed[2][19]{}, minCost[2][19]{}, total[2]{};
        for (int t=A; t; t&=t-1) {
            int i=first(t);
            for (int j=0; j<6; ++j) {
                int k=(i+shift_by[j])%19;
                if (B>>k&1) {
                    allowed[0][i]|=1<<j;
                    allowed[1][k]|=1<<j;
                    links.push_back({i,19+k,j});
                }
            }
        }
        for (int s=0; s<2; ++s) for (int t=s?B:A; t; t&=t-1) {
            int i=first(t), u=p[s][i]&63, v=p[s][i]>>6;
            int m=cost[s][allowed[s][i]][u][sixth[s][v]]+wt(v);
            minCost[s][i]=max(3,m);
            total[s]+=minCost[s][i];
            if (total[s]>bound) return false;
        }
        ++passedCost;
        for (int s=0; s<2; ++s) for (int t=s?B:A; t; t&=t-1) {
            int i=first(t), u=p[s][i]&63, v=p[s][i]>>6;
            int limit=minCost[s][i]+bound-total[s];
            sites.push_back(s*19+i);
            generate(s,i,allowed[s][i],u,sixth[s][v],limit-wt(v),wt(v),0);
            if (options[19*s+i].empty()) return false;
        }
        return consistent(bound);
    }
};

void supersets(vector<int> &out,int m,int start,int budget) {
    out.push_back(m);
    if (budget>=3) for (int i=start; i<19; ++i) if (!(m>>i&1))
        supersets(out,m|(1<<i),i+1,budget-3);
}

struct Counts {
    U scanned=0, leftOk=0, projected=0, pairs=0, minOk=0, unresolved=0;
    void add(const Counts &c) {
        scanned+=c.scanned; leftOk+=c.leftOk; projected+=c.projected;
        pairs+=c.pairs; minOk+=c.minOk; unresolved+=c.unresolved;
    }
    void lift(const Mask &left) {
        Mask p[2]={left,opposite(left)};
        vector<int> supports[2];
        for (int s=0; s<2; ++s) {
            int m=0, budget=28;
            for (int i=0; i<19; ++i) if (p[s][i]) {
                m|=1<<i;
                budget-=minimum_wt[s][p[s][i]];
            }
            if (budget<0) return;
            supersets(supports[s],m,0,budget);
        }
        ++projected;
        for (int a:supports[0]) for (int b:supports[1]) {
            ++pairs;
            if (Lift{}.test(p,a,b,28,minOk)) ++unresolved;
        }
    }
};

// Row reduction tracks both the 57-bit right syndrome and the packed
// 12-bit masks for up to five left sites (60 bits).
struct Record {
    U syn=0, word=0;
    Record operator^(Record p) const { return {syn^p.syn,word^p.word}; }
};
struct Eliminate {
    Record piv[57]{};
    vector<U> kernel;
    U mask=0;
    Record reduce(Record x) const {
        while (x.syn&mask) x=x^piv[first(x.syn&mask)];
        return x;
    }
    void add(Record x) {
        while (x.syn && piv[first(x.syn)].syn) x=x^piv[first(x.syn)];
        if (!x.syn) { kernel.push_back(x.word); return; }
        int b=first(x.syn);
        piv[b]=x; mask|=U(1)<<b;
    }
};

// Select f free sites. Enumerate assignments on the others and recover
// all free-site completions by elimination plus the full kernel.
struct Search {
    Counts counts;
    int site[9], t, f;
    Mask input{};
    struct Option { int extra,u; U residue,word; };
    vector<Option> words[9];
    vector<U> span;
    void finish(U w) {
        int left=28, tag=0;
        for (int i=f; i<t; ++i) {
            tag^=logical[input[site[i]]];
            left-=minimum_wt[0][input[site[i]]];
        }
        for (U v:span) {
            ++counts.scanned;
            U a=w^v;
            int cost=0, g=tag, i=0;
            for (; i<f; ++i) {
                int x=a&4095;
                if (!x) break;
                cost+=minimum_wt[0][x];
                if (cost+3*(f-1-i)>left) break;
                input[site[i]]=x; g^=logical[x]; a>>=12;
            }
            if (i!=f || !g) continue;
            ++counts.leftOk;
            counts.lift(input);
        }
    }
    void scan(int i,U residue,U w,int budget) {
        if (i==t) {
            if (!residue) finish(w);
            return;
        }
        for (auto &x:words[i]) {
            if (x.extra>budget) break;
            input[site[i]]=x.u;
            scan(i+1,residue^x.residue,w^x.word,budget-x.extra);
        }
    }
    void run(int m,int nt) {
        t=nt; f=min(5,t);
        int k=0;
        for (int i=0; i<19; ++i) if (m>>i&1) site[k++]=i;
        assert(k==t);
        int best=INF, choice=0;
        auto insert=[&](Eliminate &p,int slot,int pos) {
            for (int a:basis) p.add({effect[site[pos]][a],U(a)<<(slot*12)});
        };
        // Minimize the number of kernel translates, without dropping any.
        for (int r=0; r<(1<<t); ++r) if (wt(r)==f) {
            Eliminate tmp;
            int j=0;
            for (int i=0; i<t; ++i) if (r>>i&1) insert(tmp,j++,i);
            if (int(tmp.kernel.size())<best) {
                choice=r; best=tmp.kernel.size();
                if (!best) break;
            }
        }
        int order[9], m1=0, m2=f;
        for (int i=0; i<t; ++i) order[choice>>i&1?m1++:m2++]=site[i];
        copy(order,order+t,site); input.fill(0);
        Eliminate p;
        for (int i=0; i<f; ++i) insert(p,i,i);
        span={0};
        for (auto v:p.kernel) {
            size_t n=span.size();
            for (size_t i=0; i<n; ++i) span.push_back(v^span[i]);
        }
        for (int i=f; i<t; ++i) {
            words[i].clear();
            for (auto [cost,u]:feasible) {
                if (cost+3*(t-1)>28) break;
                auto [r,w]=p.reduce({effect[site[i]][u],0});
                words[i].push_back({cost-3,u,r,w});
            }
        }
        scan(f,0,0,28-3*t);
    }
};

void positiveControl() {
    Mask p[2]{};
    int A=0, B=0;
    for (int r=0; r<29; ++r) {
        int n;
        cin>>n; assert(cin && n>=0 && n<684);
        auto e=edge[n];
        int bit=coord(n/114,n/19%6);
        p[0][e.a]^=bit; p[1][e.b]^=bit;
        A|=1<<e.a; B|=1<<e.b;
    }
    assert(opposite(p[0])==p[1]);
    int tag=0; U syndrome=0;
    for (int a=0; a<19; ++a) {
        tag^=logical[p[0][a]];
        syndrome^=effect[a][p[0][a]];
    }
    assert(tag && !syndrome);
    U count=0;
    assert(Lift{}.test(p,A,B,29,count));
    cout<<"Positive control: published Z support survives lifting at bound 29\n";
}

int main(int argc,char** argv) {
    assert(argc==2 && (string(argv[1])=="X" || string(argv[1])=="Z"));
    for (auto &e:edge) {
        cin>>e.a>>e.b>>e.left>>e.right;
        assert(cin && e.a>=0 && e.a<19 && e.b>=0 && e.b<19);
        assert(e.left>0 && e.left<512 && e.right>0 && e.right<512);
    }
    bool sectorZ=string(argv[1])=="Z";
    initialize(sectorZ);
    if (sectorZ) positiveControl();
    cout<<argv[1]<<"   t orbits scanned leftOK projections supportPairs costOK unresolved\n";
    Counts total;
    for (int t=1; t<=9; ++t) {
        vector<int> seeds;
        for (int x=1; x<(1<<19); ++x) if (wt(x)==t) {
            int y=x;
            for (int j=1; j<19; ++j) {
                y=(y>>1)|((y&1)<<18);
                if (y<x) break;
            }
            if (y>=x) seeds.push_back(x);
        }
        Counts acc;
        #pragma omp parallel
        {
            Search local;
            #pragma omp for schedule(dynamic)
            for (int i=0; i<int(seeds.size()); ++i) local.run(seeds[i],t);
            #pragma omp critical
            acc.add(local.counts);
        }
        cout<<"support "<<t<<" "<<seeds.size()<<" "<<acc.scanned<<" "<<acc.leftOk
            <<" "<<acc.projected<<" "<<acc.pairs<<" "<<acc.minOk<<" "<<acc.unresolved<<endl;
        total.add(acc);
    }
    cout<<"totals scanned="<<total.scanned<<" leftOK="<<total.leftOk
        <<" projections="<<total.projected<<" supportPairs="<<total.pairs
        <<" costOK="<<total.minOk<<" unresolved="<<total.unresolved<<endl;
    if (total.unresolved) return 1;
    cout<<argv[1]<<" PASS\n";
}
'''

if __name__ == '__main__':
    main()

# proof.md
# # A finite exclusion of logical words below weight 29
#
# **Claim.** For the frozen [PC-90090 instance](README.md#inputs-and-acknowledgments), the X distance is at least 29 and the Z distance equals 29. The requested quantum distance is therefore 29.
#
# All ranks, parities and linear maps below are binary. Weight counts the original physical qubits. Integer masks have bit zero at the least significant position. The proof is computer-assisted. Its finite computations are in [verify.py](verify.py) and [search.cpp](search.cpp), with [complete output](run.log).
#
# ## 1. Fixed input and upper bound
#
# For sector X write $H=H_Z$ and $S=H_X$. For sector Z take $H=H_X$ and $S=H_Z$. We must exclude vectors of weight at most 28 in $\ker H$ outside $\operatorname{row}(S)$ for each sector.
#
# Here is an exact parametrization of the matrices in their given order. Index column $114i+19j+g$ by $0\le i,j<6$ and $g\in\mathbb Z/19$. Use
#
# $$
#  A=(0,0,0,0,0,10),\qquad B=(0,1,4,4,7,8).
# $$
#
# Think of each column as an edge between left and right vertices $a,b$, each in $\mathbb Z/19$. For $H_X$ set $(a,b)=(g,g+A_i+B_j)$. For $H_Z$ set $(a,b)=(g+B_j,g+A_i)$. On each side its nine local check bits form a label $u_i\otimes v_j$, encoded as $\sum_{k=0}^2 (u_i)_k 2^{3k} v_j$. The lists are
#
# | Matrix | Side | $u$ | $v$ |
# |---|---|---|---|
# | $H_X$ | left | 3,5,6,1,2,4 | 1,2,4,3,5,6 |
# | $H_X$ | right | 3,5,4,6,2,1 | 1,2,5,3,6,4 |
# | $H_Z$ | left | 1,2,4,3,5,6 | 3,5,2,1,4,6 |
# | $H_Z$ | right | 1,2,6,4,5,3 | 3,5,6,1,2,4 |
#
# At side $s=0,1$ and endpoint $p=a,b$ respectively, label bit $k$ is placed in row $171s+19k+p$. All remaining entries vanish. Reconstructing single-space-separated rows with LF endings gives the following SHA-256 digests. The direct comparison run also checked every byte against the pinned originals.
#
# ```text
# Hx  f5340a01b17f7ec1d259b85530511b9432e27343ba41f2cc7e5c08e9880b6bf0
# Hz  b66a218847dddedd263a8691b34090dd6a39f70556b16697edaa7c6d20fe7770
# ```
#
# Direct elimination gives $\operatorname{rank}H_X=\operatorname{rank}H_Z=341$ and $H_XH_Z^T=0$. The DistQLDPC GH-146 Z witness has the following zero-based support.
#
# ```text
# 0 5 6 15 48 104 228 233 234 243 276 332 342 347 348
# 357 390 446 575 579 585 595 608 617 618 636 646 652 671
# ```
#
# Its indicator $w$ has weight 29, $H_Xw^T=0$, and appending it as a row to $H_Z$ raises the rank to 342. Thus $d_Z\le29$.
#
# ## 2. A projection preserving nontriviality
#
# At one vertex let $w_{ij}$ be its 36 incident bits. The endpoint formulas give exactly one edge per pair $(i,j)$ at that vertex. Write
#
# $$
#  U_j=w_{0j}+w_{2j}+w_{3j},\qquad V_j=w_{5j}.
# $$
#
# Pack $(U,V)$ as $r=U+64V$ using integer arithmetic for packing. Each of the 19 left vertices now carries 12 bits. The first five edges with fixed $j$ and fixed left endpoint all have the same right endpoint because $A_0=\cdots=A_4=0$. Thus the projected bits on the right are determined uniquely by translating the six U coordinates and the six V coordinates by the respective differences $b-a$. V is an actual edge bit, with its own translation.
#
# For each nine-bit label, XOR the lowest and highest three-bit blocks. This contraction sends $u_i\otimes v_j$ to $c_i v_j$, where $c=(1,0,1,1,0,1)$ for every row in the table. Hence any closed word has contracted syndrome $\sum_j (U_j+V_j)v_j=0$ at every vertex, on both sides.
#
# Define two binary tests by summing the following local bits over all left vertices.
#
# $$
#  T_1=\sum_a \langle U(a)+V(a),t_1\rangle,\qquad
#  T_2=\sum_a \langle V(a),t_2\rangle.
# $$
#
# Use six-bit masks $(t_1,t_2)=(4,11)$ in sector X and $(1,52)$ in sector Z. The tests are actual linear forms on the 684 physical coordinates. The Python audit expands both rows, checks that they annihilate every row of $S$, and computes $\operatorname{rank}[H;T_1;T_2]=343$. The common kernel therefore has dimension $684-343=341$ and contains the 341-dimensional row space of $S$. Equality proves that a closed word is nontrivial exactly when the test pair is nonzero. In particular, some projected left vertex must be nonzero.
#
# Each vertex has 36 distinct nonzero labels. A closed nonempty vertex needs at least three occupied edges. Since each edge counts once at each side, a word through weight 28 occupies at most nine vertices per side. This includes vertices whose projection vanishes.
#
# ## 3. Exact local minima
#
# On one side call the five bits $i<5$ at fixed $j$ a tile. For a subset $D$ of allowed tiles define $C(D,u,y)$ as the minimum weight on these tiles with projected U mask $u$ and nine-bit syndrome $y$. No bit in any other tile is allowed. Starting with zero cost for state $(0,0)$ and infinity elsewhere, insert each permitted physical bit of projected mask $q$ and label $l$ using
#
# $$
#  C_{new}(u,y)=\min(C_{old}(u,y),1+C_{old}(u\oplus q,y\oplus l)).
# $$
#
# The update is exact by the two choices of that bit. Its in-place implementation is equivalent because the XOR permutation consists of pairs and a second use of the bit would increase cost by two. The sentinel 1000 exceeds all possible local weights. The table is computed separately on each side.
#
# Let $Y(V)$ be the label sum contributed by fixed sixth edges. The minimum degree realizing $(U,V)$ with zero full syndrome is
#
# $$
#  m_D(U,V)=|V|+C(D,U,Y(V)).
# $$
#
# Write $m$ for the unrestricted version. The left table has 511 feasible nonzero masks plus zero. The feasible set is a linear image of a kernel and has dimension nine. Elimination extracts and checks a basis of size nine.
#
# ## 4. Complete projected enumeration
#
# The left projected support has size $t=1,\ldots,9$. Translating $g$ by one rotates both endpoint sets and preserves labels, both matrices up to row permutations, weight and the two tests. Every nonempty proper subset has orbit size 19 because 19 is prime. We enumerate the smallest integer mask in each cyclic orbit. The Python driver checks that the orbit count times 19 equals $\binom{19}{t}$ for every size.
#
# On each support choose $f=\min(t,5)$ free sites. For those sites use the nine basis masks per site as variables in a 57-bit linear system for the 19 contracted right syndromes. Each column carries its original packed free-site assignment through every XOR. The independent pivot columns yield a reduction map. Every dependent column supplies a kernel vector with its own new input coordinate, so these vectors are independent and their number equals the nullity. Choosing sites to minimize nullity affects only runtime.
#
# For all remaining sites enumerate every nonzero feasible mask. Charge three per occupied site initially, then deduct $m-3$ for each assignment, pruning only when the budget is exceeded. Reduce each assigned site's right syndrome by the same pivot table. The reduction is linear, since it clears pivot bits in fixed order. A zero XOR of the residual syndromes is necessary and sufficient for a completion. The carried assignment gives one completion, and adding every combination of the kernel vectors gives all of them. The search discards any completion with a zero free mask, an excessive total left minimum, or a zero logical test pair. It translates all 12 coordinates to the right and checks the right minimum sum as well.
#
# Every physical word under consideration contributes an assignment in this enumeration, after a possible translation. Only necessary conditions have been imposed.
#
# ## 5. Lifting to physical bits
#
# For each surviving projection, choose both actual physical supports. On each side include every nonzero projected vertex and allow any subset of other vertices of size at most
#
# $$
#  \left\lfloor(28-\sum_p m(U(p),V(p)))/3\right\rfloor.
# $$
#
# Indeed, each such additional vertex has degree at least three and was charged zero. The routine `supersets` enumerates each choice once, independently for both sides.
#
# With supports fixed, a tile can be used only when both endpoints are active. At each active vertex recompute the lower bound $L_p=\max(3,m_{D_p})$ for that restricted set of tiles. On each side discard a support pair if $\sum_p L_p>28$. For the rest, enumerate every active local assignment of degree at most $28-\sum_{q\ne p} L_q$ on that side. Each tile has 32 possible five-bit values. Its parity on positions 0, 2 and 3 must match U. The suffix table $C$ removes a branch only if its exact minimum remaining cost exceeds the allowance. The terminal syndrome and parity are zero, and degree zero is forbidden.
#
# Now iterate two deletions.
#
# 1. At either end of a tile, remove a local assignment if the other endpoint has no assignment with exactly the same five bits.
# 2. At each vertex, remove an assignment if its degree plus the sum of the current minimum degrees at all other sites of that side exceeds 28.
#
# An actual global realization would supply a matching assignment at every neighbor and pay at least each current local minimum. Induction therefore shows that neither deletion can remove any part of a realization. An empty list or excessive sum of minima excludes the support pair. If any nonempty family survives to a fixed point, the checker counts it as unresolved and fails. Thus the calculation requires no assumption that local consistency implies a global solution.
#
# ## 6. Finite outcome
#
# | Sector | Free completions inspected | Left cost and nonzero tests | Projections passing both costs | Physical support pairs | Pairs passing restricted costs | Unresolved |
# |---|---:|---:|---:|---:|---:|---:|
# | X | 148,127,134 | 15,254 | 6,540 | 164,173 | 15,770 | 0 |
# | Z | 246,256,196 | 15,884 | 8,193 | 82,019 | 14,401 | 0 |
#
# These counts are for orbit representatives. The numbers for each separate support size are in [run.log](run.log). As a positive control, the Z witness passes both the logical projection test and the restricted lifting test when its exact supports are given with budget 29. The lower-bound calculation uses budget 28 throughout.
#
# No possible support pair remains in either sector. Hence $d_X,d_Z\ge29$. The witnessed upper bound gives $d_Z=29$ and $d=29$.
#
#
# log.md
# # Work log for PC-90090
#
# The work took place on 2026-12-16 UTC in a cloud execution environment. The times below use UTC. The [activity record](trace/activity.jsonl) has selected tool calls and public command outputs. It is a curated record, without a native session export. The two complete final console transcripts are included.
#
# ## Input and exploration
#
# - Obtained the two matrix files and existing Z witness from the pinned DistQLDPC revision via GitHub. Checked the two matrix hashes and recorded the source witness digest `28dff04a2b560f53b78f27cf28a9a8d5e53342ef95eb2b06ddb9fc5474136153`.
# - Examined Qingyun Qian's PC-90089 proof, code and run procedure. A small sample of direct physical-support enumeration was costly. Its partial output was excluded from the proof.
# - The scratch commands `python inspectgraph.py` and `python graph_check.py` identified a 19-by-19 bipartite structure with repeated shifts and two independent logical rows in each sector. The final script checks these data from scratch.
# - Projected down to twelve bits per vertex. Separate prototype runs enumerated 6,540 X and 8,193 Z projections. The scratch command `python estimate.py` counted 164,173 and 82,019 physical support pairs respectively. The initial lifting code allowed an exhaustive branching fallback. A run instrumented with `./solve2 0 <p0 2>log0` and `./solve2 1 <p1 2>log1` showed zero branching splits. The final code therefore fails on any unresolved family after consistency deletion. All scratch computations above are superseded by the included offline implementation.
#
# ## Reproduction
#
# Run these commands in the directory containing `verify.py`. In the comparison commands, the parent directory held the two original matrix files.
#
# ```sh
# python3 -IS verify.py --compare .. --quick
# OMP_NUM_THREADS=3 python3 -IS verify.py
# OMP_NUM_THREADS=1 python3 -IS verify.py --compare ..
# ```
#
# The [quick check](compare.log) established exact input matching and the upper witness. The [three-thread execution](run.log) ran from 10:49:17 to 10:49:41 and included compilation. The [one-thread execution](replay.log) ran from 10:49:46 to 10:50:38 with the original-file comparison. The program used Python 3.12.16 and GCC 14.2.0. The driver invoked `g++ -std=c++20 -O3 -fopenmp -Wall -Wextra search.cpp -o <temporary-executable>`, passing each reconstructed edge list by standard input.
#
# The two runs agreed on every support count and both totals. After restricted costs there were 15,770 X pairs and 14,401 Z pairs. After listing and deleting incompatible local choices there were zero unresolved pairs. The known Z witness survived the positive control at 29. The two runs share one algorithm, so agreement addresses run reproducibility only. Expert assessment of the coverage argument and implementation remains appropriate.
#
#
# run.log
# Wed Dec 16 10:49:17 UTC 2026
# Python 3.12.16
# g++ (Debian 14.2.0-19) 14.2.0
# OMP_NUM_THREADS=3 python3 -IS verify.py
# Hx 342x684 rank=341 augmented=343 sha256=f5340a01b17f7ec1d259b85530511b9432e27343ba41f2cc7e5c08e9880b6bf0
# Hz 342x684 rank=341 augmented=343 sha256=b66a218847dddedd263a8691b34090dd6a39f70556b16697edaa7c6d20fe7770
# CSS orthogonality and both two-bit quotient tests passed
# GH-146 Z witness weight=29 syndrome=0 rank(Hz + witness)=342 tag=[1, 0]
# X   t orbits scanned leftOK projections supportPairs costOK unresolved
# support 1 1 1 0 0 0 0 0
# support 2 9 16 0 0 0 0 0
# support 3 51 225 0 0 0 0 0
# support 4 204 3175 0 0 0 0 0
# support 5 612 51840 262 142 82157 2781 0
# support 6 1428 1185730 4240 1844 63469 9527 0
# support 7 2652 29646508 8485 3500 16789 3037 0
# support 8 3978 88859413 2228 1018 1722 407 0
# support 9 4862 28380226 39 36 36 18 0
# totals scanned=148127134 leftOK=15254 projections=6540 supportPairs=164173 costOK=15770 unresolved=0
# X PASS
# Positive control: published Z support survives lifting at bound 29
# Z   t orbits scanned leftOK projections supportPairs costOK unresolved
# support 1 1 1 0 0 0 0 0
# support 2 9 17 0 0 0 0 0
# support 3 51 271 0 0 0 0 0
# support 4 204 4655 0 0 0 0 0
# support 5 612 95826 1 1 1 0 0
# support 6 1428 2591472 2593 1344 56662 8294 0
# support 7 2652 59474744 10219 5273 22990 5500 0
# support 8 3978 145415925 3021 1535 2326 588 0
# support 9 4862 38673285 50 40 40 19 0
# totals scanned=246256196 leftOK=15884 projections=8193 supportPairs=82019 costOK=14401 unresolved=0
# Z PASS
# PASS d_X >= 29, d_Z = 29, d = 29
#
# real	0m24.392s
# user	0m43.627s
# sys	0m0.236s
# Wed Dec 16 10:49:41 UTC 2026
#
#
# replay.log
# Wed Dec 16 10:49:46 UTC 2026
# OMP_NUM_THREADS=1 python3 -IS verify.py --compare ..
# Hx 342x684 rank=341 augmented=343 sha256=f5340a01b17f7ec1d259b85530511b9432e27343ba41f2cc7e5c08e9880b6bf0
# Hz 342x684 rank=341 augmented=343 sha256=b66a218847dddedd263a8691b34090dd6a39f70556b16697edaa7c6d20fe7770
# CSS orthogonality and both two-bit quotient tests passed
# GH-146 Z witness weight=29 syndrome=0 rank(Hz + witness)=342 tag=[1, 0]
# X   t orbits scanned leftOK projections supportPairs costOK unresolved
# support 1 1 1 0 0 0 0 0
# support 2 9 16 0 0 0 0 0
# support 3 51 225 0 0 0 0 0
# support 4 204 3175 0 0 0 0 0
# support 5 612 51840 262 142 82157 2781 0
# support 6 1428 1185730 4240 1844 63469 9527 0
# support 7 2652 29646508 8485 3500 16789 3037 0
# support 8 3978 88859413 2228 1018 1722 407 0
# support 9 4862 28380226 39 36 36 18 0
# totals scanned=148127134 leftOK=15254 projections=6540 supportPairs=164173 costOK=15770 unresolved=0
# X PASS
# Positive control: published Z support survives lifting at bound 29
# Z   t orbits scanned leftOK projections supportPairs costOK unresolved
# support 1 1 1 0 0 0 0 0
# support 2 9 17 0 0 0 0 0
# support 3 51 271 0 0 0 0 0
# support 4 204 4655 0 0 0 0 0
# support 5 612 95826 1 1 1 0 0
# support 6 1428 2591472 2593 1344 56662 8294 0
# support 7 2652 59474744 10219 5273 22990 5500 0
# support 8 3978 145415925 3021 1535 2326 588 0
# support 9 4862 38673285 50 40 40 19 0
# totals scanned=246256196 leftOK=15884 projections=8193 supportPairs=82019 costOK=14401 unresolved=0
# Z PASS
# PASS d_X >= 29, d_Z = 29, d = 29
#
# real	0m52.591s
# user	0m46.689s
# sys	0m0.197s
# Wed Dec 16 10:50:38 UTC 2026
#
#
# compare.log
# Hx 342x684 rank=341 augmented=343 sha256=f5340a01b17f7ec1d259b85530511b9432e27343ba41f2cc7e5c08e9880b6bf0
# Hz 342x684 rank=341 augmented=343 sha256=b66a218847dddedd263a8691b34090dd6a39f70556b16697edaa7c6d20fe7770
# CSS orthogonality and both two-bit quotient tests passed
# GH-146 Z witness weight=29 syndrome=0 rank(Hz + witness)=342 tag=[1, 0]
#
#
# trace/activity.jsonl
# {"utc": "2026-12-16", "tool": "metadata", "request": "Scope", "output": "Selected public tool actions and reproducible outputs from a Codex run, transcribed from the work session. This is an activity record, not a native session export. File bodies and transient diagnostics are omitted. Public source URLs are in README.md."}
# {"utc": "2026-12-16", "tool": "github.fetch_file", "request": {"repo": "guluchen/DistQLDPC", "ref": "fae495bce77d6fff2cbb308aaca0676b45c8e98e", "path": "data/matrices/tier5/TN_684_2_25to29_Hx.txt"}, "output": {"bytes": 467856, "sha256": "f5340a01b17f7ec1d259b85530511b9432e27343ba41f2cc7e5c08e9880b6bf0"}}
# {"utc": "2026-12-16", "tool": "github.fetch_file", "request": {"repo": "guluchen/DistQLDPC", "ref": "fae495bce77d6fff2cbb308aaca0676b45c8e98e", "path": "data/matrices/tier5/TN_684_2_25to29_Hz.txt"}, "output": {"bytes": 467856, "sha256": "b66a218847dddedd263a8691b34090dd6a39f70556b16697edaa7c6d20fe7770"}}
# {"utc": "2026-12-16", "tool": "github.fetch_file", "request": {"repo": "guluchen/DistQLDPC", "ref": "fae495bce77d6fff2cbb308aaca0676b45c8e98e", "path": "optimization/experiments/GH-146/witnesses/renamed-2026-11-07/TN_684_2_25to29.Z.w29.txt"}, "output": {"bytes": 1046, "sha256": "28dff04a2b560f53b78f27cf28a9a8d5e53342ef95eb2b06ddb9fc5474136153"}}
# {"utc": "2026-12-16", "tool": "github.fetch_file", "request": {"repo": "QingyunQian/OpenProblemHunter", "ref": "3e80e2e84bff1e3fdecffd7d87fcd48363341655", "path": "problems/PC-090089-tanner-distance/README.md"}, "output": {"bytes": 2684, "sha256": "151085320b65dfc35af524e0106dbafdc67a5601d2f1c6da34bcc65e47570186"}}
# {"utc": "2026-12-16", "tool": "github.fetch_file", "request": {"repo": "QingyunQian/OpenProblemHunter", "ref": "3e80e2e84bff1e3fdecffd7d87fcd48363341655", "path": "problems/PC-090089-tanner-distance/proof.md"}, "output": {"bytes": 10264, "sha256": "66bdba2dbe7391a8bcbb090dfa99c9772eea82fadc37e69bbbaa411dd9422f34"}}
# {"utc": "2026-12-16", "tool": "github.fetch_file", "request": {"repo": "QingyunQian/OpenProblemHunter", "ref": "3e80e2e84bff1e3fdecffd7d87fcd48363341655", "path": "problems/PC-090089-tanner-distance/verify.cpp"}, "output": {"bytes": 11115, "sha256": "200fc4c6b92bee2c634b292571fc0c726838652048aabbc0011fb968a379c5b5"}}
# {"utc": "2026-12-16", "tool": "github.fetch_file", "request": {"repo": "QingyunQian/OpenProblemHunter", "ref": "3e80e2e84bff1e3fdecffd7d87fcd48363341655", "path": "problems/PC-090089-tanner-distance/verify_all.py"}, "output": {"bytes": 2948, "sha256": "10a9b6f2439ffb0fb954cdb84529c5991c5c1e59b1b15dd30c591c8e8b916f21"}}
# {"utc": "2026-12-16", "tool": "shell", "request": "python inspectgraph.py", "output": "Decomposition into two sets of 19 vertices and 36 labels per vertex. The exact recovered arrays and expansion are in verify.py."}
# {"utc": "2026-12-16", "tool": "shell", "request": "python graph_check.py", "output": "Logical tests for Hx use (45,1) and (32,52). Logical tests for Hz use (45,4) and (32,11). Augmented ranks 343."}
# {"utc": "2026-12-16", "tool": "shell", "request": "python estimate.py", "output": "X: 164173 support pairs. Z: 82019 support pairs. The scratch estimator is superseded by the exact calculation in search.cpp."}
# {"utc": "2026-12-16", "tool": "shell", "request": "./solve2 0 <p0 2>log0", "output": ["0 projections=6540 pairs=164173 after_cost=15770", "branches 12747 found 0"]}
# {"utc": "2026-12-16", "tool": "shell", "request": "./solve2 1 <p1 2>log1", "output": ["1 projections=8193 pairs=82019 after_cost=14401", "branches 13179 found 0"]}
# {"utc": "2026-12-16", "tool": "shell", "request": "python3 -IS verify.py --compare .. --quick", "output": ["Hx 342x684 rank=341 augmented=343 sha256=f5340a01b17f7ec1d259b85530511b9432e27343ba41f2cc7e5c08e9880b6bf0", "Hz 342x684 rank=341 augmented=343 sha256=b66a218847dddedd263a8691b34090dd6a39f70556b16697edaa7c6d20fe7770", "CSS orthogonality and both two-bit quotient tests passed", "GH-146 Z witness weight=29 syndrome=0 rank(Hz + witness)=342 tag=[1, 0]"]}
# {"utc": "Wed Dec 16 10:49:17 UTC 2026", "tool": "shell", "request": "OMP_NUM_THREADS=3 python3 -IS verify.py", "output": ["Wed Dec 16 10:49:17 UTC 2026", "Python 3.12.16", "g++ (Debian 14.2.0-19) 14.2.0", "OMP_NUM_THREADS=3 python3 -IS verify.py", "Hx 342x684 rank=341 augmented=343 sha256=f5340a01b17f7ec1d259b85530511b9432e27343ba41f2cc7e5c08e9880b6bf0", "Hz 342x684 rank=341 augmented=343 sha256=b66a218847dddedd263a8691b34090dd6a39f70556b16697edaa7c6d20fe7770", "CSS orthogonality and both two-bit quotient tests passed", "GH-146 Z witness weight=29 syndrome=0 rank(Hz + witness)=342 tag=[1, 0]", "X   t orbits scanned leftOK projections supportPairs costOK unresolved", "support 1 1 1 0 0 0 0 0", "support 2 9 16 0 0 0 0 0", "support 3 51 225 0 0 0 0 0", "support 4 204 3175 0 0 0 0 0", "support 5 612 51840 262 142 82157 2781 0", "support 6 1428 1185730 4240 1844 63469 9527 0", "support 7 2652 29646508 8485 3500 16789 3037 0", "support 8 3978 88859413 2228 1018 1722 407 0", "support 9 4862 28380226 39 36 36 18 0", "totals scanned=148127134 leftOK=15254 projections=6540 supportPairs=164173 costOK=15770 unresolved=0", "X PASS", "Positive control: published Z support survives lifting at bound 29", "Z   t orbits scanned leftOK projections supportPairs costOK unresolved", "support 1 1 1 0 0 0 0 0", "support 2 9 17 0 0 0 0 0", "support 3 51 271 0 0 0 0 0", "support 4 204 4655 0 0 0 0 0", "support 5 612 95826 1 1 1 0 0", "support 6 1428 2591472 2593 1344 56662 8294 0", "support 7 2652 59474744 10219 5273 22990 5500 0", "support 8 3978 145415925 3021 1535 2326 588 0", "support 9 4862 38673285 50 40 40 19 0", "totals scanned=246256196 leftOK=15884 projections=8193 supportPairs=82019 costOK=14401 unresolved=0", "Z PASS", "PASS d_X >= 29, d_Z = 29, d = 29", "", "real\t0m24.392s", "user\t0m43.627s", "sys\t0m0.236s", "Wed Dec 16 10:49:41 UTC 2026"]}
# {"utc": "Wed Dec 16 10:49:46 UTC 2026", "tool": "shell", "request": "OMP_NUM_THREADS=1 python3 -IS verify.py --compare ..", "output": ["Wed Dec 16 10:49:46 UTC 2026", "OMP_NUM_THREADS=1 python3 -IS verify.py --compare ..", "Hx 342x684 rank=341 augmented=343 sha256=f5340a01b17f7ec1d259b85530511b9432e27343ba41f2cc7e5c08e9880b6bf0", "Hz 342x684 rank=341 augmented=343 sha256=b66a218847dddedd263a8691b34090dd6a39f70556b16697edaa7c6d20fe7770", "CSS orthogonality and both two-bit quotient tests passed", "GH-146 Z witness weight=29 syndrome=0 rank(Hz + witness)=342 tag=[1, 0]", "X   t orbits scanned leftOK projections supportPairs costOK unresolved", "support 1 1 1 0 0 0 0 0", "support 2 9 16 0 0 0 0 0", "support 3 51 225 0 0 0 0 0", "support 4 204 3175 0 0 0 0 0", "support 5 612 51840 262 142 82157 2781 0", "support 6 1428 1185730 4240 1844 63469 9527 0", "support 7 2652 29646508 8485 3500 16789 3037 0", "support 8 3978 88859413 2228 1018 1722 407 0", "support 9 4862 28380226 39 36 36 18 0", "totals scanned=148127134 leftOK=15254 projections=6540 supportPairs=164173 costOK=15770 unresolved=0", "X PASS", "Positive control: published Z support survives lifting at bound 29", "Z   t orbits scanned leftOK projections supportPairs costOK unresolved", "support 1 1 1 0 0 0 0 0", "support 2 9 17 0 0 0 0 0", "support 3 51 271 0 0 0 0 0", "support 4 204 4655 0 0 0 0 0", "support 5 612 95826 1 1 1 0 0", "support 6 1428 2591472 2593 1344 56662 8294 0", "support 7 2652 59474744 10219 5273 22990 5500 0", "support 8 3978 145415925 3021 1535 2326 588 0", "support 9 4862 38673285 50 40 40 19 0", "totals scanned=246256196 leftOK=15884 projections=8193 supportPairs=82019 costOK=14401 unresolved=0", "Z PASS", "PASS d_X >= 29, d_Z = 29, d = 29", "", "real\t0m52.591s", "user\t0m46.689s", "sys\t0m0.197s", "Wed Dec 16 10:50:38 UTC 2026"]}
# {"utc": "2026-12-16T10:51:44+00:00", "tool": "shell", "request": "Compare support, totals and PASS lines from the two recorded runs", "output": "Matched"}
