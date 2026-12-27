"""Finite checks on small graphs. Run with python3 -B small.py. Standard library only.

Checks the arc inequalities, the clique hitting-time formula and the equality of
passage-time moments in the two directions, and prints exact means and variances
for n <= 15. These are finite identities; no asymptotic statement is tested."""
from fractions import Fraction as F
from functools import lru_cache
from math import factorial, log
from random import Random
from heapq import heappop, heappush
import sys

SEED = 770126
rng = Random(SEED)
print("command: python3 -B small.py")
print("python", sys.version.split()[0], "seed", SEED)
print("Exact sections use no random numbers. All times are unscaled.")
def radius(n):
    k = 1
    while (k+1)**3 <= n:
        k += 1
    return k

def graph(n, L, cycle):
    return [sum(1 << j for j in range(n)
                if j != i and (abs(i-j) <= L or (cycle and n-abs(i-j) <= L)))
            for i in range(n)]

def moments(G, target):
    # Boundary edge race. Last output is the expected sum of squared
    # jumps of the conditional mean, computed independently of E[T^2].
    @lru_cache(None)
    def rec(A):
        if target & A:
            return F(0), F(0), F(0)
        moves = [(1 << i, bin(A & adj).count("1")) for i, adj in enumerate(G)
                 if (1 << i) & A == 0 and A & adj]
        rate = sum(w for j,w in moves)
        assert rate > 0
        terms = [(F(w, rate), *rec(A|j)) for j,w in moves]
        m = F(1,rate)+sum(p*h for p,h,_,_ in terms)
        second = 2*m/rate+sum(p*s for p,_,s,_ in terms)
        jumps = sum(p*(v+(h-m)**2) for p,h,_,v in terms)
        assert second-m*m == jumps
        return m,second,jumps
    return rec

print("n L m E[T_n] Var(T_n) log(Var/n)/log(L) (decimal if defined)")
for n in range(3,16):
    L,m = radius(n), n//3
    rec = moments(graph(n,L,True),1 << m)
    mean,second,var = rec(1)
    assert var > 0
    if L == 1:
        # min of independent Erlangs, by integrating the survival function
        for order,value in ((1,mean),(2,second)):
            integral = sum(F(order*factorial(i+j+order-1),
                             factorial(i)*factorial(j)*2**(i+j+order))
                           for i in range(m) for j in range(n-m))
            assert integral == value
    print(n,L,m,mean,var,"undefined" if L==1 else f"{log(float(var)/n)/log(L):.9f}")
    rec.cache_clear()

cnt = 0
for size in range(2,13):
    rec = moments(graph(size,size-1,False),1 << (size-1))
    for b in range(1,size):
        mean,_,_ = rec((1 << b)-1)
        assert mean == sum(F(1,j) for j in range(b,size))/(size-b)
        cnt += 1
    rec.cache_clear()
print("clique target means: sizes 2..12, all starting counts, passed",cnt)

cnt = 0
for n in range(3,10):
    for L in range(1,min(4,n)):
        G = graph(n,L,False)
        rec = moments(G,1 << (n-1))
        # Compare a forward set to a backward singleton, including
        # the entire second moment and variance in both directions.
        for A in range(1,1 << (n-1)):
            rev = moments(G,A)
            assert rec(A)==rev(1 << (n-1))
            rev.cache_clear()
            cnt += 1
        rec.cache_clear()
print("interval reversals: sizes 3..9, L=1..min(3,n-1), all nonempty initial sets excluding last vertex, passed",cnt)

def distances(vertices, sources, L, edges, wrap):
    n = len(vertices)
    a = [[] for _ in vertices]
    for i in range(n):
        for j in range(i+1,n):
            if j-i <= L or (wrap and n+i-j <= L):
                wt = edges[tuple(sorted((vertices[i],vertices[j])))]
                a[i].append((j,wt))
                a[j].append((i,wt))
    dis = [float('inf')]*n
    heap = []
    for i in sources:
        dis[i] = 0.0
        heappush(heap,(0.0,i))
    while heap:
        t,i = heappop(heap)
        if t > dis[i]:
            continue
        for j,w in a[i]:
            if dis[j] > t+w:
                dis[j] = t+w
                heappush(heap,(t+w,j))
    return dis

cases = sorted({n for k in range(2,6) for n in (k**3-1,k**3,k**3+1)})
cnt=0
for n in cases:
    m,L = n//3,radius(n)
    I,J = list(range(L)),list(range(m,m+L))
    arc1,arc2 = list(range(m+L)),[i%n for i in range(m,n+L)]
    for it in range(40):
        edges = {tuple(sorted((i,(i+j)%n))):rng.expovariate(1.0)
                 for i in range(n) for j in range(1,L+1)}
        assert len(edges)==n*L
        T = distances(range(n),[0],L,edges,True)[m]
        both = min(distances(range(n),I,L,edges,True)[j] for j in J)
        S,W = (min(distances(arc,I,L,edges,False)[-L:]) for arc in (arc1,arc2))
        ends = sum(max(distances(cl,[0],L,edges,False)) for cl in (I,J))
        assert abs(both-min(S,W)) < 1e-10
        assert min(S,W)-1e-10 <= T <= S+ends+1e-10
        cnt += 1
print("arc comparisons: n =",cases,"40 samples each, passed",cnt)
print("All finite checks passed. No finite test asserts an asymptotic slope.")
