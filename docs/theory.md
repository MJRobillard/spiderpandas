# Theory: why searching from the anchors works

This note explains, with the cost model behind spiderpandas, why a hop query
about a rare set of nodes, its *anchors*, should be answered by expanding
outward from the anchors rather than inward from every candidate. It also shows how each
quantity in the model is read directly from the statistics spiderpandas
computes when a graph is loaded, and how the same plan applies to a graph
database such as Amazon Neptune.

## Notation

| Symbol | Meaning | spiderpandas |
|---|---|---|
| $G=(V,E)$ | directed graph | `Graph` |
| $n=\lvert V\rvert$, $m=\lvert E\rvert$ | node and edge counts | `g.n_nodes`, `g.stats.n_adjacent_pairs` |
| $A\in\mathbb{N}^{n\times n}$ | adjacency, $A_{uv}$ = number of edges $u\to v$ | `g.out_csr` ($A^\top$ is `g.in_csr`) |
| $S\subseteq V$ | the anchors, e.g. dead nodes | `"is_dead"` or `spd.cls(is_dead=True)` |
| $p=\lvert S\rvert/n$ | prevalence of the anchors | `prevalence` in `g.stats.classes` |
| $T\subseteq V$ | candidates the question is asked about | |
| $\mathbf 1_S$ | indicator vector of $S$ | `spec.mask(g.nodes)` |
| $d_{in}(v)$, $d_{out}(v)$ | distinct in- and out-neighbors | `g.degree("in")`, `g.degree("out")` |
| $\mathrm{vol}_{in}(F)=\sum_{v\in F}d_{in}(v)$ | volume of a node set | `g.volume(F, "in")`, `vol_in` |
| $\kappa$ | branching factor (defined below) | `g.stats.branching_factor` |

The running question is **reach**: *which nodes have a member of $S$ within
$k$ hops along out-edges?* Call that set $R_k$. Distance, counting and
candidate-restricted variants follow the same argument.

## 1. Reversal is exact

$(A^i)_{vs}$ counts the walks of length $i$ from $v$ to $s$, so

$$
(A^i\mathbf 1_S)_v=\sum_{s\in S}(A^i)_{vs}
$$

counts the walks of length $i$ from $v$ that end in $S$. Hence

$$
v\in R_k \iff \exists\, i\le k:\ (A^i\mathbf 1_S)_v>0 .
$$

A walk $v\to\dots\to s$ in $A$ is the walk $s\to\dots\to v$ in $A^\top$, so
$R_k$ is exactly the set of nodes a breadth-first search over $A^\top$,
started simultaneously from every node of $S$, reaches within $k$ layers:

$$
R_k=B^{in}_k(S).
$$

The same search yields more than reach:

- **distance** $d(v,S)=\min\{i:(A^i\mathbf 1_S)_v>0\}$ is the layer at which
  $v$ is first reached, so one search to depth $K$ answers reach for every
  $k\le K$;
- **walk counts** $w_k=A^k\mathbf 1_S$ are $k$ sparse matrix-vector products
  with the same matrix.

Nothing here is approximate. The test suite checks every strategy against a
brute-force, per-node oracle (`tests/oracle.py`) on randomly generated graphs.

## 2. Cost of answering from the candidates

A traversal written from the candidates' side, such as
`g.V(T).repeat(out()).times(k).has('is_dead', true)`, explores every walk
leaving every candidate. Without deduplication the work is the number of
those walks:

$$
W_{fwd}^{walks}=\sum_{v\in T}\sum_{i=1}^{k}(A^i\mathbf 1)_v .
$$

Deduplicating within each candidate's search reduces this to one bounded
breadth-first search per candidate,

$$
W_{fwd}=\sum_{v\in T}\ \sum_{i=0}^{k-1}\mathrm{vol}_{out}\big(L_i(v)\big),
$$

where $L_i(v)$ is the $i$-th layer around $v$. Either way the cost is
proportional to $\lvert T\rvert$, and for whole-graph features $T=V$.

For reach and distance, a candidate's search may also stop the moment it
discovers an anchor. Early termination costs nothing when anchors are rare,
since most searches never meet one, but it makes the candidate side cheap
when anchors are common, and it is the reason a crossover exists (§5).
Counts and other whole-neighborhood features cannot stop early.

Early termination has a simple cost model. Following an edge lands on a node
with probability proportional to its in-degree, so each adjacency entry a
search reads points to an anchor with probability close to the anchors'
*edge share*

$$
s=\frac{\mathrm{vol}_{in}(S)}{m}.
$$

A search that stops at its first anchor therefore reads about $1/s$ entries,
unless its $k$-hop neighborhood is smaller than that.

## 3. Cost of answering from the anchors

The multi-source search of §1 expands layers $F_0=S, F_1, F_2,\dots$. Layers
are disjoint, because a node joins the frontier at most once, so every
adjacency entry is scanned at most once:

$$
W_{bwd}=\sum_{i=0}^{k-1}\mathrm{vol}_{in}(F_i)\ \le\ \mathrm{vol}_{in}\big(B^{in}_{k-1}(S)\big)\ \le\ m .
$$

Two properties matter:

1. $W_{bwd}$ **does not depend on $T$.** Answering for one candidate or for
   every node costs the same.
2. **The first term is known exactly before searching.** $\mathrm{vol}_{in}(S)$
   is the `vol_in` column of `g.stats.classes`, computed at load time.

## 4. Frontier growth and heavy tails

To compare §2 with §3 beyond the first hop, model the graph as a directed
configuration model: random wiring with the observed degrees. Following an
edge lands on a node chosen in proportion to its in-degree, and the number of
edges leaving that node is, on average,

$$
\kappa=\frac{\mathbb E[d_{in}\,d_{out}]}{\mathbb E[d]}
\qquad\Big(\text{undirected: }\ \kappa=\frac{\mathbb E[d^2]}{\mathbb E[d]}-1=\mathbb E[d]-1+\frac{\mathrm{Var}(d)}{\mathbb E[d]}\Big).
$$

The same $\kappa$ governs backward search, since the expression is symmetric
in $d_{in}$ and $d_{out}$. Each layer therefore grows by about a factor
$\kappa$:

$$
\mathrm{vol}(F_i)\approx\mathrm{vol}(F_0)\,\kappa^{\,i}.
$$

$\kappa$ is not the mean degree. The undirected form shows the variance term:
heavy-tailed degree distributions, which most real networks have, push
$\kappa$ far above $\mathbb E[d]$, because a random edge is likely to lead to
a hub (the *friendship paradox*). This is why candidate-side traversals
explode on real graphs, and why spiderpandas records
$\mathbb E[d_{in}d_{out}]$ at load time rather than only the mean degree.

## 5. The speedup

Summing the geometric growth of §4 over $k$ hops gives, before the search
saturates the graph,

$$
W_{fwd}\approx \mathrm{vol}_{out}(T)\sum_{i<k}\kappa^{i},
\qquad
W_{bwd}\approx \mathrm{vol}_{in}(S)\sum_{i<k}\kappa^{i},
$$

so the growth factors cancel and

$$
\boxed{\ \frac{W_{fwd}}{W_{bwd}}\approx\frac{\mathrm{vol}_{out}(T)}{\mathrm{vol}_{in}(S)}\ }
\qquad\xrightarrow{\ T=V\ }\qquad
\frac{m}{\mathrm{vol}_{in}(S)}\approx\frac1p .
$$

Both quantities in the boxed ratio are read from load-time statistics, so the
planner can estimate the speedup before running anything.

**Saturation.** Layers stop growing once they cover most of the graph. That
happens after about

$$
i^\ast\approx\frac{\ln(1/p)}{\ln\kappa}
$$

hops. Beyond $i^\ast$, $W_{bwd}$ is capped at $m$: a single full search
that answers every $k$ at once. $W_{fwd}$ is not capped, because each
candidate repeats its own search.

**Common anchors.** The estimate above assumes the candidate side explores
whole neighborhoods. When anchors are common enough that candidate searches
stop early (§2), each reads about $1/s$ entries, while the anchor side has
saturated at about $m$:

$$
\frac{W_{fwd}}{W_{bwd}}\approx\frac{n/s}{m}=\frac{1}{s\,\bar d}.
$$

The two regimes meet at a crossover edge share of

$$
\boxed{\ s^\ast\approx\frac{1}{\bar d}\ }
$$

Below $s^\ast$, searching from the anchors does less work; above it,
searching from the candidates with early termination does. The crossover
depends on the mean degree, not on the prevalence of the anchors.

**Measured.** `benchmarks/bench_direction.py` answers reach for every node of
a heavy-tailed graph with $n=10^6$, $m=10^7$, $\bar d=10$ and $\kappa=9.7$.
To separate the algorithm from its implementation, both strategies run in
both a vectorized numpy engine and a compiled, single-threaded numba engine,
and all four agree on every answer. The candidate side stops the moment it
discovers an anchor, the strongest form of that strategy. Anchors are drawn
uniformly or in proportion to degree ("hubs").

With both strategies compiled, so that only the algorithm differs:

| anchors | prevalence | edge share $s$ | work ratio, $k=2$ | $k=3$ | time ratio, $k=2$ | $k=3$ |
|---|---|---|---|---|---|---|
| uniform | 0.1% | 0.08% | 1018 | 691 | 257 | 679 |
| uniform | 1% | 0.98% | 51 | 20 | 55 | 30 |
| hubs | 0.1% | 1.2% | 40 | 15 | 52 | 15 |
| hubs | 1% | 6.9% | 3.0 | 1.5 | 3.8 | 2.3 |
| uniform | 10% | 10.2% | 1.6 | 0.94 | 2.3 | 1.5 |
| hubs | 10% | 26.5% | 0.37 | 0.31 | 0.73 | 0.89 |

Four conclusions follow.

1. **Edge share, not prevalence, sets the speedup.** Hub anchors at 0.1%
   prevalence perform like uniform anchors at about 1%, because they touch
   1.2% of the edges. A threshold on prevalence alone is wrong by an order
   of magnitude whenever the anchors are not typical nodes.
2. **The crossover sits at $s^\ast\approx 1/\bar d$**, 10% on this graph. At
   $s=10.2\%$ the work ratio is 0.94–1.6; at $s=26.5\%$ the model predicts
   0.38 and the measurement is 0.31–0.37.
3. **With rare anchors the advantage is two to three orders of magnitude**
   in work and time alike: about 50× at 1% uniform prevalence and about
   1,000× at 0.1%.
4. **Implementation and algorithm are separate effects.** With the
   algorithm held fixed, compiling the per-candidate strategy speeds it up
   52–379×, because the numpy version pays interpreter overhead once per
   candidate per hop; compiling the anchor-side search speeds it up only
   1–3.3×, because the numpy version already does its work in a handful of
   vectorized calls. Comparing an interpreted per-candidate search with a
   vectorized anchor search multiplies both effects and overstates the
   algorithm's contribution, which is why the table above compares compiled
   with compiled.

**Independent references.** On the same graph, igraph answers the
$k$-limited question through a virtual super-source in 1.2–3.9× the time of
the compiled anchor search, after an 8 s graph copy per anchor set to attach
the super-source; networkit's compiled breadth-first search from a
super-source takes 0.40–0.45 s for unlimited depth, against 0.24–0.30 s here.
igraph's compiled per-candidate $k$-hop neighborhood, which cannot stop
early, needs 16–145 s for all nodes.

## 6. One family of plans, and how the planner chooses

The strategies of §2 and §3 are the two ends of a single family. Fix a split
$0\le h\le k$:

1. search $h$ hops backward from the anchors, labeling every node reached
   with its exact distance $\ell(w)=d(w,S)$;
2. search $k-h$ hops forward from each candidate $v$ and report
   $\min_w\big(L_v(w)+\ell(w)\big)$ over the labeled nodes $w$ it reaches,
   where $L_v(w)$ is the layer in which $v$'s search meets $w$.

**Exactness.** If $d(v,S)=d\le k$, take a shortest path from $v$ to $S$. If
$d\le h$, $v$ itself is labeled. Otherwise the node $w$ at position $d-h$ on
the path has $\ell(w)=h$ and lies $d-h\le k-h$ layers from $v$, so the
minimum is at most $d$; no combination is shorter than a true path, so it
equals $d$. Splitting therefore never changes an answer, which the test
suite checks for every $h$ against the brute-force oracle.

$h=k$ is the search from the anchors (§3), $h=0$ the per-candidate search
(§2), and $0<h<k$ is bidirectional search.

**Reach versus distance.** For reach within $k$, every labeled node a
forward search finds within $k-h$ layers settles the answer, since
$L_v(w)+\ell(w)\le (k-h)+h$. The search stops at the first one, and the
early-termination model of §2 applies with the labeled region's edge share

$$
s_h\approx\min\Big(1,\ s\sum_{i\le h}\kappa^{i}\Big).
$$

For exact distances, a label $\ell(w)>0$ does not settle the answer, since a
deeper node with a smaller label may give a shorter path, so the search
continues and loses the benefit. Distance queries therefore use only $h=0$,
where every label is 0, and $h=k$.

**Cost model.** With $G(j)=\sum_{i<j}\kappa^i$ and $\bar d_T$ the mean
degree of the candidates, the planner estimates the adjacency entries read
by each split as

$$
W(h)=\underbrace{\min\big(m,\ \mathrm{vol}_{in}(S)\,G(h)\big)}_{\text{backward}}
+\underbrace{\lvert T\rvert\cdot\min\Big(\bar d_T\,G(k-h),\ \tfrac{1}{s_h}\Big)}_{\text{forward}}
$$

and runs the cheapest. Every input is either a load-time statistic ($m$,
$\kappa$) or exact for the query at hand ($\mathrm{vol}_{in}(S)$,
$\lvert T\rvert$, $\bar d_T$). The bidirectional splits win when there are
few candidates and $k$ is large: the backward search labels a region large
enough that forward searches stop within a hop or two, without paying for
the full $k$-hop expansion on either side.

`Graph.explain` prints every split, its estimate and the choice; query
results carry the same plan in `result.attrs["plan"]`.

**Measured.** `benchmarks/bench_planner.py` times every split of the reach
query, compiled and single-threaded, over 36 configurations: uniform and hub
anchors at 0.1%, 1% and 10% prevalence; 1,000 candidates or every node; and
$k\in\{2,3,4\}$. It was run on two graphs: the 10M-edge graph of §5, and a
held-out graph with $n=5\cdot10^5$, $m=10^7$, a heavier degree tail and a
different seed.

| | first graph | held-out graph |
|---|---|---|
| fastest split chosen | 78% | 81% |
| regret, geometric mean / worst | 1.08 / 2.30 | 1.07 / 2.74 |
| speedup over always searching from the anchors, geometric mean / largest | 6.7× / 93× | 9.2× / 118× |
| speedup over the better pure strategy, chosen in hindsight, geometric mean | 1.4× | 1.5× |
| configurations where a bidirectional split was fastest | 19 of 36 | 16 of 36 |

Regret is the chosen split's time divided by the fastest split's time.
Bidirectional splits are the fastest option in about half of the
configurations, including some that ask about every node, so even a perfect
choice between the two pure strategies would be slower on average.

The remaining misses come from treating every adjacency entry as equally
expensive: a batched backward pass reads memory nearly sequentially, while
many small forward searches do not, and each forward search has a fixed
cost. Two constants fitted for this on the first graph improved its
results (89% chosen, worst regret 1.66) but not the held-out graph's (69%
chosen, geometric-mean regret 1.09), so the planner uses the uncalibrated
model above.

## 7. The same plan on Amazon Neptune

The cost model needs exactly two primitives:

1. **list the nodes with a given attribute value**, and
2. **expand a set of node ids by one hop.**

A graph database provides both through its indexes, so the plan carries
over unchanged; only the constants move from memory accesses to index
lookups and network round trips. This is the design of the Neptune backend
planned for v0.2.

**Seeding $S$ by index.** Neptune stores each property and edge as a quad
and keeps several orderings of the quad store, including one keyed by
predicate and object (POGS). A value lookup such as

```groovy
g.V().has('is_dead', true).id()
```

is served from that index in about $O(\log N+\lvert S\rvert)$, without
scanning the vertices. Finding the anchors is cheap, and so is counting them,
which is the input to the boxed ratio in §5.

**Expanding by layer, ids only.** Each hop is one batched request,

```groovy
g.V(F_i).in('<label>').dedup().id()
```

which costs $\Theta(\mathrm{vol}_{in}(F_i))$ index lookups, the same
$W_{bwd}$ as §3. The client keeps the visited set. A $k$-hop query takes
$k+1$ round trips, moves $\sum_i\lvert F_i\rvert$ ids over the network, and
never fetches a property map. Neptune bounds request size, so with batches
of $b$ ids the request count is $\sum_i\lceil\lvert F_i\rvert/b\rceil$.

**Intersecting with the candidates.** If $T$ is itself defined by an attribute
(`g.V().has('segment', 'retail').id()`), it is seeded by the same index. The
answer $R_k\cap T$ is then a hash intersection on the client in
$O(\lvert R_k\rvert+\lvert T\rvert)$, or a server-side
`hasId(within(...))` filter applied in chunks.

**What it replaces.** The candidate-side traversal of §2 runs
$\lvert T\rvert$ searches and evaluates the property predicate at the end
of each walk. Engines that merge identical traversers (TinkerPop's
`LazyBarrierStrategy`) move the cost from $W_{fwd}^{walks}$ toward
$W_{fwd}$, but the factor $\lvert T\rvert$ remains.

**Caveats to verify on a live cluster.**

- A reverse hop with no edge label, `in()` rather than `in('<label>')`,
  cannot use the predicate-keyed index. Neptune offers an optional
  object-keyed index (OSGP) for that access pattern. The backend will emit
  labeled reverse hops. Confirm the chosen access paths with Neptune's
  Gremlin `explain` and `profile` endpoints.
- Neptune's request and response size limits set $b$; it should be measured,
  not assumed.

## 8. When it does not win

- **Common anchors.** Once the anchors' edge share exceeds about
  $1/\bar d$ (10% on the benchmark graph), searching from the candidates with
  early termination does less work (§5). The query planner compares the
  estimated costs of §6 rather than applying a prevalence threshold, so it
  switches sides automatically.
- **Clustered anchors (homophily).** If $S$ is concentrated in one region,
  layers overlap sooner and saturate earlier. The search remains bounded by
  $m$, but the advantage over a small $T$ shrinks.
- **Distinct counts per node.** "How many distinct members of $S$ lie within
  $k$ hops of each node" cannot be read off one multi-source search, and no
  search can stop early. It needs either one search per anchor, costing
  about $\mathrm{vol}_{in}(S)\,G(k)$, or one per candidate, costing about
  $\mathrm{vol}_{out}(T)\,G(k)$, each search capped at $m$; the planner runs
  the cheaper. The anchor side still scales with $\lvert S\rvert$ rather
  than $n$: on the benchmark graph, counting 10,000 anchors (1%) within 3
  hops for every node takes 0.47 s from the anchors and 36 s from the nodes
  (`benchmarks/bench_counts.py`). Walk counts are cheaper still, $A^k\mathbf
  1_S$ in $k$ sparse matrix-vector products, about 0.1 s for every node.

## References

- M. E. J. Newman, S. H. Strogatz, D. J. Watts. *Random graphs with arbitrary
  degree distributions and their applications.* Phys. Rev. E 64, 026118 (2001).
- S. L. Feld. *Why your friends have more friends than you do.* American
  Journal of Sociology 96(6), 1464–1477 (1991).
- I. Pohl. *Bi-directional search.* Machine Intelligence 6, 127–140 (1971).
- S. Beamer, K. Asanović, D. Patterson. *Direction-optimizing breadth-first
  search.* SC '12 (2012).
- Amazon Neptune User Guide: *How Neptune stores data* and *Gremlin query
  hints, `explain` and `profile`*.
