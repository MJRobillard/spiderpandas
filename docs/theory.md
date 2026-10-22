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

For reach and distance, a candidate's search may also stop at the first
anchor it meets. Early termination costs nothing when anchors are rare, since
most searches never meet one, but it makes the candidate side cheap when
anchors are common. It is the reason a crossover exists (§5). Counts and
other whole-neighborhood features cannot stop early.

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

**Measured.** `benchmarks/bench_direction.py` answers reach for all
$n=10^6$ nodes of a heavy-tailed graph with $m=10^7$ edges and $\kappa=9.7$.
Work is adjacency entries scanned; the candidate side stops at the first
anchor, the strongest form of that strategy. Anchors are drawn uniformly or
in proportion to degree ("hubs").

| anchors | prevalence | edge share $\mathrm{vol}_{in}(S)/m$ | predicted $m/\mathrm{vol}_{in}(S)$ | measured work ratio, $k=2$ | $k=3$ |
|---|---|---|---|---|---|
| uniform | 0.1% | 0.1% | 1206 | 1194 | 1104 |
| uniform | 1% | 1.0% | 102 | 99 | 64 |
| hubs | 0.1% | 1.2% | 84 | 75 | 52 |
| hubs | 1% | 6.9% | 15 | 9.1 | 5.5 |
| uniform | 10% | 10.2% | 9.8 | 5.1 | 3.4 |
| uniform | 30% | 30.1% | 3.3 | 1.4 | 1.3 |
| uniform | 50% | 50.0% | 2.0 | 0.55 | 0.53 |
| hubs | 30% | 51.1% | 2.0 | 0.56 | 0.54 |

Three conclusions follow.

1. **Edge share, not prevalence, sets the speedup.** Hub anchors at 0.1%
   prevalence touch 1.2% of the edges; the prediction from edge share (84×)
   matches the measurement (75×), while $1/p$ would claim 1000×. A
   threshold on prevalence alone is wrong by an order of magnitude whenever
   the anchors are not typical nodes.
2. **$m/\mathrm{vol}_{in}(S)$ is accurate while anchors are rare and an
   upper bound otherwise.** As anchors become common, early termination
   shortens the candidate-side searches and saturation (§5) caps the anchor
   side, both of which pull the measured ratio below the prediction.
3. **The crossover sits between 30% and 50% edge share** for reach and
   distance, at the same edge share whether the anchors are uniform or hubs.
   Below it, searching from the anchors does less work; above it, searching
   from the candidates with early termination does. For counts and
   whole-neighborhood features there is no crossover: the anchor side is
   bounded by $m$ and the candidate side by $n$ searches.

Wall-clock speedups in the same run are larger (80–11,000×) because each
candidate-side search pays interpreter overhead. Against a compiled
per-candidate search the time ratio approaches the work ratio, which is the
figure to compare across implementations.

## 6. Small candidate sets: meeting in the middle

When $T$ is also small, it pays to search from both sides and intersect:

$$
W_{bi}\approx\mathrm{vol}(T)\,\kappa^{\lceil k/2\rceil-1}+\mathrm{vol}(S)\,\kappa^{\lfloor k/2\rfloor-1}
\quad\text{versus}\quad
\min\big(\mathrm{vol}(T),\mathrm{vol}(S)\big)\,\kappa^{k-1}.
$$

The exponent is halved. Rather than fix the split in advance, spiderpandas
uses a greedy rule: **expand whichever frontier has the smaller volume.**
That volume is exact, costs $O(\lvert F\rvert)$ to compute from the CSR row
pointers, and adapts automatically when one side hits a hub or saturates.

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

- **Common anchors.** Once the anchors touch more than roughly 30–50% of
  the edges, searching from the candidates with early termination does less
  work (§5). The query planner (in development) is designed to compare
  volumes rather than apply a prevalence threshold, so that it switches
  sides automatically.
- **Clustered anchors (homophily).** If $S$ is concentrated in one region,
  layers overlap sooner and saturate earlier. The search remains bounded by
  $m$, but the advantage over a small $T$ shrinks.
- **Distinct counts per node.** "How many distinct members of $S$ lie within
  $k$ hops of each node" cannot be read off one multi-source search. It needs
  one search per member of $S$, costing $\sum_{s\in S}\mathrm{vol}(B_k(s))$.
  That is still proportional to $\lvert S\rvert$ rather than $n$.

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
