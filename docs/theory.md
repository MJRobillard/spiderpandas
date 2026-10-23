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

**Clustered anchors on the benchmark graph.** Adding a third anchor scheme,
`clustered` (the $\lvert S\rvert$ nodes nearest a random node, ignoring
direction), does not hurt the planner on this graph: its clustered
configurations have regret at most 1.10. In a small-world graph a ball of
nodes around one node already contains hubs that most candidates reach
within a hop or two, so candidates meet anchors about as often as the global
edge share predicts. The cost model breaks only when the anchors sit in a
region that the rest of the graph reaches through few edges, which the next
two parts address.

**Connected components.** No path leaves a weakly connected component. Let
$C_S$ be the union of the components holding an anchor, and
$\mathrm{vol}(C_S)$ its adjacency entries. Then a candidate outside $C_S$ is
unreached for every $k$, with no search; every search, from the anchors or
from a candidate inside $C_S$, reads at most $\mathrm{vol}(C_S)$ entries; and
the cost model's caps at $m$ become caps at $\mathrm{vol}(C_S)$:

$$
W(h)=\min\big(\mathrm{vol}(C_S),\ \mathrm{vol}_{in}(S)\,G(h)\big)
+\lvert T\cap C_S\rvert\cdot\min\Big(\bar d_T\,G(k-h),\ \mathrm{vol}(C_S),\ \tfrac{1}{s_h}\Big).
$$

Both changes are exact. The components are labeled once per graph, on first
use, by a union-find over the edges: about 0.15 s for $10^6$ nodes and
$10^7$ edges. Per-component entry counts are cached, so each query adds
one pass over the anchor mask. On a graph whose 10,000 anchors lie in a
20,000-node component and whose 1,000 candidates lie in a separate
1,000,000-node one, a reach query within 4 hops went from 29.7 ms to
1.1 ms. `explain` reports the share of entries in $C_S$ and the
candidates answered without a search.

**Fixed costs per query.** A search that reaches a few hundred nodes should
not cost a pass over all $n$. The multi-source search writes into a label
array kept with the graph and resets only the entries it set, using its own
queue as the list to reset, so it costs time in proportion to the nodes it
reaches; per-candidate searches reuse that workspace's visit stamps, and
each concurrent query borrows its own workspace from a pool. Planning reads
the anchors' positions and cached degree arrays rather than scanning masks.
On the GLEIF ownership graph ($3.5\cdot10^6$ entities), screening 54,929
candidates against 225 sanctioned anchors went from 24–36 ms to about 6 ms;
what remains is converting the boolean selections to positions and labeling
the result with string ids.

**Measuring the search from the anchors.** The estimate $G(h)=\sum_{i<h}
\kappa^i$ assumes neighborhoods grow geometrically, as in a small-world
graph. A power grid is nearly planar: neighborhoods grow polynomially, so the
estimate for searching from the anchors saturates at the whole graph while
the search itself stays small. On the 70,000-bus ACTIVSg grid, the search
from 70 anchors to depth 8 read 21,473 entries where the model capped its
estimate at all 166,636, and the planner chose a bidirectional split that
took 5.30 ms against 0.52 ms from the anchors (10.33 ms against 1.49 ms with
700 anchors). The same overestimate appears when the anchors fill a small
region joined to the rest by a few edges.

So when the chosen plan is not the search from the anchors, that search runs
first, with a budget of the chosen plan's estimated cost $W(h^*)$:

- if it finishes within the budget, it is the answer;
- if it stops after completing $L\ge h^*$ layers, its labels are exact to
  depth $L$, which is the split $h=L$, and the candidates are searched
  forward $k-L$ hops;
- if it stops short of $h^*$, the chosen plan runs as estimated.

The layer that crosses the budget keeps its labels: every one is an exact
distance, so it only lowers the forward searches' cost, provided a reach
search stops only on a label within $k$ (a label one layer deeper than $L$
does not settle reach, and the kernels check this). The search adds at most
its budget, the chosen plan's estimated cost, to what the query would have
read without it; when the estimate is right, that bounds the query at about
twice the chosen plan, as in the ski-rental rule below. `explain` reports
the estimate; results record the search in `plan.anchor_search`.

*Measured.* On the planner benchmark, where the cost model is mostly right,
the search from the anchors costs a little: query time without it divided by
time with it has a geometric mean of 0.97 (best 1.46, worst 0.59, faster in
19 and slower in 27 of 54 configurations). On the three largest ACTIVSg
grids it moved spiderpandas from slower than the fastest other library
(geometric mean 0.73, faster in 15 of 36 configurations) to faster (1.14,
faster in 24 of 36); every "all buses, $k=8$" configuration went from
0.18–0.42× the fastest library to 1.06–2.97×.

**Replanning while the query runs (experimental).** The estimate $s_h$
assumes the anchors are spread like the global edge share says. A
candidate far from clustered anchors hits far less often, and its search
reads its whole $(k-h)$-hop neighborhood. With `planner.adaptive` on, a
query that searches from the candidates checks the estimate against what
the searches observe, and switches to a deeper split when it is wrong.
Answers already given stay, because every split is exact.

The candidates are searched in random order, in batches of 32, 64, ...,
up to 4,096 candidates in all, so that candidates ordered by region do not
bias the evidence. After each batch, Wald's sequential probability ratio
test weighs two hit rates per adjacency entry read: the planned one,
$H_0\colon p=s_h$, and the rate at which a deeper split would become
cheaper, $H_1\colon p=\rho^*s_h$, where $\rho^*$ is the largest power of
two below 1 at which the cost model, with every hit rate scaled by
$\rho^*$, picks a deeper split. Putting $H_1$ at that break-even point
tests only the difference that would change the decision. The log-likelihood
ratio $\Lambda$ is compared with Wald's thresholds
$\ln\frac{1-\beta}{\alpha}$ (replan) and $\ln\frac{\beta}{1-\alpha}$ (stop
testing), with $\alpha=\beta=0.01$. A replan rescales every hit rate by the
observed rate over the planned one, re-runs the cost model for the
remaining candidates, and switches only to a deeper split.

Three nuisance quantities make a single $p$ an approximation: hit rates
differ between candidates, entries read within one search are correlated
(they share frontiers and hubs), and each search is cut off by its own
neighborhood. Two likelihoods were compared:

- *Pooled*: every entry read is a Bernoulli trial,
  $\Lambda = H\ln\frac{p_1}{p_0} + (R-H)\ln\frac{1-p_1}{1-p_0}$ for $H$ hits
  in $R$ entries. Its error rates are only nominal: one search that reads
  1,000 entries counts as 1,000 trials.
- *Conditional* (the default test): every candidate is one trial,
  conditioned on its estimated reach $r_i=\min\big(d_{out}(v_i)\,G(k-h),\
  \mathrm{vol}(C_S)\big)$. Each candidate draws its own hit rate from a beta
  distribution with mean $p$ and concentration $\phi$ (beta-binomial), so it
  misses with probability $B(a, b+r_i)/B(a,b)$, $a=\phi p$,
  $b=\phi(1-p)$, and a long fruitless search is strong but not overwhelming
  evidence. $\phi=10$ is fixed; $\phi\to\infty$ recovers independent
  entries, $(1-p)^{r_i}$.

Because the test can be wrong, a budget also triggers a replan once the
entries read reach the estimated cost of the cheapest deeper split (the
ski-rental rule), and doubles after a replan that keeps the plan. That
bounds the work at about twice the cheaper of the two plans, whatever the
test does.

*Measured,* before the search from the anchors above was added. On the 54
configurations of the planner benchmark (uniform,
hub and clustered anchors), replanning fired once and never switched, while
the batching it needs made queries slower:

| | static plan | budget only | pooled test | conditional, independent entries | conditional, beta-binomial |
|---|---|---|---|---|---|
| end-to-end regret, geometric mean | 1.01 | 1.21 | 1.21 | 1.22 | 1.24 |

On Elliptic with its own illicit labels, it never fired either; there,
queries take 2–4 ms and fixed costs dominate. It does fire where the model
is wrong. On a 210,000-node graph whose 5,000 anchors lie in a
10,000-node region joined to the rest by one edge, the static plan answers
1,000 candidates within 4 hops in 13.5 ms. The conditional test replans
after the first 32 candidates, which brings the query to 8.8 ms; on the
11,000-node version of this graph in the test suite, the budget alone fires
only after more than 900 of the 1,000. Searching from the anchors would
take 3.8 ms:
the replan moves to $h=2$, not $h=k$, because the cost model also
overestimates the search from the anchors, assuming it expands into the
whole graph, and the test observes only the candidates' side. The search
from the anchors above now measures that side before the plan runs.
Replanning, which watches the candidates' side, stays off by default until
its batching overhead is removed. `benchmarks/bench_planner.py` reproduces
the comparison, including `--elliptic DIR`.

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
  $m$, but the advantage over a small $T$ shrinks. The cost model's own
  estimates suffer too, in both directions: candidates far from the cluster
  meet anchors less often than the global edge share says, and the search
  from the anchors stays smaller than $G(h)$ predicts. When the cluster is a
  separate component, both are corrected exactly (§6). When it is joined to
  the rest by a few edges, the static plan can be up to 3.6× slower than
  searching from the anchors. Searching from the anchors first, within the
  chosen plan's budget (§6), corrects the anchors' side when that search is
  cheap; when the candidates' side is the one underestimated, the budget is
  too small to help, and only replanning (§6) reacts.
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
