// "Which candidates have an anchor within k gate levels of their fan-in cone?"
// answered in C on ABC's AIG package (Gia), for bench_abc.py.
//
// Usage: khop_abc circuit.aig repeat query.bin...
//
// Each query file holds int32 k, n_anchors, n_candidates, then the anchor and
// candidate ids, where id = AIGER variable - 1 (spiderpandas' node id). For
// each query the program writes one answer byte per candidate to query.bin.out
// and prints a JSON line with the best of `repeat` timings of two routes:
//   cone:   a fan-in search from each candidate, stopping at the first anchor
//   fanout: one multi-source search from the anchors along static fanouts
// The cone route reads an anchor flag per object. Setting the flags is setup
// that a fixed anchor set pays once, so it is timed separately (mark_s), as
// is clearing them (unmark_s), and kept out of cone_s.

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "aig/gia/gia.h"

ABC_NAMESPACE_IMPL_START

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static int *read_query(const char *path, int *k, int *na, int *nc) {
    FILE *f = fopen(path, "rb");
    int head[3];
    if (!f || fread(head, sizeof(int), 3, f) != 3) {
        fprintf(stderr, "cannot read %s\n", path);
        exit(1);
    }
    *k = head[0], *na = head[1], *nc = head[2];
    int *ids = ABC_ALLOC(int, *na + *nc);
    if (fread(ids, sizeof(int), *na + *nc, f) != (size_t)(*na + *nc)) {
        fprintf(stderr, "short query %s\n", path);
        exit(1);
    }
    fclose(f);
    return ids;
}

// Push the fan-ins of node `id` that are not yet visited; return 1 on an anchor.
static int expand_fanins(Gia_Man_t *p, int id, const char *anchor, Vec_Int_t *next) {
    Gia_Obj_t *obj = Gia_ManObj(p, id);
    if (!Gia_ObjIsAnd(obj)) return 0;  // inputs and the constant have no fan-ins
    int fanin[2] = {Gia_ObjFaninId0(obj, id), Gia_ObjFaninId1(obj, id)};
    for (int j = 0; j < (Gia_ObjIsBuf(obj) ? 1 : 2); j++) {
        int f = fanin[j];
        if (f == 0 || Gia_ObjIsTravIdCurrentId(p, f)) continue;
        if (anchor[f]) return 1;
        Gia_ObjSetTravIdCurrentId(p, f);
        Vec_IntPush(next, f);
    }
    return 0;
}

static void cone(Gia_Man_t *p, const char *anchor, const int *cand, int nc, int k, char *out,
                 Vec_Int_t *front, Vec_Int_t *next) {
    for (int i = 0; i < nc; i++) {
        int c = cand[i], found = anchor[c];
        Gia_ManIncrementTravId(p);
        Gia_ObjSetTravIdCurrentId(p, c);
        Vec_IntFill(front, 1, c);
        for (int level = 0; level < k && !found && Vec_IntSize(front); level++) {
            Vec_IntClear(next);
            for (int j = 0; j < Vec_IntSize(front) && !found; j++)
                found = expand_fanins(p, Vec_IntEntry(front, j), anchor, next);
            { Vec_Int_t *tmp = front; front = next, next = tmp; }
        }
        out[i] = (char)found;
    }
}

static void fanout(Gia_Man_t *p, const int *anchors, int na, const int *cand, int nc, int k,
                   char *out, Vec_Int_t *front, Vec_Int_t *next) {
    Gia_ManIncrementTravId(p);
    Vec_IntClear(front);
    for (int i = 0; i < na; i++) {
        Gia_ObjSetTravIdCurrentId(p, anchors[i]);
        Vec_IntPush(front, anchors[i]);
    }
    for (int level = 0; level < k && Vec_IntSize(front); level++) {
        Vec_IntClear(next);
        for (int j = 0; j < Vec_IntSize(front); j++) {
            int id = Vec_IntEntry(front, j);
            for (int f = 0; f < Gia_ObjFanoutNumId(p, id); f++) {
                int o = Gia_ObjFanoutId(p, id, f);
                if (!Gia_ObjIsAnd(Gia_ManObj(p, o)) || Gia_ObjIsTravIdCurrentId(p, o)) continue;
                Gia_ObjSetTravIdCurrentId(p, o);
                Vec_IntPush(next, o);
            }
        }
        { Vec_Int_t *tmp = front; front = next, next = tmp; }
    }
    for (int i = 0; i < nc; i++) out[i] = (char)Gia_ObjIsTravIdCurrentId(p, cand[i]);
}

int khop_main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s circuit.aig repeat query.bin...\n", argv[0]);
        return 1;
    }
    int repeat = atoi(argv[2]);
    double t = now();
    Gia_Man_t *p = Gia_AigerRead(argv[1], 0, 1, 0);  // no strashing: object id = AIGER variable
    double read_s = now() - t;
    t = now();
    Gia_ManStaticFanoutStart(p);
    double fanout_s = now() - t;
    printf("{\"read_s\": %.6f, \"fanout_start_s\": %.6f, \"objects\": %d, \"ands\": %d}\n", read_s,
           fanout_s, Gia_ManObjNum(p), Gia_ManAndNum(p));

    char *anchor = ABC_CALLOC(char, Gia_ManObjNum(p));
    Vec_Int_t *front = Vec_IntAlloc(1 << 16), *next = Vec_IntAlloc(1 << 16);
    for (int q = 3; q < argc; q++) {
        int k, na, nc;
        int *ids = read_query(argv[q], &k, &na, &nc);
        for (int i = 0; i < na + nc; i++) ids[i] += 1;  // node id -> Gia object id
        int *anchors = ids, *cand = ids + na;
        char *a = ABC_ALLOC(char, nc), *b = ABC_ALLOC(char, nc);
        double best[2] = {1e300, 1e300};
        t = now();
        for (int i = 0; i < na; i++) anchor[anchors[i]] = 1;
        double mark_s = now() - t;
        // Each route repeats back to back, so one route's memory traffic does not
        // evict the caches the other's next run would use. Run 0 warms the caches
        // and is not kept.
        for (int r = 0; r <= repeat; r++) {
            t = now();
            cone(p, anchor, cand, nc, k, a, front, next);
            double s = now() - t;
            if (r && s < best[0]) best[0] = s;
        }
        for (int r = 0; r <= repeat; r++) {
            t = now();
            fanout(p, anchors, na, cand, nc, k, b, front, next);
            double s = now() - t;
            if (r && s < best[1]) best[1] = s;
        }
        t = now();
        for (int i = 0; i < na; i++) anchor[anchors[i]] = 0;
        double unmark_s = now() - t;
        for (int i = 0; i < nc; i++)
            if (a[i] != b[i]) {
                fprintf(stderr, "%s: routes disagree on candidate %d\n", argv[q], cand[i] - 1);
                return 1;
            }
        char path[4096];
        snprintf(path, sizeof path, "%s.out", argv[q]);
        FILE *f = fopen(path, "wb");
        fwrite(a, 1, nc, f);
        fclose(f);
        printf(
            "{\"query\": \"%s\", \"mark_s\": %.9f, \"unmark_s\": %.9f, \"cone_s\": %.9f, "
            "\"fanout_s\": %.9f}\n",
            argv[q], mark_s, unmark_s, best[0], best[1]);
        fflush(stdout);
        ABC_FREE(ids), ABC_FREE(a), ABC_FREE(b);
    }
    return 0;
}

ABC_NAMESPACE_IMPL_END

int main(int argc, char **argv) {
    return ABC_NAMESPACE_PREFIX khop_main(argc, argv);
}
