// Animated triangle-mesh queries for contact. Linear blend skinning of
// the collision surface, a bounding volume hierarchy built once from the
// topology and refitted per frame, closest points to points and segments.
// World space, metres. All arrays are owned by the caller.
#include "contact.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

struct V3 {
    double x, y, z;
    V3
    operator+(V3 b) const {
        return {x + b.x, y + b.y, z + b.z};
    }
    V3
    operator-(V3 b) const {
        return {x - b.x, y - b.y, z - b.z};
    }
    V3
    operator*(double k) const {
        return {x * k, y * k, z * k};
    }
    double
    dot(V3 b) const {
        return x * b.x + y * b.y + z * b.z;
    }
    V3
    cross(V3 b) const {
        return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x};
    }
};

V3
at(const double *p, int i) {
    return {p[3 * i], p[3 * i + 1], p[3 * i + 2]};
}

double
clamp01(double v) {
    return std::min(1.0, std::max(0.0, v));
}

// Closest point on triangle abc to p (Ericson 5.1.5); returns the
// barycentric weights of b and c.
V3
closest_triangle(V3 p, V3 a, V3 b, V3 c, double &v, double &w) {
    V3 ab = b - a, ac = c - a, ap = p - a;
    double d1 = ab.dot(ap), d2 = ac.dot(ap);
    if (d1 <= 0 && d2 <= 0) {
        v = w = 0;
        return a;
    }
    V3 bp = p - b;
    double d3 = ab.dot(bp), d4 = ac.dot(bp);
    if (d3 >= 0 && d4 <= d3) {
        v = 1, w = 0;
        return b;
    }
    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        v = d1 / (d1 - d3), w = 0;
        return a + ab * v;
    }
    V3 cp = p - c;
    double d5 = ab.dot(cp), d6 = ac.dot(cp);
    if (d6 >= 0 && d5 <= d6) {
        v = 0, w = 1;
        return c;
    }
    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) {
        v = 0, w = d2 / (d2 - d6);
        return a + ac * w;
    }
    double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6)), v = 1 - w;
        return b + (c - b) * w;
    }
    double denom = 1 / (va + vb + vc);
    v = vb * denom, w = vc * denom;
    return a + ab * v + ac * w;
}

// Closest points of segments p0p1 and q0q1 (Ericson 5.1.9).
void
closest_segments(V3 p0, V3 p1, V3 q0, V3 q1, double &s, double &t) {
    V3 d1 = p1 - p0, d2 = q1 - q0, r = p0 - q0;
    double a = d1.dot(d1), e = d2.dot(d2), f = d2.dot(r);
    if (a < 1e-14 && e < 1e-14) {
        s = t = 0;
        return;
    }
    if (a < 1e-14) {
        s = 0, t = clamp01(f / e);
        return;
    }
    double c = d1.dot(r);
    if (e < 1e-14) {
        t = 0, s = clamp01(-c / a);
        return;
    }
    double b = d1.dot(d2), denom = a * e - b * b;
    s = denom > 1e-14 ? clamp01((b * f - c * e) / denom) : 0.0;
    t = (b * s + f) / e;
    if (t < 0) {
        t = 0, s = clamp01(-c / a);
    } else if (t > 1) {
        t = 1, s = clamp01((b - c) / a);
    }
}

struct Hit {
    double dist, s, v, w; // segment parameter, barycentric of b and c
    V3 p, q;              // closest points on the segment and the triangle
};

// Closest points between segment p0p1 and triangle abc.
Hit
segment_triangle(V3 p0, V3 p1, V3 a, V3 b, V3 c) {
    Hit best{1e300, 0, 0, 0, p0, a};
    auto consider = [&](double s, V3 p, V3 q, double v, double w) {
        double d = (p - q).dot(p - q);
        if (d < best.dist) {
            best = {d, s, v, w, p, q};
        }
    };
    // The segment crossing the triangle's interior.
    V3 n = (b - a).cross(c - a);
    double h0 = (p0 - a).dot(n), h1 = (p1 - a).dot(n);
    if ((h0 <= 0 && h1 >= 0) || (h0 >= 0 && h1 <= 0)) {
        double s = h0 == h1 ? 0 : h0 / (h0 - h1);
        V3 x = p0 + (p1 - p0) * s;
        double v, w;
        V3 q = closest_triangle(x, a, b, c, v, w);
        if ((q - x).dot(q - x) < 1e-20) {
            best = {0, s, v, w, x, q};
            best.dist = 0;
            return best;
        }
    }
    double v, w;
    consider(0, p0, closest_triangle(p0, a, b, c, v, w), v, w);
    consider(1, p1, closest_triangle(p1, a, b, c, v, w), v, w);
    V3 edge[3][2] = {{a, b}, {b, c}, {c, a}};
    for (int k = 0; k < 3; k++) {
        double s, t;
        closest_segments(p0, p1, edge[k][0], edge[k][1], s, t);
        V3 p = p0 + (p1 - p0) * s,
           q = edge[k][0] + (edge[k][1] - edge[k][0]) * t;
        double ev = k == 0 ? t : (k == 1 ? 1 - t : 0),
               ew = k == 1 ? t : (k == 2 ? 1 - t : 0);
        consider(s, p, q, ev, ew);
    }
    best.dist = std::sqrt(best.dist);
    return best;
}

} // namespace

extern "C" {

// Linear blend skinning as Blender's armature modifier does it: weights are
// normalised by their sum; vertices without weights keep the rest position.
void
mesh_skin(
    int nv,
    const double *rest,
    const int *wi,
    const float *ww,
    int k,
    const float *bones,
    double *out
) {
    for (int v = 0; v < nv; v++) {
        double p[3] = {0, 0, 0}, total = 0;
        const double *r = rest + 3 * v;
        for (int j = 0; j < k; j++) {
            double w = ww[k * v + j];
            if (w <= 0) {
                continue;
            }
            const float *m = bones + 12 * wi[k * v + j];
            for (int i = 0; i < 3; i++) {
                p[i] += w * (m[4 * i] * r[0] + m[4 * i + 1] * r[1] +
                             m[4 * i + 2] * r[2] + m[4 * i + 3]);
            }
            total += w;
        }
        for (int i = 0; i < 3; i++) {
            out[3 * v + i] = total > 0 ? p[i] / total : r[i];
        }
    }
}

static void
leaf_box(Mesh *m, int n) {
    double *b = m->box + 6 * n;
    b[0] = b[1] = b[2] = 1e300;
    b[3] = b[4] = b[5] = -1e300;
    int first = m->node[3 * n + 2];
    for (int k = first; k < first + m->count[n]; k++) {
        const int *t = m->tri + 3 * m->order[k];
        for (int j = 0; j < 3; j++) {
            V3 p = at(m->x, t[j]);
            double c[3] = {p.x, p.y, p.z};
            for (int i = 0; i < 3; i++) {
                b[i] = std::min(b[i], c[i]),
                b[3 + i] = std::max(b[3 + i], c[i]);
            }
        }
    }
}

// Median split on the longest centroid axis, leaves of at most four
// triangles. Children always have larger indices than their parent.
int
mesh_build(Mesh *m) {
    std::vector<V3> centre(m->nt);
    for (int k = 0; k < m->nt; k++) {
        const int *t = m->tri + 3 * k;
        centre[k] =
            (at(m->x, t[0]) + at(m->x, t[1]) + at(m->x, t[2])) * (1.0 / 3);
        m->order[k] = k;
    }
    struct Task {
        int node, first, count;
    };
    std::vector<Task> stack{{0, 0, m->nt}};
    m->nn = 1;
    while (!stack.empty()) {
        Task t = stack.back();
        stack.pop_back();
        int *nd = m->node + 3 * t.node;
        if (t.count <= 4) {
            nd[0] = nd[1] = -1, nd[2] = t.first;
            m->count[t.node] = t.count;
            continue;
        }
        double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
        for (int k = t.first; k < t.first + t.count; k++) {
            V3 c = centre[m->order[k]];
            double v[3] = {c.x, c.y, c.z};
            for (int i = 0; i < 3; i++) {
                lo[i] = std::min(lo[i], v[i]), hi[i] = std::max(hi[i], v[i]);
            }
        }
        int axis = 0;
        for (int i = 1; i < 3; i++) {
            if (hi[i] - lo[i] > hi[axis] - lo[axis]) {
                axis = i;
            }
        }
        int half = t.count / 2;
        std::nth_element(
            m->order + t.first,
            m->order + t.first + half,
            m->order + t.first + t.count,
            [&](int a, int b) {
                V3 ca = centre[a], cb = centre[b];
                double va = axis == 0 ? ca.x : (axis == 1 ? ca.y : ca.z);
                double vb = axis == 0 ? cb.x : (axis == 1 ? cb.y : cb.z);
                return va < vb;
            }
        );
        int left = m->nn++, right = m->nn++;
        nd[0] = left, nd[1] = right, nd[2] = -1;
        m->count[t.node] = 0;
        stack.push_back({right, t.first + half, t.count - half});
        stack.push_back({left, t.first, half});
    }
    return m->nn;
}

// Recompute every box from the current positions, children first.
void
mesh_refit(Mesh *m) {
    for (int n = m->nn - 1; n >= 0; n--) {
        if (m->count[n] > 0) {
            leaf_box(m, n);
            continue;
        }
        double *b = m->box + 6 * n;
        const double *l = m->box + 6 * m->node[3 * n],
                     *r = m->box + 6 * m->node[3 * n + 1];
        for (int i = 0; i < 3; i++) {
            b[i] = std::min(l[i], r[i]),
            b[3 + i] = std::max(l[3 + i], r[3 + i]);
        }
    }
}

static double
box_distance2(const double *b, V3 lo, V3 hi) {
    // Squared distance between the node box and the query box [lo, hi].
    double d = 0, q[6] = {lo.x, lo.y, lo.z, hi.x, hi.y, hi.z};
    for (int i = 0; i < 3; i++) {
        double g = std::max(0.0, std::max(b[i] - q[3 + i], q[i] - b[3 + i]));
        d += g * g;
    }
    return d;
}

// Every tree triangle within radius of segment ab (a == b for a point).
// Writes up to cap hits: triangle (index into the tree's tri array) and 10
// doubles per hit: distance, segment parameter, barycentric v and w,
// triangle point xyz, unit face normal xyz. Returns the number found, which
// may exceed cap.
int
mesh_segment_query(
    const Mesh *m,
    const double *a,
    const double *b,
    double radius,
    int cap,
    int *tris,
    double *data
) {
    V3 p0 = at(a, 0), p1 = at(b, 0);
    V3 lo{std::min(p0.x, p1.x), std::min(p0.y, p1.y), std::min(p0.z, p1.z)};
    V3 hi{std::max(p0.x, p1.x), std::max(p0.y, p1.y), std::max(p0.z, p1.z)};
    double r2 = radius * radius;
    int found = 0, stack[128], top = 0;
    stack[top++] = 0;
    while (top) {
        int n = stack[--top];
        if (box_distance2(m->box + 6 * n, lo, hi) > r2) {
            continue;
        }
        if (m->count[n] == 0) {
            stack[top++] = m->node[3 * n];
            stack[top++] = m->node[3 * n + 1];
            continue;
        }
        int first = m->node[3 * n + 2];
        for (int k = first; k < first + m->count[n]; k++) {
            int ti = m->order[k];
            const int *t = m->tri + 3 * ti;
            V3 A = at(m->x, t[0]), B = at(m->x, t[1]), C = at(m->x, t[2]);
            Hit h = segment_triangle(p0, p1, A, B, C);
            if (h.dist > radius) {
                continue;
            }
            if (found < cap) {
                V3 nrm = (B - A).cross(C - A);
                double l = std::sqrt(nrm.dot(nrm));
                nrm = l > 0 ? nrm * (1 / l) : V3{0, 0, 0};
                double *d = data + 10 * found;
                d[0] = h.dist, d[1] = h.s, d[2] = h.v, d[3] = h.w;
                d[4] = h.q.x, d[5] = h.q.y, d[6] = h.q.z;
                d[7] = nrm.x, d[8] = nrm.y, d[9] = nrm.z;
                tris[found] = ti;
            }
            found++;
        }
    }
    return found;
}

// Nearest tree triangle to each of n segments, searched within radius (the
// bound shrinks as closer triangles are found). Writes 7 doubles per segment:
// distance (inf if none), triangle, segment parameter, barycentric v and w,
// and the side of the face the segment point lies on (+1 front by winding,
// -1 behind, 0 touching or crossing).
void
mesh_nearest_batch(
    const Mesh *m,
    int n,
    const double *a,
    const double *b,
    double radius,
    double *out
) {
    for (int k = 0; k < n; k++) {
        V3 p0 = at(a, k), p1 = at(b, k);
        V3 lo{std::min(p0.x, p1.x), std::min(p0.y, p1.y), std::min(p0.z, p1.z)};
        V3 hi{std::max(p0.x, p1.x), std::max(p0.y, p1.y), std::max(p0.z, p1.z)};
        double best = radius, *o = out + 7 * k;
        o[0] = INFINITY, o[1] = -1, o[2] = o[3] = o[4] = o[5] = 0, o[6] = 0;
        int stack[128], top = 0;
        stack[top++] = 0;
        while (top) {
            int node = stack[--top];
            if (box_distance2(m->box + 6 * node, lo, hi) > best * best) {
                continue;
            }
            if (m->count[node] == 0) {
                stack[top++] = m->node[3 * node];
                stack[top++] = m->node[3 * node + 1];
                continue;
            }
            int first = m->node[3 * node + 2];
            for (int i = first; i < first + m->count[node]; i++) {
                int ti = m->order[i];
                const int *t = m->tri + 3 * ti;
                V3 A = at(m->x, t[0]), B = at(m->x, t[1]), C = at(m->x, t[2]);
                Hit h = segment_triangle(p0, p1, A, B, C);
                if (h.dist > best || (h.dist == best && o[1] >= 0)) {
                    continue;
                }
                best = h.dist;
                V3 nrm = (B - A).cross(C - A);
                double side = (h.p - h.q).dot(nrm);
                o[0] = h.dist, o[1] = ti, o[2] = h.s, o[3] = h.v, o[4] = h.w;
                o[5] = h.dist < 1e-12 ? 0 : (side > 0 ? 1 : -1);
            }
        }
    }
}

void
mesh_closest(
    const Mesh *m, int ti, const double *a, const double *b, double *out
) {
    const int *t = m->tri + 3 * ti;
    V3 A = at(m->x, t[0]), B = at(m->x, t[1]), C = at(m->x, t[2]);
    Hit h = segment_triangle(at(a, 0), at(b, 0), A, B, C);
    V3 nrm = (B - A).cross(C - A);
    double l = std::sqrt(nrm.dot(nrm));
    nrm = l > 0 ? nrm * (1 / l) : V3{0, 0, 0};
    out[0] = h.dist, out[1] = h.s, out[2] = h.v, out[3] = h.w;
    out[4] = h.q.x, out[5] = h.q.y, out[6] = h.q.z;
    out[7] = nrm.x, out[8] = nrm.y, out[9] = nrm.z;
}

// Brute force reference for validation: same output, no tree.
int
mesh_segment_brute(
    const Mesh *m,
    const double *a,
    const double *b,
    double radius,
    int cap,
    int *tris,
    double *data
) {
    V3 p0 = at(a, 0), p1 = at(b, 0);
    int found = 0;
    for (int ti = 0; ti < m->nt; ti++) {
        const int *t = m->tri + 3 * ti;
        V3 A = at(m->x, t[0]), B = at(m->x, t[1]), C = at(m->x, t[2]);
        Hit h = segment_triangle(p0, p1, A, B, C);
        if (h.dist > radius) {
            continue;
        }
        if (found < cap) {
            V3 nrm = (B - A).cross(C - A);
            double l = std::sqrt(nrm.dot(nrm));
            nrm = l > 0 ? nrm * (1 / l) : V3{0, 0, 0};
            double *dd = data + 10 * found;
            dd[0] = h.dist, dd[1] = h.s, dd[2] = h.v, dd[3] = h.w;
            dd[4] = h.q.x, dd[5] = h.q.y, dd[6] = h.q.z;
            dd[7] = nrm.x, dd[8] = nrm.y, dd[9] = nrm.z;
            tris[found] = ti;
        }
        found++;
    }
    return found;
}

} // extern "C"
