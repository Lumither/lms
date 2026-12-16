// Body queries and the triangle-mesh garment solver.
//
// Body: signed distance to an animated triangle surface. The distance is exact
// (BVH closest point, contact.cpp); the sign is the generalized winding number
// (Jacobson et al. 2013) with a dipole far field per BVH node (after Barill et
// al. 2018), so small holes, slits and non-manifold seams in the PMX body do
// not flip inside and outside.
//
// Garment: XPBD (Macklin et al. 2016) with small substeps (Macklin et al.
// 2019): springs along mesh edges, or per-triangle warp/weft/shear strain in
// the rest material frame (Mueller et al. 2014, strain based dynamics) where a
// triangle's compliances are not negative; lms uses the springs.
// Dihedral bending with rest angles (pressed pleats are rest curvature, not
// shape matching), pins, body contact with thickness and friction, cloth-cloth
// vertex-triangle contact, and damping split into internal (constraint-rate)
// and aerodynamic parts.
#include "contact.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace {

struct V {
    double x, y, z;
    V
    operator+(V o) const {
        return {x + o.x, y + o.y, z + o.z};
    }
    V
    operator-(V o) const {
        return {x - o.x, y - o.y, z - o.z};
    }
    V
    operator*(double s) const {
        return {x * s, y * s, z * s};
    }
    double
    dot(V o) const {
        return x * o.x + y * o.y + z * o.z;
    }
    V
    cross(V o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
    double
    norm() const {
        return std::sqrt(dot(*this));
    }
};

V
ld(const double *p, int i) {
    return {p[3 * i], p[3 * i + 1], p[3 * i + 2]};
}

void
st(double *p, int i, V v) {
    p[3 * i] = v.x, p[3 * i + 1] = v.y, p[3 * i + 2] = v.z;
}

constexpr double PI = 3.14159265358979323846;

// Solid angle of triangle abc seen from the origin (van Oosterom & Strackee
// 1983).
double
solid_angle(V a, V b, V c) {
    double la = a.norm(), lb = b.norm(), lc = c.norm();
    double num = a.dot(b.cross(c));
    double den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
    return 2 * std::atan2(num, den);
}

// Closest point on triangle abc to p: returns the point, barycentric v, w.
V
closest_tri(V p, V a, V b, V c, double &v, double &w) {
    V ab = b - a, ac = c - a, ap = p - a;
    double d1 = ab.dot(ap), d2 = ac.dot(ap);
    if (d1 <= 0 && d2 <= 0) {
        return v = 0, w = 0, a;
    }
    V bp = p - b;
    double d3 = ab.dot(bp), d4 = ac.dot(bp);
    if (d3 >= 0 && d4 <= d3) {
        return v = 1, w = 0, b;
    }
    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        double t = d1 / (d1 - d3);
        return v = t, w = 0, a + ab * t;
    }
    V cp = p - c;
    double d5 = ab.dot(cp), d6 = ac.dot(cp);
    if (d6 >= 0 && d5 <= d6) {
        return v = 0, w = 1, c;
    }
    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) {
        double t = d2 / (d2 - d6);
        return v = 0, w = t, a + ac * t;
    }
    double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        double t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return v = 1 - t, w = t, b + (c - b) * t;
    }
    double den = 1 / (va + vb + vc);
    v = vb * den, w = vc * den;
    return a + ab * v + ac * w;
}

double
box_d2(const double *b, V p) {
    double d = 0;
    const double q[3] = {p.x, p.y, p.z};
    for (int i = 0; i < 3; i++) {
        double e = std::max({b[i] - q[i], 0.0, q[i] - b[3 + i]});
        d += e * e;
    }
    return d;
}

} // namespace

extern "C" {

// Per BVH node (after mesh_refit), 8 doubles: area vector sum (3),
// area-weighted centroid (3), radius of the node box around that centroid,
// and total (scalar) area.
void
body_winding_prepare(const Mesh *m, double *nd) {
    // Children are created after their parent in mesh_build; walk backwards.
    for (int n = m->nn - 1; n >= 0; n--) {
        double *o = nd + 8 * n;
        V N{0, 0, 0}, C{0, 0, 0};
        double wsum = 0;
        if (m->count[n] == 0) {
            const double *l = nd + 8 * m->node[3 * n],
                         *r = nd + 8 * m->node[3 * n + 1];
            N = V{l[0], l[1], l[2]} + V{r[0], r[1], r[2]};
            wsum = l[7] + r[7];
            C = wsum > 0 ? (V{l[3], l[4], l[5]} * l[7] +
                            V{r[3], r[4], r[5]} * r[7]) *
                               (1 / wsum)
                         : (V{l[3], l[4], l[5]} + V{r[3], r[4], r[5]}) * 0.5;
        } else {
            int first = m->node[3 * n + 2];
            for (int i = first; i < first + m->count[n]; i++) {
                const int *t = m->tri + 3 * m->order[i];
                V a = ld(m->x, t[0]), b = ld(m->x, t[1]), c = ld(m->x, t[2]);
                V an = (b - a).cross(c - a) * 0.5;
                double aa = an.norm();
                N = N + an;
                C = C + (a + b + c) * (aa / 3);
                wsum += aa;
            }
            C = wsum > 0 ? C * (1 / wsum) : C;
        }
        const double *b = m->box + 6 * n;
        double r2 = 0;
        for (int k = 0; k < 8; k++) {
            V corner{
                b[(k & 1) ? 3 : 0], b[(k & 2) ? 4 : 1], b[(k & 4) ? 5 : 2]
            };
            r2 = std::max(r2, (corner - C).dot(corner - C));
        }
        o[0] = N.x, o[1] = N.y, o[2] = N.z, o[3] = C.x, o[4] = C.y, o[5] = C.z,
        o[6] = std::sqrt(r2), o[7] = wsum;
    }
}

// Generalized winding number at n points: about 1 inside a closed surface with
// outward normals, 0 outside. beta: far-field distance in node radii (2 is
// accurate to about 1e-3 here; 0 forces the exact sum).
void
body_winding(
    const Mesh *m,
    const double *nd,
    int n,
    const double *q,
    double beta,
    double *out
) {
    for (int k = 0; k < n; k++) {
        V p = ld(q, k);
        double w = 0;
        int stack[256], top = 0;
        stack[top++] = 0;
        while (top) {
            int node = stack[--top];
            const double *o = nd + 8 * node;
            V c{o[3], o[4], o[5]};
            V d = c - p;
            double dist = d.norm();
            if (beta > 0 && dist > beta * o[6]) {
                w += V{o[0], o[1], o[2]}.dot(d) / (4 * PI * dist * dist * dist);
                continue;
            }
            if (m->count[node] == 0) {
                stack[top++] = m->node[3 * node];
                stack[top++] = m->node[3 * node + 1];
                continue;
            }
            int first = m->node[3 * node + 2];
            for (int i = first; i < first + m->count[node]; i++) {
                const int *t = m->tri + 3 * m->order[i];
                w += solid_angle(
                         ld(m->x, t[0]) - p,
                         ld(m->x, t[1]) - p,
                         ld(m->x, t[2]) - p
                     ) /
                     (4 * PI);
            }
        }
        out[k] = w;
    }
}

// Signed distance within `band` (|d| <= band; farther points get +-inf by
// winding). Writes 9 doubles per point: signed distance, triangle, bary v, w,
// unit outward direction xyz (from the closest point towards the outside),
// winding number, and 1 if the closest point is interior to its face.
void
body_sdf_impl(
    const Mesh *m,
    const double *nd,
    int n,
    const double *q,
    double band,
    double beta,
    double *out,
    bool always
) {
    for (int k = 0; k < n; k++) {
        V p = ld(q, k);
        double best = band * band, bv = 0, bw = 0;
        int bt = -1;
        V bq{0, 0, 0};
        int stack[256], top = 0;
        stack[top++] = 0;
        while (top) {
            int node = stack[--top];
            if (box_d2(m->box + 6 * node, p) > best) {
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
                double v, w;
                V c = closest_tri(
                    p, ld(m->x, t[0]), ld(m->x, t[1]), ld(m->x, t[2]), v, w
                );
                double d2 = (p - c).dot(p - c);
                if (d2 < best) {
                    best = d2, bt = ti, bv = v, bw = w, bq = c;
                }
            }
        }
        double *o = out + 9 * k;
        if (bt < 0 && !always) {
            o[0] = INFINITY, o[1] = -1;
            for (int i = 2; i < 9; i++) {
                o[i] = 0;
            }
            continue;
        }
        double wind;
        body_winding(m, nd, 1, q + 3 * k, beta, &wind);
        bool inside = wind > 0.5;
        if (bt < 0) {
            o[0] = inside ? -INFINITY : INFINITY, o[1] = -1;
            for (int i = 2; i < 9; i++) {
                o[i] = 0;
            }
            o[7] = wind;
            continue;
        }
        const int *t = m->tri + 3 * bt;
        V A = ld(m->x, t[0]), B = ld(m->x, t[1]), C = ld(m->x, t[2]);
        V fn = (B - A).cross(C - A);
        fn = fn * (1 / std::max(fn.norm(), 1e-300));
        double dist = std::sqrt(best);
        V dir = p - bq;
        double dl = dir.norm();
        V nrm = dl > 1e-9 ? dir * (1 / dl) : fn;
        if (inside) {
            nrm = nrm * -1;
        }
        if (dl <= 1e-9 && fn.dot(nrm) < 0) {
            nrm = nrm * -1;
        }
        o[0] = inside ? -dist : dist, o[1] = bt, o[2] = bv, o[3] = bw;
        o[4] = nrm.x, o[5] = nrm.y, o[6] = nrm.z, o[7] = wind;
        o[8] = (bv > 1e-6 && bw > 1e-6 && bv + bw < 1 - 1e-6) ? 1 : 0;
    }
}

void
body_sdf(
    const Mesh *m,
    const double *nd,
    int n,
    const double *q,
    double band,
    double beta,
    double *out
) {
    body_sdf_impl(m, nd, n, q, band, beta, out, true);
}
}

// ---------------------------------------------------------------------------
// Garment solver

// External body: signed distance at n points for the substep ending at fraction
// t of the frame. Writes 7 doubles per point: distance (negative inside),
// outward normal, surface displacement over the substep (for friction). Used
// for capsule, grid and neural bodies.
typedef void (*BodyFn)(
    double t0, double t1, int n, const double *x, double *out
);

struct Garment {
    int n;
    double *x, *v;             // n*3 persistent state
    double *xp;                // n*3 scratch: position at substep start
    const double *w;           // inverse mass, 0 = pinned
    const double *pin0, *pin1; // n*3 pinned targets at frame start and end
    const double *rest;        // n*3 rest positions (contact exclusions)
    const double *drag;        // n: isotropic drag rate (1/s)
    const double *aero;        // n: rho * Cd / (2 * areal density) (1/m)
    const double *thick;       // n: body contact thickness (m)
    int nt;
    const int *tri;         // nt*3
    const double *tri_data; // nt*10: Dm^-1 (4, row-major), area, compliance
                            // warp, weft, shear, damping beta, stretch limit
    const int *tri_layer;   // nt
    int ne;
    const int *edge; // ne*2 membrane springs (used when tri_data compliances
                     // are negative)
    const double *
        edge_data; // ne*4: rest length, compliance, damping zeta, stretch limit
    int nb;
    const int *bend;         // nb*4: edge a, edge b, wing c, wing d
    const double *bend_data; // nb*3: rest angle, compliance, damping beta
    // body
    Mesh *body;
    BodyFn ext;                  // used when body is null
    double *body_nodes;          // nn*8 winding data
    const double *body0, *body1; // nbv*3 positions at frame start and end
    double *body_prev;           // nbv*3 scratch
    double friction;
    double band;       // body query band (m)
    int *contact_tri;  // n: last body triangle in contact (-1 none), persistent
    double *contact_n; // n*3: last outward normal, persistent
    // cloth-cloth
    double cloth_thickness;
    double cloth_friction;
    int cloth_contact;     // 0 off, 1 between layers, 2 also within a layer
    const int *vert_layer; // n: layer of every vertex
    // integration
    int substeps, iterations;
    double dt, gravity;
    double *stats; // out, 8: body contacts, max body depth, cloth contacts, max
                   // cloth depth, max strain, iterations, inverted tris, -
    int *flag; // out n: bit 1 body contact, bit 2 cloth contact (last substep)
};

void
body_sdf_impl(
    const Mesh *m,
    const double *nd,
    int n,
    const double *q,
    double band,
    double beta,
    double *out,
    bool always
);

namespace {

V
grad_dir(double a, V f) {
    return f * a;
}

// Signed dihedral angle of edge (x3, x4) with wings x1, x2 and its gradient
// (Bridson et al. 2003). Returns theta; g[0..3] = d theta / d x1..x4.
double
dihedral(V x1, V x2, V x3, V x4, V g[4]) {
    V e = x4 - x3;
    double le = e.norm();
    V n1 = (x1 - x3).cross(x1 - x4), n2 = (x2 - x4).cross(x2 - x3);
    double a1 = n1.dot(n1), a2 = n2.dot(n2);
    if (le < 1e-12 || a1 < 1e-24 || a2 < 1e-24) {
        g[0] = g[1] = g[2] = g[3] = V{0, 0, 0};
        return 0;
    }
    V m1 = n1 * (1 / std::sqrt(a1)), m2 = n2 * (1 / std::sqrt(a2));
    V eh = e * (1 / le);
    double theta = std::atan2(m1.cross(m2).dot(eh), m1.dot(m2));
    V u1 = n1 * (le / a1), u2 = n2 * (le / a2);
    V u3 = n1 * ((x1 - x4).dot(eh) / a1) + n2 * ((x2 - x4).dot(eh) / a2);
    V u4 = n1 * (-(x1 - x3).dot(eh) / a1) + n2 * (-(x2 - x3).dot(eh) / a2);
    g[0] = u1 * -1, g[1] = u2 * -1, g[2] = u3 * -1, g[3] = u4 * -1;
    return theta;
}

struct Grid {
    double cell;
    std::unordered_map<int64_t, std::vector<int>> map;
    static int64_t
    key(int i, int j, int k) {
        return (int64_t(i) * 73856093) ^ (int64_t(j) * 19349663) ^
               (int64_t(k) * 83492791);
    }
};

void
body_lerp(Garment *g, double t) {
    Mesh *m = g->body;
    for (int i = 0; i < 3 * m->nv; i++) {
        m->x[i] = g->body0[i] + t * (g->body1[i] - g->body0[i]);
    }
    mesh_refit(m);
    body_winding_prepare(m, g->body_nodes);
}

} // namespace

extern "C" {

void
garment_dihedral(const double *p, double *out) {
    V g[4];
    out[0] = dihedral(ld(p, 0), ld(p, 1), ld(p, 2), ld(p, 3), g);
    for (int i = 0; i < 4; i++) {
        out[1 + 3 * i] = g[i].x, out[2 + 3 * i] = g[i].y,
                    out[3 + 3 * i] = g[i].z;
    }
}

void
garment_frame(Garment *g) {
    const int n = g->n, S = g->substeps;
    const double h = g->dt / S;
    std::vector<double> lam_t(3 * g->nt), lam_b(g->nb), lam_e(g->ne);
    std::vector<double> sdf(9);
    // body contact per vertex for the substep: plane point and normal
    std::vector<double> cpt(3 * n), cnr(3 * n);
    std::vector<char> active(n);
    std::vector<int> pairs; // vertex, triangle, side
    std::vector<double> pair_data;
    double stat_body = 0, stat_depth = 0, stat_cloth = 0, stat_cdepth = 0,
           stat_strain = 0;
    for (int i = 0; i < 8; i++) {
        g->stats[i] = 0;
    }
    const int nbv = g->body ? g->body->nv : 0;
    for (int s = 0; s < S; s++) {
        double t0 = double(s) / S, t1 = double(s + 1) / S;
        if (g->body) {
            for (int i = 0; i < 3 * nbv; i++) {
                g->body_prev[i] =
                    g->body0[i] + t0 * (g->body1[i] - g->body0[i]);
            }
            body_lerp(g, t1);
        }
        // predict
        std::vector<V> nrm(n, V{0, 0, 0});
        for (int t = 0; t < g->nt; t++) {
            const int *tr = g->tri + 3 * t;
            V a = ld(g->x, tr[0]), b = ld(g->x, tr[1]), c = ld(g->x, tr[2]);
            V an = (b - a).cross(c - a);
            for (int k = 0; k < 3; k++) {
                nrm[tr[k]] = nrm[tr[k]] + an;
            }
        }
        for (int i = 0; i < n; i++) {
            V x = ld(g->x, i);
            st(g->xp, i, x);
            if (g->w[i] == 0) {
                V p0 = ld(g->pin0, i), p1 = ld(g->pin1, i);
                st(g->x, i, p0 + (p1 - p0) * t1);
                continue;
            }
            V v = ld(g->v, i);
            v.z -= g->gravity * h;
            double nl = nrm[i].norm();
            if (nl > 0 && g->aero[i] > 0) {
                V nn = nrm[i] * (1 / nl);
                double vn = v.dot(nn);
                // quadratic normal drag, integrated exactly for this substep:
                // dvn/dt = -k vn |vn|
                double vn1 = vn / (1 + g->aero[i] * std::fabs(vn) * h);
                v = v + nn * (vn1 - vn);
            }
            v = v * std::exp(-g->drag[i] * h);
            st(g->v, i, v);
            st(g->x, i, x + v * h);
        }
        // body contact candidates (one query per substep, planes reused by
        // every iteration)
        int nbody = 0;
        std::vector<double> ext_out;
        std::vector<V> ext_disp;
        if (!g->body && g->ext) {
            ext_out.assign(7 * n, 0.0);
            ext_disp.assign(n, V{0, 0, 0});
            g->ext(t0, t1, n, g->x, ext_out.data());
            for (int i = 0; i < n; i++) {
                active[i] = 0;
                g->flag[i] = 0;
                if (g->w[i] == 0) {
                    continue;
                }
                const double *o = ext_out.data() + 7 * i;
                double d = o[0];
                if (!(d < g->thick[i] + 0.5 * g->band)) {
                    continue;
                }
                V nr{o[1], o[2], o[3]};
                V p = ld(g->x, i);
                st(cpt.data(), i, p - nr * d);
                st(cnr.data(), i, nr);
                ext_disp[i] = V{o[4], o[5], o[6]};
                active[i] = 1;
                if (d < g->thick[i]) {
                    nbody++;
                }
            }
        }
        for (int i = 0; i < n; i++) {
            if (!g->body) {
                break;
            }
            active[i] = 0;
            g->flag[i] = 0;
            if (g->w[i] == 0) {
                continue;
            }
            double q[3] = {g->x[3 * i], g->x[3 * i + 1], g->x[3 * i + 2]};
            // The sign (winding number) is only needed near the surface or
            // after a recent contact.
            body_sdf_impl(
                g->body,
                g->body_nodes,
                1,
                q,
                g->band,
                2.0,
                sdf.data(),
                g->contact_tri[i] >= 0
            );
            double d = sdf[0];
            V nr{sdf[4], sdf[5], sdf[6]};
            int ti = int(sdf[1]);
            if (ti < 0) {
                if (d < 0 && g->contact_tri[i] >= 0) {
                    // deep inside and beyond the band: return along the
                    // remembered side
                    ti = g->contact_tri[i];
                } else {
                    g->contact_tri[i] = -1;
                    continue;
                }
            }
            // Persistence: a vertex that was outside a face last substep and is
            // now far inside (beyond its thickness) has most likely passed the
            // nearest surface of a thin limb; resolve towards the remembered
            // face instead of the far side.
            if (d < -2 * g->thick[i] && g->contact_tri[i] >= 0) {
                int pt = g->contact_tri[i];
                const int *tr = g->body->tri + 3 * pt;
                V A = ld(g->body->x, tr[0]), B = ld(g->body->x, tr[1]),
                  C = ld(g->body->x, tr[2]);
                double bv, bw;
                V cp = closest_tri(ld(g->x, i), A, B, C, bv, bw);
                V fn = (B - A).cross(C - A);
                fn = fn * (1 / std::max(fn.norm(), 1e-300));
                V old = ld(g->contact_n, i);
                if (fn.dot(old) < 0) {
                    fn = fn * -1;
                }
                st(cpt.data(), i, cp);
                st(cnr.data(), i, fn);
                active[i] = 1;
                nbody++;
                continue;
            }
            if (d < g->thick[i] + 0.5 * g->band) {
                const int *tr = g->body->tri + 3 * ti;
                V A = ld(g->body->x, tr[0]), B = ld(g->body->x, tr[1]),
                  C = ld(g->body->x, tr[2]);
                double bv = sdf[2], bw = sdf[3];
                V cp = A + (B - A) * bv + (C - A) * bw;
                st(cpt.data(), i, cp);
                st(cnr.data(), i, nr);
                active[i] = 1;
                if (d < g->thick[i]) {
                    g->contact_tri[i] = ti;
                    st(g->contact_n, i, nr);
                    nbody++;
                }
            } else {
                g->contact_tri[i] = -1;
            }
        }
        stat_body = std::max(stat_body, double(nbody));
        // cloth-cloth candidates: rebuilt every 8 substeps with a margin (pairs
        // move little in between)
        const double margin = 0.01;
        if (g->cloth_contact && s % 8 == 0) {
            pairs.clear();
            // Sorted cell list: (cell key, triangle) for every cell a
            // triangle's box touches.
            double cell = 0.03, r = g->cloth_thickness + margin;
            std::vector<std::pair<int64_t, int>> cells;
            cells.reserve(4 * g->nt);
            for (int t = 0; t < g->nt; t++) {
                const int *tr = g->tri + 3 * t;
                double lo[3], hi[3];
                for (int k = 0; k < 3; k++) {
                    lo[k] = std::min(
                                {g->x[3 * tr[0] + k],
                                 g->x[3 * tr[1] + k],
                                 g->x[3 * tr[2] + k]}
                            ) -
                            r;
                    hi[k] = std::max(
                                {g->x[3 * tr[0] + k],
                                 g->x[3 * tr[1] + k],
                                 g->x[3 * tr[2] + k]}
                            ) +
                            r;
                }
                for (int a = int(std::floor(lo[0] / cell));
                     a <= int(std::floor(hi[0] / cell));
                     a++) {
                    for (int b = int(std::floor(lo[1] / cell));
                         b <= int(std::floor(hi[1] / cell));
                         b++) {
                        for (int c = int(std::floor(lo[2] / cell));
                             c <= int(std::floor(hi[2] / cell));
                             c++) {
                            cells.push_back({Grid::key(a, b, c), t});
                        }
                    }
                }
            }
            std::sort(cells.begin(), cells.end());
            for (int i = 0; i < n; i++) {
                if (g->w[i] == 0) {
                    continue;
                }
                V p = ld(g->x, i);
                int64_t key = Grid::key(
                    int(std::floor(p.x / cell)),
                    int(std::floor(p.y / cell)),
                    int(std::floor(p.z / cell))
                );
                auto it = std::lower_bound(
                    cells.begin(), cells.end(), std::make_pair(key, -1)
                );
                for (; it != cells.end() && it->first == key; ++it) {
                    int t = it->second;
                    if (g->cloth_contact == 1 &&
                        g->tri_layer[t] == g->vert_layer[i]) {
                        continue;
                    }
                    const int *tr = g->tri + 3 * t;
                    if (tr[0] == i || tr[1] == i || tr[2] == i) {
                        continue;
                    }
                    double v, w;
                    V cp = closest_tri(
                        p,
                        ld(g->x, tr[0]),
                        ld(g->x, tr[1]),
                        ld(g->x, tr[2]),
                        v,
                        w
                    );
                    if ((p - cp).norm() > r + g->cloth_thickness) {
                        continue;
                    }
                    // Pairs that are this close at rest are folds of the
                    // design, not contacts.
                    double rv, rw;
                    V rp = ld(g->rest, i);
                    V rc = closest_tri(
                        rp,
                        ld(g->rest, tr[0]),
                        ld(g->rest, tr[1]),
                        ld(g->rest, tr[2]),
                        rv,
                        rw
                    );
                    if ((rp - rc).norm() < 2 * g->cloth_thickness) {
                        continue;
                    }
                    V Ap = ld(g->xp, tr[0]), Bp = ld(g->xp, tr[1]),
                      Cp = ld(g->xp, tr[2]);
                    V np = (Bp - Ap).cross(Cp - Ap);
                    double side = (ld(g->xp, i) - Ap).dot(np) >= 0 ? 1 : -1;
                    pairs.push_back(i), pairs.push_back(t),
                        pairs.push_back(int(side));
                }
            }
        }
        std::fill(lam_t.begin(), lam_t.end(), 0.0);
        std::fill(lam_b.begin(), lam_b.end(), 0.0);
        std::fill(lam_e.begin(), lam_e.end(), 0.0);
        for (int it = 0; it < g->iterations; it++) {
            // membrane strain (warp, weft, shear) per triangle
            for (int t = 0; t < g->nt; t++) {
                const int *tr = g->tri + 3 * t;
                const double *d = g->tri_data + 10 * t;
                double w0 = g->w[tr[0]], w1 = g->w[tr[1]], w2 = g->w[tr[2]];
                if (w0 + w1 + w2 == 0) {
                    continue;
                }
                V x0 = ld(g->x, tr[0]), x1 = ld(g->x, tr[1]),
                  x2 = ld(g->x, tr[2]);
                V e1 = x1 - x0, e2 = x2 - x0;
                // F = [e1 e2] Dm^-1 ; columns f1 (warp), f2 (weft)
                V f1 = e1 * d[0] + e2 * d[2], f2 = e1 * d[1] + e2 * d[3];
                // dF/dx: f_k = sum_j c_jk x_j with c_1k = Dm^-1[0][k], c_2k =
                // Dm^-1[1][k], c_0k = -(c_1k + c_2k)
                double c[3][2] = {
                    {-(d[0] + d[2]), -(d[1] + d[3])}, {d[0], d[1]}, {d[2], d[3]}
                };
                V xv[3] = {x0, x1, x2},
                  xpv[3] = {
                      ld(g->xp, tr[0]), ld(g->xp, tr[1]), ld(g->xp, tr[2])
                  };
                double wv[3] = {w0, w1, w2};
                for (int kind = 0; kind < 3; kind++) {
                    double comp = d[5 + kind];
                    if (comp < 0) {
                        continue;
                    }
                    V grad[3];
                    double C;
                    double l1 = f1.norm(), l2 = f2.norm();
                    if (l1 < 1e-12 || l2 < 1e-12) {
                        break;
                    }
                    V u1 = f1 * (1 / l1), u2 = f2 * (1 / l2);
                    if (kind == 0) {
                        C = l1 - 1;
                        for (int j = 0; j < 3; j++) {
                            grad[j] = u1 * c[j][0];
                        }
                    } else if (kind == 1) {
                        C = l2 - 1;
                        for (int j = 0; j < 3; j++) {
                            grad[j] = u2 * c[j][1];
                        }
                    } else {
                        double cs = u1.dot(u2);
                        C = cs;
                        V g1 = (u2 - u1 * cs) * (1 / l1),
                          g2 = (u1 - u2 * cs) * (1 / l2);
                        for (int j = 0; j < 3; j++) {
                            grad[j] = g1 * c[j][0] + g2 * c[j][1];
                        }
                    }
                    // Rayleigh (stiffness-proportional) damping with time
                    // constant zeta: with compliance alpha = 1 / (k A) and
                    // damping coefficient zeta k A, XPBD's gamma is zeta / h.
                    double at = comp / (h * h), gamma = d[8] / h;
                    double sum = 0, dv = 0;
                    for (int j = 0; j < 3; j++) {
                        sum += wv[j] * grad[j].dot(grad[j]);
                        dv += grad[j].dot(xv[j] - xpv[j]);
                    }
                    double &lam = lam_t[3 * t + kind];
                    double dl =
                        (-C - at * lam - gamma * dv) / ((1 + gamma) * sum + at);
                    lam += dl;
                    for (int j = 0; j < 3; j++) {
                        xv[j] = xv[j] + grad[j] * (wv[j] * dl);
                    }
                    e1 = xv[1] - xv[0], e2 = xv[2] - xv[0];
                    f1 = e1 * d[0] + e2 * d[2], f2 = e1 * d[1] + e2 * d[3];
                }
                // strain limit (hard, unilateral): warp and weft stretch at
                // most d[9]
                if (d[9] > 0) {
                    for (int kind = 0; kind < 2; kind++) {
                        V f = kind == 0 ? f1 : f2;
                        double l = f.norm();
                        if (l <= 1 + d[9] || l < 1e-12) {
                            continue;
                        }
                        V u = f * (1 / l);
                        V grad[3];
                        double sum = 0;
                        for (int j = 0; j < 3; j++) {
                            grad[j] = u * c[j][kind],
                            sum += wv[j] * grad[j].dot(grad[j]);
                        }
                        double dl = -(l - 1 - d[9]) / sum;
                        for (int j = 0; j < 3; j++) {
                            xv[j] = xv[j] + grad[j] * (wv[j] * dl);
                        }
                        e1 = xv[1] - xv[0], e2 = xv[2] - xv[0];
                        f1 = e1 * d[0] + e2 * d[2], f2 = e1 * d[1] + e2 * d[3];
                    }
                }
                for (int j = 0; j < 3; j++) {
                    st(g->x, tr[j], xv[j]);
                }
                if (it == g->iterations - 1) {
                    stat_strain =
                        std::max({stat_strain, f1.norm() - 1, f2.norm() - 1});
                }
            }
            // membrane springs (edge model): distance constraints with
            // compliance L^2 / (k A)
            for (int e = 0; e < g->ne; e++) {
                int a = g->edge[2 * e], b = g->edge[2 * e + 1];
                double wa = g->w[a], wb = g->w[b];
                if (wa + wb == 0) {
                    continue;
                }
                const double *ed = g->edge_data + 4 * e;
                V xa = ld(g->x, a), xb = ld(g->x, b), dvec = xa - xb;
                double l = dvec.norm();
                if (l < 1e-12) {
                    continue;
                }
                V n = dvec * (1 / l);
                double C = l - ed[0];
                double at = ed[1] / (h * h), gamma = ed[2] / h;
                double dv = n.dot((xa - ld(g->xp, a)) - (xb - ld(g->xp, b)));
                double dl = (-C - at * lam_e[e] - gamma * dv) /
                            ((1 + gamma) * (wa + wb) + at);
                lam_e[e] += dl;
                xa = xa + n * (wa * dl), xb = xb - n * (wb * dl);
                // hard stretch limit
                double lim = ed[0] * (1 + ed[3]);
                if (ed[3] > 0 && (xa - xb).norm() > lim) {
                    V d2 = xa - xb;
                    double l2 = d2.norm();
                    V n2 = d2 * (1 / l2);
                    double c2 = (l2 - lim) / (wa + wb);
                    xa = xa - n2 * (wa * c2), xb = xb + n2 * (wb * c2);
                }
                st(g->x, a, xa), st(g->x, b, xb);
                if (it == g->iterations - 1) {
                    stat_strain =
                        std::max(stat_strain, (xa - xb).norm() / ed[0] - 1);
                }
            }
            // bending: signed dihedral angle with rest angle
            for (int b = 0; b < g->nb; b++) {
                const int *e = g->bend + 4 * b;
                const double *bd = g->bend_data + 3 * b;
                // order for dihedral(): wings x1 x2, edge x3 x4
                int id[4] = {e[2], e[3], e[0], e[1]};
                double wv[4], sum = 0, dv = 0;
                V xs[4], gr[4];
                for (int j = 0; j < 4; j++) {
                    wv[j] = g->w[id[j]], xs[j] = ld(g->x, id[j]);
                }
                if (wv[0] + wv[1] + wv[2] + wv[3] == 0) {
                    continue;
                }
                double th = dihedral(xs[0], xs[1], xs[2], xs[3], gr);
                double C = th - bd[0];
                C = std::atan2(std::sin(C), std::cos(C));
                for (int j = 0; j < 4; j++) {
                    sum += wv[j] * gr[j].dot(gr[j]),
                        dv += gr[j].dot(xs[j] - ld(g->xp, id[j]));
                }
                if (sum < 1e-12) {
                    continue;
                }
                double at = bd[1] / (h * h), gamma = bd[2] / h;
                double dl = (-C - at * lam_b[b] - gamma * dv) /
                            ((1 + gamma) * sum + at);
                lam_b[b] += dl;
                for (int j = 0; j < 4; j++) {
                    st(g->x, id[j], xs[j] + gr[j] * (wv[j] * dl));
                }
            }
            // body contact: unilateral plane constraints from this substep's
            // query
            for (int i = 0; i < n; i++) {
                if (!active[i]) {
                    continue;
                }
                V p = ld(g->x, i), cp = ld(cpt.data(), i),
                  nr = ld(cnr.data(), i);
                double d = (p - cp).dot(nr) - g->thick[i];
                if (d >= 0) {
                    continue;
                }
                p = p - nr * d;
                if (it == g->iterations - 1) {
                    // Coulomb friction relative to the body surface motion over
                    // the substep
                    V disp = (p - ld(g->xp, i));
                    // body velocity at the contact: approximate with the
                    // nearest body point's motion
                    int ti = g->contact_tri[i] >= 0 ? g->contact_tri[i] : -1;
                    V bm{0, 0, 0};
                    if (!g->body && !ext_disp.empty()) {
                        bm = ext_disp[i];
                    } else if (ti >= 0) {
                        const int *tr = g->body->tri + 3 * ti;
                        V a0 = ld(g->body_prev, tr[0]),
                          b0 = ld(g->body_prev, tr[1]),
                          c0 = ld(g->body_prev, tr[2]);
                        V a1 = ld(g->body->x, tr[0]),
                          b1 = ld(g->body->x, tr[1]),
                          c1 = ld(g->body->x, tr[2]);
                        bm = ((a1 - a0) + (b1 - b0) + (c1 - c0)) * (1.0 / 3);
                    }
                    V rel = disp - bm;
                    V tan = rel - nr * rel.dot(nr);
                    double tl = tan.norm(), lim = g->friction * (-d);
                    p = p - (tl <= lim ? tan : tan * (lim / tl));
                    g->flag[i] |= 1;
                    stat_depth = std::max(stat_depth, -d);
                }
                st(g->x, i, p);
            }
            // cloth-cloth vertex-triangle
            for (size_t k = 0; k < pairs.size(); k += 3) {
                int i = pairs[k], t = pairs[k + 1];
                double side = pairs[k + 2];
                const int *tr = g->tri + 3 * t;
                V p = ld(g->x, i), A = ld(g->x, tr[0]), B = ld(g->x, tr[1]),
                  C = ld(g->x, tr[2]);
                double v, w;
                V cp = closest_tri(p, A, B, C, v, w);
                V nn = (B - A).cross(C - A);
                double nl = nn.norm();
                if (nl < 1e-18) {
                    continue;
                }
                nn = nn * (side / nl);
                double dn = (p - cp).dot(nn);
                bool interior = v > 1e-6 && w > 1e-6 && v + w < 1 - 1e-6;
                if (!interior) {
                    // closest point on an edge or corner: separate along the
                    // true direction, and only if the vertex is still on its
                    // side of the face
                    V dd = p - cp;
                    double dl = dd.norm();
                    if (dn <= 0 || dl < 1e-12) {
                        continue;
                    }
                    nn = dd * (1 / dl);
                    dn = dl;
                }
                double d = dn - g->cloth_thickness;
                if (d >= 0) {
                    continue;
                }
                double b[3] = {1 - v - w, v, w};
                double wi = g->w[i], sum = wi;
                for (int j = 0; j < 3; j++) {
                    sum += g->w[tr[j]] * b[j] * b[j];
                }
                if (sum < 1e-18) {
                    continue;
                }
                double dl = -d / sum;
                st(g->x, i, p + nn * (wi * dl));
                for (int j = 0; j < 3; j++) {
                    st(g->x,
                       tr[j],
                       ld(g->x, tr[j]) - nn * (g->w[tr[j]] * b[j] * dl));
                }
                if (it == g->iterations - 1) {
                    g->flag[i] |= 2;
                    stat_cloth += 1;
                    stat_cdepth = std::max(stat_cdepth, -d);
                }
            }
        }
        for (int i = 0; i < n; i++) {
            if (g->w[i] == 0) {
                V p0 = ld(g->pin0, i), p1 = ld(g->pin1, i);
                st(g->v, i, (p1 - p0) * (1 / g->dt));
                continue;
            }
            st(g->v, i, (ld(g->x, i) - ld(g->xp, i)) * (1 / h));
        }
    }
    int inverted = 0;
    for (int t = 0; t < g->nt; t++) {
        const int *tr = g->tri + 3 * t;
        const double *d = g->tri_data + 10 * t;
        V x0 = ld(g->x, tr[0]), e1 = ld(g->x, tr[1]) - x0,
          e2 = ld(g->x, tr[2]) - x0;
        // inverted relative to the rest orientation: the material frame's
        // handedness flips
        V f1 = e1 * d[0] + e2 * d[2], f2 = e1 * d[1] + e2 * d[3];
        if (f1.cross(f2).dot(e1.cross(e2)) < 0) {
            inverted++;
        }
    }
    g->stats[0] = stat_body, g->stats[1] = stat_depth,
    g->stats[2] = stat_cloth / S, g->stats[3] = stat_cdepth;
    g->stats[4] = stat_strain, g->stats[5] = g->iterations,
    g->stats[6] = inverted;
    (void)grad_dir;
}
}
