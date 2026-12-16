// Animated XPBD for skirt layers, a ribbon tie and hair guides. Hair can be
// Cosserat rods: segments carry an orientation and are coupled by
// stretch-shear and bend-twist constraints (Kugelstadt and Schoemer 2016,
// Position and Orientation Based Cosserat Rods), here with XPBD compliance.
// World space, metres, Z up. One call advances one animation frame and keeps
// x and v. Anchors, rest frames and capsule colliders move linearly within it.
#include "contact.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

struct Vec {
    double x, y, z;
    Vec
    operator+(Vec b) const {
        return {x + b.x, y + b.y, z + b.z};
    }
    Vec
    operator-(Vec b) const {
        return {x - b.x, y - b.y, z - b.z};
    }
    Vec
    operator*(double k) const {
        return {x * k, y * k, z * k};
    }
    double
    dot(Vec b) const {
        return x * b.x + y * b.y + z * b.z;
    }
    Vec
    cross(Vec b) const {
        return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x};
    }
    double
    length() const {
        return std::sqrt(dot(*this));
    }
};

struct Quat {
    double w, x, y, z;
    Quat
    operator*(Quat b) const {
        return {
            w * b.w - x * b.x - y * b.y - z * b.z,
            w * b.x + x * b.w + y * b.z - z * b.y,
            w * b.y - x * b.z + y * b.w + z * b.x,
            w * b.z + x * b.y - y * b.x + z * b.w
        };
    }
    Vec
    rotate(Vec v) const {
        Vec u{x, y, z};
        Vec t = u.cross(v) * 2;
        return v + t * w + u.cross(t);
    }
    Quat
    operator+(Quat b) const {
        return {w + b.w, x + b.x, y + b.y, z + b.z};
    }
    Quat
    operator*(double k) const {
        return {w * k, x * k, y * k, z * k};
    }
    Quat
    conj() const {
        return {w, -x, -y, -z};
    }
    Quat
    normalized() const {
        double n = std::sqrt(w * w + x * x + y * y + z * z);
        return {w / n, x / n, y / n, z / n};
    }
};

Quat
pure(Vec v) {
    return {0, v.x, v.y, v.z};
}

// Dense 6x6 blocks for the tree solver, row-major.
struct Mat6 {
    double m[36] = {};
    double &
    operator()(int r, int c) {
        return m[6 * r + c];
    }
    double
    operator()(int r, int c) const {
        return m[6 * r + c];
    }
};

Mat6
operator*(const Mat6 &a, const Mat6 &b) {
    Mat6 c;
    for (int i = 0; i < 6; i++) {
        for (int k = 0; k < 6; k++) {
            double v = a(i, k);
            if (v != 0) {
                for (int j = 0; j < 6; j++) {
                    c(i, j) += v * b(k, j);
                }
            }
        }
    }
    return c;
}

Mat6
transpose(const Mat6 &a) {
    Mat6 t;
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) {
            t(j, i) = a(i, j);
        }
    }
    return t;
}

void
mul(const Mat6 &a, const double *x, double *y) {
    for (int i = 0; i < 6; i++) {
        double v = 0;
        for (int j = 0; j < 6; j++) {
            v += a(i, j) * x[j];
        }
        y[i] = v;
    }
}

// Gauss-Jordan with partial pivoting. Body blocks are positive and joint
// blocks negative definite, so pivots stay away from zero.
Mat6
inverse(Mat6 a) {
    Mat6 r;
    for (int i = 0; i < 6; i++) {
        r(i, i) = 1;
    }
    for (int c = 0; c < 6; c++) {
        int p = c;
        for (int i = c + 1; i < 6; i++) {
            if (std::abs(a(i, c)) > std::abs(a(p, c))) {
                p = i;
            }
        }
        for (int j = 0; j < 6; j++) {
            std::swap(a(c, j), a(p, j)), std::swap(r(c, j), r(p, j));
        }
        double d = 1 / a(c, c);
        for (int j = 0; j < 6; j++) {
            a(c, j) *= d, r(c, j) *= d;
        }
        for (int i = 0; i < 6; i++) {
            if (i != c && a(i, c) != 0) {
                double f = a(i, c);
                for (int j = 0; j < 6; j++) {
                    a(i, j) -= f * a(c, j), r(i, j) -= f * r(c, j);
                }
            }
        }
    }
    return r;
}

// Rows 0-2 of a joint block act on position, 3-5 on rotation.
void
put3(Mat6 &a, int r, int c, const double b[9]) {
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            a(r + i, c + j) = b[3 * i + j];
        }
    }
}

void
skew(Vec v, double k, double out[9]) {
    out[0] = 0, out[1] = -v.z * k, out[2] = v.y * k;
    out[3] = v.z * k, out[4] = 0, out[5] = -v.x * k;
    out[6] = -v.y * k, out[7] = v.x * k, out[8] = 0;
}

Quat
loadq(const double *p) {
    return {p[0], p[1], p[2], p[3]};
}

void
storeq(double *p, Quat q) {
    p[0] = q.w, p[1] = q.x, p[2] = q.y, p[3] = q.z;
}

Vec
load(const double *p) {
    return {p[0], p[1], p[2]};
}

void
store(double *p, Vec v) {
    p[0] = v.x, p[1] = v.y, p[2] = v.z;
}

Vec
lerp(Vec a, Vec b, double t) {
    return a + (b - a) * t;
}

Vec
unit(Vec v, Vec fallback) {
    double l = v.length();
    return l > 1e-12 ? v * (1 / l) : fallback;
}

// Rotational part of A = sum m (x - c) r^T, warm-started from q
// (Mueller et al. 2016, A Robust Method to Extract the Rotational Part of
// Deformations). A is given by its columns.
Quat
polar(const Vec a[3], Quat q) {
    for (int it = 0; it < 12; it++) {
        Vec r[3] = {
            q.rotate({1, 0, 0}), q.rotate({0, 1, 0}), q.rotate({0, 0, 1})
        };
        Vec omega = r[0].cross(a[0]) + r[1].cross(a[1]) + r[2].cross(a[2]);
        double scale =
            std::abs(r[0].dot(a[0]) + r[1].dot(a[1]) + r[2].dot(a[2])) + 1e-9;
        omega = omega * (1 / scale);
        double w = omega.length();
        if (w < 1e-9) {
            break;
        }
        Vec axis = omega * (1 / w);
        double s = std::sin(w / 2);
        q = Quat{std::cos(w / 2), axis.x * s, axis.y * s, axis.z * s} * q;
        double n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
        q = {q.w / n, q.x / n, q.y / n, q.z / n};
    }
    return q;
}

// Closest points of segments p0p1 and q0q1 as parameters s and t
// (Ericson 5.1.9).
void
closest(Vec p0, Vec p1, Vec q0, Vec q1, double &s, double &t) {
    Vec d1 = p1 - p0, d2 = q1 - q0, r = p0 - q0;
    double a = d1.dot(d1), e = d2.dot(d2), f = d2.dot(r);
    if (a < 1e-14 && e < 1e-14) {
        s = t = 0;
        return;
    }
    if (a < 1e-14) {
        s = 0;
        t = std::clamp(f / e, 0.0, 1.0);
        return;
    }
    double c = d1.dot(r);
    if (e < 1e-14) {
        t = 0;
        s = std::clamp(-c / a, 0.0, 1.0);
        return;
    }
    double b = d1.dot(d2), denom = a * e - b * b;
    s = denom > 1e-14 ? std::clamp((b * f - c * e) / denom, 0.0, 1.0) : 0.0;
    t = (b * s + f) / e;
    if (t < 0) {
        t = 0;
        s = std::clamp(-c / a, 0.0, 1.0);
    } else if (t > 1) {
        t = 1;
        s = std::clamp((b - c) / a, 0.0, 1.0);
    }
}

} // namespace

extern "C" {

struct Config {
    double dt, gravity[3], friction, margin;
    int substeps, iterations;
};

// Every array is owned by the caller. Index arrays hold int32, data float64.
struct System {
    int n;
    double *x, *v;          // n*3, persistent state
    const double *w, *drag; // inverse mass, air drag per second
    const double *a0, *a1;  // n*3 anchor targets (used where w == 0)
    const double *f0, *f1;  // nf*9: rotation x and y columns, translation
    int nf;
    int ne;
    const int *edge;         // ne*2
    const double *edge_data; // ne*2: rest length, compliance
    int nt;
    const int *tether;           // nt*2: anchor, particle
    const double *tether_length; // nt
    int nm;
    const int *cluster_start;   // nm+1 offsets into cluster_index
    const int *cluster_index;   // particles of every cluster
    const double *cluster_rest; // per entry: rest offset from rest centroid
    const double *cluster_rate; // nm: shape matching rate per second
    double *cluster_q;          // nm*4, persistent warm start
    int no;
    const int *outside;        // no*3: outer particle, inner particle, frame
    const double *outside_gap; // no
    int ns;
    const int *segment;           // ns*2, a == b for a single particle
    const double *segment_radius; // ns
    const uint64_t *segment_mask; // ns, bit k: ignore capsule k
    const double *slack; // ns*nc: rest overlap allowed per segment and capsule
    int np;
    const int *pair; // np*2 segment indices that may collide
    int nc;
    const double *c0, *c1; // nc*7: a, b, radius
    double *stats; // contacts with bodies, between segments, max body depth
    // Optional, may be null: per projection kind the largest single correction
    // in this call, its particle, and substep * 1000 + iteration.
    double *debug;
    // Rods. A segment joins particles a and b; its orientation maps local z
    // onto the segment. Inverse inertia 0 marks a kinematic segment, which
    // follows k0 to k1 within the frame.
    int nr;
    const int *rod;         // nr*2: particle a, particle b
    double *rod_q;          // nr*4 (w, x, y, z), persistent
    double *rod_omega;      // nr*3 world angular velocity, persistent
    const double *rod_data; // nr*4: rest length, inverse inertia (quaternion
                            // metric), stretch-shear compliance, angular drag
    const double *rod_k0, *rod_k1; // nr*4 kinematic orientation targets
    int nb;
    const int *bend;         // nb*2: segment, next segment
    const double *bend_data; // nb*6: rest Darboux vector Im(q^-1 u), then
                             // compliance about local x, y (bend), z (twist)
    // Tree rods (Deul et al. 2018, Direct Position-Based Solver for Stiff
    // Rods): rigid segments joined by zero-stretch and bend-twist joints,
    // one Newton step per iteration solved exactly in linear time on the
    // tree. Contacts on rod segments act on the bodies.
    int nbody;
    double *body_x, *body_v, *body_q, *body_omega; // persistent
    const double *body_data; // nbody*7: inverse mass (0 kinematic), half
                             // length, inverse inertia about local x y z,
                             // drag, angular drag
    const double *body_k0, *body_k1; // nbody*7 kinematic pose: x, q
    const int *body_end;             // nbody*2: particles at -z and +z
    int nj;
    const int *joint;         // nj*2: parent body, child body
    const double *joint_data; // nj*9: rest Darboux vector (1/m), then
                              // compliance of the gap xyz (m/N), and of
                              // bend xy and twist (1/(N m^3))
    int nnode;
    const int *node; // nnode*3: 0 body or 1 joint, index, parent node or -1;
                     // children come before their parent
    const int *segment_body; // ns: rod body of a segment or -1
    int nv;
    const int *volume;         // nv*2 bodies, joined at their -z ends
    const double *volume_data; // nv*2: rest length, compliance
    // Animated surface contact: the character's triangles move per
    // substep from mesh0 to mesh1. A null mesh disables surface contact.
    Mesh *mesh;
    const double *mesh0, *mesh1; // nv*3 positions at the frame's start, end
    const int *mesh_region;      // nt: body region per triangle
    const int *mesh_sided; // nt: 1 one-sided (outward), 2 two-sided, 0 ignored
    int nregion;
    const uint64_t *mesh_mask; // ns: bit r set = the segment ignores region r
    const double *mesh_radius; // ns: contact thickness of a segment
    const double *mesh_slack;  // ns*nregion: rest overlap allowed
    // Contact compliance per segment (m/N; null or 0 = hard). A hair guide's
    // radius stands for a bundle that compresses around an arm.
    const double *contact_compliance;
};

void
xpbd_frame(const Config *cfg, System *s) {
    const int n = s->n, steps = std::max(1, cfg->substeps);
    const int iterations = std::max(1, cfg->iterations);
    const double h = cfg->dt / steps, h2 = 1 / (h * h);
    const Vec g = load(cfg->gravity);
    std::vector<Vec> old(n), center(s->nf), axis(s->nf);
    std::vector<double> lambda(s->ne), mass(n);
    std::vector<Vec> cap_a(s->nc), cap_b(s->nc), cap_pa(s->nc), cap_pb(s->nc);
    std::vector<double> cap_r(s->nc), cluster_k(s->nm);
    std::vector<std::pair<int, int>> body;
    std::vector<Vec> mid(s->ns);
    std::vector<double> half(s->ns);
    std::vector<int> near;
    struct SurfaceContact {
        int k, t;
        double side;
    };
    std::vector<SurfaceContact> surface;
    std::vector<double> contact_lambda;
    std::vector<double> mesh_prev(s->mesh ? 3 * s->mesh->nv : 0);
    auto X = [&](int i) { return load(s->x + 3 * i); };
    auto put = [&](int i, Vec p) { store(s->x + 3 * i, p); };
    auto W = [&](int i) { return s->w[i]; };
    int step = 0, iter = 0;
    // Projection kinds: 0 distance, 1 tether, 2 shape, 3 outside, 4 body,
    // 5 pair, 6 final distance, 7 rod stretch-shear or tree step, 8 rod
    // bend-twist or tree contact.
    auto note = [&](int kind, int i, Vec d) {
        if (!s->debug) {
            return;
        }
        double m = d.length(), *slot = s->debug + 3 * kind;
        if (m > slot[0]) {
            slot[0] = m, slot[1] = i, slot[2] = step * 1000 + iter;
        }
    };
    // Kinematic particles dominate the cluster centroid and rotation.
    for (int i = 0; i < n; i++) {
        mass[i] = W(i) > 0 ? 1 / W(i) : 1e4;
    }
    // A rate per second gives the same pull for any substep and iteration
    // count.
    for (int m = 0; m < s->nm; m++) {
        double sub = 1 - std::exp(-s->cluster_rate[m] * h);
        cluster_k[m] = 1 - std::pow(1 - sub, 1.0 / iterations);
    }

    std::vector<Quat> rod_old(s->nr);
    std::vector<Vec> rod_lambda(s->nr), bend_lambda(s->nb);
    auto Q = [&](int e) { return loadq(s->rod_q + 4 * e); };
    auto WQ = [&](int e) { return s->rod_data[4 * e + 1]; };
    auto rods = [&](int it) {
        const Quat e3bar{0, 0, 0, -1};
        for (int r = 0; r < s->nr; r++) {
            int e = it % 2 ? r : s->nr - 1 - r;
            int a = s->rod[2 * e], b = s->rod[2 * e + 1];
            double l = s->rod_data[4 * e], wq = WQ(e);
            double alpha = s->rod_data[4 * e + 2] * h2;
            double K = (W(a) + W(b)) / (l * l) + 4 * wq;
            if (K == 0) {
                continue;
            }
            Quat q = Q(e);
            Vec C = (X(b) - X(a)) * (1 / l) - q.rotate({0, 0, 1});
            Vec dl = (C + rod_lambda[e] * alpha) * (-1 / (K + alpha));
            rod_lambda[e] = rod_lambda[e] + dl;
            note(7, a, dl * (W(a) / l)), note(7, b, dl * (W(b) / l));
            put(a, X(a) - dl * (W(a) / l));
            put(b, X(b) + dl * (W(b) / l));
            if (wq > 0) {
                storeq(
                    s->rod_q + 4 * e,
                    (q + pure(dl) * q * e3bar * -wq).normalized()
                );
            }
        }
        for (int r = 0; r < s->nb; r++) {
            int k = it % 2 ? r : s->nb - 1 - r;
            int e = s->bend[2 * k], f = s->bend[2 * k + 1];
            double wq = WQ(e), wu = WQ(f);
            if (wq + wu == 0) {
                continue;
            }
            const double *d = s->bend_data + 6 * k;
            Quat q = Q(e), u = Q(f), rel = q.conj() * u;
            Vec om{rel.x, rel.y, rel.z}, om0 = load(d);
            // q and -q are the same rotation: compare with the nearer sign.
            Vec minus = om - om0, plus = om + om0;
            Vec C = minus.dot(minus) <= plus.dot(plus) ? minus : plus;
            double c[3] = {C.x, C.y, C.z}, lam[3], dl[3];
            Vec &L = bend_lambda[k];
            lam[0] = L.x, lam[1] = L.y, lam[2] = L.z;
            for (int i = 0; i < 3; i++) {
                double alpha = d[3 + i] * h2;
                dl[i] = -(c[i] + alpha * lam[i]) / (wq + wu + alpha);
            }
            Vec dv{dl[0], dl[1], dl[2]};
            L = L + dv;
            if (wq > 0) {
                storeq(s->rod_q + 4 * e, (q + u * pure(dv) * -wq).normalized());
            }
            if (wu > 0) {
                storeq(s->rod_q + 4 * f, (u + q * pure(dv) * wu).normalized());
            }
            if (s->debug) {
                note(8, s->rod[2 * f + 1], dv * (wq + wu));
            }
        }
    };

    // Tree rods.
    const int nbody = s->nbody;
    std::vector<Vec> body_old(nbody);
    std::vector<Quat> body_qold(nbody);
    std::vector<double> joint_lambda(6 * s->nj), volume_lambda(s->nv);
    std::vector<Mat6> D(s->nnode), Hp(s->nnode);
    std::vector<double> y(6 * s->nnode);
    auto BX = [&](int e) { return load(s->body_x + 3 * e); };
    auto BQ = [&](int e) { return loadq(s->body_q + 4 * e); };
    auto IM = [&](int e) { return s->body_data[7 * e]; };
    auto HALF = [&](int e) { return s->body_data[7 * e + 1]; };
    // World inverse inertia applied to a vector.
    auto inv_inertia = [&](int e, Vec t) {
        Quat q = BQ(e);
        Vec l = q.conj().rotate(t);
        const double *d = s->body_data + 7 * e + 2;
        return q.rotate({l.x * d[0], l.y * d[1], l.z * d[2]});
    };
    auto end_point = [&](int e, double side) {
        return BX(e) + BQ(e).rotate({0, 0, side * HALF(e)});
    };
    auto sync = [&]() {
        for (int e = 0; e < nbody; e++) {
            put(s->body_end[2 * e], end_point(e, -1));
        }
        for (int e = 0; e < nbody; e++) {
            put(s->body_end[2 * e + 1], end_point(e, 1));
        }
    };
    // Generalised inverse mass of body e for a push along n at offset r.
    auto body_w = [&](int e, Vec r, Vec n) {
        if (IM(e) == 0) {
            return 0.0;
        }
        Vec rn = r.cross(n);
        return IM(e) + rn.dot(inv_inertia(e, rn));
    };
    auto body_push = [&](int e, Vec r, Vec impulse) {
        if (IM(e) == 0) {
            return;
        }
        store(s->body_x + 3 * e, BX(e) + impulse * IM(e));
        Vec dt = inv_inertia(e, r.cross(impulse));
        Quat q = BQ(e);
        storeq(s->body_q + 4 * e, (q + pure(dt) * q * 0.5).normalized());
    };
    // Joint constraint (Deul et al. 2018, Eq. 23) and its Jacobians with
    // respect to (dx, dtheta) of the parent and child bodies.
    // C[0..2] is the gap between the segment ends in world metres.
    // C[3..5] is the Darboux vector minus its rest value, in 1/m,
    // expressed in the parent segment's frame (z along the segment).
    // dtheta is a world rotation vector: dq = 1/2 (0, dtheta) q.
    // The paper differentiates with respect to quaternions instead;
    // the rotation Jacobian below is derived here and checked in
    // tests/test_rods.py. Compliance units: see rod_tree in
    // lms/physics/rods.py.
    auto joint_eval = [&](int j, double C[6], Mat6 &Jp, Mat6 &Jc) {
        int P = s->joint[2 * j], K = s->joint[2 * j + 1];
        const double *d = s->joint_data + 9 * j;
        Quat qp = BQ(P), qc = BQ(K);
        Vec ra = qp.rotate({0, 0, HALF(P)}), rb = qc.rotate({0, 0, -HALF(K)});
        Vec cs = (BX(P) + ra) - (BX(K) + rb);
        double lbar = HALF(P) + HALF(K);
        Quat r = qp.conj() * qc;
        if (r.w < 0) {
            r = r * -1;
        }
        Vec om = Vec{r.x, r.y, r.z} * (2 / lbar) - load(d);
        C[0] = cs.x, C[1] = cs.y, C[2] = cs.z;
        C[3] = om.x, C[4] = om.y, C[5] = om.z;
        Jp = Mat6{}, Jc = Mat6{};
        double I3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, mI3[9], sk[9];
        for (int i = 0; i < 9; i++) {
            mI3[i] = -I3[i];
        }
        put3(Jp, 0, 0, I3);
        skew(ra, -1, sk);
        put3(Jp, 0, 3, sk);
        put3(Jc, 0, 0, mI3);
        skew(rb, 1, sk);
        put3(Jc, 0, 3, sk);
        // dOmega = (1/lbar) (r_w I - [r_v]x) R_p^T (dtheta_c - dtheta_p)
        double A[9], Rt[9], B[9];
        skew({r.x, r.y, r.z}, -1, A);
        A[0] += r.w, A[4] += r.w, A[8] += r.w;
        Vec cx = qp.rotate({1, 0, 0}), cy = qp.rotate({0, 1, 0}),
            cz = qp.rotate({0, 0, 1});
        Rt[0] = cx.x, Rt[1] = cx.y, Rt[2] = cx.z;
        Rt[3] = cy.x, Rt[4] = cy.y, Rt[5] = cy.z;
        Rt[6] = cz.x, Rt[7] = cz.y, Rt[8] = cz.z;
        for (int i = 0; i < 3; i++) {
            for (int k = 0; k < 3; k++) {
                double v = 0;
                for (int m = 0; m < 3; m++) {
                    v += A[3 * i + m] * Rt[3 * m + k];
                }
                B[3 * i + k] = v / lbar;
            }
        }
        put3(Jc, 3, 3, B);
        for (int i = 0; i < 9; i++) {
            B[i] = -B[i];
        }
        put3(Jp, 3, 3, B);
    };
    // One Newton step for every joint at once: block LDL^T on the tree,
    // children before parents (Deul et al. 2018, Eq. 22, after Baraff 1996,
    // "Linear-Time Dynamics using Lagrange Multipliers").
    auto tree_solve = [&]() {
        std::vector<Mat6> Jp(s->nj), Jc(s->nj);
        std::vector<double> C(6 * s->nj);
        for (int j = 0; j < s->nj; j++) {
            joint_eval(j, &C[6 * j], Jp[j], Jc[j]);
        }
        for (int k = 0; k < s->nnode; k++) {
            int kind = s->node[3 * k], idx = s->node[3 * k + 1];
            Mat6 &d = D[k];
            d = Mat6{};
            double *yk = &y[6 * k];
            if (kind == 0) {
                double m = IM(idx) > 0 ? 1 / IM(idx) : 0;
                d(0, 0) = d(1, 1) = d(2, 2) = m;
                // World inertia R diag(I) R^T.
                Quat q = BQ(idx);
                Vec ax[3] = {
                    q.rotate({1, 0, 0}),
                    q.rotate({0, 1, 0}),
                    q.rotate({0, 0, 1})
                };
                for (int a = 0; a < 3; a++) {
                    double inv = s->body_data[7 * idx + 2 + a];
                    double I = inv > 0 ? 1 / inv : 0;
                    double v[3] = {ax[a].x, ax[a].y, ax[a].z};
                    for (int i = 0; i < 3; i++) {
                        for (int j = 0; j < 3; j++) {
                            d(3 + i, 3 + j) += I * v[i] * v[j];
                        }
                    }
                }
                for (int i = 0; i < 6; i++) {
                    yk[i] = 0;
                }
            } else {
                const double *jd = s->joint_data + 9 * idx;
                for (int i = 0; i < 6; i++) {
                    double alpha = jd[3 + i] * h2;
                    d(i, i) = -alpha;
                    yk[i] = C[6 * idx + i] + alpha * joint_lambda[6 * idx + i];
                }
            }
            // Off-diagonal block to the parent node: H = [[M, -J^T], [-J, -a]].
            int parent = s->node[3 * k + 2];
            Hp[k] = Mat6{};
            if (parent >= 0) {
                int pk = s->node[3 * parent], pi = s->node[3 * parent + 1];
                if (kind == 1) {
                    // Joint below a body: the body is its parent.
                    const Mat6 &J = s->joint[2 * idx] == pi ? Jp[idx] : Jc[idx];
                    for (int i = 0; i < 36; i++) {
                        Hp[k].m[i] = -J.m[i];
                    }
                } else if (pk == 1) {
                    const Mat6 &J = s->joint[2 * pi] == idx ? Jp[pi] : Jc[pi];
                    Hp[k] = transpose(J);
                    for (int i = 0; i < 36; i++) {
                        Hp[k].m[i] = -Hp[k].m[i];
                    }
                }
            }
        }
        // Factor and forward-substitute, children before parents.
        std::vector<Mat6> Dinv(s->nnode);
        for (int k = 0; k < s->nnode; k++) {
            Dinv[k] = inverse(D[k]);
            int parent = s->node[3 * k + 2];
            if (parent < 0) {
                continue;
            }
            Mat6 HtDi = transpose(Hp[k]) * Dinv[k];
            Mat6 sub = HtDi * Hp[k];
            for (int i = 0; i < 36; i++) {
                D[parent].m[i] -= sub.m[i];
            }
            double t[6];
            mul(HtDi, &y[6 * k], t);
            for (int i = 0; i < 6; i++) {
                y[6 * parent + i] -= t[i];
            }
        }
        // Back-substitute from the roots.
        std::vector<double> z(6 * s->nnode);
        for (int k = s->nnode - 1; k >= 0; k--) {
            int parent = s->node[3 * k + 2];
            double r[6];
            for (int i = 0; i < 6; i++) {
                r[i] = y[6 * k + i];
            }
            if (parent >= 0) {
                double t[6];
                mul(Hp[k], &z[6 * parent], t);
                for (int i = 0; i < 6; i++) {
                    r[i] -= t[i];
                }
            }
            mul(Dinv[k], r, &z[6 * k]);
        }
        for (int k = 0; k < s->nnode; k++) {
            int kind = s->node[3 * k], idx = s->node[3 * k + 1];
            const double *dz = &z[6 * k];
            if (kind == 1) {
                for (int i = 0; i < 6; i++) {
                    joint_lambda[6 * idx + i] += dz[i];
                }
                continue;
            }
            if (IM(idx) == 0) {
                continue;
            }
            Vec dx{dz[0], dz[1], dz[2]}, dt{dz[3], dz[4], dz[5]};
            note(7, s->body_end[2 * idx + 1], dx);
            store(s->body_x + 3 * idx, BX(idx) + dx);
            Quat q = BQ(idx);
            storeq(s->body_q + 4 * idx, (q + pure(dt) * q * 0.5).normalized());
        }
    };
    // Soft distances between the -z ends of bodies on neighbouring strands.
    auto volumes = [&]() {
        for (int k = 0; k < s->nv; k++) {
            int e = s->volume[2 * k], f = s->volume[2 * k + 1];
            Vec ra = BQ(e).rotate({0, 0, -HALF(e)}),
                rb = BQ(f).rotate({0, 0, -HALF(f)});
            Vec d = (BX(e) + ra) - (BX(f) + rb);
            double len = std::max(d.length(), 1e-12);
            Vec n = d * (1 / len);
            double wsum = body_w(e, ra, n) + body_w(f, rb, n);
            if (wsum == 0) {
                continue;
            }
            double alpha = s->volume_data[2 * k + 1] * h2;
            double dl =
                (s->volume_data[2 * k] - len - alpha * volume_lambda[k]) /
                (wsum + alpha);
            volume_lambda[k] += dl;
            body_push(e, ra, n * dl);
            body_push(f, rb, n * -dl);
        }
    };

    auto distances = [&](int it, int kind) {
        for (int r = 0; r < s->ne; r++) {
            int k = it % 2 ? r : s->ne - 1 - r;
            int i = s->edge[2 * k], j = s->edge[2 * k + 1];
            double wsum = W(i) + W(j);
            if (wsum == 0) {
                continue;
            }
            Vec d = X(i) - X(j);
            double len = std::max(d.length(), 1e-12);
            double alpha = s->edge_data[2 * k + 1] * h2;
            double dl = (s->edge_data[2 * k] - len - alpha * lambda[k]) /
                        (wsum + alpha);
            lambda[k] += dl;
            Vec corr = d * (dl / len);
            note(kind, i, corr * W(i)), note(kind, j, corr * W(j));
            put(i, X(i) + corr * W(i)), put(j, X(j) - corr * W(j));
        }
    };

    for (step = 0; step < steps; step++) {
        double t0 = double(step) / steps, t1 = double(step + 1) / steps;
        for (int k = 0; k < s->nf; k++) {
            const double *p = s->f0 + 9 * k, *q = s->f1 + 9 * k;
            Vec x = unit(lerp(load(p), load(q), t1), {1, 0, 0});
            Vec y = lerp(load(p + 3), load(q + 3), t1);
            y = unit(y - x * x.dot(y), {0, 1, 0});
            axis[k] = x.cross(y);
            center[k] = lerp(load(p + 6), load(q + 6), t1);
        }
        for (int k = 0; k < s->nc; k++) {
            const double *p = s->c0 + 7 * k, *q = s->c1 + 7 * k;
            cap_pa[k] = lerp(load(p), load(q), t0);
            cap_pb[k] = lerp(load(p + 3), load(q + 3), t0);
            cap_a[k] = lerp(load(p), load(q), t1);
            cap_b[k] = lerp(load(p + 3), load(q + 3), t1);
            cap_r[k] = p[6] + (q[6] - p[6]) * t1;
        }
        for (int e = 0; e < s->nr; e++) {
            Quat q = Q(e);
            rod_old[e] = q;
            if (WQ(e) == 0) {
                Quat a = loadq(s->rod_k0 + 4 * e), b = loadq(s->rod_k1 + 4 * e);
                if (a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z < 0) {
                    b = b * -1;
                }
                storeq(s->rod_q + 4 * e, (a * (1 - t1) + b * t1).normalized());
                continue;
            }
            Vec om = load(s->rod_omega + 3 * e) *
                     std::exp(-s->rod_data[4 * e + 3] * h);
            store(s->rod_omega + 3 * e, om);
            storeq(
                s->rod_q + 4 * e, (q + pure(om) * q * (0.5 * h)).normalized()
            );
        }
        std::fill(rod_lambda.begin(), rod_lambda.end(), Vec{0, 0, 0});
        std::fill(bend_lambda.begin(), bend_lambda.end(), Vec{0, 0, 0});
        for (int i = 0; i < n; i++) {
            old[i] = X(i);
            if (W(i) == 0) {
                put(i, lerp(load(s->a0 + 3 * i), load(s->a1 + 3 * i), t1));
                continue;
            }
            Vec v = (load(s->v + 3 * i) + g * h) * std::exp(-s->drag[i] * h);
            store(s->v + 3 * i, v);
            put(i, old[i] + v * h);
        }
        for (int e = 0; e < nbody; e++) {
            body_old[e] = BX(e), body_qold[e] = BQ(e);
            const double *d = s->body_data + 7 * e;
            if (d[0] == 0) {
                const double *a = s->body_k0 + 7 * e, *b = s->body_k1 + 7 * e;
                Quat qa = loadq(a + 3), qb = loadq(b + 3);
                if (qa.w * qb.w + qa.x * qb.x + qa.y * qb.y + qa.z * qb.z < 0) {
                    qb = qb * -1;
                }
                store(s->body_x + 3 * e, lerp(load(a), load(b), t1));
                storeq(
                    s->body_q + 4 * e, (qa * (1 - t1) + qb * t1).normalized()
                );
                continue;
            }
            Vec v = (load(s->body_v + 3 * e) + g * h) * std::exp(-d[5] * h);
            store(s->body_v + 3 * e, v);
            store(s->body_x + 3 * e, body_old[e] + v * h);
            Vec om = load(s->body_omega + 3 * e) * std::exp(-d[6] * h);
            store(s->body_omega + 3 * e, om);
            Quat q = body_qold[e];
            storeq(
                s->body_q + 4 * e, (q + pure(om) * q * (0.5 * h)).normalized()
            );
        }
        std::fill(joint_lambda.begin(), joint_lambda.end(), 0.0);
        std::fill(volume_lambda.begin(), volume_lambda.end(), 0.0);
        if (nbody) {
            sync();
        }
        // The surface at this substep's start and end; contacts within reach,
        // at most three per segment with clearly different normals.
        surface.clear();
        if (s->mesh) {
            Mesh *m = s->mesh;
            for (int i = 0; i < 3 * m->nv; i++) {
                mesh_prev[i] = s->mesh0[i] + (s->mesh1[i] - s->mesh0[i]) * t0;
                m->x[i] = s->mesh0[i] + (s->mesh1[i] - s->mesh0[i]) * t1;
            }
            mesh_refit(m);
            const uint64_t all = s->nregion >= 64
                                     ? ~uint64_t(0)
                                     : (uint64_t(1) << s->nregion) - 1;
            int tris[64];
            double data[640];
            for (int k = 0; k < s->ns; k++) {
                if ((s->mesh_mask[k] & all) == all) {
                    continue;
                }
                int a = s->segment[2 * k], b = s->segment[2 * k + 1];
                int e = s->segment_body ? s->segment_body[k] : -1;
                if (e < 0 && W(a) == 0 && W(b) == 0) {
                    continue;
                }
                Vec pa = X(a), pb = X(b);
                double reach = s->mesh_radius[k] + cfg->margin + 0.02;
                int found = std::min(
                    64,
                    mesh_segment_query(m, &pa.x, &pb.x, reach, 64, tris, data)
                );
                int keep[3], kept = 0;
                std::vector<int> idx(found);
                for (int i = 0; i < found; i++) {
                    idx[i] = i;
                }
                std::sort(idx.begin(), idx.end(), [&](int x, int y) {
                    return data[10 * x] < data[10 * y];
                });
                for (int i : idx) {
                    int t = tris[i];
                    if (s->mesh_mask[k] >> s->mesh_region[t] & 1 ||
                        s->mesh_sided[t] == 0) {
                        continue;
                    }
                    Vec n = load(data + 10 * i + 7);
                    bool distinct = true;
                    for (int j = 0; j < kept; j++) {
                        if (n.dot(load(data + 10 * keep[j] + 7)) > 0.87) {
                            distinct = false;
                        }
                    }
                    if (!distinct) {
                        continue;
                    }
                    keep[kept++] = i;
                    double side = 1;
                    bool interior =
                        data[10 * i + 2] > 1e-6 && data[10 * i + 3] > 1e-6 &&
                        data[10 * i + 2] + data[10 * i + 3] < 1 - 1e-6;
                    if (s->mesh_sided[t] == 2 || !interior) {
                        // A shell, or near an edge where inside and outside
                        // are undefined: stay on the side the segment
                        // started the substep on.
                        const int *tv = m->tri + 3 * t;
                        double bc[3] = {
                            1 - data[10 * i + 2] - data[10 * i + 3],
                            data[10 * i + 2],
                            data[10 * i + 3]
                        };
                        Vec q{0, 0, 0};
                        for (int j = 0; j < 3; j++) {
                            q = q + load(mesh_prev.data() + 3 * tv[j]) * bc[j];
                        }
                        Vec p0 = e >= 0
                                     ? body_old[e]
                                     : lerp(old[a], old[b], data[10 * i + 1]);
                        side = (p0 - q).dot(n) >= 0 ? 1 : -1;
                    }
                    surface.push_back({k, t, side});
                    if (kept == 3) {
                        break;
                    }
                }
            }
        }
        // Broad phase once per substep. Neighbours move far less than the
        // search margin.
        body.clear();
        near.clear();
        for (int k = 0; k < s->ns; k++) {
            Vec a = X(s->segment[2 * k]), b = X(s->segment[2 * k + 1]);
            for (int c = 0; c < s->nc; c++) {
                if (s->segment_mask[k] >> c & 1) {
                    continue;
                }
                double u, v;
                closest(a, b, cap_a[c], cap_b[c], u, v);
                Vec d = lerp(a, b, u) - lerp(cap_a[c], cap_b[c], v);
                double reach = s->segment_radius[k] + cap_r[c] + cfg->margin -
                               s->slack[k * s->nc + c] + 0.03;
                if (d.dot(d) < reach * reach) {
                    body.push_back({k, c});
                }
            }
        }
        // Bounding spheres reject most pairs before the exact test; any pair
        // they reject is farther apart than the exact test's reach.
        for (int k = 0; k < s->ns; k++) {
            Vec a = X(s->segment[2 * k]), b = X(s->segment[2 * k + 1]);
            mid[k] = (a + b) * 0.5;
            half[k] = (b - a).length() * 0.5 + s->segment_radius[k];
        }
        for (int p = 0; p < s->np; p++) {
            int k = s->pair[2 * p], m = s->pair[2 * p + 1];
            Vec gap = mid[k] - mid[m];
            double bound = half[k] + half[m] + 0.03;
            if (gap.dot(gap) > bound * bound) {
                continue;
            }
            Vec a = X(s->segment[2 * k]), b = X(s->segment[2 * k + 1]);
            Vec c = X(s->segment[2 * m]), d = X(s->segment[2 * m + 1]);
            double u, v;
            closest(a, b, c, d, u, v);
            Vec e = lerp(a, b, u) - lerp(c, d, v);
            double reach = s->segment_radius[k] + s->segment_radius[m] + 0.03;
            if (e.dot(e) < reach * reach) {
                near.push_back(p);
            }
        }
        std::fill(lambda.begin(), lambda.end(), 0.0);
        contact_lambda.assign(body.size(), 0.0);
        double deepest = 0;
        for (int it = 0; it < iterations; it++) {
            iter = it;
            const bool last = it == iterations - 1;
            distances(it, 0);
            // Long-range attachments bound stretch along chains.
            for (int k = 0; k < s->nt; k++) {
                int a = s->tether[2 * k], i = s->tether[2 * k + 1];
                Vec d = X(i) - X(a);
                double len = d.length();
                if (len > s->tether_length[k] && W(i) > 0) {
                    note(1, i, d * (s->tether_length[k] / len) - d);
                    put(i, X(a) + d * (s->tether_length[k] / len));
                }
            }
            rods(it);
            if (s->nnode) {
                volumes();
            }
            // Shape matching: each cluster is pulled towards its authored
            // shape under the best rotation, which conserves momentum and
            // needs no external frame.
            for (int m = 0; m < s->nm; m++) {
                int b = s->cluster_start[m], e = s->cluster_start[m + 1];
                double total = 0;
                Vec c{0, 0, 0};
                for (int k = b; k < e; k++) {
                    int i = s->cluster_index[k];
                    c = c + X(i) * mass[i];
                    total += mass[i];
                }
                c = c * (1 / total);
                Vec a[3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
                for (int k = b; k < e; k++) {
                    int i = s->cluster_index[k];
                    Vec d = (X(i) - c) * mass[i];
                    Vec r = load(s->cluster_rest + 3 * k);
                    a[0] = a[0] + d * r.x, a[1] = a[1] + d * r.y;
                    a[2] = a[2] + d * r.z;
                }
                double *qp = s->cluster_q + 4 * m;
                Quat q = polar(a, {qp[0], qp[1], qp[2], qp[3]});
                qp[0] = q.w, qp[1] = q.x, qp[2] = q.y, qp[3] = q.z;
                for (int k = b; k < e; k++) {
                    int i = s->cluster_index[k];
                    if (W(i) == 0) {
                        continue;
                    }
                    Vec goal = c + q.rotate(load(s->cluster_rest + 3 * k));
                    note(2, i, (goal - X(i)) * cluster_k[m]);
                    put(i, X(i) + (goal - X(i)) * cluster_k[m]);
                }
            }
            // The outer layer stays radially outside the inner layer.
            for (int k = 0; k < s->no; k++) {
                int i = s->outside[3 * k], j = s->outside[3 * k + 1];
                int f = s->outside[3 * k + 2];
                Vec r = X(j) - center[f];
                Vec out = unit(r - axis[f] * r.dot(axis[f]), {1, 0, 0});
                double gap = (X(i) - X(j)).dot(out) - s->outside_gap[k];
                double wsum = W(i) + W(j);
                if (gap >= 0 || wsum == 0) {
                    continue;
                }
                note(3, i, out * (gap * W(i) / wsum)),
                    note(3, j, out * (gap * W(j) / wsum));
                put(i, X(i) - out * (gap * W(i) / wsum));
                put(j, X(j) + out * (gap * W(j) / wsum));
            }
            for (size_t bi = 0; bi < body.size(); bi++) {
                auto [k, c] = body[bi];
                int e = s->segment_body ? s->segment_body[k] : -1;
                if (e >= 0) {
                    Vec pa = end_point(e, -1), pb = end_point(e, 1);
                    double u, v;
                    closest(pa, pb, cap_a[c], cap_b[c], u, v);
                    Vec p = lerp(pa, pb, u), q = lerp(cap_a[c], cap_b[c], v);
                    double gap = s->segment_radius[k] + cap_r[c] + cfg->margin -
                                 s->slack[k * s->nc + c];
                    Vec d = p - q;
                    double dist = d.length();
                    if (dist >= gap || IM(e) == 0) {
                        continue;
                    }
                    Vec nrm = unit(
                        d, unit(p - (cap_a[c] + cap_b[c]) * 0.5, {0, 0, 1})
                    );
                    double depth = gap - dist;
                    deepest = std::max(deepest, depth);
                    Vec r = p - BX(e);
                    Vec before =
                        body_old[e] +
                        body_qold[e].rotate({0, 0, (2 * u - 1) * HALF(e)});
                    Vec moved =
                        (p - before) - (q - lerp(cap_pa[c], cap_pb[c], v));
                    Vec slip = moved - nrm * moved.dot(nrm);
                    double sl = slip.length();
                    double alpha = s->contact_compliance
                                       ? s->contact_compliance[k] * h2
                                       : 0;
                    if (alpha > 0) {
                        // XPBD: the contact force grows with depth instead of
                        // removing it at once; it can only push.
                        double wn = body_w(e, r, nrm);
                        if (wn <= 0) {
                            continue;
                        }
                        double dl =
                            (depth - alpha * contact_lambda[bi]) / (wn + alpha);
                        dl = std::max(dl, -contact_lambda[bi]);
                        contact_lambda[bi] += dl;
                        depth = dl * wn;
                    }
                    Vec corr = nrm * depth;
                    if (sl > 1e-12 && depth > 0) {
                        corr = corr -
                               slip * std::min(1.0, cfg->friction * depth / sl);
                    }
                    double len = corr.length();
                    double w = len > 0 ? body_w(e, r, corr * (1 / len)) : 0;
                    if (w > 0) {
                        note(8, s->body_end[2 * e + 1], corr);
                        body_push(e, r, corr * (1 / w));
                    }
                    if (last) {
                        s->stats[0]++;
                    }
                    continue;
                }
                int a = s->segment[2 * k], b = s->segment[2 * k + 1];
                Vec pa = X(a), pb = X(b);
                double u, v;
                closest(pa, pb, cap_a[c], cap_b[c], u, v);
                Vec p = lerp(pa, pb, u), q = lerp(cap_a[c], cap_b[c], v);
                double gap = s->segment_radius[k] + cap_r[c] + cfg->margin -
                             s->slack[k * s->nc + c];
                Vec d = p - q;
                double dist = d.length();
                if (a != b && (W(a) == 0) != (W(b) == 0)) {
                    // A pinned end inside the collider cannot be cleared by
                    // the cloth. Penetration is linear along the segment, so
                    // remove the pinned end's share and leave the free end
                    // its own depth; otherwise the lever 1 / u diverges.
                    int pin = W(a) == 0 ? a : b;
                    double t, w;
                    closest(X(pin), X(pin), cap_a[c], cap_b[c], t, w);
                    double pen =
                        gap - (X(pin) - lerp(cap_a[c], cap_b[c], w)).length();
                    if (pen > 0) {
                        gap -= pen * (pin == a ? 1 - u : u);
                    }
                }
                if (dist >= gap) {
                    continue;
                }
                Vec nrm =
                    unit(d, unit(p - (cap_a[c] + cap_b[c]) * 0.5, {0, 0, 1}));
                double ka = a == b ? 1 : 1 - u, kb = a == b ? 0 : u;
                double denom = ka * ka * W(a) + kb * kb * W(b);
                if (denom <= 0) {
                    continue;
                }
                double depth = gap - dist;
                deepest = std::max(deepest, depth);
                // Positional Coulomb friction against the collider's motion.
                Vec moved = (p - lerp(old[a], old[b], u)) -
                            (q - lerp(cap_pa[c], cap_pb[c], v));
                Vec slip = moved - nrm * moved.dot(nrm);
                double sl = slip.length();
                Vec corr = nrm * depth;
                if (sl > 1e-12) {
                    corr =
                        corr - slip * std::min(1.0, cfg->friction * depth / sl);
                }
                note(4, a, corr * (ka * W(a) / denom)),
                    note(4, b, corr * (kb * W(b) / denom));
                put(a, X(a) + corr * (ka * W(a) / denom));
                if (a != b) {
                    put(b, X(b) + corr * (kb * W(b) / denom));
                }
                if (last) {
                    s->stats[0]++;
                }
            }
            for (int p : near) {
                int k = s->pair[2 * p], m = s->pair[2 * p + 1];
                int ek = s->segment_body ? s->segment_body[k] : -1;
                int em = s->segment_body ? s->segment_body[m] : -1;
                if (ek >= 0 || em >= 0) {
                    int seg[2] = {k, m}, body[2] = {ek, em};
                    Vec p0[2], p1[2];
                    for (int i = 0; i < 2; i++) {
                        if (body[i] >= 0) {
                            p0[i] = end_point(body[i], -1);
                            p1[i] = end_point(body[i], 1);
                        } else {
                            p0[i] = X(s->segment[2 * seg[i]]);
                            p1[i] = X(s->segment[2 * seg[i] + 1]);
                        }
                    }
                    double uv[2];
                    closest(p0[0], p1[0], p0[1], p1[1], uv[0], uv[1]);
                    Vec at[2] = {
                        lerp(p0[0], p1[0], uv[0]), lerp(p0[1], p1[1], uv[1])
                    };
                    Vec e = at[0] - at[1];
                    double gap = s->segment_radius[k] + s->segment_radius[m];
                    double dist = e.length();
                    if (dist >= gap) {
                        continue;
                    }
                    Vec nrm = unit(e, {0, 0, 1});
                    double w[2];
                    for (int i = 0; i < 2; i++) {
                        if (body[i] >= 0) {
                            w[i] = body_w(body[i], at[i] - BX(body[i]), nrm);
                        } else {
                            int a = s->segment[2 * seg[i]],
                                b = s->segment[2 * seg[i] + 1];
                            double ka = a == b ? 1 : 1 - uv[i],
                                   kb = a == b ? 0 : uv[i];
                            w[i] = ka * ka * W(a) + kb * kb * W(b);
                        }
                    }
                    if (w[0] + w[1] <= 0) {
                        continue;
                    }
                    double l = (gap - dist) / (w[0] + w[1]);
                    for (int i = 0; i < 2; i++) {
                        double sign = i == 0 ? 1 : -1;
                        if (body[i] >= 0) {
                            body_push(
                                body[i], at[i] - BX(body[i]), nrm * (sign * l)
                            );
                            continue;
                        }
                        int a = s->segment[2 * seg[i]],
                            b = s->segment[2 * seg[i] + 1];
                        double ka = a == b ? 1 : 1 - uv[i],
                               kb = a == b ? 0 : uv[i];
                        put(a, X(a) + nrm * (sign * l * ka * W(a)));
                        if (b != a) {
                            put(b, X(b) + nrm * (sign * l * kb * W(b)));
                        }
                    }
                    if (last) {
                        s->stats[1]++;
                    }
                    continue;
                }
                int a = s->segment[2 * k], b = s->segment[2 * k + 1];
                int c = s->segment[2 * m], d = s->segment[2 * m + 1];
                double u, v;
                closest(X(a), X(b), X(c), X(d), u, v);
                Vec e = lerp(X(a), X(b), u) - lerp(X(c), X(d), v);
                double gap = s->segment_radius[k] + s->segment_radius[m];
                double dist = e.length();
                if (dist >= gap) {
                    continue;
                }
                Vec nrm = unit(e, {0, 0, 1});
                double ka = a == b ? 1 : 1 - u, kb = a == b ? 0 : u;
                double kc = c == d ? 1 : 1 - v, kd = c == d ? 0 : v;
                double denom = ka * ka * W(a) + kb * kb * W(b) +
                               kc * kc * W(c) + kd * kd * W(d);
                if (denom <= 0) {
                    continue;
                }
                double l = (gap - dist) / denom;
                note(5, a, nrm * (l * ka * W(a))),
                    note(5, c, nrm * (l * kc * W(c)));
                put(a, X(a) + nrm * (l * ka * W(a)));
                if (b != a) {
                    put(b, X(b) + nrm * (l * kb * W(b)));
                }
                put(c, X(c) - nrm * (l * kc * W(c)));
                if (d != c) {
                    put(d, X(d) - nrm * (l * kd * W(d)));
                }
                if (last) {
                    s->stats[1]++;
                }
            }
            // Contact with the animated surface: push the segment out along the
            // face normal to its thickness, with friction against the
            // surface's own motion.
            for (const SurfaceContact &c : surface) {
                int k = c.k, a = s->segment[2 * k], b = s->segment[2 * k + 1];
                int e = s->segment_body ? s->segment_body[k] : -1;
                Vec pa = e >= 0 ? end_point(e, -1) : X(a),
                    pb = e >= 0 ? end_point(e, 1) : X(b);
                double o[10];
                mesh_closest(s->mesh, c.t, &pa.x, &pb.x, o);
                double u = o[1], dist = o[0];
                Vec p = lerp(pa, pb, u), q = load(o + 4),
                    n = load(o + 7) * c.side;
                double thick =
                    s->mesh_radius[k] + cfg->margin -
                    s->mesh_slack[k * s->nregion + s->mesh_region[c.t]];
                Vec d = p - q;
                double along = d.dot(n), depth;
                Vec dir = n;
                if (dist < 1e-12) {
                    depth = thick;
                } else if (along >= 0) {
                    depth = thick - dist, dir = d * (1 / dist);
                } else {
                    depth = thick + dist;
                }
                if (e < 0 && a != b && (W(a) == 0) != (W(b) == 0)) {
                    // As for capsules: depth owned by a pinned end is not the
                    // free end's to clear.
                    int pin = W(a) == 0 ? a : b;
                    Vec pp = X(pin);
                    double po[10];
                    mesh_closest(s->mesh, c.t, &pp.x, &pp.x, po);
                    Vec pd = pp - load(po + 4);
                    double pen = pd.dot(n) >= 0 ? thick - po[0] : thick + po[0];
                    if (pen > 0) {
                        depth -= pen * (pin == a ? 1 - u : u);
                    }
                }
                if (depth <= 0) {
                    continue;
                }
                deepest = std::max(deepest, depth);
                const int *tv = s->mesh->tri + 3 * c.t;
                double bc[3] = {1 - o[2] - o[3], o[2], o[3]};
                Vec q0{0, 0, 0};
                for (int j = 0; j < 3; j++) {
                    q0 = q0 + load(mesh_prev.data() + 3 * tv[j]) * bc[j];
                }
                Vec p0 =
                    e >= 0
                        ? body_old[e] +
                              body_qold[e].rotate({0, 0, (2 * u - 1) * HALF(e)})
                        : lerp(old[a], old[b], u);
                Vec moved = (p - p0) - (q - q0);
                Vec slip = moved - dir * moved.dot(dir);
                double sl = slip.length();
                Vec corr = dir * depth;
                if (sl > 1e-12) {
                    corr =
                        corr - slip * std::min(1.0, cfg->friction * depth / sl);
                }
                double len = corr.length();
                if (e >= 0) {
                    Vec r = p - BX(e);
                    double w = body_w(e, r, corr * (1 / len));
                    if (w > 0) {
                        note(4, s->body_end[2 * e + 1], corr);
                        body_push(e, r, corr * (1 / w));
                    }
                } else {
                    double ka = a == b ? 1 : 1 - u, kb = a == b ? 0 : u;
                    double denom = ka * ka * W(a) + kb * kb * W(b);
                    if (denom <= 0) {
                        continue;
                    }
                    note(
                        4,
                        W(a) > 0 ? a : b,
                        corr * (std::max(ka * W(a), kb * W(b)) / denom)
                    );
                    put(a, X(a) + corr * (ka * W(a) / denom));
                    if (a != b) {
                        put(b, X(b) + corr * (kb * W(b) / denom));
                    }
                }
                if (last) {
                    s->stats[3]++;
                }
            }
            // Lengths get the last word; residual error shows as contact
            // depth.
            distances(it, 6);
            // Joints get the last word on the rods: a Newton step after the
            // contacts closes any gap they opened.
            if (s->nnode) {
                tree_solve();
            }
            if (nbody) {
                sync();
            }
        }
        s->stats[2] = std::max(s->stats[2], deepest);
        for (int i = 0; i < n; i++) {
            store(s->v + 3 * i, (X(i) - old[i]) * (1 / h));
        }
        for (int e = 0; e < s->nr; e++) {
            Quat d = Q(e) * rod_old[e].conj();
            if (d.w < 0) {
                d = d * -1;
            }
            store(s->rod_omega + 3 * e, Vec{d.x, d.y, d.z} * (2 / h));
        }
        for (int e = 0; e < nbody; e++) {
            store(s->body_v + 3 * e, (BX(e) - body_old[e]) * (1 / h));
            Quat d = BQ(e) * body_qold[e].conj();
            if (d.w < 0) {
                d = d * -1;
            }
            store(s->body_omega + 3 * e, Vec{d.x, d.y, d.z} * (2 / h));
        }
    }
}

} // extern "C"
