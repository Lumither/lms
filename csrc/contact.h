// Animated triangle-mesh queries, implemented in contact.cpp and shared by both
// solvers.
#pragma once

extern "C" {

// A triangle mesh with a BVH over its triangles (see contact.cpp).
struct Mesh {
    int nv;
    double *x;      // nv*3 current positions
    int nt;         // triangles in the tree
    const int *tri; // nt*3 vertex indices
    int nn;         // nodes, at most 2*nt
    int *node;      // nn*3: left child, right child (-1 for a leaf), first
                    // index into order (leaves)
    int *count;     // nn: triangles in a leaf, 0 for inner nodes
    double *box;    // nn*6: min xyz, max xyz
    int *order;     // nt: triangle indices in leaf order
};

void
mesh_refit(Mesh *m);
int
mesh_segment_query(
    const Mesh *m,
    const double *a,
    const double *b,
    double radius,
    int cap,
    int *tris,
    double *data
);
// Closest points between segment ab and triangle t: writes distance, segment
// parameter, barycentric v and w, triangle point xyz, unit face normal xyz.
void
mesh_closest(
    const Mesh *m, int t, const double *a, const double *b, double *out
);
}
