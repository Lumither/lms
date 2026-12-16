#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

// Tensor layout: eight floats per vertex, four ints per face, three per map.
// packed types avoid float3 padding on the [N,8] ray and [M,3] map strides.
struct Query {
    packed_float3 origin;
    packed_float3 direction;
    float limit;
    float variate;
};

inline float opacity(device const float *vertices, int4 face, float2 uv,
                     device const packed_int3 *maps, device const uchar4 *atlas) {
    const int3 tex = maps[face.w];
    const float2 a(vertices[8u * face.x + 6], vertices[8u * face.x + 7]);
    const float2 b(vertices[8u * face.y + 6], vertices[8u * face.y + 7]);
    const float2 c(vertices[8u * face.z + 6], vertices[8u * face.z + 7]);
    float2 xy = a * (1.0f - uv.x - uv.y) + b * uv.x + c * uv.y;
    xy = (xy - floor(xy)) * float2(tex.yz - 1);
    const int2 base = clamp(int2(xy), int2(0), tex.yz - 2);
    const float2 w = xy - float2(base);
    const int i = tex.x + base.y * tex.y + base.x;
    const float t = mix(float(atlas[i].w), float(atlas[i + 1].w), w.x);
    const float u = mix(float(atlas[i + tex.y].w), float(atlas[i + tex.y + 1].w), w.x);
    return saturate(mix(t, u, w.y) / 255.0f);
}

kernel void trace_luminous(
    primitive_acceleration_structure bvh [[buffer(0)]],
    device const float *vertices [[buffer(1)]],
    device const int4 *faces [[buffer(2)]],
    device const packed_int3 *maps [[buffer(3)]],
    device const uchar4 *atlas [[buffer(4)]],
    device const Query *rays [[buffer(5)]],
    device int *ids [[buffer(6)]],
    device float4 *hits [[buffer(7)]],
    constant uint &kind [[buffer(8)]],
    uint i [[thread_position_in_grid]]) {
    const Query q = rays[i];
    float sampleValue = q.variate;
    float trans = 1.0f, fringe = 0.0f;
    ray r;
    r.origin = float3(q.origin);
    r.direction = float3(q.direction);
    r.min_distance = 0.008f;
    r.max_distance = q.limit;
    intersector<triangle_data> closest;
    closest.assume_geometry_type(geometry_type::triangle);
    ids[i] = -1;
    // Negative samples are inactive lanes in a fixed-size wavefront.
    if (sampleValue < 0.0f) {
        hits[i] = float4(0.0f);
        return;
    }
    for (uint depth = 0; depth < 48 && r.min_distance < r.max_distance; ++depth) {
        auto h = closest.intersect(r, bvh);
        if (h.type == intersection_type::none) break;
        r.min_distance = h.distance + 0.008f;
        int4 face = faces[h.primitive_id];
        int m = face.w;
        if (kind != 0 && (m == 21 || m == 8 || m == 9 || m == 10)) continue;
        if (kind == 2 && (m == 29 || m == 30)) continue;
        float2 uv = h.triangle_barycentric_coord;
        float a = opacity(vertices, face, uv, maps, atlas);
        if (m == 21) {
            fringe = max(fringe, a);
            continue;
        }
        if (kind == 2) {
            trans *= 1.0f - a;
            if (trans < 0.001f) break;
            continue;
        }
        if (m == 22) a = 1.0f - pow(1.0f - a, 2.7f);
        if (m == 19 || m == 20) a = min(a * 1.15f, 1.0f);
        if (a >= 0.999f || sampleValue < a) {
            ids[i] = int(h.primitive_id);
            hits[i] = float4(uv, h.distance, fringe);
            return;
        }
        sampleValue = (sampleValue - a) / (1.0f - a);
    }
    hits[i] = float4(0.0f, 0.0f, kind == 2 ? trans : 0.0f, fringe);
}
