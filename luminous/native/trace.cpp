// Minimal Embree 4 C ABI as in core/pmstudio.cpp. All shading lives in torch.
// The caller owns and pins the four shared CPU tensor buffers for the BVH
// lifetime.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <dlfcn.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using Handle = void *;
struct alignas(16) Ray {
    float origin[3], near, direction[3], time, far;
    uint32_t mask, id, flags;
};
struct alignas(16) Hit {
    Ray ray;
    float ng[3], u, v;
    uint32_t primitive, geometry, instances[64];
};
struct Vertex {
    float pos[3], normal[3], uv[2];
};
struct Triangle {
    int a, b, c, material;
};
struct Image {
    int offset, width, height;
};
struct Query {
    float p[3], d[3], far, sample;
};
struct Result {
    float u, v, distance, fringe;
};
static_assert(sizeof(Ray) == 48 && sizeof(Vertex) == 32 && sizeof(Query) == 32);

template <typename Function>
Function
symbol(Handle lib, const char *name) {
    auto p = dlsym(lib, name);
    if (!p) {
        throw std::runtime_error(name);
    }
    return reinterpret_cast<Function>(p);
}
struct Scene {
    Handle lib = nullptr, device = nullptr, scene = nullptr;
    void (*intersect)(Handle, Hit *, void *) = nullptr;
    void (*releaseDevice)(Handle) = nullptr;
    void (*releaseScene)(Handle) = nullptr;
    Handle geometry = nullptr; // Borrowed until releaseScene.
    const Vertex *verts;
    const Triangle *faces;
    const Image *images;
    const uint8_t *pixels;

    ~Scene() {
        if (scene) {
            releaseScene(scene);
        }
        if (device) {
            releaseDevice(device);
        }
        if (lib) {
            dlclose(lib);
        }
    }

    void
    init(const char *path, int nv, int nf, int threads) {
        lib = dlopen(path, RTLD_LOCAL | RTLD_NOW);
        if (!lib) {
            throw std::runtime_error(dlerror());
        }
        intersect = symbol<decltype(intersect)>(lib, "rtcIntersect1");
        releaseDevice =
            symbol<decltype(releaseDevice)>(lib, "rtcReleaseDevice");
        releaseScene = symbol<decltype(releaseScene)>(lib, "rtcReleaseScene");
        auto set = symbol<void (*)(
            Handle, int, unsigned, int, const void *, size_t, size_t, size_t
        )>(lib, "rtcSetSharedGeometryBuffer");
        auto commit = symbol<void (*)(Handle)>(lib, "rtcCommitGeometry");
        auto attach =
            symbol<unsigned (*)(Handle, Handle)>(lib, "rtcAttachGeometry");
        auto release = symbol<void (*)(Handle)>(lib, "rtcReleaseGeometry");
        std::string config = "threads=" + std::to_string(threads);
        device =
            symbol<Handle (*)(const char *)>(lib, "rtcNewDevice")(config.c_str()
            );
        if (!device) {
            throw std::runtime_error("Could not create Embree device");
        }
        scene = symbol<Handle (*)(Handle)>(lib, "rtcNewScene")(device);
        if (!scene) {
            throw std::runtime_error("Could not create Embree scene");
        }
        auto g =
            symbol<Handle (*)(Handle, int)>(lib, "rtcNewGeometry")(device, 0);
        if (!g) {
            throw std::runtime_error("Could not create triangle geometry");
        }
        set(g, 1, 0, 0x9003, verts, 0, sizeof(Vertex), nv);
        set(g, 0, 0, 0x5003, faces, 0, sizeof(Triangle), nf);
        commit(g);
        attach(scene, g);
        geometry = g;
        release(g);
        symbol<void (*)(Handle)>(lib, "rtcCommitScene")(scene);
        if (symbol<int (*)(Handle)>(lib, "rtcGetDeviceError")(device)) {
            throw std::runtime_error("Embree BVH build failed");
        }
    }

    float
    opacity(const Triangle &f, float u, float v) const {
        Image im = images[f.material];
        if (!im.width) {
            return 1;
        }
        auto coord = [&](int k, int size) {
            float s = verts[f.a].uv[k] * (1 - u - v) + verts[f.b].uv[k] * u +
                      verts[f.c].uv[k] * v;
            return (s - std::floor(s)) * (size - 1);
        };
        float x = coord(0, im.width), y = coord(1, im.height);
        int i = std::clamp(int(x), 0, im.width - 2),
            j = std::clamp(int(y), 0, im.height - 2);
        const auto *p = pixels + 4 * (im.offset + j * im.width + i) + 3;
        x -= i;
        y -= j;
        return ((p[0] * (1 - x) + p[4] * x) * (1 - y) +
                (p[4 * im.width] * (1 - x) + p[4 * im.width + 4] * x) * y) /
               255.f;
    }

    // Stochastic alpha for surfaces, continuous transmittance for shadow rays.
    // Remap the rejected interval to keep the conditional variate uniform.
    void
    query(const Query &q, int kind, int &index, Result &r) const {
        float sample = q.sample, near = .008f, trans = 1.f;
        index = -1;
        r = {0, 0, 0, 0};
        Hit h{};
        for (int depth = 0; depth < 48 && near < q.far; depth++) {
            h.ray = {
                {q.p[0], q.p[1], q.p[2]},
                near,
                {q.d[0], q.d[1], q.d[2]},
                0,
                q.far,
                ~0u,
                0,
                0
            };
            h.geometry = ~0u;
            intersect(scene, &h, nullptr);
            if (h.geometry == ~0u) {
                break;
            }
            near = h.ray.far + .008f;
            const Triangle &f = faces[h.primitive];
            int m = f.material;
            if (kind != 0 && (m == 21 || m == 8 || m == 9 || m == 10)) {
                continue;
            }
            if (kind == 2 && (m == 29 || m == 30)) {
                continue;
            }
            float a = opacity(f, h.u, h.v);
            if (m == 21) {
                r.fringe = std::max(r.fringe, a);
                continue;
            }
            if (kind == 2) {
                trans *= 1 - a;
                if (trans < .001f) {
                    break;
                }
                continue;
            }
            if (m == 22) {
                a = 1 - std::pow(1 - a, 2.7f);
            }
            if (m == 19 || m == 20) {
                a = std::min(a * 1.15f, 1.f);
            }
            if (a >= .999f || sample < a) {
                index = h.primitive;
                r.u = h.u;
                r.v = h.v;
                r.distance = h.ray.far;
                return;
            }
            sample = (sample - a) / (1 - a);
        }
        if (kind == 2) {
            r.distance = trans;
        }
    }
};
thread_local std::string lastError;
} // namespace

extern "C" const char *
trace_error() {
    return lastError.c_str();
}
extern "C" Scene *
trace_create(
    const char *path,
    int nv,
    int nf,
    int threads,
    const Vertex *v,
    const Triangle *f,
    const Image *images,
    const uint8_t *pixels
) {
    try {
        auto s = std::make_unique<Scene>();
        s->verts = v;
        s->faces = f;
        s->images = images;
        s->pixels = pixels;
        s->init(path, nv, nf, threads);
        return s.release();
    } catch (const std::exception &e) {
        lastError = e.what();
        return nullptr;
    }
}
extern "C" int
trace_refit(Scene *s) {
    try {
        auto lib = s->lib;
        // Dynamic scene, low build quality and REFIT triangle geometry.
        symbol<void (*)(Handle, int)>(lib, "rtcSetSceneFlags")(s->scene, 1);
        symbol<void (*)(Handle, int)>(lib, "rtcSetSceneBuildQuality")(
            s->scene, 0
        );
        symbol<void (*)(Handle, int)>(lib, "rtcSetGeometryBuildQuality")(
            s->geometry, 3
        );
        symbol<void (*)(Handle, int, unsigned)>(lib, "rtcUpdateGeometryBuffer")(
            s->geometry, 1, 0
        );
        symbol<void (*)(Handle)>(lib, "rtcCommitGeometry")(s->geometry);
        symbol<void (*)(Handle)>(lib, "rtcCommitScene")(s->scene);
        if (symbol<int (*)(Handle)>(lib, "rtcGetDeviceError")(s->device)) {
            throw std::runtime_error("Embree BVH update failed");
        }
        return 0;
    } catch (const std::exception &e) {
        lastError = e.what();
        return -1;
    }
}
extern "C" void
trace_destroy(Scene *s) {
    delete s;
}
extern "C" int
trace_batch(
    const Scene *s,
    const Query *rays,
    int n,
    int kind,
    int *ids,
    Result *result,
    int threads
) {
    std::atomic<int> next{0};
    auto work = [&]() {
        for (int i; (i = next.fetch_add(512)) < n;) {
            for (int j = i; j < std::min(n, i + 512); j++) {
                s->query(rays[j], kind, ids[j], result[j]);
            }
        }
    };
    std::vector<std::thread> pool;
    try {
        for (int t = 1; t < threads && t * 512 < n; t++) {
            pool.emplace_back(work);
        }
    } catch (const std::exception &) {
        // Already created threads and the caller can drain the same queue.
    }
    work();
    for (auto &thread : pool) {
        thread.join();
    }
    return 0;
}
