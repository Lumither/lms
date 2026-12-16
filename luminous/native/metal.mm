// Torch custom class owns both the acceleration structure and tensor storage.
// Each query encodes directly into PyTorch's current serial MPS stream.
#include <ATen/mps/MPSStream.h>
#include <ATen/ops/empty.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <torch/custom_class.h>

namespace {
using at::Tensor;

void
check(const Tensor &t, at::ScalarType type, int cols) {
    TORCH_CHECK(
        t.is_mps() && t.scalar_type() == type && t.is_contiguous() &&
            t.dim() == 2 && t.size(1) == cols && t.storage_offset() == 0 &&
            t.size(0) <= INT32_MAX,
        "Expected packed MPS [N,",
        cols,
        "] tensor"
    );
}

// On the MPS backend tensor storage is the Objective-C MTLBuffer object.
id<MTLBuffer>
buffer(const Tensor &t) {
    return (__bridge id<MTLBuffer>)t.storage().data();
}

struct MetalScene final : torch::CustomClassHolder {
    Tensor vertices, faces, layouts, atlas, indexStorage;
    MTLPrimitiveAccelerationStructureDescriptor *desc;
    id<MTLCommandQueue> queue;
    id<MTLAccelerationStructure> bvh;
    id<MTLComputePipelineState> pipeline;

    MetalScene(
        Tensor v,
        Tensor indices,
        Tensor f,
        Tensor l,
        Tensor pixels,
        std::string source
    )
        : vertices(v), faces(f), layouts(l), atlas(pixels),
          indexStorage(indices) {
        @autoreleasepool {
            check(v, at::kFloat, 8);
            check(indices, at::kInt, 3);
            check(f, at::kInt, 4);
            check(l, at::kInt, 3);
            check(pixels, at::kByte, 4);
            TORCH_CHECK(
                f.size(0) > 0 && indices.size(0) == f.size(0) &&
                    v.size(0) > 0 && l.size(0) > 0 && pixels.size(0) > 0,
                "Empty or mismatched Metal geometry"
            );
            auto device = at::mps::getCurrentMPSStream()->device();
            TORCH_CHECK(
                device.supportsRaytracing,
                "This MPS device does not support Metal ray tracing"
            );
            NSError *error = nil;
            auto options = [MTLCompileOptions new];
            options.languageVersion = MTLLanguageVersion3_0;
            auto lib = [device
                newLibraryWithSource:[NSString
                                         stringWithUTF8String:source.c_str()]
                             options:options
                               error:&error];
            TORCH_CHECK(
                lib,
                "Metal kernel compilation failed: ",
                error.localizedDescription.UTF8String
            );
            auto fn = [lib newFunctionWithName:@"trace_luminous"];
            TORCH_CHECK(fn, "Missing trace_luminous");
            pipeline = [device newComputePipelineStateWithFunction:fn
                                                             error:&error];
            TORCH_CHECK(
                pipeline,
                "Metal pipeline failed: ",
                error.localizedDescription.UTF8String
            );

            auto triangles =
                [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            triangles.vertexBuffer = buffer(v);
            triangles.vertexFormat = MTLAttributeFormatFloat3;
            triangles.vertexStride = 8 * sizeof(float);
            triangles.indexBuffer = buffer(indices);
            triangles.indexType = MTLIndexTypeUInt32;
            triangles.triangleCount = f.size(0);
            triangles.opaque = YES; // Alpha is evaluated in nearest-hit order.
            desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
            desc.usage = MTLAccelerationStructureUsageRefit;
            desc.geometryDescriptors = @[ triangles ];
            auto sizes = [device accelerationStructureSizesWithDescriptor:desc];
            bvh = [device newAccelerationStructureWithSize:
                              sizes.accelerationStructureSize];
            auto scratch = [device
                newBufferWithLength:std::max<NSUInteger>(
                                        256, sizes.buildScratchBufferSize
                                    )
                            options:MTLResourceStorageModePrivate];
            queue = [device newCommandQueue];
            auto commands = [queue commandBuffer];
            auto build = [commands accelerationStructureCommandEncoder];
            TORCH_CHECK(
                bvh && scratch && build,
                "Cannot allocate Metal acceleration structure"
            );
            [build buildAccelerationStructure:bvh
                                   descriptor:desc
                                scratchBuffer:scratch
                          scratchBufferOffset:0];
            [build endEncoding];
            [commands commit];
            [commands waitUntilCompleted];
            TORCH_CHECK(
                commands.status == MTLCommandBufferStatusCompleted,
                "Metal BVH build failed: ",
                commands.error.localizedDescription.UTF8String
            );
        }
    }

    void
    refit() {
        @autoreleasepool {
            auto device = queue.device;
            auto sizes = [device accelerationStructureSizesWithDescriptor:desc];
            auto scratch = [device
                newBufferWithLength:std::max<NSUInteger>(
                                        256, sizes.refitScratchBufferSize
                                    )
                            options:MTLResourceStorageModePrivate];
            auto commands = [queue commandBuffer];
            auto encoder = [commands accelerationStructureCommandEncoder];
            TORCH_CHECK(
                scratch && encoder, "Cannot allocate Metal refit resources"
            );
            [encoder refitAccelerationStructure:bvh
                                     descriptor:desc
                                    destination:nil
                                  scratchBuffer:scratch
                            scratchBufferOffset:0];
            [encoder endEncoding];
            [commands commit];
            [commands waitUntilCompleted];
            TORCH_CHECK(
                commands.status == MTLCommandBufferStatusCompleted,
                "Metal BVH refit failed: ",
                commands.error.localizedDescription.UTF8String
            );
        }
    }

    std::tuple<Tensor, Tensor>
    trace(Tensor rays, int64_t kind) {
        check(rays, at::kFloat, 8);
        TORCH_CHECK(kind >= 0 && kind <= 2, "Invalid ray type");
        int64_t n = rays.size(0);
        Tensor ids = at::empty({n}, rays.options().dtype(at::kInt));
        Tensor hit = at::empty({n, 4}, rays.options());
        if (n) {
            uint32_t mode = kind;
            auto stream = at::mps::getCurrentMPSStream();
            at::mps::dispatch_sync_with_rethrow(stream->queue(), ^{
              @autoreleasepool {
                  auto encoder = stream->commandEncoder();
                  [encoder setComputePipelineState:pipeline];
                  [encoder setAccelerationStructure:bvh atBufferIndex:0];
                  [encoder setBuffer:buffer(vertices) offset:0 atIndex:1];
                  [encoder setBuffer:buffer(faces) offset:0 atIndex:2];
                  [encoder setBuffer:buffer(layouts) offset:0 atIndex:3];
                  [encoder setBuffer:buffer(atlas) offset:0 atIndex:4];
                  [encoder setBuffer:buffer(rays) offset:0 atIndex:5];
                  [encoder setBuffer:buffer(ids) offset:0 atIndex:6];
                  [encoder setBuffer:buffer(hit) offset:0 atIndex:7];
                  [encoder setBytes:&mode length:sizeof(mode) atIndex:8];
                  NSUInteger width = std::min<NSUInteger>(
                      pipeline.maxTotalThreadsPerThreadgroup, 128
                  );
                  [encoder dispatchThreads:MTLSizeMake(n, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
              }
            });
        }
        return {ids, hit};
    }
};
auto registration =
    torch::class_<MetalScene>("luminous_metal", "Scene")
        .def(torch::init<Tensor, Tensor, Tensor, Tensor, Tensor, std::string>())
        .def("refit", &MetalScene::refit)
        .def("trace", &MetalScene::trace);
} // namespace
