// How much GPU time does a small per-frame network take from a renderer that already keeps the GPU full,
// and what changes when the network runs on the Neural Engine instead?
//
// A synthetic load renders back to back with two frames in flight. A second thread runs the network 30 times a second.
// The slowdown of the load is the GPU time the network took. Usage: bench <model.mlpackage> [rounds] [seconds] [load ms]
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

static const double kRate = 30;
static id<MTLDevice> device;
static id<MTLComputePipelineState> loadPipeline, inPipeline, outPipeline;

[[noreturn]] static void Fail(const char* what, NSError* error = nil) {
  fprintf(stderr, "failed: %s %s\n", what, error.localizedDescription.UTF8String ?: "");
  exit(1);
}

static const char* const kShaders = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void load(device float4* data [[buffer(0)]], constant uint& rounds [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  float4 v = data[i];
  for (uint r = 0; r < rounds; ++r) { v = fma(v, float4(.999f, .998f, .997f, .996f), float4(.001f)); v += sin(v.yzwx) * .01f; }
  data[i] = v;
}
struct Shape { uint width, height, channels, row; };
// Renderer layout (channels together) to network layout (one plane per channel), and back.
kernel void to_planes(device const half* in [[buffer(0)]], device half* out [[buffer(1)]], constant Shape& s [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
  for (uint c = 0; c < s.channels; ++c) out[(c * s.height + p.y) * s.row + p.x] = in[(p.y * s.width + p.x) * s.channels + c];
}
kernel void from_planes(device const half* in [[buffer(0)]], device half* out [[buffer(1)]], constant Shape& s [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
  for (uint c = 0; c < s.channels; ++c) out[(p.y * s.width + p.x) * s.channels + c] = in[(c * s.height + p.y) * s.row + p.x];
}
)MSL";

struct Shape { uint32_t width, height, channels, row; };

// Memory that the GPU and the Neural Engine both use directly.
struct Surface {
  CVPixelBufferRef pixels = nullptr;
  id<MTLBuffer> buffer;
  MLMultiArray* array;
  Shape shape;
  Surface(NSArray<NSNumber*>* dims) {
    shape = {dims[3].unsignedIntValue, dims[2].unsignedIntValue, dims[1].unsignedIntValue, 0};
    NSDictionary* attributes = @{(id)kCVPixelBufferIOSurfacePropertiesKey : @{}, (id)kCVPixelBufferBytesPerRowAlignmentKey : @64};
    if (CVPixelBufferCreate(nullptr, shape.width, size_t(shape.channels) * shape.height, kCVPixelFormatType_OneComponent16Half, (__bridge CFDictionaryRef)attributes, &pixels)) Fail("surface");
    IOSurfaceRef surface = CVPixelBufferGetIOSurface(pixels);
    shape.row = uint32_t(IOSurfaceGetBytesPerRow(surface) / 2);
    const size_t page = NSPageSize(), bytes = (IOSurfaceGetAllocSize(surface) + page - 1) / page * page;
    buffer = [device newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(surface) length:bytes options:MTLResourceStorageModeShared deallocator:nil];
    array = [[MLMultiArray alloc] initWithPixelBuffer:pixels shape:dims];
    if (!buffer || !array) Fail("shared memory");
  }
};

static void Convert(id<MTLCommandBuffer> cb, id<MTLComputePipelineState> pipeline, id<MTLBuffer> in, id<MTLBuffer> out, Shape shape) {
  auto e = [cb computeCommandEncoder];
  [e setComputePipelineState:pipeline];
  [e setBuffer:in offset:0 atIndex:0];
  [e setBuffer:out offset:0 atIndex:1];
  [e setBytes:&shape length:sizeof shape atIndex:2];
  [e dispatchThreads:MTLSizeMake(shape.width, shape.height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
  [e endEncoding];
}

struct Network {
  virtual ~Network() = default;
  virtual void Encode(MPSCommandBuffer* cb) = 0;   // everything between the renderer's input and output buffers
};

static id<MTLBuffer> rendererIn, rendererOut;
static NSArray<NSNumber*>*inDims, *outDims;

struct OnGPU : Network {
  MPSGraphExecutable* graph;
  id<MTLCommandQueue> queue;
  id<MTLBuffer> in, out;
  MPSGraphTensorData *inData, *outData;
  Shape a, b;
  OnGPU(NSURL* package) {
    auto d = [MPSGraphCompilationDescriptor new];
    d.optimizationLevel = MPSGraphOptimizationLevel0;   // GPU only. Level 1 may move parts to the Neural Engine.
    graph = [[MPSGraphExecutable alloc] initWithCoreMLPackageAtURL:package compilationDescriptor:d];
    if (!graph) Fail("MPSGraph model");
    a = {inDims[3].unsignedIntValue, inDims[2].unsignedIntValue, inDims[1].unsignedIntValue, inDims[3].unsignedIntValue};
    b = {outDims[3].unsignedIntValue, outDims[2].unsignedIntValue, outDims[1].unsignedIntValue, outDims[3].unsignedIntValue};
    in = [device newBufferWithLength:size_t(a.width) * a.height * a.channels * 2 options:MTLResourceStorageModePrivate];
    out = [device newBufferWithLength:size_t(b.width) * b.height * b.channels * 2 options:MTLResourceStorageModePrivate];
    inData = [[MPSGraphTensorData alloc] initWithMTLBuffer:in shape:inDims dataType:MPSDataTypeFloat16];
    outData = [[MPSGraphTensorData alloc] initWithMTLBuffer:out shape:outDims dataType:MPSDataTypeFloat16];
  }
  void Encode(MPSCommandBuffer* cb) override {
    Convert(cb, inPipeline, rendererIn, in, a);
    [graph encodeToCommandBuffer:cb inputsArray:@[ inData ] resultsArray:@[ outData ] executionDescriptor:nil];
    Convert(cb, outPipeline, out, rendererOut, b);
  }
};

// The GPU signals an event and waits. The event's listener runs the prediction on the same memory and signals back.
struct OnNeuralEngine : Network {
  MLModel* model;
  Surface in{inDims}, out{outDims};
  id<MLFeatureProvider> features;
  MLPredictionOptions* options = [MLPredictionOptions new];
  id<MTLSharedEvent> event = [device newSharedEvent];
  MTLSharedEventListener* listener;
  uint64_t value = 0;
  OnNeuralEngine(NSURL* compiled) {
    NSError* error = nil;
    auto c = [MLModelConfiguration new];
    c.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    model = [MLModel modelWithContentsOfURL:compiled configuration:c error:&error];
    if (!model) Fail("Core ML model", error);
    features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x" : in.array} error:&error];
    options.outputBackings = @{@"y" : out.array};
    for (int i = 0; i < 5; ++i) if (![model predictionFromFeatures:features options:options error:&error]) Fail("prediction", error);
    listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_queue_create("ane", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0))];
  }
  void Encode(MPSCommandBuffer* cb) override {
    Convert(cb, inPipeline, rendererIn, in.buffer, in.shape);
    const uint64_t go = ++value, done = ++value;
    [cb encodeSignalEvent:event value:go];
    MLModel* m = model; id<MLFeatureProvider> f = features; MLPredictionOptions* o = options;
    [event notifyListener:listener atValue:go block:^(id<MTLSharedEvent> e, uint64_t) {
      @autoreleasepool {
        NSError* error = nil;
        if (![m predictionFromFeatures:f options:o error:&error]) Fail("prediction", error);
        e.signaledValue = done;
      }
    }];
    [cb encodeWaitForEvent:event value:done];
    Convert(cb, outPipeline, out.buffer, rendererOut, out.shape);
  }
};

struct Result { double frame, delay, rate; };   // ms per load frame, ms until the network's result is ready, runs per second

static Result Run(id<MTLCommandQueue> loadQueue, id<MTLCommandQueue> netQueue, id<MTLBuffer> data, uint32_t rounds, Network* net, double seconds) {
  auto delays = std::make_shared<std::vector<double>>();
  NSLock* lock = [NSLock new];
  std::atomic<bool> stop{false};
  std::thread thread;
  if (net) thread = std::thread([&] {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    auto inflight = dispatch_semaphore_create(1);
    const double start = CFAbsoluteTimeGetCurrent();
    for (int i = 0; !stop; ++i) @autoreleasepool {
      const double wait = start + i / kRate - CFAbsoluteTimeGetCurrent();
      if (wait > 0) usleep(useconds_t(wait * 1e6));
      dispatch_semaphore_wait(inflight, DISPATCH_TIME_FOREVER);
      auto cb = [MPSCommandBuffer commandBufferFromCommandQueue:netQueue];
      net->Encode(cb);
      const double t = CFAbsoluteTimeGetCurrent();
      [cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
        if (b.error) Fail("network frame", b.error);
        [lock lock]; delays->push_back((CFAbsoluteTimeGetCurrent() - t) * 1e3); [lock unlock];
        dispatch_semaphore_signal(inflight);
      }];
      [cb commit];
    }
    dispatch_semaphore_wait(inflight, DISPATCH_TIME_FOREVER);
    dispatch_semaphore_signal(inflight);
  });
  auto two = dispatch_semaphore_create(2);
  auto frame = [&] { @autoreleasepool {
    dispatch_semaphore_wait(two, DISPATCH_TIME_FOREVER);
    auto cb = [loadQueue commandBuffer];
    for (int pass = 0; pass < 8; ++pass) {
      auto e = [cb computeCommandEncoder];
      [e setComputePipelineState:loadPipeline];
      [e setBuffer:data offset:0 atIndex:0];
      [e setBytes:&rounds length:4 atIndex:1];
      [e dispatchThreads:MTLSizeMake(data.length / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [e endEncoding];
    }
    [cb addCompletedHandler:^(id<MTLCommandBuffer> b) { if (b.error) Fail("load frame", b.error); dispatch_semaphore_signal(two); }];
    [cb commit];
  } };
  for (double t = CFAbsoluteTimeGetCurrent(); CFAbsoluteTimeGetCurrent() - t < 0.7;) frame();   // settle
  [lock lock]; delays->clear(); [lock unlock];
  const double t0 = CFAbsoluteTimeGetCurrent();
  int n = 0;
  while (CFAbsoluteTimeGetCurrent() - t0 < seconds) { frame(); ++n; }
  const double elapsed = CFAbsoluteTimeGetCurrent() - t0, ms = elapsed * 1e3 / n;
  [lock lock]; const double rate = delays->size() / elapsed; [lock unlock];
  stop = true;
  if (net) thread.join();
  for (int i = 0; i < 2; ++i) dispatch_semaphore_wait(two, DISPATCH_TIME_FOREVER);
  for (int i = 0; i < 2; ++i) dispatch_semaphore_signal(two);
  std::sort(delays->begin(), delays->end());
  return {ms, delays->empty() ? 0 : (*delays)[delays->size() / 2], rate};
}

static double Median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.size() % 2 ? v[v.size() / 2] : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2; }

int main(int argc, char** argv) { @autoreleasepool {
  if (argc < 2) { fprintf(stderr, "usage: bench <model.mlpackage> [rounds] [seconds] [load ms]\n"); return 2; }
  const int repeats = argc > 2 ? atoi(argv[2]) : 3;
  const double seconds = argc > 3 ? atof(argv[3]) : 2, target = argc > 4 ? atof(argv[4]) : 15;
  NSError* error = nil;
  device = MTLCreateSystemDefaultDevice();
  auto library = [device newLibraryWithSource:@(kShaders) options:nil error:&error];
  if (!library) Fail("shaders", error);
  auto pipeline = [&](NSString* name) { return [device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:nil]; };
  loadPipeline = pipeline(@"load"); inPipeline = pipeline(@"to_planes"); outPipeline = pipeline(@"from_planes");

  NSURL* package = [NSURL fileURLWithPath:@(argv[1])];
  NSURL* compiled = [MLModel compileModelAtURL:package error:&error];
  if (!compiled) Fail("compile", error);
  auto c = [MLModelConfiguration new];
  c.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
  auto description = [MLModel modelWithContentsOfURL:compiled configuration:c error:&error].modelDescription;
  if (!description) Fail("Core ML model", error);
  inDims = description.inputDescriptionsByName[@"x"].multiArrayConstraint.shape;
  outDims = description.outputDescriptionsByName[@"y"].multiArrayConstraint.shape;
  auto bytes = [](NSArray<NSNumber*>* d) { size_t n = 2; for (NSNumber* x in d) n *= x.unsignedIntegerValue; return n; };
  rendererIn = [device newBufferWithLength:bytes(inDims) options:MTLResourceStorageModeShared];
  rendererOut = [device newBufferWithLength:bytes(outDims) options:MTLResourceStorageModePrivate];
  auto noise = (__fp16*)rendererIn.contents;
  for (size_t i = 0; i < rendererIn.length / 2; ++i) noise[i] = ((i * 2654435761u) >> 24 & 255) / 256.f - .5f;

  // Where Core ML wants to run each operation.
  __block std::map<std::string, int> places;
  auto ready = dispatch_semaphore_create(0);
  [MLComputePlan loadContentsOfURL:compiled configuration:c completionHandler:^(MLComputePlan* plan, NSError*) {
    for (MLModelStructureProgramOperation* op in plan.modelStructure.program.functions[@"main"].block.operations) {
      id place = [plan computeDeviceUsageForMLProgramOperation:op].preferredComputeDevice;
      if (place) places[[place isKindOfClass:MLNeuralEngineComputeDevice.class] ? "Neural Engine" : [place isKindOfClass:MLCPUComputeDevice.class] ? "CPU" : "GPU"]++;
    }
    dispatch_semaphore_signal(ready);
  }];
  dispatch_semaphore_wait(ready, DISPATCH_TIME_FOREVER);

  char chip[128] = ""; size_t length = sizeof chip;
  sysctlbyname("machdep.cpu.brand_string", chip, &length, nullptr, 0);
  printf("%s, macOS %s, %s\n", chip, NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String, package.lastPathComponent.UTF8String);
  printf("operations placed by Core ML:");
  for (auto& [where, count] : places) printf(" %s %d", where.c_str(), count);
  printf("\n");

  auto renderQueue = [device newCommandQueue], ownQueue = [device newCommandQueue];
  auto data = [device newBufferWithLength:1920 * 1080 * 16 options:MTLResourceStorageModePrivate];
  uint32_t rounds = 16;
  for (int i = 0; i < 4; ++i) rounds = std::clamp<uint32_t>(uint32_t(rounds * target / Run(renderQueue, nil, data, rounds, nullptr, .5).frame), 1, 4096);

  OnGPU gpu(package);
  OnNeuralEngine ane(compiled);
  struct Mode { const char* name; id<MTLCommandQueue> queue; Network* net; std::vector<double> frame, taken, delay, rate; };
  std::vector<Mode> modes = {{"GPU, own queue", ownQueue, &gpu}, {"Neural Engine, own queue", ownQueue, &ane}, {"Neural Engine, renderer's queue", renderQueue, &ane}};
  std::vector<double> alone;
  for (int r = 0; r < repeats; ++r) {
    const double before = Run(renderQueue, nil, data, rounds, nullptr, seconds).frame;
    std::vector<double> frames;
    for (size_t k = 0; k < modes.size(); ++k) {
      Mode& m = modes[(k + r) % modes.size()];
      const Result x = Run(renderQueue, m.queue, data, rounds, m.net, seconds);
      m.frame.push_back(x.frame); m.delay.push_back(x.delay); m.rate.push_back(x.rate);
    }
    const double after = Run(renderQueue, nil, data, rounds, nullptr, seconds).frame, base = (before + after) / 2;
    alone.push_back(before); alone.push_back(after);
    for (Mode& m : modes) m.taken.push_back((1 - base / m.frame.back()) * 1000 / m.rate.back());   // time lost per second, per run
  }
  const auto [low, high] = std::minmax_element(alone.begin(), alone.end());
  printf("load alone: %.2f ms per frame (%.2f to %.2f)\n", Median(alone), *low, *high);
  if (*high > *low * 1.02) printf("NOISY: the load alone varied by more than 2%%. Something else is using the GPU. Close other apps and run again.\n");
  printf("\n");
  printf("| Network runs on | runs per second | load frame | taken from the renderer per run | delay until ready |\n|---|---:|---:|---:|---:|\n");
  for (Mode& m : modes) printf("| %s | %.0f | %.2f ms | %.2f ms (%.2f to %.2f) | %.1f ms |\n", m.name, Median(m.rate), Median(m.frame), Median(m.taken), *std::min_element(m.taken.begin(), m.taken.end()), *std::max_element(m.taken.begin(), m.taken.end()), Median(m.delay));
  [NSFileManager.defaultManager removeItemAtURL:compiled error:nil];
  fflush(stdout);
  _exit(0);
} }
