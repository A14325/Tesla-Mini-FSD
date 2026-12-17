// M5: C++17 inference runtime + latency benchmark on ONNX Runtime.
//
// Per tick: uint8 frames from a ring buffer -> float preprocessing -> inference -> plan.
// Buffers are allocated once outside the loop (RAII, no per-tick allocation);
// warm-up runs precede the timed runs; reports p50 / p99 / mean.
//
// usage: mini_fsd_runtime <model.onnx> [iters=2000] [execution provider: cpu|cuda|trt]
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kFrames = 3;
constexpr int kStride = 2;
constexpr int kImg = 64;
constexpr int kPix = kImg * kImg;
constexpr int kRing = (kFrames - 1) * kStride + 1;

// Ring buffer of raw uint8 camera frames; newest frame written each tick.
class FrameRing {
 public:
  FrameRing() : data_(static_cast<size_t>(kRing) * kPix, 0) {}
  uint8_t* next_slot() {
    head_ = (head_ + 1) % kRing;
    return data_.data() + static_cast<size_t>(head_) * kPix;
  }
  // Writes frames t-4, t-2, t (oldest first) as float in [0, 1].
  void preprocess(float* out) const {
    for (int f = 0; f < kFrames; ++f) {
      int back = (kFrames - 1 - f) * kStride;
      int slot = (head_ - back + kRing) % kRing;
      const uint8_t* src = data_.data() + static_cast<size_t>(slot) * kPix;
      float* dst = out + static_cast<size_t>(f) * kPix;
      for (int i = 0; i < kPix; ++i) dst[i] = src[i] * (1.0f / 255.0f);
    }
  }

 private:
  std::vector<uint8_t> data_;
  int head_ = 0;
};

double percentile(std::vector<double> v, double p) {
  std::sort(v.begin(), v.end());
  size_t idx = static_cast<size_t>(p / 100.0 * (v.size() - 1));
  return v[idx];
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " model.onnx [iters] [cpu|cuda|trt]\n";
    return 1;
  }
  const std::string model = argv[1];
  const int iters = argc > 2 ? std::stoi(argv[2]) : 2000;
  const std::string ep = argc > 3 ? argv[3] : "cpu";

  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "mini_fsd");
  Ort::SessionOptions so;
  so.SetIntraOpNumThreads(1);
  so.SetInterOpNumThreads(1);
  so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  if (ep == "cuda") {
    OrtCUDAProviderOptions cuda{};
    so.AppendExecutionProvider_CUDA(cuda);
  } else if (ep == "trt") {
    OrtTensorRTProviderOptions trt{};
    trt.trt_fp16_enable = 1;
    so.AppendExecutionProvider_TensorRT(trt);
  }
  Ort::Session session(env, model.c_str(), so);

  // Pre-allocated input/output buffers bound once (no allocation inside the loop).
  std::vector<float> image(static_cast<size_t>(kFrames) * kPix);
  std::array<float, 1> speed{0.5f};
  std::array<float, 10> path{};
  std::array<float, 1> target_speed{};
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::array<int64_t, 4> img_shape{1, kFrames, kImg, kImg};
  std::array<int64_t, 2> spd_shape{1, 1};
  std::array<int64_t, 3> path_shape{1, 5, 2};
  std::array<int64_t, 1> v_shape{1};
  Ort::IoBinding io(session);
  io.BindInput("image", Ort::Value::CreateTensor<float>(mem, image.data(), image.size(), img_shape.data(), 4));
  io.BindInput("speed", Ort::Value::CreateTensor<float>(mem, speed.data(), 1, spd_shape.data(), 2));
  io.BindOutput("path", Ort::Value::CreateTensor<float>(mem, path.data(), path.size(), path_shape.data(), 3));
  io.BindOutput("target_speed", Ort::Value::CreateTensor<float>(mem, target_speed.data(), 1, v_shape.data(), 1));

  FrameRing ring;
  std::mt19937 rng(0);
  std::uniform_int_distribution<int> pix(0, 255);
  auto tick = [&]() {
    uint8_t* slot = ring.next_slot();  // stand-in for a camera DMA write
    for (int i = 0; i < kPix; i += 97) slot[i] = static_cast<uint8_t>(pix(rng));
    ring.preprocess(image.data());
    session.Run(Ort::RunOptions{nullptr}, io);
  };

  for (int i = 0; i < 100; ++i) tick();  // warm-up
  std::vector<double> ms(static_cast<size_t>(iters));
  std::vector<double> pre_ms(static_cast<size_t>(iters));
  for (int i = 0; i < iters; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    uint8_t* slot = ring.next_slot();
    for (int j = 0; j < kPix; j += 97) slot[j] = static_cast<uint8_t>(pix(rng));
    ring.preprocess(image.data());
    auto t1 = std::chrono::steady_clock::now();
    session.Run(Ort::RunOptions{nullptr}, io);
    auto t2 = std::chrono::steady_clock::now();
    pre_ms[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ms[i] = std::chrono::duration<double, std::milli>(t2 - t0).count();
  }
  double mean = std::accumulate(ms.begin(), ms.end(), 0.0) / ms.size();
  std::cout << "{\"provider\": \"" << ep << "\", \"iters\": " << iters
            << ", \"preprocess_p50_ms\": " << percentile(pre_ms, 50)
            << ", \"tick_p50_ms\": " << percentile(ms, 50) << ", \"tick_p99_ms\": " << percentile(ms, 99)
            << ", \"tick_mean_ms\": " << mean << ", \"throughput_hz\": " << 1000.0 / mean
            << ", \"path0\": [" << path[0] << ", " << path[1] << "]}" << std::endl;
  return 0;
}
