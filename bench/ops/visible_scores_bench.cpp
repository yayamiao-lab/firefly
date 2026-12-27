// One call per CUDA Graph. All key groups are visible. No model inputs required.
#include "ninfer/ops/grouped_sparse_index.h"
#include "ops/op_tester.h"
#include "ops/a16_host.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

static void run(int length, int tokens) {
    const int groups = length / 4;
    std::vector<float> q(tokens * 512), k(groups * 128);
    fill_uniform(q, 29, -0.25f, 0.25f);
    fill_uniform(k, 58, -0.25f, 0.25f);
    auto dq = to_device_a16(q, true);
    auto dk = to_device_a16(k, true);
    std::vector<int> p(tokens);
    std::iota(p.begin(), p.end(), length - tokens);
    auto dp = to_device(p);
    GuardedDeviceBuffer work(size_t(tokens) * groups * sizeof(float));
    Tensor query(dq.p, DType::FP16, {128, 4, tokens});
    Tensor keys(dk.p, DType::FP16, {128, groups});
    Tensor pos(dp.p, DType::I32, {tokens});
    Tensor out(work.data(), DType::FP32, {groups, tokens});
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaEvent_t start, end;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create");
    cuda_check(cudaEventCreate(&start), "start");
    cuda_check(cudaEventCreate(&end), "end");
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
    ops::positive_multihead_visible_scores(query, keys, pos, out, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
    cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    const int n = std::clamp(int(800000000LL / (int64_t(tokens) * groups)), 8, 128);
    for (int i = 0; i < 4; ++i) cuda_check(cudaGraphLaunch(exec, stream), "warmup");
    for (int b = 0; b < 7; ++b) {
        cuda_check(cudaEventRecord(start, stream), "mark start");
        for (int i = 0; i < n; ++i) cuda_check(cudaGraphLaunch(exec, stream), "replay");
        cuda_check(cudaEventRecord(end, stream), "mark end");
        cuda_check(cudaEventSynchronize(end), "sync");
        float ms;
        cuda_check(cudaEventElapsedTime(&ms, start, end), "time");
        printf("%d,%d,%d,%d,%.6f\n", length, tokens, b, n, ms * 1000 / n);
        fflush(stdout);
    }
    if (work.verify_guards("scores")) std::abort();
    cuda_check(cudaGraphExecDestroy(exec), "destroy exec");
    cuda_check(cudaGraphDestroy(graph), "destroy graph");
    cuda_check(cudaStreamDestroy(stream), "destroy stream");
    cuda_check(cudaEventDestroy(start), "destroy start");
    cuda_check(cudaEventDestroy(end), "destroy end");
}

int main() {
    if (cuda_unavailable()) return 77;
    std::puts("context_tokens,queries,batch,replays,microseconds");
    for (int length : {8192, 32768, 131072, 262144, 524288, 1048576}) {
        run(length, 128);
        run(length, std::min(1024, (64 * 1024 * 1024) / (length / 4)));
    }
}
