#include <cupti.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cinttypes>
#include <mutex>
#include <vector>

namespace {
void check(CUptiResult status, const char* what) {
  if (status != CUPTI_SUCCESS) {
    const char* msg = nullptr;
    cuptiGetResultString(status, &msg);
    std::fprintf(stderr, "%s failed (%u) %s\n", what, unsigned(status), msg ? msg : "");
    std::exit(2);
  }
}
#define TRACE(call) check(call, #call)

FILE *out;
std::mutex lock;
std::vector<uint64_t> ticks;
std::size_t dropped;
bool registered;

void CUPTIAPI request(uint8_t **buffer, size_t *size, size_t *limit) {
  *size = 8 << 20;
  *buffer = static_cast<uint8_t *>(std::malloc(*size));
  if (!*buffer) std::abort();
  *limit = 0;
}
void CUPTIAPI complete(CUcontext ctx, uint32_t stream, uint8_t *buffer,
                       size_t, size_t used) {
  std::lock_guard<std::mutex> guard(lock);
  CUpti_Activity *record = nullptr;
  CUptiResult r;
  if (!used) { std::free(buffer); return; }
  while ((r = cuptiActivityGetNextRecord(buffer, used, &record)) == CUPTI_SUCCESS) {
    if (!out) continue;
    if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL ||
        record->kind == CUPTI_ACTIVITY_KIND_KERNEL) {
      const auto &k = *reinterpret_cast<CUpti_ActivityKernel9 *>(record);
      std::fprintf(out, "kernel,%u,%" PRIu64 ",%" PRIu64 ",0,%d,%d,%d,%u,%u,%s\n",
                   k.streamId, k.start, k.end, k.gridX, k.gridY, k.blockX,
                   k.registersPerThread, k.staticSharedMemory + k.dynamicSharedMemory, k.name);
    } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
      const auto &m = *reinterpret_cast<CUpti_ActivityMemcpy6 *>(record);
      std::fprintf(out, "copy,%u,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",,,,,,copy%u\n",
                   m.streamId, m.start, m.end, m.bytes, unsigned(m.copyKind));
    } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
      const auto &m = *reinterpret_cast<CUpti_ActivityMemset4 *>(record);
      std::fprintf(out, "set,%u,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",,,,,,memset\n",
                   m.streamId, m.start, m.end, m.bytes);
    }
  }
  if (r != CUPTI_ERROR_MAX_LIMIT_REACHED) { std::fprintf(stderr,"used %zu first %u\n",used,unsigned(*buffer)); TRACE(r); }
  size_t count = 0;
  TRACE(cuptiActivityGetNumDroppedRecords(ctx, stream, &count));
  dropped += count;
  std::free(buffer);
}
constexpr CUpti_ActivityKind kinds[] = {CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
  CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_MEMSET};
}

extern "C" void trace_begin(const char* path) {
  if (!registered) {
    TRACE(cuptiActivityRegisterCallbacks(request, complete));
    registered = true;
  }
  ticks.clear();
  ticks.reserve(1000);
  dropped = 0;
  out = std::fopen(path, "w");
  if (!out) std::abort();
  std::fprintf(out, "kind,stream,start,end,bytes,grid_x,grid_y,block_x,regs,shared,name\n");
  for (auto k : kinds) TRACE(cuptiActivityEnable(k));
}
extern "C" void trace_tick() {
  uint64_t stamp;
  TRACE(cuptiGetTimestamp(&stamp));
  ticks.push_back(stamp);
}
extern "C" void trace_end() {
  for (auto k : kinds) TRACE(cuptiActivityDisable(k));
  TRACE(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
  std::lock_guard<std::mutex> guard(lock);
  for (size_t i=1; i<ticks.size(); ++i)
    std::fprintf(out, "step,0,%" PRIu64 ",%" PRIu64 ",0,,,,,,%zu\n",
                 ticks[i-1], ticks[i], i-1);
  std::fclose(out);
  out = nullptr;
  if (dropped) {
    std::fprintf(stderr,"Lost %zu records\n", dropped);
    std::exit(3);
  }
}
