"""口述影像混音服务 (audio description mixing service)."""

SAMPLE_RATE = 48000
SAMPLE_WIDTH_BYTES = 2
CHANNELS = 1
MS_PER_SECOND = 1000
SAMPLES_PER_MS = SAMPLE_RATE // MS_PER_SECOND  # 48
MAX_NARRATIONS = 32

# 单次 PCM 读取 / 相加缓冲区的固定上限（字节）。按整帧对齐使用，
# 端点处的混音不会一次读入整条音轨，也不会为整条音轨额外复制 int32 副本。
IO_CHUNK_BYTES = 128 * 1024
