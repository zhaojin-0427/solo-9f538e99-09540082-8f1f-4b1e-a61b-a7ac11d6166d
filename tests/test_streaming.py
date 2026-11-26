"""流式混音与 WAV 头/边界校验的专项测试。

覆盖：
- 仅凭文件头校验（不读 data 块 PCM）即可发现格式不符 / 数据不完整；
- 落选录音从不创建 PCM 流、从不读取采样；
- 原声与入选录音都只读一遍，单次读取量有固定上限；
- 叠加区跨分块边界时，限幅与整段一次性处理结果逐采样一致；
- 成品写出失败时不创建任务。
"""

import io
import json
import struct
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app import IO_CHUNK_BYTES
from app.audio import (
    AudioFormatError,
    PcmStream,
    WavHeader,
    build_mix_wav,
    inspect_wav,
    mix,
)
from app.main import app, job_store
from tests.wavtools import SR, make_wav, parse_wav

CHUNK_FRAMES = IO_CHUNK_BYTES // 2


# --------------------------------------------------------------------------- #
# 构造畸形 / 截断 WAV
# --------------------------------------------------------------------------- #


def _raw_wav(
    *,
    data: bytes,
    data_size: int | None = None,
    channels: int = 1,
    sample_rate: int = SR,
    bits: int = 16,
    format_tag: int = 1,
    riff_size: int | None = None,
    extra_chunks: bytes = b"",
) -> bytes:
    """手工拼 WAV，允许声明大小与实际内容不一致。"""
    block_align = channels * bits // 8
    fmt = struct.pack(
        "<HHLLHH",
        format_tag,
        channels,
        sample_rate,
        sample_rate * block_align,
        block_align,
        bits,
    )
    body = b"WAVE" + b"fmt " + struct.pack("<L", len(fmt)) + fmt
    body += extra_chunks
    declared = len(data) if data_size is None else data_size
    body += b"data" + struct.pack("<L", declared) + data
    body += b"\x00" * (len(data) % 2)
    return b"RIFF" + struct.pack("<L", len(body) if riff_size is None else riff_size) + body


class _CountingFile(io.BytesIO):
    """记录累计 read() 返回字节数。"""

    def __init__(self, data: bytes):
        super().__init__(data)
        self.bytes_read = 0
        self.max_read = 0

    def read(self, size=-1):
        chunk = super().read(size)
        self.bytes_read += len(chunk)
        self.max_read = max(self.max_read, len(chunk))
        return chunk


# --------------------------------------------------------------------------- #
# 头校验：不读 PCM
# --------------------------------------------------------------------------- #


def test_inspect_wav_reads_header_only_not_pcm():
    payload = np.zeros(SR * 10, dtype=np.int16)  # 10 秒 = 960000 字节 data
    data = make_wav(payload)
    counter = _CountingFile(data)

    header = inspect_wav(counter, label="原声", file_size=len(data))

    assert header.frames == payload.size
    assert header.data_offset + header.data_bytes <= len(data)
    # 只读了 RIFF/fmt/data 头，远小于 data 块
    assert counter.bytes_read < 256
    assert counter.max_read <= 16  # 逐块读头，每块不超过 fmt 的 16 字节


def test_inspect_wav_accepts_clean_wav_and_skips_unknown_chunks():
    data = make_wav(np.arange(100, dtype=np.int16))
    header = inspect_wav(io.BytesIO(data), file_size=len(data))
    assert header.frames == 100

    # 在 fmt 与 data 之间放一个奇数长度的未知块（带 1 字节填充）
    with_chunk = _raw_wav(
        data=np.arange(100, dtype=np.int16).tobytes(),
        extra_chunks=b"LIST" + struct.pack("<L", 3) + b"abc\x00",
    )
    header2 = inspect_wav(io.BytesIO(with_chunk), file_size=len(with_chunk))
    assert header2.frames == 100


def test_inspect_wav_tolerates_container_length_mismatch_when_data_complete():
    """RIFF 容器长度写得比实际文件大（常见的流式写 WAV 遗留），
    只要 data 块声明的采样完整存在，就应接受。"""
    payload = np.arange(100, dtype=np.int16).tobytes()
    data = _raw_wav(data=payload, riff_size=99999)
    assert len(data) < 99999
    header = inspect_wav(io.BytesIO(data), file_size=len(data))
    assert header.frames == 100

    # 但 data 块本身声明得比文件大时仍然拒绝
    truncated = _raw_wav(data=payload, data_size=len(payload) + 40)
    with pytest.raises(AudioFormatError):
        inspect_wav(io.BytesIO(truncated), file_size=len(truncated))


@pytest.mark.parametrize(
    ("name", "data", "needle"),
    [
        (
            "声明的数据比实际文件多",
            _raw_wav(data=np.zeros(20, np.int16).tobytes(), data_size=4000),
            "缺少声明的完整数据",
        ),
        (
            "data 块不是完整帧",
            _raw_wav(data=b"\x00" * 21, data_size=21),
            "不是完整帧",
        ),
        (
            "data 块越过 RIFF 声明范围",
            _raw_wav(data=np.zeros(20, np.int16).tobytes(), riff_size=52),
            "越过 RIFF 头声明的文件边界",
        ),
        (
            "缺少 fmt 块",
            b"RIFF" + struct.pack("<L", 4) + b"WAVE",
            "缺少 fmt 块",
        ),
        (
            "非 PCM 格式",
            _raw_wav(data=np.zeros(20, np.int16).tobytes(), format_tag=3),
            "未压缩 PCM",
        ),
        (
            "立体声",
            _raw_wav(data=np.zeros(40, np.int16).tobytes(), channels=2),
            "单声道",
        ),
        (
            "44.1kHz",
            _raw_wav(data=np.zeros(20, np.int16).tobytes(), sample_rate=44100),
            "48000",
        ),
        (
            "8 位",
            _raw_wav(data=b"\x00" * 20, bits=8),
            "16 位",
        ),
        (
            "非 WAV",
            b"not a wav file at all",
            "RIFF/WAVE",
        ),
        (
            "空文件",
            b"",
            "不足 RIFF 头",
        ),
    ],
)
def test_inspect_wav_rejects_bad_or_truncated(name, data, needle):
    with pytest.raises(AudioFormatError) as exc:
        inspect_wav(io.BytesIO(data), label=name, file_size=len(data))
    assert needle in str(exc.value)


# --------------------------------------------------------------------------- #
# 流式读取上限与跨块一致性
# --------------------------------------------------------------------------- #


def test_build_mix_wav_reads_bounded_chunks_and_matches_reference():
    rng = np.random.default_rng(11)
    total = 5000
    original = rng.integers(-20000, 20000, total, dtype=np.int16)

    clip_a = rng.integers(-20000, 20000, 1234, dtype=np.int16)
    clip_b = rng.integers(-20000, 20000, 777, dtype=np.int16)
    head = np.full(300, 32000, dtype=np.int16)  # 用于触发正饱和
    tail = np.full(300, -32000, dtype=np.int16)  # 用于触发负饱和

    # 起点故意不与任何块边界对齐，跨越多个分块
    overlays = [(601, clip_a), (601 + 1234, clip_b), (3000, head), (4000, tail)]

    original_stream = _stream_of(original)
    overlay_streams = [(start, _stream_of(clip)) for start, clip in overlays]

    chunk_bytes = 14  # 7 帧/块，远小于任何片段
    mixed_bytes = build_mix_wav(
        original_stream,
        total,
        overlay_streams,
        chunk_bytes=chunk_bytes,
    )
    mixed = parse_wav(mixed_bytes)

    reference = mix(
        original,
        [(start, clip) for start, clip in overlays],
    )
    np.testing.assert_array_equal(mixed, reference)
    assert mixed.size == total


def test_stream_reads_never_exceed_chunk_limit():
    rng = np.random.default_rng(3)
    original = rng.integers(-1000, 1000, 1000, dtype=np.int16)
    clip = rng.integers(-1000, 1000, 700, dtype=np.int16)

    reads: list[tuple[str, int]] = []

    class SpyStream(PcmStream):
        def read_frames(self, count):
            reads.append((self.label, count))
            return super().read_frames(count)

    original_stream = SpyStream(
        io.BytesIO(original.tobytes()), _raw_header(original), label="原声"
    )
    clip_stream = SpyStream(
        io.BytesIO(clip.tobytes()), _raw_header(clip), label="口述"
    )
    chunk_bytes = 10  # 5 帧/块
    build_mix_wav(
        original_stream,
        original.size,
        [(123, clip_stream)],
        chunk_bytes=chunk_bytes,
    )

    assert reads, "应当有分块读取"
    assert all(count <= chunk_bytes // 2 for _label, count in reads)
    assert sum(c for label, c in reads if label == "原声") == original.size
    # 只读片段覆盖到的部分，且恰好等于片段长度
    assert sum(c for label, c in reads if label == "口述") == clip.size


def test_integration_cross_chunk_clipping_at_frame_boundary():
    """默认 128KiB 分块下，跨块边界的叠加仍逐采样正确限幅。"""
    total_frames = SR * 2  # 96000 帧，块边界在 65536 帧
    original = np.full(total_frames, 30000, dtype=np.int16)

    # 叠加 [60000, 72000) 帧 = [1250, 1500)ms，跨过 65536 帧块边界
    start_frame, length_frames = 60000, 12000
    assert start_frame < CHUNK_FRAMES < start_frame + length_frames
    long_wav = make_wav(np.full(length_frames, 10000, dtype=np.int16))
    short_wav = make_wav(np.full(SR // 20, 1, dtype=np.int16))

    narrations = [{"id": "n1", "window_start_ms": 1250, "window_end_ms": 2000}]
    resp = _upload(make_wav(original), narrations, [long_wav], [short_wav])
    assert resp.status_code == 201, resp.text
    body = resp.json()
    item = body["manifest"]["items"][0]
    assert item["selected_version"] == "long"
    assert item["start_sample"] == start_frame
    assert body["manifest"]["total_samples"] == total_frames

    mixed = parse_wav(
        TestClient(app).get(f"/api/jobs/{body['job_id']}/mix.wav").content
    )
    assert mixed.size == total_frames
    # 叠加区内正饱和，区外保持原声
    np.testing.assert_array_equal(
        mixed[start_frame : start_frame + length_frames], 32767
    )
    np.testing.assert_array_equal(mixed[:start_frame], original[:start_frame])
    np.testing.assert_array_equal(
        mixed[start_frame + length_frames :], original[start_frame + length_frames :]
    )


def _header_of(samples: np.ndarray):
    data = make_wav(samples)
    return inspect_wav(io.BytesIO(data), file_size=len(data))


def _raw_header(samples: np.ndarray) -> WavHeader:
    """裸 PCM 数组的合成头（data 从偏移 0 开始）。"""
    return WavHeader(
        sample_rate=SR,
        channels=1,
        sample_width=2,
        data_offset=0,
        data_bytes=samples.size * 2,
        file_bytes=samples.size * 2,
    )


def _stream_of(samples: np.ndarray, *, label="音频") -> PcmStream:
    """把裸 PCM 数组包装成流（data 从 0 开始），用于单元级分块测试。"""
    raw = samples.astype("<i2", copy=False).tobytes()
    return PcmStream(io.BytesIO(raw), _raw_header(samples), label=label)


# --------------------------------------------------------------------------- #
# 落选录音跳过 PCM
# --------------------------------------------------------------------------- #


class _InstanceSpy(PcmStream):
    """记录所有被创建的 PCM 流与其读取量。"""

    created: list["_InstanceSpy"] = []

    def __init__(self, fp, header, *, label="音频"):
        super().__init__(fp, header, label=label)
        self.reads: list[int] = []
        _InstanceSpy.created.append(self)

    def read_frames(self, count):
        self.reads.append(count)
        return super().read_frames(count)


def _upload(original, narrations, longs, shorts, dialogue=None):
    files = []
    for wav in longs:
        files.append(("long_files", ("long.wav", wav, "audio/wav")))
    for wav in shorts:
        files.append(("short_files", ("short.wav", wav, "audio/wav")))
    files.append(("original", ("original.wav", original, "audio/wav")))
    plan = json.dumps(
        {"dialogue": dialogue or [], "narrations": narrations}, ensure_ascii=False
    )
    return TestClient(app).post(
        "/api/mix", data={"plan": plan}, files=files, follow_redirects=False
    )


def test_losing_recordings_never_read_pcm(monkeypatch):
    _InstanceSpy.created = []
    monkeypatch.setattr(main_module, "PcmStream", _InstanceSpy)

    original = np.zeros(SR * 4000 // 1000, dtype=np.int16)
    narrations = [
        {"id": f"n{i}", "window_start_ms": 0, "window_end_ms": 3000}
        for i in range(1, 4)
    ]
    longs = [make_wav(np.full(SR * 1200 // 1000, 1000, np.int16)) for _ in range(3)]
    shorts = [make_wav(np.full(SR * 700 // 1000, 500, np.int16)) for _ in range(3)]

    resp = _upload(make_wav(original), narrations, longs, shorts)
    assert resp.status_code == 201, resp.text
    manifest = resp.json()["manifest"]
    assert manifest["long_version_count"] == 1

    selected_labels = {
        f"第 {it['index']} 条口述" + ("长版" if it["selected_version"] == "long" else "短版")
        for it in manifest["items"]
    }
    created_labels = {stream.label for stream in _InstanceSpy.created}
    assert created_labels == {"原声 WAV"} | selected_labels

    # 落选版本（例如未被选中的长版 / 短版）从未创建流，更未读取 PCM
    unselected_labels = {
        f"第 {i} 条口述" + ("短版" if it["selected_version"] == "long" else "长版")
        for i, it in zip(range(1, 4), manifest["items"])
    }
    assert unselected_labels and created_labels.isdisjoint(unselected_labels)

    # 每个创建的流读取的帧数恰好等于它被用到的长度，且单次不超上限
    for stream in _InstanceSpy.created:
        assert stream.reads, f"{stream.label} 应被读取"
        assert all(n <= CHUNK_FRAMES for n in stream.reads)
    by_label = {stream.label: sum(stream.reads) for stream in _InstanceSpy.created}
    assert by_label["原声 WAV"] == original.size
    for it in manifest["items"]:
        label = f"第 {it['index']} 条口述" + (
            "长版" if it["selected_version"] == "long" else "短版"
        )
        assert by_label[label] == it["duration_samples"]


def test_truncated_losing_recording_still_returns_400(monkeypatch):
    """即使这条录音最终会落选，缺少声明采样也必须在排程前被拒绝。"""
    _InstanceSpy.created = []
    monkeypatch.setattr(main_module, "PcmStream", _InstanceSpy)

    original = np.zeros(SR, dtype=np.int16)  # 1000ms
    narrations = [
        {"id": "a", "window_start_ms": 0, "window_end_ms": 1000},
        {"id": "b", "window_start_ms": 0, "window_end_ms": 1000},
    ]
    long_a = make_wav(np.full(SR // 2, 10, np.int16))
    short_a = make_wav(np.full(SR // 4, 5, np.int16))
    # b 无论如何都放不下，必然落选；但它的长版文件被截断
    truncated_long_b = make_wav(np.full(SR // 2, 10, np.int16))[:-100]
    short_b = make_wav(np.full(SR // 4, 5, np.int16))

    resp = _upload(
        make_wav(original), narrations, [long_a, truncated_long_b], [short_a, short_b]
    )
    assert resp.status_code == 400, resp.text
    assert "第 2 条口述长版" in resp.text
    assert _InstanceSpy.created == []  # 头校验阶段未读取任何 PCM


def test_bad_format_on_losing_recording_returns_400():
    original = np.zeros(SR, dtype=np.int16)
    narrations = [
        {"id": "a", "window_start_ms": 0, "window_end_ms": 1000},
        {"id": "b", "window_start_ms": 0, "window_end_ms": 1000},
    ]
    good = make_wav(np.full(SR // 2, 10, np.int16))
    stereo = _raw_wav(data=np.zeros(SR // 2 * 2, np.int16).tobytes(), channels=2)

    resp = _upload(make_wav(original), narrations, [good, stereo], [good, good])
    assert resp.status_code == 400
    assert "第 2 条口述长版" in resp.text
    assert "单声道" in resp.text


# --------------------------------------------------------------------------- #
# 无解 / 写出失败都不建任务
# --------------------------------------------------------------------------- #


def _job_count() -> int:
    with job_store._lock:
        return len(job_store._jobs)


def test_no_solution_creates_no_job():
    before = _job_count()
    original = np.zeros(SR * 2, dtype=np.int16)
    narrations = [{"id": "n1", "window_start_ms": 0, "window_end_ms": 500}]
    long_wav = make_wav(np.full(SR // 10, 10, np.int16))  # 100ms
    short_wav = make_wav(np.full(SR // 10, 10, np.int16))
    # 对白 [0,500) 占满整个窗口，长短两版都无处可放
    resp = _upload(
        make_wav(original),
        narrations,
        [long_wav],
        [short_wav],
        dialogue=[{"start_ms": 0, "end_ms": 500}],
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["error"] == "no_feasible_schedule"
    assert _job_count() == before


def test_mix_write_failure_creates_no_job(monkeypatch):
    before = _job_count()

    def boom(*args, **kwargs):
        raise OSError("磁盘写入失败（模拟）")

    monkeypatch.setattr(main_module, "_render_mix", boom)

    original = np.zeros(SR, dtype=np.int16)
    narrations = [{"id": "n1", "window_start_ms": 0, "window_end_ms": 500}]
    wav = make_wav(np.full(SR // 10, 10, np.int16))
    resp = _upload(make_wav(original), narrations, [wav], [wav])

    assert resp.status_code == 500
    assert resp.json()["detail"]["error"] == "mix_generation_failed"
    assert _job_count() == before


def test_partial_write_failure_discards_output(monkeypatch):
    """写入中途失败时抛错而不是返回半成品 WAV。"""
    original = np.zeros(100, dtype=np.int16)
    clip = np.ones(20, dtype=np.int16)

    real_writeframesraw = wave.Wave_write.writeframesraw
    calls = {"n": 0}

    def failing_write(self, data):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("模拟写入失败")
        return real_writeframesraw(self, data)

    monkeypatch.setattr(wave.Wave_write, "writeframesraw", failing_write)

    with pytest.raises(OSError):
        build_mix_wav(
            _stream_of(original),
            100,
            [(10, _stream_of(clip))],
            chunk_bytes=2,
        )
