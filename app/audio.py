"""WAV 头校验、PCM 流式读取与混音。

约束：全部音频为 48 kHz、16 位、单声道 PCM WAV。混音 = 原声 + 口述，
相加后按 int16 范围限幅（饱和裁剪），原声其余采样与总长度保持不变。

为支持“落选录音不读 PCM”和固定上限的读入/相加缓冲区，这里把工作拆成两步：

1. :func:`inspect_wav` 只解析 RIFF/fmt/data 头，核对实际文件边界与声明的
   采样数，不读取 data 块内容；
2. :class:`PcmStream` / :func:`build_mix_wav` 在合成阶段按固定字节数分块
   读取原声与入选录音，并逐块相加、限幅、写入内存中的 WAV。
"""

import io
import struct
import sys
import wave
from dataclasses import dataclass
from typing import BinaryIO

import numpy as np

from . import (
    CHANNELS,
    IO_CHUNK_BYTES,
    SAMPLE_RATE,
    SAMPLE_WIDTH_BYTES,
)

_RIFF_HEADER_SIZE = 12
_CHUNK_HEADER_SIZE = 8
_PCM_FORMAT_TAG = 1
_MAX_HEADER_CHUNKS = 1024


class AudioFormatError(ValueError):
    """音频格式不符合 48kHz/16bit/单声道 PCM WAV 要求。"""


@dataclass(frozen=True)
class WavHeader:
    """一个已校验 WAV 的关键头信息（data 块位于文件中的绝对边界）。"""

    sample_rate: int
    channels: int
    sample_width: int
    data_offset: int
    data_bytes: int
    file_bytes: int

    @property
    def frame_size(self) -> int:
        return self.channels * self.sample_width

    @property
    def frames(self) -> int:
        """data 块声明的完整采样帧数。"""
        return self.data_bytes // self.frame_size


def _file_size_of(fp: BinaryIO) -> int:
    try:
        current = fp.tell()
        fp.seek(0, io.SEEK_END)
        size = fp.tell()
        fp.seek(current, io.SEEK_SET)
        return size
    except (OSError, AttributeError) as exc:
        raise AudioFormatError("无法读取音频文件大小（文件不可定位）") from exc


def _parse_fmt(fmt: bytes, label: str) -> tuple[int, int, int]:
    """校验 fmt 块前 16 字节，返回 (channels, sample_width, frame_size)。"""
    if len(fmt) < 16:
        raise AudioFormatError(f"{label} 的 fmt 块长度不足 16 字节：{len(fmt)}")
    (
        format_tag,
        channels,
        sample_rate,
        _byte_rate,  # 派生字段，不参与解码
        _block_align,  # 派生字段，不参与解码
        bits_per_sample,
    ) = struct.unpack_from("<HHLLHH", fmt, 0)

    if format_tag != _PCM_FORMAT_TAG:
        raise AudioFormatError(
            f"{label} 必须为未压缩 PCM（format tag {_PCM_FORMAT_TAG}），"
            f"实际 tag {format_tag}"
        )
    if channels != CHANNELS:
        raise AudioFormatError(f"{label} 必须为单声道，实际 {channels} 声道")
    if sample_rate != SAMPLE_RATE:
        raise AudioFormatError(
            f"{label} 采样率必须为 {SAMPLE_RATE} Hz，实际 {sample_rate} Hz"
        )
    if bits_per_sample != SAMPLE_WIDTH_BYTES * 8:
        raise AudioFormatError(
            f"{label} 必须为 16 位 PCM，实际 {bits_per_sample} 位"
        )

    sample_width = (bits_per_sample + 7) // 8
    # 帧大小按 声道数 × 采样字节数 计算（与标准库 wave 一致），
    # block align / byte rate 属派生字段，不影响 PCM 解码，这里不强制核对。
    return channels, sample_width, channels * sample_width


def inspect_wav(
    fp: BinaryIO,
    *,
    label: str = "音频",
    file_size: int | None = None,
) -> WavHeader:
    """只解析并校验 WAV 头，不读取 data 块的 PCM 内容。

    核对项：
    - RIFF/WAVE 结构、fmt 块格式（48 kHz / 16 位 / 单声道 / 未压缩 PCM）；
    - data 块声明的字节数不超过实际文件，且不大于 RIFF 声明范围；
    - data 块长度为完整帧的整数倍（即声明的采样数完整存在）。

    任一项不符抛 :class:`AudioFormatError`，调用方据此返回 400。
    """
    if file_size is None:
        file_size = _file_size_of(fp)
    if file_size < _RIFF_HEADER_SIZE:
        raise AudioFormatError(
            f"{label} 不是合法的 WAV 文件：仅 {file_size} 字节，不足 RIFF 头"
        )

    fp.seek(0)
    riff = fp.read(_RIFF_HEADER_SIZE)
    if len(riff) != _RIFF_HEADER_SIZE or riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
        raise AudioFormatError(f"{label} 不是合法的 RIFF/WAVE 文件")

    riff_size = struct.unpack_from("<I", riff, 4)[0]
    riff_end = 8 + riff_size
    if riff_end < _RIFF_HEADER_SIZE:
        raise AudioFormatError(f"{label} 的 RIFF 头长度 {riff_size} 不合法")

    # 与标准库 wave 一致：块扫描以 RIFF 头声明的末尾为界。若 RIFF 末尾超出
    # 实际文件，扫描仍受实际文件末尾限制；此时只有“声明的完整采样都在”才放行
    # （末尾缺的只能是填充字节），缺 data 内容则在下方的边界核对中报错。
    scan_end = min(riff_end, file_size)

    fmt: tuple[int, int, int] | None = None
    data: tuple[int, int] | None = None
    pos = _RIFF_HEADER_SIZE
    seen_chunks = 0

    while pos + _CHUNK_HEADER_SIZE <= scan_end:
        fp.seek(pos)
        chunk_header = fp.read(_CHUNK_HEADER_SIZE)
        if len(chunk_header) != _CHUNK_HEADER_SIZE:
            raise AudioFormatError(f"{label} 的块头在文件中被截断")
        chunk_id = chunk_header[:4]
        chunk_size = struct.unpack_from("<I", chunk_header, 4)[0]
        body_offset = pos + _CHUNK_HEADER_SIZE
        body_end = body_offset + chunk_size

        # 先与“实际文件边界”核对，再与“RIFF 声明边界”核对
        if body_end > file_size:
            raise AudioFormatError(
                f"{label} 缺少声明的完整数据：块 {chunk_id!r} 声明 "
                f"{chunk_size} 字节，实际只剩 "
                f"{max(0, file_size - body_offset)} 字节"
            )
        if body_end > riff_end:
            raise AudioFormatError(
                f"{label} 的块 {chunk_id!r} 越过 RIFF 头声明的文件边界"
            )

        if chunk_id == b"fmt ":
            if fmt is not None:
                raise AudioFormatError(f"{label} 含多个 fmt 块")
            if chunk_size < 16:
                raise AudioFormatError(
                    f"{label} 的 fmt 块长度不足 16 字节：{chunk_size}"
                )
            fp.seek(body_offset)
            fmt = _parse_fmt(fp.read(16), label)
        elif chunk_id == b"data":
            if fmt is None:
                raise AudioFormatError(f"{label} 的 data 块出现在 fmt 块之前")
            data = (body_offset, chunk_size)
            # 与 wave 模块一致：以第一个 data 块为音频数据，其后不再解析
            break

        # 奇数长度块带 1 字节对齐填充
        pos = body_end + (chunk_size & 1)
        seen_chunks += 1
        if seen_chunks > _MAX_HEADER_CHUNKS:
            raise AudioFormatError(
                f"{label} 的 WAV 块数超过上限 {_MAX_HEADER_CHUNKS}，拒绝解析"
            )

    if fmt is None:
        raise AudioFormatError(f"{label} 缺少 fmt 块")
    if data is None:
        raise AudioFormatError(f"{label} 缺少 data 块")

    channels, sample_width, frame_size = fmt
    data_offset, data_bytes = data
    if data_bytes % frame_size != 0:
        raise AudioFormatError(
            f"{label} 的 data 块长度 {data_bytes} 字节不是完整帧"
            f"（每帧 {frame_size} 字节），声明的采样数不完整"
        )

    return WavHeader(
        sample_rate=SAMPLE_RATE,
        channels=channels,
        sample_width=sample_width,
        data_offset=data_offset,
        data_bytes=data_bytes,
        file_bytes=file_size,
    )


class PcmStream:
    """从已校验 WAV 的 data 块顺序读取 int16 采样，单次读取量由调用方限定。"""

    def __init__(self, fp: BinaryIO, header: WavHeader, *, label: str = "音频"):
        self._fp = fp
        self.header = header
        self.label = label
        self._fp.seek(header.data_offset)
        self._remaining_frames = header.frames

    @property
    def remaining_frames(self) -> int:
        return self._remaining_frames

    def read_frames(self, count: int) -> np.ndarray:
        """读取最多 count 帧；返回 int16 一维数组（长度可能因文件尾而变短）。"""
        if count < 0:
            raise ValueError("count 不能为负")
        count = min(count, self._remaining_frames)
        if count == 0:
            return np.empty(0, dtype=np.int16)
        expected_bytes = count * self.header.frame_size
        raw = self._fp.read(expected_bytes)
        if len(raw) != expected_bytes:
            raise AudioFormatError(
                f"{self.label} 数据读取不足：需要 {expected_bytes} 字节，"
                f"实际读到 {len(raw)} 字节"
            )
        self._remaining_frames -= count
        samples = np.frombuffer(raw, dtype="<i2")
        if sys.byteorder != "little":
            samples = samples.astype(np.int16)
        return samples


def build_mix_wav(
    original: PcmStream,
    total_frames: int,
    overlays: list[tuple[int, PcmStream]],
    *,
    chunk_bytes: int = IO_CHUNK_BYTES,
) -> bytes:
    """把入选录音叠加到原声并按 int16 饱和限幅，返回内存中的 WAV 字节。

    - 原声与每条入选录音都只顺序读取一遍；
    - 单次读入与相加的缓冲区上限由 ``chunk_bytes`` 固定（默认
      :data:`app.IO_CHUNK_BYTES`），不会复制整条音轨；
    - 输出先写到内存 BytesIO，可继续驻留内存供下载；
    - 未叠加区域的采样与总长度保持原声不变。

    overlays 为按起点升序、互不重叠的 ``(start_sample, PcmStream)``。
    """
    if total_frames != original.header.frames:
        raise ValueError(
            f"原声长度不一致：期望 {total_frames} 帧，实际 {original.header.frames} 帧"
        )
    if chunk_bytes < SAMPLE_WIDTH_BYTES:
        chunk_bytes = SAMPLE_WIDTH_BYTES
    chunk_frames = max(1, chunk_bytes // SAMPLE_WIDTH_BYTES)

    ordered = sorted(overlays, key=lambda item: item[0])
    last_end = 0
    for start, stream in ordered:
        end = start + stream.header.frames
        if start < 0 or start < last_end or end > total_frames:
            raise ValueError(
                f"口述片段位置非法：start={start}, end={end}, 原声帧数={total_frames}"
            )
        last_end = end

    output = io.BytesIO()
    writer = wave.open(output, "wb")
    writer.setnchannels(CHANNELS)
    writer.setsampwidth(SAMPLE_WIDTH_BYTES)
    writer.setframerate(SAMPLE_RATE)
    writer.setnframes(total_frames)

    completed = False
    try:
        pos = 0
        while pos < total_frames:
            count = min(chunk_frames, total_frames - pos)
            original_chunk = original.read_frames(count)
            if original_chunk.size != count:
                raise AudioFormatError(
                    f"{original.label} 数据不足：块 [{pos}, {pos + count}) 未读满"
                )

            active = [
                (start, stream)
                for start, stream in ordered
                if start < pos + count
                and start + stream.header.frames > pos
            ]
            if not active:
                # 未叠加区域：按原样写出，保持原声采样不变
                writer.writeframesraw(original_chunk.tobytes())
            else:
                mixed = original_chunk.astype(np.int32)
                for start, stream in active:
                    piece_start = max(pos, start)
                    piece_end = min(pos + count, start + stream.header.frames)
                    piece_len = piece_end - piece_start
                    if piece_len <= 0:
                        continue
                    piece = stream.read_frames(piece_len)
                    if piece.size != piece_len:
                        raise AudioFormatError(
                            f"{stream.label} 数据不足：块内有 {piece_len} 帧未读满"
                        )
                    # int32 += int16 原地相加，不额外复制整个片段
                    mixed[piece_start - pos : piece_end - pos] += piece
                # 逐块饱和限幅；逐采样结果与整段一次限幅完全相同
                np.clip(mixed, -32768, 32767, out=mixed)
                writer.writeframesraw(mixed.astype(np.int16).tobytes())

            pos += count

        writer.close()
        completed = True
    finally:
        if not completed:
            # 写出失败：关闭并丢弃半成品，不返回任何可下载内容
            try:
                writer.close()
            except Exception:
                pass

    if original.remaining_frames != 0:
        raise AudioFormatError(f"{original.label} 未完整读取")
    for _start, stream in ordered:
        if stream.remaining_frames != 0:
            raise AudioFormatError(f"{stream.label} 未完整读取")

    return output.getvalue()


def read_wav(data: bytes, *, label: str = "音频") -> np.ndarray:
    """读取 WAV 字节并校验格式，返回 int16 一维数组（兼容旧接口）。"""
    fp = io.BytesIO(data)
    header = inspect_wav(fp, label=label, file_size=len(data))
    fp.seek(header.data_offset)
    frames = fp.read(header.data_bytes)
    if len(frames) != header.data_bytes:
        raise AudioFormatError(
            f"{label} 数据长度 {len(frames)} 与帧头声明 {header.data_bytes} 不一致"
        )
    samples = np.frombuffer(frames, dtype="<i2")
    if sys.byteorder != "little":
        samples = samples.astype(np.int16)
    return np.ascontiguousarray(samples, dtype=np.int16)


def write_wav(samples: np.ndarray) -> bytes:
    """将 int16 一维数组写成 48kHz/16bit/单声道 PCM WAV（兼容旧接口）。"""
    if samples.dtype != np.int16:
        raise ValueError("write_wav 仅接受 int16 数组")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH_BYTES)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(samples.tobytes())
    return buffer.getvalue()


def mix(
    original: np.ndarray,
    overlays: list[tuple[int, np.ndarray]],
) -> np.ndarray:
    """把口述片段叠加到原声上并限幅（兼容旧接口，整段数组版本）。

    新的上传接口使用 :func:`build_mix_wav` 分块处理，不分配整段 int32 副本。
    """
    mixed = original.astype(np.int32, copy=True)
    for start, clip in overlays:
        end = start + clip.size
        if start < 0 or end > mixed.size:
            raise ValueError(
                f"口述片段越界：start={start}, end={end}, 原声长度={mixed.size}"
            )
        mixed[start:end] += clip.astype(np.int32)
    np.clip(mixed, -32768, 32767, out=mixed)
    return mixed.astype(np.int16, copy=False)
