"""FastAPI 应用：上传原声、对白时段与口述录音，求解并生成混音 WAV。"""

import json
import time
import uuid
from dataclasses import dataclass
from typing import BinaryIO

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from . import MAX_NARRATIONS, SAMPLE_RATE
from .audio import (
    AudioFormatError,
    PcmStream,
    WavHeader,
    build_mix_wav,
    inspect_wav,
)
from .jobs import Job, JobStore
from .schemas import Plan
from .solver import (
    Clip,
    NoFeasibleScheduleError,
    ms_to_samples,
    solve,
)

app = FastAPI(
    title="口述影像声轨混音服务",
    description=(
        "上传 48kHz/16bit/单声道 PCM 原声 WAV、对白时段与最多 32 条口述"
        "（每条含长/短两版录音），服务自动选择版本与位置，使长版保留最多，"
        "输出混音 WAV 与排程清单。排不下全部口述时返回 422 且不生成混音。"
    ),
    version="1.0.0",
)

job_store = JobStore()


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(request, exc: RequestValidationError):
    # 表单/文件层面的请求格式问题统一为 400；业务无解仍由路由显式返回 422
    return JSONResponse(
        status_code=400,
        content={"error": "invalid_request", "detail": exc.errors()},
    )


class BadRequest(HTTPException):
    def __init__(self, detail: str):
        super().__init__(status_code=400, detail=detail)


def _load_plan(plan_raw: str) -> Plan:
    try:
        payload = json.loads(plan_raw)
    except json.JSONDecodeError as exc:
        raise BadRequest(f"plan 不是合法 JSON：{exc}") from exc
    if not isinstance(payload, dict):
        raise BadRequest("plan 必须是 JSON 对象")
    try:
        return Plan.model_validate(payload)
    except ValueError as exc:
        # pydantic 校验错误统一转 400，附带字段信息
        raise BadRequest(f"plan 内容不合法：{exc}") from exc


async def _inspect_upload(file: UploadFile, label: str) -> WavHeader:
    """在后台线程中解析并校验一个上传 WAV 的头（不读取 PCM 数据）。"""
    if file.size == 0:
        raise BadRequest(f"{label} 为空文件")
    try:
        # 传入已知大小，让文件边界核对基于 multipart 解析器记录的字节数
        return await run_in_threadpool(
            inspect_wav, file.file, label=label, file_size=file.size
        )
    except AudioFormatError as exc:
        raise BadRequest(str(exc)) from exc


@dataclass
class _Recording:
    """一条已通过头校验的上传录音（保留临时文件，合成时才读 PCM）。"""

    fp: BinaryIO
    header: WavHeader
    label: str


def _render_mix(
    original_fp: BinaryIO,
    original_header: WavHeader,
    overlay_sources: list[tuple[int, _Recording]],
) -> bytes:
    """在后台线程中分块读取原声与入选录音，合成并返回 WAV 字节。

    传入的都是 multipart 解析得到的临时文件；这里在合成前 seek 到 data 块
    起点，之后只顺序读取。未入选的录音不会出现在 ``overlay_sources`` 中，
    它们的 PCM 数据从头到尾不会被读取。
    """
    original = PcmStream(original_fp, original_header, label="原声 WAV")
    overlays = [
        (start, PcmStream(rec.fp, rec.header, label=rec.label))
        for start, rec in overlay_sources
    ]
    return build_mix_wav(original, original_header.frames, overlays)


@app.post(
    "/api/mix",
    summary="上传素材并生成口述影像混音",
    status_code=201,
    response_description="排程成功，返回任务 id、长/短版计数、清单与下载地址",
    responses={
        400: {
            "description": (
                "请求或素材不合法：plan 非法、文件数不匹配、WAV 头不是 "
                "48kHz/16bit/单声道未压缩 PCM、文件被截断（含落选录音）等"
            )
        },
        422: {
            "description": (
                "请求合法但排程无解；不会生成混音，也不会创建任务"
            )
        },
        500: {
            "description": (
                "混音写出失败；不会创建任务，不会留下半成品可下载内容"
            )
        },
    },
)
async def create_mix(
    plan: str = Form(
        ...,
        description=(
            "JSON 字符串：{\"dialogue\": [{\"start_ms\", \"end_ms\"}], "
            "\"narrations\": [{\"id\", \"window_start_ms\", \"window_end_ms\"}]}，"
            "口述顺序即数组顺序，最多 32 条，时段为毫秒半开区间 [start, end)"
        ),
    ),
    original: UploadFile = File(..., description="原声 WAV（48kHz/16bit/单声道 PCM）"),
    long_files: list[UploadFile] = File(
        ..., description="各条口述的长版录音 WAV，文件名顺序与 narrations 序号对应"
    ),
    short_files: list[UploadFile] = File(
        ..., description="各条口述的短版录音 WAV，文件名顺序与 narrations 序号对应"
    ),
) -> dict:
    spec = _load_plan(plan)
    n = len(spec.narrations)
    if len(long_files) != n or len(short_files) != n:
        raise BadRequest(
            f"口述 {n} 条，但上传长版 {len(long_files)} 个、短版 {len(short_files)} 个，"
            "数量必须与 narrations 一一对应"
        )

    # 第一步：只核对所有 WAV 的文件头与实际数据边界（含落选录音）。
    # 这一步不读取任何 PCM 采样，也就能在排程前拒绝格式不符/数据不完整的文件。
    original_header = await _inspect_upload(original, "原声 WAV")
    total_length = original_header.frames

    long_recs: list[_Recording] = []
    short_recs: list[_Recording] = []
    for i, narration in enumerate(spec.narrations, start=1):
        long_recs.append(
            _Recording(
                fp=long_files[i - 1].file,
                header=await _inspect_upload(long_files[i - 1], f"第 {i} 条口述长版"),
                label=f"第 {i} 条口述长版",
            )
        )
        short_recs.append(
            _Recording(
                fp=short_files[i - 1].file,
                header=await _inspect_upload(short_files[i - 1], f"第 {i} 条口述短版"),
                label=f"第 {i} 条口述短版",
            )
        )

    # 第二步：用头里声明的采样数建排程输入（不再触碰 PCM）。
    clips: list[Clip] = []
    for i, narration in enumerate(spec.narrations, start=1):
        long_frames = long_recs[i - 1].header.frames
        short_frames = short_recs[i - 1].header.frames

        w_start = ms_to_samples(narration.window_start_ms)
        w_end = ms_to_samples(narration.window_end_ms)
        if w_end > total_length:
            raise BadRequest(
                f"第 {i} 条口述（id={narration.id!r}）窗口终点 "
                f"{narration.window_end_ms}ms 超出原声长度 "
                f"{total_length * 1000 // SAMPLE_RATE}ms（{total_length} 采样）"
            )
        if long_frames > w_end - w_start and short_frames > w_end - w_start:
            raise BadRequest(
                f"第 {i} 条口述（id={narration.id!r}）的窗口只有 "
                f"{w_end - w_start} 采样，短版录音却有 {short_frames} 采样，"
                "任何版本都无法完整放入"
            )
        clips.append(
            Clip(
                id=narration.id,
                window_start=w_start,
                window_end=w_end,
                long_samples=long_frames,
                short_samples=short_frames,
            )
        )

    dialogue = [(d.start_ms, d.end_ms) for d in spec.dialogue]
    for j, (d_start, d_end) in enumerate(dialogue, start=1):
        if ms_to_samples(d_end) > total_length:
            raise BadRequest(
                f"第 {j} 个对白时段终点 {d_end}ms 超出原声长度 "
                f"{total_length * 1000 // SAMPLE_RATE}ms"
            )

    try:
        scheduled = solve(clips, dialogue)
    except NoFeasibleScheduleError as exc:
        # 无解：不生成任何混音/任务
        raise HTTPException(
            status_code=422,
            detail={
                "error": "no_feasible_schedule",
                "message": str(exc),
                "failed_narration_index": exc.narration_index,
                "failed_narration_id": exc.narration_id,
                "reason": exc.reason,
            },
        ) from exc

    # 第三步：只为入选版本创建 PCM 读取流；落选录音的 data 块始终不读。
    overlay_sources = [
        (
            item.start_sample,
            long_recs[item.index - 1]
            if item.version == "long"
            else short_recs[item.index - 1],
        )
        for item in scheduled
    ]
    try:
        mix_bytes = await run_in_threadpool(
            _render_mix, original.file, original_header, overlay_sources
        )
    except AudioFormatError as exc:
        # 头校验已通过，但合成时读到不完整数据：仍按请求不合法处理
        raise BadRequest(str(exc)) from exc
    except Exception as exc:
        # 成品写出失败：不建任务，避免留下不可下载或半成品的条目
        raise HTTPException(
            status_code=500,
            detail={"error": "mix_generation_failed", "message": str(exc)},
        ) from exc

    manifest_entries = [
        {
            "index": item.index,
            "id": item.id,
            "selected_version": item.version,
            "start_sample": item.start_sample,
            "end_sample": item.end_sample,
            "duration_samples": item.duration_samples,
            "start_ms": item.start_sample * 1000 // SAMPLE_RATE,
            "end_ms": item.end_sample * 1000 // SAMPLE_RATE,
            "window_start_ms": spec.narrations[item.index - 1].window_start_ms,
            "window_end_ms": spec.narrations[item.index - 1].window_end_ms,
        }
        for item in scheduled
    ]
    long_count = sum(1 for item in scheduled if item.version == "long")
    manifest = {
        "sample_rate_hz": SAMPLE_RATE,
        "sample_width_bits": 16,
        "channels": 1,
        "total_samples": total_length,
        "total_ms": total_length * 1000 // SAMPLE_RATE,
        "dialogue_ms": [
            {"start_ms": s, "end_ms": e} for s, e in dialogue
        ],
        "narration_count": n,
        "long_version_count": long_count,
        "short_version_count": n - long_count,
        "items": manifest_entries,
    }

    job = Job(
        job_id=uuid.uuid4().hex,
        created_at=time.time(),
        mix_wav=mix_bytes,
        manifest=manifest,
    )
    job_store.put(job)
    return {
        "job_id": job.job_id,
        "status": "solved",
        "long_version_count": long_count,
        "short_version_count": n - long_count,
        "total_narrations": n,
        "manifest": manifest,
        "download_url": f"/api/jobs/{job.job_id}/mix.wav",
        "manifest_url": f"/api/jobs/{job.job_id}/manifest",
    }


@app.get("/api/jobs/{job_id}", summary="查询任务摘要与清单")
async def get_job(job_id: str) -> dict:
    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="任务不存在或已过期")
    return {
        "job_id": job.job_id,
        "created_at": job.created_at,
        "manifest": job.manifest,
        "download_url": f"/api/jobs/{job.job_id}/mix.wav",
        "manifest_url": f"/api/jobs/{job.job_id}/manifest",
    }


@app.get("/api/jobs/{job_id}/manifest", summary="下载排程清单 JSON")
async def get_manifest(job_id: str):
    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="任务不存在或已过期")
    return JSONResponse(job.manifest)


@app.get("/api/jobs/{job_id}/mix.wav", summary="下载混音 WAV")
async def get_mix(job_id: str):
    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="任务不存在或已过期")
    return Response(
        content=job.mix_wav,
        media_type="audio/wav",
        headers={
            "Content-Disposition": f'attachment; filename="mix_{job_id}.wav"',
            "Content-Length": str(len(job.mix_wav)),
        },
    )


@app.delete("/api/jobs/{job_id}", summary="删除任务")
async def delete_job(job_id: str) -> dict:
    if not job_store.delete(job_id):
        raise HTTPException(status_code=404, detail="任务不存在或已过期")
    return {"job_id": job_id, "deleted": True}


@app.get("/health", summary="健康检查")
async def health() -> dict:
    return {"status": "ok", "sample_rate_hz": SAMPLE_RATE, "max_narrations": MAX_NARRATIONS}
