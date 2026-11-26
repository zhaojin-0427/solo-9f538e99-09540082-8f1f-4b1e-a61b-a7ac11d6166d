# 口述影像声轨混音服务

为展映影片制作口述影像（Audio Description）声轨的 HTTP 服务。上传原声 WAV、
对白时段与最多 32 条口述（每条含长、短两版录音和一个可播时段），服务自动为
每条口述选择一个版本并安排播放位置，在**全部口述都能完整播放**的前提下
**最大化长版保留数量**，输出混音 WAV 与排程清单。

- Web 框架：FastAPI（交互式文档 `/docs`，可直接在页面上传文件）
- 音频：48 kHz / 16 位 / 单声道 PCM WAV，`numpy` 做 int32 求和 + 饱和限幅
- 排程：动态规划，O(n²)，n ≤ 32
- 部署：Docker Compose

## 约束与规则

1. 所有时段以**毫秒**给出，半开区间 `[start, end)`（含起点、不含终点）。
2. 每条口述必须二选一（长版或短版），在自己的可播窗口内**连续完整**播放。
3. 口述按上传顺序**依次**播放，彼此不能重叠；也不能与任何对白时段重叠
   （端点相等允许，因为区间半开）。
4. 混音 = 原声采样 + 口述采样，相加后按 int16 饱和限幅（-32768 / 32767），
   不发生回绕；原声未叠加区域的采样与总长度保持不变。限幅逐采样进行，
   与一次整段限幅结果相同，与分块边界无关。
5. 若任意一条口述在任何版本组合下都排不下，返回 `422` 且**不生成混音、不建任务**。
   成品写出失败返回 `500`，同样**不建任务**。
6. 毫秒与采样在 48 kHz 下为固定整数比（1 ms = 48 采样），全程整数无损换算。
7. 上传的每个 WAV（**含最终会落选的录音**）都必须先通过文件头与实际数据
   边界核对：格式不符、或缺少声明长度的完整采样（文件被截断）一律 `400`。

## 处理流程与内存

`POST /api/mix` 分三步，详见 `app/audio.py` 与 `app/main.py`：

1. **只读文件头**：对原声与所有长短版录音（2n + 1 个文件）解析 RIFF/fmt/data
   头，核对 48 kHz / 16 bit / 单声道 / 未压缩 PCM，并把 data 块声明长度与
   实际文件末尾、RIFF 声明边界、整帧对齐逐项比对。此步**不读取任何 PCM**，
   所以落选录音的问题也会在排程前暴露为 `400`。
2. **排程**：用头里声明的采样数构造求解输入，规则与求解器完全不变
   （见下节）。
3. **合成**：只为入选版本创建 PCM 读流，落选录音的 data 块从头到尾不被读取。
   原声与每条入选录音各顺序读一遍，单次读入与相加的缓冲区固定上限
   `IO_CHUNK_BYTES = 128 KiB`（整帧对齐），逐块相加、限幅后写入内存中的
   WAV（成品字节仍留在内存供下载，不做落盘）。

`PcmStream` 与 `build_mix_wav` 的单元测试见 `tests/test_streaming.py`。


## 启动

```bash
docker compose up --build
# 服务监听 http://localhost:8000
# 接口文档（可上传试跑）: http://localhost:8000/docs
```

本地无 Docker 时可直接运行：

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 接口

### `POST /api/mix` — 上传素材并生成混音（`multipart/form-data`）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `plan` | JSON 字符串 | 对白时段与各条口述的可播窗口，结构见下 |
| `original` | WAV 文件 | 原声，48kHz/16bit/单声道 PCM |
| `long_files` | WAV 文件 × n | 各条口述的长版录音，**字段重复 n 次**，顺序与 `narrations` 对应 |
| `short_files` | WAV 文件 × n | 各条口述的短版录音，**字段重复 n 次**，顺序与 `narrations` 对应 |

`plan` 结构：

```json
{
  "dialogue": [
    {"start_ms": 1500, "end_ms": 3000}
  ],
  "narrations": [
    {"id": "ad1", "window_start_ms": 0, "window_end_ms": 8000},
    {"id": "ad2", "window_start_ms": 0, "window_end_ms": 8000}
  ]
}
```

curl 示例：

```bash
curl -X POST http://localhost:8000/api/mix \
  -F 'plan={"dialogue":[],"narrations":[{"id":"ad1","window_start_ms":0,"window_end_ms":5000}]}' \
  -F "original=@original.wav;type=audio/wav" \
  -F "long_files=@ad1_long.wav;type=audio/wav" \
  -F "short_files=@ad1_short.wav;type=audio/wav"
```

成功返回 `201`，内含 `job_id`、长/短版计数、完整清单 `manifest` 与下载地址。
清单每条记录：序号、id、所选版本（`long`/`short`）、起止采样位置、起止毫秒、
时长、所属窗口。

### 其他接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/jobs/{id}` | 任务摘要与清单 |
| GET | `/api/jobs/{id}/manifest` | 清单 JSON |
| GET | `/api/jobs/{id}/mix.wav` | 下载混音 WAV |
| DELETE | `/api/jobs/{id}` | 删除任务 |
| GET | `/health` | 健康检查 |
| GET | `/docs` | Swagger UI（可直接上传） |

任务保存在内存中（上限 64 个，LRU 淘汰，TTL 1 小时）。

### 错误码

- `400`：请求本身不合法（plan JSON 错误、文件数不匹配、任一所上传 WAV
  不是 48kHz/16bit/单声道未压缩 PCM、data 块声明长度超出实际文件/RIFF 边界
  或不是完整帧、窗口超出原声长度、窗口比短版还短、口述超过 32 条等）。
  落选录音同样参与这一校验。
- `422`：请求合法但**排程无解**，`detail` 中给出排不下的是第几条及其 id、原因；
  此时不会产生任何混音或任务。
- `500`：混音写出失败；不会创建任务，也不会留下半成品下载内容。
- `404`：任务不存在或已过期。

## 排程算法（`app/solver.py`）

把每条口述抽象为：窗口 `[w_start, w_end)`、长版长度 `L_i`、短版长度 `S_i`。
对白区间先合并重叠/相接部分并按起点排序。

动态规划：处理完前 i 条、恰有 k 条长版时，`dp[k]` 记录第 i 条的**最早结束
采样**。对第 i 条分别尝试长、短两个版本，在不早于上一条结束点、不超出窗口、
不与对白相交的前提下求最早合法起点（线性扫描合并后的对白区间即可）；
新状态只保留最小结束点——更早结束对后续片段只会更宽松，不丢最优解。

- i 轮结束后若所有状态都不可达，说明第 i 条在任何版本组合下都放不下 → 无解。
- 全部处理完后取可达状态中最大的 k，即为最多长版数；回溯父指针得到版本选择，
  再正向重放得到每条的精确起止采样。

最优性已用暴力枚举（2^n 全部版本组合）在 60 组随机小实例上逐条对比验证
（见 `tests/test_brute_force.py`）。

## 测试

```bash
pip install pytest httpx
python -m pytest tests/ -q
```

- `test_solver.py`：长版让位、对白避让、窗口边界、半开区间相接、无解诊断等。
- `test_brute_force.py`：60 组随机实例的 DP/暴力枚举最优性对比 + 32 条上限性能。
- `test_api.py`：端到端上传、限幅（正/负饱和）、混音长度与未叠加区域不变、
  对白时段逐采样保持、422 无解、格式校验、任务生命周期、`/docs` 可用。
- `test_streaming.py`：只读文件头校验（截断/坏格式/越界/非整帧）、落选录音
  从不读取 PCM、单次读入上限、跨分块边界的逐采样限幅一致、无解与写出失败
  均不建任务。

测试使用 FastAPI `TestClient`；另用真实 uvicorn + 读取探针做过一次实测，
结果见下方“实测记录”。

生成演示素材：`python scripts/make_demo_assets.py <目录>`。

## 目录结构

```
app/
  __init__.py     # 常量（采样率、块大小上限等）
  schemas.py      # plan 的 pydantic 模型与校验
  solver.py       # DP 排程求解器
  audio.py        # WAV 头校验、PCM 流式读取、分块求和与饱和限幅
  jobs.py         # 内存任务存储（容量 + TTL）
  main.py         # FastAPI 路由
tests/            # 104 个测试
scripts/          # 演示素材生成脚本
Dockerfile
docker-compose.yml
requirements.txt
```

## 实测记录

环境无 Docker daemon，因此本机无法真正 `docker compose up`；用 uvicorn 起真实
服务 + 对上传临时文件加读取探针，实测如下（脚本未入库）：

- **跳读落选录音**：4 条口述、3 长 1 短。读取日志显示只有原声和 3 个入选文件
  的 data 区被读；落选的 `long4.wav` 与 3 个未选短版只被读了 44 字节文件头，
  data 区读取量为 0。
- **每路只读一遍、单次有上限**：原声 data 累计读取 384000 B（正好一遍），
  单次最大 131072 B = `IO_CHUNK_BYTES`；入选录音同理，读取量等于片段长度。
- **跨块限幅**：300s 原声、叠加区跨越 128 KiB 分块边界，成品逐采样与
  “整段 int32 求和 + 一次限幅”的参考结果完全一致（0 个采样不同），
  正/负饱和段分别为 32767 / -32768，未叠加区与总长不变。
- **落选录音截断**：把第 2 条（必落选）长版截短 100 B，请求在头校验阶段
  返回 `400`，提示“第 2 条口述长版 文件被截断”，未读取任何 data 块。
  另把落选录音换成双声道，同样在排程前 `400`。
- **无解 / 写出失败**：无解返回 `422`、写失败返回 `500`，两者均不新增任务。
- **并发**：12 路并发上传（各自 2s 原声）全部 `201`，每路成品逐采样正确。
- **与旧实现差分**：同一份输入随机生成 200 组叠加布局（含 0 长度原声、多种
  分块大小 2B～128KiB），新分块实现的成品与 HEAD 版整段 `mix()` 逐采样完全一致。
- **内存**：300s（28.8 MB WAV）素材，`mix()` 整段实现的峰值 RSS 增量约
  82 MB；分块实现约 58 MB（成品 WAV 仍需驻留内存）。合成耗时约 0.27 s。
- **compose 配置**：用 Compose v2 二进制离线 `config` 校验通过（无 daemon，
  未 build/up）。

## 已知限制（缺项）

- 本环境没有 Docker daemon，镜像未实际 `docker build` / `compose up` 运行；
  仅做了 `docker compose config` 静态校验，服务本体通过 uvicorn 实跑验证。
- 任务只存内存，重启即丢失，没有持久化与鉴权；TTL 1 小时、容量 64 个。
- 未做上传体积/总请求大小的硬性配额（依赖反向代理或 ASGI 服务器限制）。
- 分块上限只约束混音阶段的读入/相加缓冲；请求体的 multipart 解析仍由
  Starlette 先落到临时文件，成品 WAV 也仍整段驻留内存。
- “落选录音跳过 PCM”只覆盖 data 块；所有文件（含落选）仍会被读取文件头，
  上传时 Starlette 也仍会把整个 multipart 请求体写到临时文件。
- 混音为固定 48kHz/16bit/单声道，不做重采样或格式转换，不符合规格直接 400。
- 单实例部署，未考虑多副本下的任务共享。
