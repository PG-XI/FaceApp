# -*- coding: utf-8 -*-
"""W7：绘制 I/O 事件链分层流程图（硬件/内核 → 系统服务 → 生产者 → 并发控制 → 消费者/服务进程 → UI → 可观测性）
输出：tools/testdata/event_chain_layers.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parent / "testdata" / "event_chain_layers.png"

fig, ax = plt.subplots(figsize=(16, 12.2), dpi=140)
ax.set_xlim(0, 16)
ax.set_ylim(0, 12.2)
ax.axis("off")

MX, MW = 0.25, 9.35          # 主列
RX, RW = 9.95, 5.8           # 右侧实测数据面板


def box(x, y, w, h, title, body="", fc="#eef3fb", ec="#2f5597", tsize=10.5, bsize=8.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=1.6, edgecolor=ec, facecolor=fc))
    if body:
        ax.text(x + 0.14, y + h - 0.16, title, fontsize=tsize, fontweight="bold", va="top", color="#1f3864")
        ax.text(x + 0.14, y + h - 0.56, body, fontsize=bsize, va="top", color="#1a1a1a", linespacing=1.5)
    else:
        ax.text(x + w / 2, y + h / 2, title, fontsize=tsize, fontweight="bold", ha="center", va="center", color="#1f3864")


def arrow(x1, y1, x2, y2, label="", color="#2f5597", lw=1.8,
          lx=0.12, ly=0.0, fs=8.6, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=15,
                                 linewidth=lw, color=color))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, fontsize=fs, color=color,
                ha="left", va="center")


# ---------------- 主列：自顶向下 7 层 ----------------
box(MX, 10.80, MW, 1.25, "① 硬件 / 内核层",
    "前置摄像头 CMOS 传感器 → MIPI CSI → 相机驱动（Linux 内核 V4L2）\n"
    "说明：硬件中断与驱动收帧发生在内核/供应商层，应用层无法打点；\n"
    "应用可见的最早时间戳 = CameraX 帧回调 arriveNs（elapsedRealtimeNanos，跨进程同钟）",
    fc="#f3f3f3", ec="#7f7f7f")

box(MX, 9.50, MW, 1.02, "② 系统服务层（Camera HAL → cameraserver → CameraX）",
    "CameraX CameraPipe：ImageAnalysis（640×480，RGBA_8888，STRATEGY_KEEP_ONLY_LATEST）\n"
    "帧就绪后回调应用注册的 Analyzer（运行在 camera-analysis 线程）",
    fc="#eaf1fb", ec="#4472c4")

box(MX, 7.86, MW, 1.34, "③ 应用层 · 生产者（主进程，camera-analysis 单线程，analyzeFrame）",
    "帧到达打点 arriveNs → uprightBitmap 按 rotationDegrees 转正（Trace: frameCopy）\n"
    "→ 准入：Semaphore.tryAcquire() 成功则继续；失败 → upright.recycle() 丢帧（记录丢帧原因）\n"
    "→ 提交到线程池并打点 submitNs → finally 立即 image.close()（相机持续 ~30 FPS）",
    fc="#e8f3e8", ec="#548235")

box(MX, 6.32, MW, 1.24, "④ 并发控制（生产者—消费者之间的缓冲与限流）",
    "ThreadPoolExecutor（core = max = N = 1/2/4，LinkedBlockingQueue，线程名 infer-worker-1..N）\n"
    "Semaphore（许可数 = N）：限流开 = 有界并发 + 无许可直接丢帧；限流关 = 无限排队（安全上限 64 帧）\n"
    "许可在 worker 任务 finally 统一归还（正常 / 异常 / 超时路径）；切换线程池时重建池并 resetStats()",
    fc="#fff4e0", ec="#c55a11")

# ⑤ 消费者：左右两个子框（主进程 infer-worker | :inference 服务进程）
box(MX, 3.76, 5.05, 2.26, "⑤a 消费者 · 主进程 infer-worker-k（processFrame）",
    "workerStartNs 打点（排队 = workerStart − submit）\n"
    "Trace: inferWorker\n"
    "SCRFD-500M 检测（detect，~26–55 ms）\n"
    "→ 5 点对齐 FaceAligner（align）\n"
    "→ 双进程：Binder IPC 调 analyze()\n"
    "→ 单进程：本地活体 + 识别\n"
    "→ 模板匹配 best（阈值 0.45）\n"
    "→ runOnUiThread 上屏",
    fc="#e8f3e8", ec="#548235", tsize=10, bsize=8.4)
box(MX + 5.62, 3.76, MW - 5.62, 2.26, "⑤b :inference 服务进程（Binder 线程池）",
    "IFaceInference.analyze(face112,\nlive80, requestId, captureTs, sendTs)\n"
    "→ MiniFASNetV2 活体（livePredict）\n"
    "→ MobileFaceNet 识别（recEmbed）\n"
    "→ FaceResult（512 维 embedding、\n   liveMs / recMs、时间戳、PID）\n"
    "服务顺序：先活体后识别",
    fc="#fdeeee", ec="#c00000", tsize=10, bsize=8.4)

# ⑤a ↔ ⑤b 的 Binder IPC 双向箭头
ax.add_patch(FancyArrowPatch((MX + 5.05, 4.85), (MX + 5.62, 4.85), arrowstyle="<|-|>",
                             mutation_scale=14, linewidth=1.8, color="#c00000"))
ax.text(MX + 5.33, 4.55, "Binder\nIPC", fontsize=7.6, color="#c00000", ha="center", va="top")

box(MX, 2.44, MW, 1.0, "⑥ UI 主线程（uiUpdate）",
    "appliedSeq 防乱序（旧帧结果丢弃并回收位图）→ 更新 tvResult 文本 + OverlayView 人脸框/关键点\n"
    "→ 上屏打点 uiDoneNs；端到端延迟 = uiDoneNs − arriveNs；Trace: uiUpdate",
    fc="#eaf1fb", ec="#4472c4")

box(MX, 1.12, MW, 0.98, "⑦ 可观测性（状态页 + 事件日志）",
    "Log.i(\"FaceIO\") 逐帧事件链：帧#N 投递+x 排队x 检测完+x 推理完+x 上屏+x 端到端=x ms\n"
    "AppState 共享统计 → StatusActivity 每 0.5 s 刷新：E2E 均值/P50/P95、丢弃率、FPS、CPU%、IPC 时延",
    fc="#f0eaf7", ec="#7030a0")

# 层间箭头（沿主列中线）
cx = MX + MW / 2
arrow(cx, 10.80, cx, 10.52, "帧回调（硬件中断 → 驱动 → 用户态，应用层不打点）", ly=-0.0)
arrow(cx, 9.50, cx, 9.20, "ImageAnalysis Analyzer（camera-analysis 线程）")
arrow(cx, 7.86, cx, 7.56, "提交任务 submitNs")
arrow(cx, 6.32, cx, 6.02, "工作线程取到任务 workerStartNs（排队时间）")
arrow(MX + 2.5, 3.76, MX + 2.5, 3.44, "runOnUiThread（主线程 Handler）")
arrow(MX + 2.5, 2.44, MX + 2.5, 2.10, "写 AppState / 打日志")

# ---------------- 右侧：实测事件链数据 ----------------
ax.add_patch(FancyBboxPatch((RX, 1.12), RW, 10.53, boxstyle="round,pad=0.02,rounding_size=0.08",
                            linewidth=1.8, edgecolor="#bf8f00", facecolor="#fffbe6"))
ax.text(RX + 0.2, 11.42, "实测事件链（双进程 / 线程池=1 / 限流开）", fontsize=11, fontweight="bold", color="#7f6000")
ax.text(RX + 0.2, 11.02, "单位 ms，相对帧回调 arriveNs（平板实测）", fontsize=8.6, color="#7f6000")

steps = [
    ("帧回调 arriveNs", "0.0", "生产者：camera-analysis 收到帧"),
    ("投递 submitNs", "+0.6", "uprightBitmap 转正 + Semaphore 准入"),
    ("线程开始 workerStartNs", "+0.7", "排队 ≈ 0.2 ms（有界时几乎不排队）"),
    ("检测完 detectDoneNs", "+26.2", "SCRFD 检测 ~25–30 ms"),
    ("推理完 inferDoneNs", "+48.6", "IPC 往返 ≈ 26 ms（活体 3.8 + 识别 ~14–20 + 纯开销 1.6）"),
    ("上屏 uiDoneNs", "+49.7", "端到端 ≈ 50 ms（P50 56.4 / P95 64.2）"),
]
y = 10.25
for name, t, note in steps:
    ax.text(RX + 0.25, y, name, fontsize=9.4, fontweight="bold", color="#1f3864")
    ax.text(RX + RW - 0.25, y, t, fontsize=10.5, fontweight="bold", color="#c00000", ha="right")
    ax.text(RX + 0.25, y - 0.3, note, fontsize=8.2, color="#333333")
    y -= 0.78

ax.plot([RX + 0.2, RX + RW - 0.2], [y + 0.12, y + 0.12], color="#bf8f00", linewidth=1)
y -= 0.12
ax.text(RX + 0.2, y, "对照实验（E2E P50 / 丢弃率 / CPU）", fontsize=9.6, fontweight="bold", color="#7f6000")
y -= 0.36
for line in [
    "池1 有界：E2E 56.4 ms ｜丢弃 57.8%｜CPU 38%",
    "池2 有界：E2E 100.9 ms｜丢弃 44.7%｜CPU 56%",
    "池4 有界：E2E 196.3 ms｜丢弃 38.5%｜CPU 182%",
    "池1 无限排队：排队 3740 ms → E2E ≈ 4 s",
    "  在途 64 帧位图 ≈ 75 MB（Native Heap 174 MB）",
]:
    ax.text(RX + 0.25, y, line, fontsize=8.3, color="#333333")
    y -= 0.32

ax.text(RX + 0.2, y - 0.1, "数据来源：应用层真实时间戳 + Log/Trace", fontsize=8.0, color="#7f6000")
ax.text(RX + 0.2, y - 0.42, "（Perfetto trace、线程 schedstat 另存）", fontsize=8.0, color="#7f6000")

fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print("saved", OUT)
