package com.example.faceapp

import android.app.Activity
import android.app.ActivityManager
import android.content.Context
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.Process
import android.os.SystemClock
import android.widget.TextView
import java.io.File

/** 系统运行状态页：半透明悬浮于主界面之上（MainActivity 保持 STARTED，相机与推理不停），每 0.5 s 刷新 */
class StatusActivity : Activity() {

    private lateinit var tv: TextView
    private val handler = Handler(Looper.getMainLooper())

    private var lastCpuTicks = 0L
    private var lastCpuNs = 0L

    private val refresh = object : Runnable {
        override fun run() {
            render()
            handler.postDelayed(this, 500)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_status)
        tv = findViewById(R.id.tvStatusDetail)
        handler.post(refresh)
    }

    override fun onDestroy() {
        handler.removeCallbacksAndMessages(null)
        super.onDestroy()
    }

    private fun fmt(v: Float, digits: Int = 1): String = if (v < 0f) "—" else "%.${digits}f".format(v)

    private fun render() {
        val am = getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mem = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mem)

        val dual = AppState.dualMode
        val myPid = Process.myPid()
        val svcPid = if (dual) findServicePid(am) else -1

        val pssText = runCatching {
            if (svcPid > 0) {
                val infos = am.getProcessMemoryInfo(intArrayOf(myPid, svcPid))
                "主进程 %.0f MB ｜ 服务进程 %.0f MB".format(infos[0].totalPss / 1024f, infos[1].totalPss / 1024f)
            } else {
                val infos = am.getProcessMemoryInfo(intArrayOf(myPid))
                "主进程 %.0f MB ｜ 服务进程 —".format(infos[0].totalPss / 1024f)
            }
        }.getOrElse { "读取失败: ${it.message}" }

        // 进程 CPU 占用：/proc/<pid>/stat 的 utime+stime 差分（CLK_TCK=100，单核=100%，多核可 >100%）
        val nowNs = SystemClock.elapsedRealtimeNanos()
        val ticks = readCpuTicks(myPid) + (if (svcPid > 0) readCpuTicks(svcPid) else 0L)
        if (lastCpuNs != 0L) {
            val dtSec = (nowNs - lastCpuNs) / 1e9
            if (dtSec > 0.05) {
                AppState.cpuPercent = ((ticks - lastCpuTicks) / 100.0 / dtSec * 100.0).toFloat()
            }
        }
        lastCpuTicks = ticks
        lastCpuNs = nowNs

        val pool = AppState.inferPool
        val sem = AppState.inferSemaphore
        val inFlight = AppState.inFlight.get()
        val cores = pool?.corePoolSize ?: AppState.poolSize
        val poolText = if (pool != null)
            "infer-worker × $cores（核心 ${pool.corePoolSize} / 最大 ${pool.maximumPoolSize}，活跃 ${pool.activeCount}，队列 ${pool.queue.size}，累计完成 ${pool.completedTaskCount}）"
        else "—"
        val limitText = if (AppState.limitEnabled)
            "有界并发 + 丢帧（Semaphore 许可总数 $cores，可用许可 ${sem?.availablePermits() ?: -1}，在途任务 $inFlight）"
        else
            "无限排队（Semaphore 未启用，在途任务 $inFlight，队列 ${pool?.queue?.size ?: 0}，安全上限 64 帧）"

        val processed = AppState.processedFrames
        val dropped = AppState.droppedFrames
        val total = processed + dropped
        val dropRate = if (total > 0) dropped * 100f / total else -1f

        tv.text = buildString {
            appendLine("===== 系统运行状态（每 0.5 s 刷新）=====")
            appendLine(
                if (dual) "运行模式：双进程（主进程=采集/检测/对齐，:inference=活体+识别）"
                else "运行模式：单进程（检测+活体+识别均在主进程）"
            )
            appendLine("主进程 PID：$myPid")
            appendLine("推理服务进程 PID：${if (svcPid > 0) svcPid.toString() else "—"}")
            appendLine("服务连接状态：${if (dual) AppState.serviceState else "—（单进程）"}")
            if (dual) {
                appendLine("IPC 请求数：${AppState.ipcRequests}（成功 ${AppState.ipcOk} / 失败 ${AppState.ipcFailures} / 超时 ${AppState.ipcTimeouts}）")
                appendLine("IPC 往返时延：最近 ${fmt(AppState.ipcLastMs, 2)} ms / 平均 ${fmt(AppState.ipcAvgMs, 2)} ms（含服务端计算）")
                appendLine("IPC 纯开销（往返−服务端计算）：最近 ${fmt(AppState.ipcNetLastMs, 2)} ms / 平均 ${fmt(AppState.ipcNetAvgMs, 2)} ms")
            } else {
                appendLine("IPC 请求数：—（单进程模式）")
                appendLine("IPC 往返时延：—")
            }
            appendLine("各阶段耗时（ms）：检测 ${fmt(AppState.lastDetMs)} / 对齐 ${fmt(AppState.lastAlignMs)} / 活体 ${fmt(AppState.lastLiveMs)} / 识别 ${fmt(AppState.lastRecMs)} / UI ${fmt(AppState.lastUiMs)}")
            appendLine("端到端延迟（帧到达→结果显示）：${fmt(AppState.lastE2eMs)} ms")
            appendLine("端到端延迟统计（到达→结果就绪，近 ${AppState.e2eWindowCount} 帧）：均值 ${fmt(AppState.e2eAvgMs)} / P50 ${fmt(AppState.e2eP50Ms)} / P95 ${fmt(AppState.e2eP95Ms)} ms")
            appendLine("排队等待（投递→工作线程取到任务）：最近 ${fmt(AppState.queueWaitLastMs, 2)} ms / 平均 ${fmt(AppState.queueWaitAvgMs, 2)} ms")
            appendLine("推理线程池：$poolText")
            appendLine("限流控制：$limitText")
            appendLine("已处理帧 / 丢弃帧：$processed / $dropped（丢弃率 ${fmt(dropRate)}%）  相机FPS ${fmt(AppState.camFps)} / 有效处理FPS ${fmt(AppState.effFps)}")
            appendLine("最近丢帧原因：${AppState.lastDropReason}")
            appendLine("进程 CPU（${if (dual) "主进程+服务进程" else "主进程"}，单核=100%）：${fmt(AppState.cpuPercent, 0)}%")
            appendLine(chainText())
            appendLine("进程内存(PSS)：$pssText")
            appendLine("可用内存：${mem.availMem / 1024 / 1024} MB / 共 ${mem.totalMem / 1024 / 1024} MB")
            appendLine()
            appendLine("===== 线程清单（主进程）=====")
            append(threadsText())
        }
    }

    /** 最新一帧事件链（ms，相对帧回调）：回调→投递→线程开始→检测完→推理完→上屏 */
    private fun chainText(): String {
        val a = AppState.chainArriveNs
        if (a == 0L) return "最新事件链：—"
        fun rel(t: Long): String = if (t == 0L) "—" else "%.1f".format((t - a) / 1_000_000f)
        val queue = (AppState.chainWorkerStartNs - AppState.chainSubmitNs) / 1_000_000f
        val total = (AppState.chainUiDoneNs - a) / 1_000_000f
        return ("最新事件链 #${AppState.chainSeq}（ms，相对帧回调）：回调 0.0 → 投递 ${rel(AppState.chainSubmitNs)}" +
                " → 线程开始 ${rel(AppState.chainWorkerStartNs)}（排队 %.1f）→ 检测完 ${rel(AppState.chainDetectDoneNs)}" +
                " → 推理完 ${rel(AppState.chainInferDoneNs)} → 上屏 ${rel(AppState.chainUiDoneNs)}（共 %.1f）")
            .format(queue, total)
    }

    private fun readCpuTicks(pid: Int): Long {
        val stat = runCatching { File("/proc/$pid/stat").readText() }.getOrNull() ?: return 0L
        val end = stat.lastIndexOf(')')
        if (end < 0) return 0L
        // comm 之后的字段从 state(第3字段) 开始：utime=index 11, stime=index 12
        val parts = stat.substring(end + 2).split(' ')
        val u = parts.getOrNull(11)?.toLongOrNull() ?: return 0L
        val s = parts.getOrNull(12)?.toLongOrNull() ?: 0L
        return u + s
    }

    private fun findServicePid(am: ActivityManager): Int {
        val procs = am.runningAppProcesses
        procs?.firstOrNull { it.processName == "$packageName:inference" }?.let { return it.pid }
        return AppState.servicePid
    }

    private fun threadsText(): String =
        Thread.getAllStackTraces().keys
            .filter { it.isAlive }
            .sortedBy { it.name }
            .joinToString("\n") { "  ${it.name}（${it.state}）" }
}
