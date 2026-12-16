package com.example.faceapp

import java.util.concurrent.Semaphore
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.atomic.AtomicInteger

/** 主进程内共享的运行状态：MainActivity 写，StatusActivity 每 0.5 s 读取刷新 */
object AppState {

    @Volatile var dualMode: Boolean = true
    @Volatile var serviceState: String = "未绑定"
    @Volatile var servicePid: Int = -1

    @Volatile var ipcRequests: Long = 0
    @Volatile var ipcOk: Long = 0
    @Volatile var ipcFailures: Long = 0
    @Volatile var ipcTimeouts: Long = 0
    @Volatile var ipcLastMs: Float = -1f
    @Volatile var ipcAvgMs: Float = -1f
    @Volatile var ipcNetLastMs: Float = -1f
    @Volatile var ipcNetAvgMs: Float = -1f
    private var ipcSumMs = 0.0
    private var ipcNetSumMs = 0.0

    @Volatile var lastDetMs: Float = -1f
    @Volatile var lastAlignMs: Float = -1f
    @Volatile var lastLiveMs: Float = -1f
    @Volatile var lastRecMs: Float = -1f
    @Volatile var lastUiMs: Float = -1f
    @Volatile var lastE2eMs: Float = -1f

    // ---- W6：线程池 / 信号量 / 生产者-消费者 ----
    @Volatile var poolSize: Int = 1
    @Volatile var limitEnabled: Boolean = true
    val inFlight = AtomicInteger(0)
    @Volatile var inferPool: ThreadPoolExecutor? = null
    @Volatile var inferSemaphore: Semaphore? = null
    @Volatile var processedFrames: Long = 0
    @Volatile var droppedFrames: Long = 0
    @Volatile var lastDropReason: String = "—"
    @Volatile var camFps: Float = -1f
    @Volatile var effFps: Float = -1f
    @Volatile var queueWaitLastMs: Float = -1f
    @Volatile var queueWaitAvgMs: Float = -1f
    @Volatile var e2eAvgMs: Float = -1f
    @Volatile var e2eP50Ms: Float = -1f
    @Volatile var e2eP95Ms: Float = -1f
    @Volatile var e2eWindowCount: Int = 0
    @Volatile var cpuPercent: Float = -1f

    // 最新一帧的事件链（elapsedRealtimeNanos，主线程在结果上屏时写入）
    @Volatile var chainSeq: Long = 0
    @Volatile var chainArriveNs: Long = 0
    @Volatile var chainSubmitNs: Long = 0
    @Volatile var chainWorkerStartNs: Long = 0
    @Volatile var chainDetectDoneNs: Long = 0
    @Volatile var chainInferDoneNs: Long = 0
    @Volatile var chainUiDoneNs: Long = 0

    private val e2eWindow = FloatArray(100)
    private var e2eWindowSize = 0
    private var e2eWindowPos = 0
    private var queueWaitSumMs = 0.0

    @Synchronized
    fun recordIpcOk(ms: Float, netMs: Float) {
        ipcRequests++
        ipcOk++
        ipcLastMs = ms
        ipcSumMs += ms
        ipcAvgMs = (ipcSumMs / ipcOk).toFloat()
        ipcNetLastMs = netMs
        ipcNetSumMs += netMs
        ipcNetAvgMs = (ipcNetSumMs / ipcOk).toFloat()
    }

    @Synchronized
    fun recordIpcFail(timeout: Boolean) {
        ipcRequests++
        if (timeout) ipcTimeouts++ else ipcFailures++
    }

    /** 消费者完成一帧：更新已处理帧数、E2E 延迟窗口（近 100 帧均值/P50/P95）与排队等待 */
    @Synchronized
    fun recordProcessed(e2eMs: Float, queueWaitMs: Float) {
        processedFrames++
        e2eWindow[e2eWindowPos] = e2eMs
        e2eWindowPos = (e2eWindowPos + 1) % e2eWindow.size
        if (e2eWindowSize < e2eWindow.size) e2eWindowSize++
        val sorted = e2eWindow.copyOf(e2eWindowSize)
        sorted.sort()
        var sum = 0.0
        for (v in sorted) sum += v
        e2eAvgMs = (sum / sorted.size).toFloat()
        e2eP50Ms = sorted[((sorted.size - 1) * 0.5f).toInt()]
        e2eP95Ms = sorted[Math.round((sorted.size - 1) * 0.95f)]
        e2eWindowCount = e2eWindowSize
        queueWaitLastMs = queueWaitMs
        queueWaitSumMs += queueWaitMs
        queueWaitAvgMs = (queueWaitSumMs / processedFrames).toFloat()
    }

    @Synchronized
    fun recordDropped(reason: String) {
        droppedFrames++
        lastDropReason = reason
    }

    @Synchronized
    fun resetStats() {
        ipcRequests = 0
        ipcOk = 0
        ipcFailures = 0
        ipcTimeouts = 0
        ipcLastMs = -1f
        ipcAvgMs = -1f
        ipcNetLastMs = -1f
        ipcNetAvgMs = -1f
        ipcSumMs = 0.0
        ipcNetSumMs = 0.0
        lastDetMs = -1f
        lastAlignMs = -1f
        lastLiveMs = -1f
        lastRecMs = -1f
        lastUiMs = -1f
        lastE2eMs = -1f
        processedFrames = 0
        droppedFrames = 0
        lastDropReason = "—"
        camFps = -1f
        effFps = -1f
        queueWaitLastMs = -1f
        queueWaitAvgMs = -1f
        e2eAvgMs = -1f
        e2eP50Ms = -1f
        e2eP95Ms = -1f
        e2eWindowCount = 0
        e2eWindowSize = 0
        e2eWindowPos = 0
        e2eWindow.fill(0f)
        queueWaitSumMs = 0.0
        chainSeq = 0
        chainArriveNs = 0
        chainSubmitNs = 0
        chainWorkerStartNs = 0
        chainDetectDoneNs = 0
        chainInferDoneNs = 0
        chainUiDoneNs = 0
    }
}
