package com.example.faceapp

import android.Manifest
import android.app.AlertDialog
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.RemoteException
import android.os.SystemClock
import android.os.Trace
import android.util.Log
import android.util.Size
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.example.faceapp.detect.Detection
import com.example.faceapp.detect.ScrfdDetector
import com.example.faceapp.live.LivenessDetector
import com.example.faceapp.rec.ArcFaceRecognizer
import com.example.faceapp.rec.FaceAligner
import com.example.faceapp.rec.FaceTemplateStore
import com.example.faceapp.service.InferenceService
import com.example.faceapp.ui.OverlayView
import java.nio.ByteBuffer
import java.util.concurrent.Callable
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.ExecutionException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.Semaphore
import java.util.concurrent.ThreadFactory
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

class MainActivity : ComponentActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var overlayView: OverlayView
    private lateinit var tvStatus: TextView
    private lateinit var tvDet: TextView
    private lateinit var tvRec: TextView
    private lateinit var tvLive: TextView
    private lateinit var tvIpc: TextView
    private lateinit var tvNote: TextView
    private lateinit var btnMode: Button
    private lateinit var btnPool: Button
    private lateinit var btnLimit: Button
    private var registerMode = false
    private var pendingAutoRegister = false

    // 生产者：CameraX 帧回调线程，只做帧转正 + 信号量准入 + 投递，不跑模型
    private lateinit var analysisExecutor: ExecutorService
    // 杂项单线程：注册、加载/关闭本地模型
    private lateinit var miscExecutor: ExecutorService
    // 双进程 Binder 调用线程（由 infer-worker 提交并 get(2000ms) 做超时）
    private lateinit var ipcCallExecutor: ExecutorService
    // 消费者：推理线程池，大小 1/2/4 可切换（切换时重建，线程名恒为 infer-worker-1..N）
    private val poolLock = Any()
    private var inferPool: ThreadPoolExecutor? = null
    // 有界在途控制：许可数 = 线程池大小（限流关闭时不使用）
    @Volatile
    private var semaphore = Semaphore(1)

    private var cameraProvider: ProcessCameraProvider? = null

    @Volatile
    private var detector: ScrfdDetector? = null

    // 单进程模式在主进程加载；双进程模式为 null（活体+识别模型在 :inference 服务进程）
    @Volatile
    private var recognizer: ArcFaceRecognizer? = null

    @Volatile
    private var liveness: LivenessDetector? = null

    @Volatile
    private var inference: IFaceInference? = null

    private var bindRequested = false

    private lateinit var templateStore: FaceTemplateStore
    private val mainHandler = Handler(Looper.getMainLooper())
    private val requestSeq = AtomicLong(0)
    private val frameSeq = AtomicLong(0)
    private val appliedSeq = AtomicLong(0)

    // 以下仅主线程访问（applyUi / 注册按钮）
    private var lastUpright: Bitmap? = null
    private var lastDetections: List<Detection> = emptyList()

    @Volatile
    private var liveEma: Float? = null

    private val frameCount = AtomicInteger(0)
    private val fpsArrived = AtomicInteger(0)
    private val fpsCompleted = AtomicInteger(0)

    @Volatile
    private var fpsWindowStart = 0L

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) {
                startCamera()
            } else {
                tvStatus.text = "未获得相机权限，无法预览"
            }
        }

    private val rebindRunnable: Runnable = Runnable {
        if (AppState.dualMode && inference == null) {
            if (bindRequested) {
                runCatching { unbindService(serviceConn) }
                bindRequested = false
            }
            bindInferenceService()
        }
    }

    private val serviceConn: ServiceConnection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
            if (!AppState.dualMode) {
                unbindInferenceService()
                return
            }
            inference = IFaceInference.Stub.asInterface(service)
            AppState.serviceState = "已连接"
            tvStatus.text = "推理服务已连接（:inference）"
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            inference = null
            AppState.serviceState = "已断开，正在重连…"
            tvStatus.text = "推理服务异常断开，正在重连…"
            mainHandler.removeCallbacks(rebindRunnable)
            mainHandler.postDelayed(rebindRunnable, 600)
        }

        override fun onBindingDied(name: ComponentName?) {
            inference = null
            AppState.serviceState = "绑定失效，正在重连…"
            mainHandler.removeCallbacks(rebindRunnable)
            mainHandler.postDelayed(rebindRunnable, 600)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        overlayView = findViewById(R.id.overlayView)
        tvStatus = findViewById(R.id.tvStatus)
        tvDet = findViewById(R.id.tvDet)
        tvRec = findViewById(R.id.tvRec)
        tvLive = findViewById(R.id.tvLive)
        tvIpc = findViewById(R.id.tvIpc)
        tvNote = findViewById(R.id.tvNote)
        registerMode = intent.getBooleanExtra(EXTRA_REGISTER_MODE, false)
        pendingAutoRegister = registerMode
        findViewById<View>(R.id.rowRegister).visibility = if (registerMode) View.VISIBLE else View.GONE
        btnMode = findViewById(R.id.btnMode)
        btnPool = findViewById(R.id.btnPool)
        btnLimit = findViewById(R.id.btnLimit)

        val prefs = getSharedPreferences("faceapp", MODE_PRIVATE)
        AppState.dualMode = prefs.getBoolean(KEY_DUAL_MODE, true)
        val savedPool = prefs.getInt(KEY_POOL_SIZE, 1)
        AppState.poolSize = if (savedPool == 2 || savedPool == 4) savedPool else 1
        AppState.limitEnabled = prefs.getBoolean(KEY_LIMIT_ON, true)

        analysisExecutor = Executors.newSingleThreadExecutor { r -> Thread(r, "camera-analysis") }
        miscExecutor = Executors.newSingleThreadExecutor { r -> Thread(r, "misc-worker") }
        ipcCallExecutor = Executors.newCachedThreadPool { r ->
            Thread(r, "ipc-call-" + ipcCallSeq.incrementAndGet())
        }
        val pool = createInferPool(AppState.poolSize)
        inferPool = pool
        semaphore = Semaphore(AppState.poolSize)
        AppState.inferPool = pool
        AppState.inferSemaphore = semaphore

        templateStore = FaceTemplateStore(this)

        miscExecutor.execute {
            try {
                detector = ScrfdDetector(applicationContext)
            } catch (t: Throwable) {
                runOnUiThread { setNote("检测模型加载失败: ${t.message}") }
            }
            if (!AppState.dualMode) loadLocalModels()
        }

        findViewById<Button>(R.id.btnRegister).setOnClickListener { onRegisterClick() }
        findViewById<Button>(R.id.btnTemplates).setOnClickListener { onTemplatesClick() }
        findViewById<Button>(R.id.btnStatus).setOnClickListener {
            startActivity(Intent(this, StatusActivity::class.java))
        }
        btnMode.setOnClickListener { onModeClick() }
        btnPool.setOnClickListener { onPoolClick() }
        btnLimit.setOnClickListener { onLimitClick() }
        findViewById<Button>(R.id.btnCrash).setOnClickListener { onCrashClick() }

        updateModeUi()
        updatePoolUi()
        updateLimitUi()
        if (AppState.dualMode) bindInferenceService()

        val granted = ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        if (granted) {
            startCamera()
        } else {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    /** 单进程模式：在 misc-worker 线程加载识别与活体模型 */
    private fun loadLocalModels() {
        var ok = true
        if (recognizer == null) {
            try {
                recognizer = ArcFaceRecognizer(applicationContext)
            } catch (t: Throwable) {
                ok = false
                runOnUiThread { setNote("识别模型加载失败: ${t.message}") }
            }
        }
        if (liveness == null) {
            try {
                liveness = LivenessDetector(applicationContext)
            } catch (t: Throwable) {
                ok = false
                runOnUiThread { setNote("活体模型加载失败: ${t.message}") }
            }
        }
        if (ok) {
            runOnUiThread {
                setNote("模型已加载（检测+识别+活体，单进程）  已注册 ${templateStore.size()} 人")
            }
        }
    }

    private fun updateModeUi() {
        btnMode.text = if (AppState.dualMode) "模式：双进程" else "模式：单进程"
    }

    private fun updatePoolUi() {
        btnPool.text = "线程池：${AppState.poolSize}"
    }

    private fun updateLimitUi() {
        btnLimit.text = if (AppState.limitEnabled) "限流：开" else "限流：关"
    }

    private fun onModeClick() {
        val toDual = !AppState.dualMode
        AppState.dualMode = toDual
        getSharedPreferences("faceapp", MODE_PRIVATE).edit().putBoolean(KEY_DUAL_MODE, toDual).apply()
        AppState.resetStats()
        liveEma = null
        requestSeq.set(0)
        if (toDual) {
            bindInferenceService()
            miscExecutor.execute {
                recognizer?.close()
                recognizer = null
                liveness?.close()
                liveness = null
            }
            Toast.makeText(this, "已切换为双进程模式（:inference 服务）", Toast.LENGTH_SHORT).show()
        } else {
            unbindInferenceService()
            miscExecutor.execute { loadLocalModels() }
            Toast.makeText(this, "已切换为单进程模式，正在主进程加载模型…", Toast.LENGTH_SHORT).show()
        }
        updateModeUi()
    }

    private fun onPoolClick() {
        val next = when (AppState.poolSize) {
            1 -> 2
            2 -> 4
            else -> 1
        }
        getSharedPreferences("faceapp", MODE_PRIVATE).edit().putInt(KEY_POOL_SIZE, next).apply()
        applyPoolSize(next)
        AppState.resetStats()
        liveEma = null
        updatePoolUi()
        Toast.makeText(this, "推理线程池：$next 线程（统计已清零）", Toast.LENGTH_SHORT).show()
    }

    private fun applyPoolSize(size: Int) {
        val newPool = createInferPool(size)
        val newSem = Semaphore(size)
        val old: ThreadPoolExecutor?
        synchronized(poolLock) {
            old = inferPool
            inferPool = newPool
            semaphore = newSem
        }
        AppState.poolSize = size
        AppState.inferPool = newPool
        AppState.inferSemaphore = newSem
        // 旧池不再接新任务，在途任务跑完自行退出
        old?.shutdown()
    }

    private fun createInferPool(size: Int): ThreadPoolExecutor {
        val namePool = ConcurrentLinkedQueue((1..MAX_POOL).map { "infer-worker-$it" })
        val factory = ThreadFactory { r ->
            val name = namePool.poll() ?: "infer-worker-extra"
            Thread({ try { r.run() } finally { namePool.offer(name) } }, name)
        }
        return ThreadPoolExecutor(
            size, size, 0L, TimeUnit.MILLISECONDS,
            LinkedBlockingQueue(), factory
        )
    }

    private fun onLimitClick() {
        val on = !AppState.limitEnabled
        AppState.limitEnabled = on
        getSharedPreferences("faceapp", MODE_PRIVATE).edit().putBoolean(KEY_LIMIT_ON, on).apply()
        AppState.resetStats()
        liveEma = null
        updateLimitUi()
        Toast.makeText(
            this,
            if (on) "限流开：有界并发 + 无许可直接丢帧" else "限流关：无限排队（安全上限 $UNLIMITED_MAX_INFLIGHT 帧）",
            Toast.LENGTH_SHORT
        ).show()
    }

    private fun onCrashClick() {
        if (!AppState.dualMode) {
            Toast.makeText(this, "仅双进程模式下可模拟服务崩溃", Toast.LENGTH_SHORT).show()
            return
        }
        val svc = inference
        if (svc == null) {
            Toast.makeText(this, "推理服务当前未连接", Toast.LENGTH_SHORT).show()
            return
        }
        Toast.makeText(this, "已让 :inference 进程自杀，观察断连与自动重连…", Toast.LENGTH_SHORT).show()
        try {
            svc.crashForDemo()
        } catch (e: RemoteException) {
            // 服务在返回前被杀，属预期
        }
    }

    private fun bindInferenceService() {
        if (bindRequested) return
        val intent = Intent(this, InferenceService::class.java)
        bindRequested = runCatching {
            bindService(intent, serviceConn, Context.BIND_AUTO_CREATE)
        }.getOrDefault(false)
        AppState.serviceState = if (bindRequested) "绑定中…" else "绑定失败"
    }

    private fun unbindInferenceService() {
        mainHandler.removeCallbacks(rebindRunnable)
        if (bindRequested) {
            runCatching { unbindService(serviceConn) }
            bindRequested = false
        }
        inference = null
        AppState.serviceState = "未绑定"
    }

    private fun onIpcBroken(svc: IFaceInference) {
        runOnUiThread {
            if (inference === svc) {
                inference = null
                AppState.serviceState = "调用异常，正在重连…"
                mainHandler.removeCallbacks(rebindRunnable)
                mainHandler.postDelayed(rebindRunnable, 600)
            }
        }
    }

    private fun modeTag(): String {
        if (!AppState.dualMode) return "  单进程"
        return if (inference != null) "  双进程 :inference 已连接"
        else "  双进程 服务未连接（${AppState.serviceState}）"
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                val provider = future.get()
                cameraProvider = provider

                val preview = Preview.Builder().build().also {
                    it.setSurfaceProvider(previewView.surfaceProvider)
                }

                val analysis = ImageAnalysis.Builder()
                    .setTargetResolution(Size(640, 480))
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()

                analysis.setAnalyzer(analysisExecutor) { image ->
                    analyzeFrame(image)
                }

                provider.unbindAll()
                provider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_FRONT_CAMERA,
                    preview,
                    analysis
                )
                tvStatus.text = "相机已启动"
            } catch (e: Exception) {
                tvStatus.text = "相机启动失败: ${e.message}"
            }
        }, ContextCompat.getMainExecutor(this))
    }

    /** 生产者：CameraX 帧回调（camera-analysis 线程）。只做转正 + 准入 + 投递，随后立即 close 帧 */
    private fun analyzeFrame(image: ImageProxy) {
        try {
            val arriveNs = SystemClock.elapsedRealtimeNanos()
            frameCount.incrementAndGet()
            fpsArrived.incrementAndGet()

            val now = System.currentTimeMillis()
            if (fpsWindowStart == 0L) {
                fpsWindowStart = now
            }
            if (now - fpsWindowStart >= 1000L) {
                val dt = now - fpsWindowStart
                val camFps = fpsArrived.getAndSet(0) * 1000f / dt
                val effFps = fpsCompleted.getAndSet(0) * 1000f / dt
                fpsWindowStart = now
                AppState.camFps = camFps
                AppState.effFps = effFps
                val frames = frameCount.get()
                val dropped = AppState.droppedFrames
                val tag = modeTag()
                runOnUiThread {
                    tvStatus.text =
                        "分析线程: camera-analysis  已接收帧: $frames  相机FPS: %.1f  处理FPS: %.1f  丢弃: %d%s"
                            .format(camFps, effFps, dropped, tag)
                }
            }

            val upright = try {
                Trace.beginSection("frameCopy")
                uprightBitmap(image)
            } finally {
                Trace.endSection()
            }
            onFrameProduced(upright, arriveNs)
        } finally {
            image.close()
        }
    }

    /** 生产者准入：限流开→Semaphore.tryAcquire，无许可丢帧；限流关→无限排队（安全上限 64 帧） */
    private fun onFrameProduced(upright: Bitmap, arriveNs: Long) {
        val seq = frameSeq.incrementAndGet()
        val bounded = AppState.limitEnabled
        val cfg = synchronized(poolLock) {
            Pair(if (bounded) semaphore else null, inferPool)
        }
        val sem: Semaphore? = cfg.first
        val pool: ThreadPoolExecutor? = cfg.second
        val admitted: Boolean
        var dropReason = ""
        if (sem != null) {
            admitted = sem.tryAcquire()
            if (!admitted) dropReason = "无可用许可（有界丢帧）"
        } else {
            admitted = AppState.inFlight.get() < UNLIMITED_MAX_INFLIGHT
            if (!admitted) dropReason = "在途达安全上限 $UNLIMITED_MAX_INFLIGHT（无限排队丢帧）"
        }
        if (!admitted) {
            upright.recycle()
            AppState.recordDropped(dropReason)
            Log.i("FaceIO", "丢弃帧#$seq：$dropReason")
            return
        }
        if (pool == null) {
            upright.recycle()
            sem?.release()
            return
        }
        AppState.inFlight.incrementAndGet()
        val submitNs = SystemClock.elapsedRealtimeNanos()
        try {
            pool.execute {
                try {
                    processFrame(seq, upright, arriveNs, submitNs)
                } catch (t: Throwable) {
                    Log.w("FaceIO", "帧#$seq 处理异常: $t")
                } finally {
                    AppState.inFlight.decrementAndGet()
                    // 正常、异常、超时路径统一在此归还许可
                    sem?.release()
                }
            }
        } catch (e: RejectedExecutionException) {
            upright.recycle()
            AppState.inFlight.decrementAndGet()
            sem?.release()
        }
    }

    /** 消费者：infer-worker 线程执行 检测→对齐→(双进程 IPC / 单进程本地) 活体+识别→模板匹配→UI */
    private fun processFrame(seq: Long, upright: Bitmap, arriveNs: Long, submitNs: Long) {
        val workerStartNs = SystemClock.elapsedRealtimeNanos()
        Trace.beginSection("inferWorker")
        var aligned: Bitmap? = null
        try {
            val det = detector ?: return
            Trace.beginSection("detect")
            val t0 = SystemClock.elapsedRealtimeNanos()
            val dets = try {
                det.detect(upright)
            } finally {
                Trace.endSection()
            }
            val detMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000f
            val detectDoneNs = SystemClock.elapsedRealtimeNanos()
            AppState.lastDetMs = detMs

            var recLine = ""
            var pReal: Float? = null
            var liveMs = -1f
            var recMs = -1f
            var ipcLine = ""
            var inferDoneNs = detectDoneNs

            if (dets.isNotEmpty()) {
                Trace.beginSection("align")
                val tA = SystemClock.elapsedRealtimeNanos()
                val al = try {
                    FaceAligner.align(upright, dets[0].landmarks)
                } finally {
                    Trace.endSection()
                }
                aligned = al
                AppState.lastAlignMs = (SystemClock.elapsedRealtimeNanos() - tA) / 1_000_000f

                var embedding: FloatArray? = null
                if (AppState.dualMode) {
                    val svc = inference
                    if (svc == null) {
                        recLine = "\n识别/活体: 推理服务未连接（${AppState.serviceState}）"
                    } else {
                        Trace.beginSection("ipcAnalyze")
                        val liveCrop = LivenessDetector.cropFace(upright, dets[0].rect)
                        val liveBytes = bitmapToArgbBytes(liveCrop)
                        liveCrop.recycle()
                        val faceBytes = bitmapToArgbBytes(al)
                        val reqId = requestSeq.incrementAndGet()
                        val tI = SystemClock.elapsedRealtimeNanos()
                        val future: Future<FaceResult> = ipcCallExecutor.submit(Callable {
                            svc.analyze(
                                faceBytes, liveBytes, reqId, arriveNs,
                                SystemClock.elapsedRealtimeNanos()
                            )
                        })
                        try {
                            val res: FaceResult? = future.get(IPC_TIMEOUT_MS, TimeUnit.MILLISECONDS)
                            val ipcMs = (SystemClock.elapsedRealtimeNanos() - tI) / 1_000_000f
                            if (res != null && res.status == 0 && res.embedding.size == 512) {
                                val netMs = (ipcMs - res.liveMs - res.recMs).coerceAtLeast(0f)
                                AppState.recordIpcOk(ipcMs, netMs)
                                AppState.lastLiveMs = res.liveMs
                                AppState.lastRecMs = res.recMs
                                AppState.servicePid = res.serverPid
                                embedding = res.embedding
                                pReal = res.livenessScore
                                liveMs = res.liveMs
                                recMs = res.recMs
                                ipcLine = "\nIPC: #%d  往返 %.2f ms  纯开销 %.2f ms  PID %d"
                                    .format(res.requestId, ipcMs, netMs, res.serverPid)
                            } else {
                                AppState.recordIpcFail(false)
                                recLine = "\n推理服务返回异常 status=${res?.status}（${res?.detail ?: "未知"}）"
                            }
                        } catch (te: TimeoutException) {
                            future.cancel(true)
                            AppState.recordIpcFail(true)
                            recLine = "\nIPC 超时（>$IPC_TIMEOUT_MS ms），本帧跳过"
                        } catch (ee: ExecutionException) {
                            AppState.recordIpcFail(false)
                            val cause = ee.cause
                            recLine = "\nIPC 调用失败: ${cause?.let { "${it.javaClass.simpleName}: ${it.message}" } ?: "未知"}"
                            if (cause is RemoteException) onIpcBroken(svc)
                        } catch (ie: InterruptedException) {
                            Thread.currentThread().interrupt()
                            recLine = "\nIPC 被中断"
                        }
                        Trace.endSection()
                    }
                } else {
                    val live = liveness
                    val rec = recognizer
                    if (live != null) {
                        Trace.beginSection("livePredict")
                        val t2 = SystemClock.elapsedRealtimeNanos()
                        val lr = try {
                            live.predict(upright, dets[0].rect)
                        } finally {
                            Trace.endSection()
                        }
                        liveMs = (SystemClock.elapsedRealtimeNanos() - t2) / 1_000_000f
                        pReal = lr.pReal
                        AppState.lastLiveMs = liveMs
                    }
                    if (rec != null) {
                        Trace.beginSection("recEmbed")
                        val t1 = SystemClock.elapsedRealtimeNanos()
                        embedding = try {
                            rec.embed(al)
                        } finally {
                            Trace.endSection()
                        }
                        recMs = (SystemClock.elapsedRealtimeNanos() - t1) / 1_000_000f
                        AppState.lastRecMs = recMs
                    }
                }
                inferDoneNs = SystemClock.elapsedRealtimeNanos()

                val emb = embedding
                if (emb != null) {
                    recLine = when {
                        templateStore.size() == 0 -> "\n识别: 未注册任何用户  识别 %.1f ms".format(recMs)
                        else -> {
                            val m = templateStore.best(emb)
                            if (m != null && m.second >= MATCH_THRESHOLD)
                                "\n识别: ${m.first}  相似度 %.3f  识别 %.1f ms".format(m.second, recMs)
                            else
                                "\n识别: 未知身份（最高相似度 %.3f）  识别 %.1f ms".format(m?.second ?: 0f, recMs)
                        }
                    }
                }
            }

            val readyNs = SystemClock.elapsedRealtimeNanos()
            val queueWaitMs = ((workerStartNs - submitNs) / 1_000_000f).coerceAtLeast(0f)
            AppState.recordProcessed((readyNs - arriveNs) / 1_000_000f, queueWaitMs)
            fpsCompleted.incrementAndGet()

            val detLine = if (dets.isEmpty())
                "未检测到人脸  检测 %.1f ms".format(detMs)
            else if (dets.size > 1)
                "检测: %d 人  最高置信度 %.2f  检测 %.1f ms（仅识别最高置信度人脸）".format(dets.size, dets[0].score, detMs)
            else
                "检测: %d 人  最高置信度 %.2f  检测 %.1f ms".format(dets.size, dets[0].score, detMs)
            val hasFace = dets.isNotEmpty()

            runOnUiThread {
                if (seq <= appliedSeq.get()) {
                    // 更新帧的结果已上屏，本帧丢弃结果并回收位图
                    if (lastUpright !== upright) upright.recycle()
                    return@runOnUiThread
                }
                appliedSeq.set(seq)
                Trace.beginSection("uiUpdate")
                try {
                    val uiStart = SystemClock.elapsedRealtimeNanos()
                    val old = lastUpright
                    lastUpright = upright
                    lastDetections = dets
                    if (old != null && old !== upright) old.recycle()
                    overlayView.imageWidth = upright.width
                    overlayView.imageHeight = upright.height
                    overlayView.mirror = true
                    overlayView.setDetections(dets)

                    var liveLine = ""
                    val pr = pReal
                    if (pr != null) {
                        val prev = liveEma
                        val ema = if (prev == null) pr else prev + LIVE_EMA_ALPHA * (pr - prev)
                        liveEma = ema
                        liveLine = "\n活体: %s  %.3f  活体 %.1f ms".format(
                            if (ema >= 0.5f) "真人" else "假体", ema, liveMs
                        )
                    } else if (!hasFace) {
                        liveEma = null
                    }
                    tvDet.text = detLine
                    tvRec.text = recLine.removePrefix("\n").ifEmpty { "识别: —" }
                    tvLive.text = liveLine.removePrefix("\n").ifEmpty { "活体: —" }
                    tvIpc.text = ipcLine.removePrefix("\n").ifEmpty { "IPC: —" }
                    if (pendingAutoRegister && hasFace &&
                        (if (AppState.dualMode) inference != null else recognizer != null)
                    ) {
                        pendingAutoRegister = false
                        onRegisterClick()
                    }

                    val uiDoneNs = SystemClock.elapsedRealtimeNanos()
                    AppState.lastUiMs = (uiDoneNs - uiStart) / 1_000_000f
                    AppState.lastE2eMs = (uiDoneNs - arriveNs) / 1_000_000f
                    AppState.chainSeq = seq
                    AppState.chainArriveNs = arriveNs
                    AppState.chainSubmitNs = submitNs
                    AppState.chainWorkerStartNs = workerStartNs
                    AppState.chainDetectDoneNs = detectDoneNs
                    AppState.chainInferDoneNs = inferDoneNs
                    AppState.chainUiDoneNs = uiDoneNs
                    Log.i(
                        "FaceIO",
                        "帧#%d 投递+%.1f 排队%.1f 检测完+%.1f 推理完+%.1f 上屏+%.1f 端到端=%.1f ms".format(
                            seq,
                            (submitNs - arriveNs) / 1_000_000f,
                            (workerStartNs - submitNs) / 1_000_000f,
                            (detectDoneNs - arriveNs) / 1_000_000f,
                            (inferDoneNs - arriveNs) / 1_000_000f,
                            (uiDoneNs - arriveNs) / 1_000_000f,
                            (uiDoneNs - arriveNs) / 1_000_000f
                        )
                    )
                } finally {
                    Trace.endSection()
                }
            }
        } finally {
            aligned?.let { if (!it.isRecycled) it.recycle() }
            Trace.endSection()
        }
    }

    private fun setNote(msg: String) {
        tvNote.text = msg
        tvNote.visibility = if (msg.isEmpty()) View.GONE else View.VISIBLE
    }

    private fun onRegisterClick() {
        if (!registerMode) return
        pendingAutoRegister = false
        if (AppState.dualMode) {
            if (inference == null) {
                Toast.makeText(this, "推理服务尚未连接（${AppState.serviceState}）", Toast.LENGTH_SHORT).show()
                return
            }
        } else if (recognizer == null) {
            Toast.makeText(this, "识别模型尚未加载完成", Toast.LENGTH_SHORT).show()
            return
        }
        if (lastUpright == null || lastDetections.isEmpty()) {
            Toast.makeText(this, "未检测到人脸，请正对摄像头", Toast.LENGTH_SHORT).show()
            return
        }
        val input = EditText(this).apply {
            setText("用户" + (templateStore.size() + 1))
            hint = "姓名"
        }
        AlertDialog.Builder(this)
            .setTitle("注册人脸")
            .setMessage("将当前画面中的人脸注册为：")
            .setView(input)
            .setPositiveButton("确定") { _, _ ->
                val name = input.text.toString().trim().ifEmpty { "用户" + (templateStore.size() + 1) }
                val src = lastUpright
                val dets = lastDetections
                val bmp = src?.let { runCatching { it.copy(Bitmap.Config.ARGB_8888, false) }.getOrNull() }
                if (bmp == null || dets.isEmpty()) {
                    Toast.makeText(this, "画面已更新，请重新点击注册", Toast.LENGTH_SHORT).show()
                    return@setPositiveButton
                }
                val landmarks = dets[0].landmarks
                val rect = dets[0].rect
                miscExecutor.execute {
                    try {
                        val aligned = FaceAligner.align(bmp, landmarks)
                        try {
                            val emb: FloatArray = if (AppState.dualMode) {
                                val svc = inference ?: throw IllegalStateException("推理服务未连接（${AppState.serviceState}）")
                                val liveCrop = LivenessDetector.cropFace(bmp, rect)
                                val liveBytes = bitmapToArgbBytes(liveCrop)
                                liveCrop.recycle()
                                val nowNs = SystemClock.elapsedRealtimeNanos()
                                val res: FaceResult? = svc.analyze(
                                    bitmapToArgbBytes(aligned), liveBytes,
                                    requestSeq.incrementAndGet(), nowNs, nowNs
                                )
                                if (res == null || res.status != 0 || res.embedding.size != 512)
                                    throw IllegalStateException("服务返回异常 status=${res?.status} ${res?.detail ?: ""}")
                                res.embedding
                            } else {
                                val rec = recognizer ?: throw IllegalStateException("识别模型尚未加载完成")
                                rec.embed(aligned)
                            }
                            val isNew = templateStore.add(name, emb)
                            val msg = if (isNew) "已注册: $name" else "已更新: $name"
                            runOnUiThread {
                                Toast.makeText(this, "$msg（共 ${templateStore.size()} 人）", Toast.LENGTH_SHORT).show()
                            }
                        } finally {
                            aligned.recycle()
                        }
                    } catch (t: Throwable) {
                        runOnUiThread {
                            Toast.makeText(this, "注册失败: ${t.message}", Toast.LENGTH_SHORT).show()
                        }
                    } finally {
                        bmp.recycle()
                    }
                }
            }
            .setNegativeButton("取消", null)
            .show()
    }

    /** 模板管理：列出已注册模板，点击可删除（持久化到 files/face_templates.txt） */
    private fun onTemplatesClick() {
        if (!registerMode) return
        val names = templateStore.names()
        if (names.isEmpty()) {
            Toast.makeText(this, "尚未注册任何模板", Toast.LENGTH_SHORT).show()
            return
        }
        AlertDialog.Builder(this)
            .setTitle("模板管理（共 ${names.size} 人，点击可删除）")
            .setItems(names.toTypedArray()) { _, i ->
                val name = names[i]
                AlertDialog.Builder(this)
                    .setTitle("删除模板")
                    .setMessage("确定删除「$name」的人脸模板？")
                    .setPositiveButton("删除") { _, _ ->
                        val removed = templateStore.remove(name)
                        Toast.makeText(
                            this,
                            if (removed) "已删除: $name（剩余 ${templateStore.size()} 人）"
                            else "删除失败: $name",
                            Toast.LENGTH_SHORT
                        ).show()
                    }
                    .setNegativeButton("取消", null)
                    .show()
            }
            .setNegativeButton("关闭", null)
            .show()
    }

    /** 把 ARGB_8888 位图按 ARGB int 序列化为字节（与服务端 bitmapFromArgb 对应） */
    private fun bitmapToArgbBytes(bmp: Bitmap): ByteArray {
        val px = IntArray(bmp.width * bmp.height)
        bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
        val buf = ByteBuffer.allocate(px.size * 4)
        buf.asIntBuffer().put(px)
        return buf.array()
    }

    /** RGBA_8888 ImageProxy → 按 rotationDegrees 转正的 Bitmap */
    private fun uprightBitmap(image: ImageProxy): Bitmap {
        val plane = image.planes[0]
        val width = image.width
        val height = image.height
        val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        if (plane.rowStride == width * 4) {
            plane.buffer.rewind()
            bmp.copyPixelsFromBuffer(plane.buffer)
        } else {
            val buf = plane.buffer
            val row = ByteArray(width * 4)
            val pixels = IntArray(width * height)
            for (y in 0 until height) {
                buf.position(y * plane.rowStride)
                buf.get(row, 0, row.size)
                for (x in 0 until width) {
                    val i = x * 4
                    val r = row[i].toInt() and 0xFF
                    val g = row[i + 1].toInt() and 0xFF
                    val b = row[i + 2].toInt() and 0xFF
                    val a = row[i + 3].toInt() and 0xFF
                    pixels[y * width + x] = (a shl 24) or (r shl 16) or (g shl 8) or b
                }
            }
            bmp.setPixels(pixels, 0, width, 0, 0, width, height)
        }
        val rot = image.imageInfo.rotationDegrees
        if (rot == 0) return bmp
        val m = Matrix().apply { postRotate(rot.toFloat()) }
        val rotated = Bitmap.createBitmap(bmp, 0, 0, width, height, m, false)
        bmp.recycle()
        return rotated
    }

    override fun onDestroy() {
        super.onDestroy()
        mainHandler.removeCallbacksAndMessages(null)
        unbindInferenceService()
        cameraProvider?.unbindAll()
        analysisExecutor.shutdown()
        miscExecutor.shutdown()
        ipcCallExecutor.shutdownNow()
        inferPool?.shutdownNow()
    }

    companion object {
        const val EXTRA_REGISTER_MODE = "register_mode"
        private const val MATCH_THRESHOLD = 0.45f
        private const val LIVE_EMA_ALPHA = 0.3f
        private const val IPC_TIMEOUT_MS = 2000L
        private const val KEY_DUAL_MODE = "dual_mode"
        private const val KEY_POOL_SIZE = "pool_size"
        private const val KEY_LIMIT_ON = "limit_enabled"
        private const val UNLIMITED_MAX_INFLIGHT = 64
        private const val MAX_POOL = 4
        private val ipcCallSeq = AtomicInteger(0)
    }
}
