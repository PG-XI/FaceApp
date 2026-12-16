package com.example.faceapp.service

import android.app.Service
import android.content.Intent
import android.graphics.Bitmap
import android.os.IBinder
import android.os.Process
import android.os.SystemClock
import com.example.faceapp.FaceResult
import com.example.faceapp.IFaceInference
import com.example.faceapp.live.LivenessDetector
import com.example.faceapp.rec.ArcFaceRecognizer
import java.nio.ByteBuffer

/**
 * 独立推理服务进程（:inference）：运行 MiniFASNetV2 活体 + MobileFaceNet 识别。
 * 主进程负责相机/检测/对齐，只把 112x112 对齐人脸与 80x80 活体裁剪经 Binder 传入。
 * 顺序：先活体把关（轻量模型、防欺骗），再识别身份。
 */
class InferenceService : Service() {

    private var recognizer: ArcFaceRecognizer? = null
    private var liveness: LivenessDetector? = null
    private var initError: String? = null

    private val binder = object : IFaceInference.Stub() {

        override fun analyze(
            face112: ByteArray,
            live80: ByteArray,
            requestId: Long,
            captureTs: Long,
            sendTs: Long
        ): FaceResult {
            val recvNs = SystemClock.elapsedRealtimeNanos()
            try {
                if (initError != null) return error(requestId, recvNs, 10, initError!!)
                val rec = recognizer ?: return error(requestId, recvNs, 10, "识别模型未加载")
                val live = liveness ?: return error(requestId, recvNs, 11, "活体模型未加载")
                if (face112.size != 112 * 112 * 4) {
                    return error(requestId, recvNs, 20, "face112 尺寸错误: ${face112.size}")
                }
                if (live80.size != 80 * 80 * 4) {
                    return error(requestId, recvNs, 21, "live80 尺寸错误: ${live80.size}")
                }

                val faceBmp = bitmapFromArgb(face112, 112)
                val liveBmp = bitmapFromArgb(live80, 80)
                try {
                    val t0 = SystemClock.elapsedRealtimeNanos()
                    val lr = live.predictCrop(liveBmp)
                    val liveMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000f

                    val t1 = SystemClock.elapsedRealtimeNanos()
                    val emb = rec.embed(faceBmp)
                    val recMs = (SystemClock.elapsedRealtimeNanos() - t1) / 1_000_000f

                    return FaceResult(
                        requestId = requestId,
                        serverPid = Process.myPid(),
                        serverRecvTsNs = recvNs,
                        serverDoneTsNs = SystemClock.elapsedRealtimeNanos(),
                        status = 0,
                        livenessScore = lr.pReal,
                        liveMs = liveMs,
                        recMs = recMs,
                        embedding = emb
                    )
                } finally {
                    faceBmp.recycle()
                    liveBmp.recycle()
                }
            } catch (t: Throwable) {
                return error(requestId, recvNs, 1, "${t.javaClass.simpleName}: ${t.message}")
            }
        }

        override fun crashForDemo() {
            Process.killProcess(Process.myPid())
        }
    }

    private fun error(requestId: Long, recvNs: Long, code: Int, detail: String): FaceResult =
        FaceResult(
            requestId = requestId,
            serverPid = Process.myPid(),
            serverRecvTsNs = recvNs,
            serverDoneTsNs = SystemClock.elapsedRealtimeNanos(),
            status = code,
            detail = detail
        )

    private fun bitmapFromArgb(bytes: ByteArray, size: Int): Bitmap {
        val px = IntArray(size * size)
        ByteBuffer.wrap(bytes).asIntBuffer().get(px)
        return Bitmap.createBitmap(px, size, size, Bitmap.Config.ARGB_8888)
    }

    override fun onCreate() {
        super.onCreate()
        try {
            recognizer = ArcFaceRecognizer(applicationContext)
        } catch (t: Throwable) {
            initError = "识别模型加载失败: ${t.message}"
        }
        try {
            liveness = LivenessDetector(applicationContext)
        } catch (t: Throwable) {
            if (initError == null) initError = "活体模型加载失败: ${t.message}"
        }
    }

    override fun onBind(intent: Intent?): IBinder = binder

    override fun onDestroy() {
        recognizer?.close()
        liveness?.close()
        super.onDestroy()
    }
}
