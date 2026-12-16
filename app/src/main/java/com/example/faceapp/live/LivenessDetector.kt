package com.example.faceapp.live

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * MiniFASNetV2 静默活体检测：
 * 检测框中心外扩 2.7 倍裁剪(不越界) -> 80x80；
 * 输入原始 BGR 0~255(不归一化) NCHW；输出 3 类 logits，类别 1 = 真人。
 * 双进程模式下：cropFace 在主进程调用，predictCrop 在 :inference 进程推理。
 */
class LivenessDetector(context: Context) {

    companion object {
        private const val MODEL_FILE = "models/MiniFASNetV2.onnx"
        private const val SIZE = 80
        private const val REAL_INDEX = 1
        const val CROP_SCALE = 2.7

        /** 与 yakhyo onnx_inference.py 的 _crop_face 完全一致（双精度运算 + 向零截断） */
        fun cropFace(image: Bitmap, rect: RectF, scale: Double = CROP_SCALE): Bitmap {
            val srcW = image.width
            val srcH = image.height
            val x = rect.left.toInt()
            val y = rect.top.toInt()
            val boxW = (rect.right - rect.left).toInt()
            val boxH = (rect.bottom - rect.top).toInt()

            val s = minOf((srcH - 1.0) / boxH, (srcW - 1.0) / boxW, scale)
            val newW = boxW * s
            val newH = boxH * s
            val cx = x + boxW / 2.0
            val cy = y + boxH / 2.0

            val x1 = max(0, (cx - newW / 2).toInt())
            val y1 = max(0, (cy - newH / 2).toInt())
            val x2 = min(srcW - 1, (cx + newW / 2).toInt())
            val y2 = min(srcH - 1, (cy + newH / 2).toInt())

            val w = (x2 - x1 + 1).coerceAtLeast(1)
            val h = (y2 - y1 + 1).coerceAtLeast(1)
            val cropped = Bitmap.createBitmap(image, x1, y1, w, h)
            if (cropped.width == SIZE && cropped.height == SIZE) return cropped
            val scaled = Bitmap.createScaledBitmap(cropped, SIZE, SIZE, true)
            if (scaled !== cropped) cropped.recycle()
            return scaled
        }
    }

    data class Result(
        val isReal: Boolean,
        val label: String,
        val score: Float,
        val pReal: Float
    )

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String

    init {
        val bytes = context.assets.open(MODEL_FILE).use { it.readBytes() }
        session = env.createSession(bytes, OrtSession.SessionOptions())
        inputName = session.inputNames.first()
    }

    /** 单进程便捷入口：裁剪 + 推理 */
    fun predict(image: Bitmap, rect: RectF): Result {
        val face = cropFace(image, rect)
        try {
            return predictCrop(face)
        } finally {
            face.recycle()
        }
    }

    /** 对已裁剪好的 80x80 人脸做活体推理（双进程服务端入口） */
    fun predictCrop(face: Bitmap): Result {
        require(face.width == SIZE && face.height == SIZE) {
            "expect 80x80, got ${face.width}x${face.height}"
        }
        val px = IntArray(SIZE * SIZE)
        face.getPixels(px, 0, SIZE, 0, 0, SIZE, SIZE)
        val plane = SIZE * SIZE
        val input = FloatArray(3 * plane)
        for (i in px.indices) {
            val p = px[i]
            input[i] = (p and 0xFF).toFloat()                       // B
            input[plane + i] = ((p shr 8) and 0xFF).toFloat()       // G
            input[2 * plane + i] = ((p shr 16) and 0xFF).toFloat()  // R
        }
        val tensor = OnnxTensor.createTensor(
            env, FloatBuffer.wrap(input),
            longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong())
        )
        try {
            val res = session.run(mapOf(inputName to tensor))
            try {
                val fb = (res.get(0) as OnnxTensor).floatBuffer
                fb.rewind()
                val logits = FloatArray(fb.remaining())
                fb.get(logits)
                val probs = softmax(logits)
                var idx = 0
                for (i in probs.indices) if (probs[i] > probs[idx]) idx = i
                val real = idx == REAL_INDEX
                return Result(
                    isReal = real,
                    label = if (real) "真人" else "假体",
                    score = probs[idx],
                    pReal = probs[REAL_INDEX]
                )
            } finally {
                res.close()
            }
        } finally {
            tensor.close()
        }
    }

    fun close() {
        runCatching { session.close() }
    }

    private fun softmax(x: FloatArray): FloatArray {
        var m = x[0]
        for (v in x) if (v > m) m = v
        val out = FloatArray(x.size)
        var sum = 0f
        for (i in x.indices) {
            out[i] = exp(x[i] - m)
            sum += out[i]
        }
        for (i in out.indices) out[i] /= sum
        return out
    }
}
