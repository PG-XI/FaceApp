package com.example.faceapp.detect

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.PointF
import android.graphics.RectF
import java.nio.FloatBuffer

/**
 * SCRFD-500M-KPS 人脸检测（与 tools/test_models.py 的 Python 参考实现一致）：
 * 输入 640x640, RGB, (x-127.5)/128, 等比缩放后左上角补零；
 * 输出 strides [8,16,32] 各 2 个锚点，解码 score/bbox/kps，阈值 0.5，NMS 0.4。
 * detect() 传入的 Bitmap 应为“正立”方向（调用方已按 rotationDegrees 旋转）。
 */
class ScrfdDetector(context: Context) {

    private companion object {
        const val MODEL_FILE = "models/det_500m.onnx"
        const val INPUT_SIZE = 640
        val STRIDES = intArrayOf(8, 16, 32)
        const val NUM_ANCHORS = 2
        const val SCORE_THRESH = 0.5f
        const val NMS_THRESH = 0.4f
        const val MEAN = 127.5f
        const val STD = 128f
    }

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    private val outputNames: List<String>

    init {
        val bytes = context.assets.open(MODEL_FILE).use { it.readBytes() }
        session = env.createSession(bytes, OrtSession.SessionOptions())
        inputName = session.inputNames.first()
        outputNames = session.outputNames.toList()
        require(outputNames.size == 9) { "Unexpected det outputs: ${outputNames.size}" }
    }

    fun detect(bitmap: Bitmap): List<Detection> {
        val srcW = bitmap.width
        val srcH = bitmap.height
        val imRatio = srcH.toFloat() / srcW
        val newW: Int
        val newH: Int
        if (imRatio > 1f) {
            newH = INPUT_SIZE
            newW = (newH / imRatio).toInt()
        } else {
            newW = INPUT_SIZE
            newH = (newW * imRatio).toInt()
        }
        val detScale = newH.toFloat() / srcH

        val scaled = if (newW != srcW || newH != srcH)
            Bitmap.createScaledBitmap(bitmap, newW, newH, true) else bitmap
        val pixels = IntArray(newW * newH)
        scaled.getPixels(pixels, 0, newW, 0, 0, newW, newH)
        if (scaled !== bitmap) scaled.recycle()

        val plane = INPUT_SIZE * INPUT_SIZE
        val input = FloatArray(3 * plane)
        val invStd = 1f / STD
        for (y in 0 until newH) {
            val srcRow = y * newW
            val dstRow = y * INPUT_SIZE
            for (x in 0 until newW) {
                val p = pixels[srcRow + x]
                val idx = dstRow + x
                input[idx] = (((p shr 16) and 0xFF) - MEAN) * invStd
                input[plane + idx] = (((p shr 8) and 0xFF) - MEAN) * invStd
                input[2 * plane + idx] = ((p and 0xFF) - MEAN) * invStd
            }
        }

        val tensor = OnnxTensor.createTensor(
            env, FloatBuffer.wrap(input),
            longArrayOf(1, 3, INPUT_SIZE.toLong(), INPUT_SIZE.toLong())
        )
        try {
            val result = session.run(mapOf(inputName to tensor))
            try {
                val outs = arrayOfNulls<FloatArray>(outputNames.size)
                for (i in 0 until outputNames.size) {
                    val t = result.get(i) as OnnxTensor
                    val fb = t.floatBuffer
                    fb.rewind()
                    val arr = FloatArray(fb.remaining())
                    fb.get(arr)
                    outs[i] = arr
                }
                @Suppress("UNCHECKED_CAST")
                return decode(outs as Array<FloatArray>, detScale)
            } finally {
                result.close()
            }
        } finally {
            tensor.close()
        }
    }

    private fun decode(outs: Array<FloatArray>, detScale: Float): List<Detection> {
        val fmc = STRIDES.size
        val cands = ArrayList<Cand>()
        for (i in STRIDES.indices) {
            val stride = STRIDES[i]
            val scores = outs[i]
            val bbox = outs[i + fmc]
            val kps = outs[i + 2 * fmc]
            val h = INPUT_SIZE / stride
            val w = INPUT_SIZE / stride
            for (s in 0 until h * w) {
                val cx = (s % w) * stride
                val cy = (s / w) * stride
                for (a in 0 until NUM_ANCHORS) {
                    val idx = s * NUM_ANCHORS + a
                    val score = scores[idx]
                    if (score < SCORE_THRESH) continue
                    val d0 = bbox[idx * 4] * stride
                    val d1 = bbox[idx * 4 + 1] * stride
                    val d2 = bbox[idx * 4 + 2] * stride
                    val d3 = bbox[idx * 4 + 3] * stride
                    val k = FloatArray(10)
                    for (j in 0 until 5) {
                        k[j * 2] = cx + kps[idx * 10 + j * 2] * stride
                        k[j * 2 + 1] = cy + kps[idx * 10 + j * 2 + 1] * stride
                    }
                    cands.add(Cand(cx - d0, cy - d1, cx + d2, cy + d3, score, k))
                }
            }
        }
        if (cands.isEmpty()) return emptyList()
        cands.sortWith(compareByDescending { it.score })
        return nms(cands).map { c ->
            val kp = (0 until 5).map { j ->
                PointF(c.kps[j * 2] / detScale, c.kps[j * 2 + 1] / detScale)
            }
            Detection(
                RectF(c.x1 / detScale, c.y1 / detScale, c.x2 / detScale, c.y2 / detScale),
                kp,
                c.score
            )
        }
    }

    private fun nms(sorted: List<Cand>): List<Cand> {
        val keep = ArrayList<Cand>()
        var rest: List<Cand> = sorted
        while (rest.isNotEmpty()) {
            val best = rest[0]
            keep.add(best)
            val areaBest = (best.x2 - best.x1 + 1) * (best.y2 - best.y1 + 1)
            val next = ArrayList<Cand>(rest.size)
            for (i in 1 until rest.size) {
                val c = rest[i]
                val xx1 = maxOf(best.x1, c.x1)
                val yy1 = maxOf(best.y1, c.y1)
                val xx2 = minOf(best.x2, c.x2)
                val yy2 = minOf(best.y2, c.y2)
                val w = maxOf(0f, xx2 - xx1 + 1)
                val h = maxOf(0f, yy2 - yy1 + 1)
                val inter = w * h
                val areaC = (c.x2 - c.x1 + 1) * (c.y2 - c.y1 + 1)
                val ovr = inter / (areaBest + areaC - inter)
                if (ovr <= NMS_THRESH) next.add(c)
            }
            rest = next
        }
        return keep
    }

    private class Cand(
        val x1: Float, val y1: Float, val x2: Float, val y2: Float,
        val score: Float, val kps: FloatArray
    )
}