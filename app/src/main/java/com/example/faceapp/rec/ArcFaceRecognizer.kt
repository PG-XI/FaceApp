package com.example.faceapp.rec

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import java.nio.FloatBuffer
import kotlin.math.sqrt

/**
 * MobileFaceNet (w600k_mbf) 特征提取：
 * 输入 112x112, RGB, (x-127.5)/127.5, NCHW；输出 512 维特征（返回前做 L2 归一化）。
 */
class ArcFaceRecognizer(context: Context) {

    private companion object {
        const val MODEL_FILE = "models/w600k_mbf.onnx"
        const val SIZE = 112
        const val MEAN = 127.5f
        const val STD = 127.5f
    }

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    private val outputCount: Int

    init {
        val bytes = context.assets.open(MODEL_FILE).use { it.readBytes() }
        session = env.createSession(bytes, OrtSession.SessionOptions())
        inputName = session.inputNames.first()
        outputCount = session.outputNames.size
        require(outputCount == 1) { "Unexpected rec outputs: $outputCount" }
    }

    fun embed(aligned: Bitmap): FloatArray {
        require(aligned.width == SIZE && aligned.height == SIZE)
        val px = IntArray(SIZE * SIZE)
        aligned.getPixels(px, 0, SIZE, 0, 0, SIZE, SIZE)
        val plane = SIZE * SIZE
        val input = FloatArray(3 * plane)
        val invStd = 1f / STD
        for (i in px.indices) {
            val p = px[i]
            input[i] = (((p shr 16) and 0xFF) - MEAN) * invStd
            input[plane + i] = (((p shr 8) and 0xFF) - MEAN) * invStd
            input[2 * plane + i] = ((p and 0xFF) - MEAN) * invStd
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
                val out = FloatArray(fb.remaining())
                fb.get(out)
                var s = 0f
                for (v in out) s += v * v
                val inv = 1f / sqrt(s)
                for (i in out.indices) out[i] *= inv
                return out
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
}