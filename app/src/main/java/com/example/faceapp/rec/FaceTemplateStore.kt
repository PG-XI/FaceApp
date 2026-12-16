package com.example.faceapp.rec

import android.content.Context
import java.io.File

/**
 * 已注册人脸模板（姓名 -> 512 维归一化特征），持久化到 filesDir/face_templates.txt。
 * 同一姓名重复注册会覆盖旧模板。
 */
class FaceTemplateStore(context: Context) {

    private val file = File(context.filesDir, "face_templates.txt")
    private val templates = LinkedHashMap<String, FloatArray>()

    init {
        load()
    }

    @Synchronized
    fun names(): List<String> = templates.keys.toList()

    @Synchronized
    fun size(): Int = templates.size

    /** 返回 true 表示新增，false 表示覆盖了同名旧模板 */
    @Synchronized
    fun add(name: String, embedding: FloatArray): Boolean {
        val isNew = !templates.containsKey(name)
        templates[name] = embedding.copyOf()
        save()
        return isNew
    }

    @Synchronized
    fun remove(name: String): Boolean {
        val removed = templates.remove(name) != null
        if (removed) save()
        return removed
    }

    /** 返回最相似模板 (姓名, 余弦相似度)，无模板返回 null */
    @Synchronized
    fun best(embedding: FloatArray): Pair<String, Float>? {
        var bestName: String? = null
        var bestSim = -2f
        for ((n, e) in templates) {
            if (e.size != embedding.size) continue
            var dot = 0f
            for (i in e.indices) dot += e[i] * embedding[i]
            if (dot > bestSim) {
                bestSim = dot
                bestName = n
            }
        }
        return bestName?.let { it to bestSim }
    }

    private fun save() {
        val text = templates.entries.joinToString("\n") { (n, e) ->
            n + "\t" + e.joinToString(",")
        }
        file.writeText(text)
    }

    private fun load() {
        if (!file.exists()) return
        runCatching {
            for (line in file.readLines()) {
                val parts = line.split("\t")
                if (parts.size != 2) continue
                val arr = parts[1].split(",").map { it.toFloat() }.toFloatArray()
                if (arr.size == 512) templates[parts[0]] = arr
            }
        }
    }
}