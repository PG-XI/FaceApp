package com.example.faceapp

import android.os.Parcel
import android.os.Parcelable

/**
 * :inference 服务的推理结果（跨进程 AIDL 返回）。
 * status: 0=成功；10=服务未就绪；11=活体模型缺失；20/21=输入尺寸错误；1=推理异常
 * 时间戳均为 SystemClock.elapsedRealtimeNanos()（同设备各进程同一时钟）
 */
data class FaceResult(
    val requestId: Long = 0L,
    val serverPid: Int = 0,
    val serverRecvTsNs: Long = 0L,
    val serverDoneTsNs: Long = 0L,
    val status: Int = 0,
    val livenessScore: Float = 0f,
    val liveMs: Float = 0f,
    val recMs: Float = 0f,
    val embedding: FloatArray = FloatArray(0),
    val detail: String? = null
) : Parcelable {

    override fun describeContents(): Int = 0

    override fun writeToParcel(parcel: Parcel, flags: Int) {
        parcel.writeLong(requestId)
        parcel.writeInt(serverPid)
        parcel.writeLong(serverRecvTsNs)
        parcel.writeLong(serverDoneTsNs)
        parcel.writeInt(status)
        parcel.writeFloat(livenessScore)
        parcel.writeFloat(liveMs)
        parcel.writeFloat(recMs)
        parcel.writeInt(embedding.size)
        parcel.writeFloatArray(embedding)
        parcel.writeString(detail)
    }

    companion object CREATOR : Parcelable.Creator<FaceResult> {
        override fun createFromParcel(parcel: Parcel): FaceResult {
            val requestId = parcel.readLong()
            val serverPid = parcel.readInt()
            val recvNs = parcel.readLong()
            val doneNs = parcel.readLong()
            val status = parcel.readInt()
            val livenessScore = parcel.readFloat()
            val liveMs = parcel.readFloat()
            val recMs = parcel.readFloat()
            val size = parcel.readInt()
            val embedding = FloatArray(size)
            parcel.readFloatArray(embedding)
            val detail = parcel.readString()
            return FaceResult(
                requestId = requestId,
                serverPid = serverPid,
                serverRecvTsNs = recvNs,
                serverDoneTsNs = doneNs,
                status = status,
                livenessScore = livenessScore,
                liveMs = liveMs,
                recMs = recMs,
                embedding = embedding,
                detail = detail
            )
        }

        override fun newArray(size: Int): Array<FaceResult?> = arrayOfNulls(size)
    }
}
