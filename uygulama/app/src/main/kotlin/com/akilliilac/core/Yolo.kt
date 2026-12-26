// Model girişinin hazırlanması ve YOLO11 çıktısının çözülmesi (Android'e bağımlı değil).
//
// Model çıktısı: [1, 4 + sınıfSayısı, N], her sütun bir aday kutu:
//   satır 0..3 : cx, cy, w, h  (piksel ya da 0..1; otomatik algılanır)
//   satır 4..  : her sınıfın olasılığı
package com.akilliilac.core

import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

// Model gerçek verilerle eğitildi (BarBeR + MedicineBoxes): yalnız bu iki sınıf var.
val classNames = listOf("ilac_kutusu", "karekod")

/** Orijinal görüntüyü oranını koruyarak kare model girişine sığdırma. */
class Letterbox(srcW: Int, srcH: Int, val inputSize: Int) {
    val scale = min(inputSize.toDouble() / srcW, inputSize.toDouble() / srcH)
    val padX = (inputSize - srcW * scale) / 2
    val padY = (inputSize - srcH * scale) / 2
}

/** Kamera karesinin düzlemleri (YUV_420_888). */
class Yuv(
    val y: ByteArray, val u: ByteArray, val v: ByteArray,
    val width: Int, val height: Int, val yRow: Int, val uvRow: Int, val uvPix: Int,
)

/** YUV -> RGB, döndürme ve letterbox tek geçişte (yalnızca gereken pikseller örneklenir). */
fun fillModelInput(f: Yuv, rotation: Int, lb: Letterbox, input: FloatArray) {
    val s = lb.inputSize
    val rotated = rotation == 90 || rotation == 270
    val uw = if (rotated) f.height else f.width
    val uh = if (rotated) f.width else f.height
    val gray = (114 / 255.0).toFloat()
    for (my in 0 until s) {
        val uy = floor((my + 0.5 - lb.padY) / lb.scale).toInt()
        for (mx in 0 until s) {
            val o = (my * s + mx) * 3
            val ux = floor((mx + 0.5 - lb.padX) / lb.scale).toInt()
            if (ux < 0 || uy < 0 || ux >= uw || uy >= uh) {
                input[o] = gray
                input[o + 1] = gray
                input[o + 2] = gray
                continue
            }
            // dik görüntüdeki (ux, uy) -> sensördeki (sx, sy)
            val sx: Int
            val sy: Int
            when (rotation) {
                90 -> { sx = uy; sy = f.height - 1 - ux }
                180 -> { sx = f.width - 1 - ux; sy = f.height - 1 - uy }
                270 -> { sx = f.width - 1 - uy; sy = ux }
                else -> { sx = ux; sy = uy }
            }
            val yv = f.y[sy * f.yRow + sx].toInt() and 255
            val uvi = (sy shr 1) * f.uvRow + (sx shr 1) * f.uvPix
            val v = (f.v[uvi].toInt() and 255) - 128
            val u = (f.u[uvi].toInt() and 255) - 128
            input[o] = ((yv + 1.402 * v).coerceIn(0.0, 255.0) / 255.0).toFloat()
            input[o + 1] = ((yv - 0.344136 * u - 0.714136 * v).coerceIn(0.0, 255.0) / 255.0).toFloat()
            input[o + 2] = ((yv + 1.772 * u).coerceIn(0.0, 255.0) / 255.0).toFloat()
        }
    }
}

private fun iou(a: Detection, b: Detection): Double {
    val ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    val iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    val inter = ix * iy
    val union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return if (union <= 0) 0.0 else inter / union
}

/** [output]: uzunluk (4 + sınıf) * [candidates], [kanal][aday] sırasında. Kutular kamera koordinatında döner. */
fun decodeYolo(
    output: FloatArray,
    candidates: Int,
    lb: Letterbox,
    srcW: Int,
    srcH: Int,
    confThreshold: Float = 0.25f,
    iouThreshold: Double = 0.45,
    names: List<String> = classNames,
): List<Detection> {
    val n = candidates
    val isNormalized = (0 until n).all { output[it] <= 2f }
    val k = if (isNormalized) lb.inputSize.toDouble() else 1.0
    val raw = ArrayList<Detection>()
    for (i in 0 until n) {
        var best = -1
        var bestScore = confThreshold
        for (c in names.indices) {
            val score = output[(4 + c) * n + i]
            if (score > bestScore) {
                bestScore = score
                best = c
            }
        }
        if (best < 0) continue
        val cx = output[i] * k
        val cy = output[n + i] * k
        val w = output[2 * n + i] * k
        val h = output[3 * n + i] * k
        fun ox(x: Double) = ((x - lb.padX) / lb.scale).coerceIn(0.0, srcW.toDouble())
        fun oy(y: Double) = ((y - lb.padY) / lb.scale).coerceIn(0.0, srcH.toDouble())
        raw.add(Detection(names[best], bestScore.toDouble(), ox(cx - w / 2), oy(cy - h / 2), ox(cx + w / 2), oy(cy + h / 2)))
    }
    // Sınıf bazlı NMS
    raw.sortByDescending { it.confidence }
    val kept = ArrayList<Detection>()
    for (d in raw) if (kept.all { it.className != d.className || iou(it, d) < iouThreshold }) kept.add(d)
    return kept
}
