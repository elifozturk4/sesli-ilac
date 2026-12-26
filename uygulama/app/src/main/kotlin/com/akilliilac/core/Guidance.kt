// core/guidance.py dosyasının Kotlin karşılığı (Python sürümü REFERANSTIR).
// YOLO'nun bulduğu karekod konumundan sesli yönlendirme üretir.
package com.akilliilac.core

data class Detection(
    val className: String,
    val confidence: Double,
    val x1: Double, val y1: Double, val x2: Double, val y2: Double, // piksel, görüntü koordinatları
)

const val minConf = 0.4
// Telefonda dikdörtgen nesneler kutu sanıldığı için 0,25'ten yükseltildi.
// 0,7'de J7 Prime'da elde tutulan kutunun uç yüzü (0,47) "kutu görünmüyor" sayılıyordu; 0,4'e indirildi.
const val minBoxConf = 0.4
const val centerTolerance = 0.18
const val minCodeSize = 0.15
const val maxCodeSize = 0.70
// shortcut: kutu boyutu eşikleri telefonda denenmedi (tahmin); yanlış yönlendirirse ayarla.
const val minBoxSize = 0.35
const val maxBoxSize = 0.90

enum class Guide(val message: String) {
    // "Kutu görünmüyor" denmez: kullanıcı kutuyu tuttuğu halde model tanımamış olabilir.
    NO_PACKAGE("İlaç kutusu görünmüyor."),
    TURN_BOX("Kutuyu çevirin."),
    MOVE_LEFT("Biraz sola."),
    MOVE_RIGHT("Biraz sağa."),
    MOVE_UP("Biraz yukarı."),
    MOVE_DOWN("Biraz aşağı."),
    CLOSER("Karekod uzakta. Telefonu biraz yaklaştırın."),
    BOX_CLOSER("Telefonu biraz yaklaştırın."),
    FARTHER("Telefonu biraz uzaklaştırın."),
    READY("Sabit tutun."),
    INFO_CODE("Bu bilgi karekodu. Kutuyu çevirin."),
}

data class Guidance(val guide: Guide, val code: Detection? = null) {
    val message get() = guide.message
}

/** [infoCodes]: barkod okuyucunun QR olarak tanıdığı alanlar. İlaç karekodu DataMatrix'tir; QR'a yönlendirilmez. */
fun guideUser(
    dets: List<Detection>,
    width: Double,
    height: Double,
    boxConf: Double = minBoxConf,
    infoCodes: List<Detection> = emptyList(),
): Guidance {
    fun isInfo(d: Detection) = infoCodes.any { (d.x1 + d.x2) / 2 in it.x1..it.x2 && (d.y1 + d.y2) / 2 in it.y1..it.y2 }
    fun pick(name: String, conf: Double) =
        dets.filter { it.className == name && it.confidence >= conf && !(name == "karekod" && isInfo(it)) }
            .maxByOrNull { it.confidence }

    val code = pick("karekod", minConf) ?: return Guidance(
        when {
            infoCodes.isNotEmpty() -> Guide.INFO_CODE
            else -> {
                val box = pick("ilac_kutusu", boxConf)
                val boxSize = box?.let { maxOf((it.x2 - it.x1) / width, (it.y2 - it.y1) / height) }
                when {
                    box == null -> Guide.NO_PACKAGE
                    boxSize!! < minBoxSize -> Guide.BOX_CLOSER
                    boxSize > maxBoxSize -> Guide.FARTHER
                    else -> Guide.TURN_BOX
                }
            }
        }
    )
    val dx = (code.x1 + code.x2) / 2 / width - 0.5
    val dy = (code.y1 + code.y2) / 2 / height - 0.5
    val size = maxOf(code.x2 - code.x1, code.y2 - code.y1) / minOf(width, height)
    val guide = when {
        Math.abs(dx) > centerTolerance && Math.abs(dx) >= Math.abs(dy) -> if (dx > 0) Guide.MOVE_RIGHT else Guide.MOVE_LEFT
        Math.abs(dy) > centerTolerance -> if (dy > 0) Guide.MOVE_DOWN else Guide.MOVE_UP
        size < minCodeSize -> Guide.CLOSER
        size > maxCodeSize -> Guide.FARTHER
        else -> Guide.READY
    }
    return Guidance(guide, code)
}

/** Görüntü koordinatındaki alanın, görüntünün ortalanıp taşacak şekilde doldurduğu görünümdeki yeri: sol, üst, sağ, alt. */
fun boxOnView(d: Detection, imageWidth: Double, imageHeight: Double, viewWidth: Double, viewHeight: Double): DoubleArray {
    val scale = maxOf(viewWidth / imageWidth, viewHeight / imageHeight)
    val left = (viewWidth - imageWidth * scale) / 2
    val top = (viewHeight - imageHeight * scale) / 2
    return doubleArrayOf(left + d.x1 * scale, top + d.y1 * scale, left + d.x2 * scale, top + d.y2 * scale)
}

/** Aynı yönlendirme ancak değiştiğinde veya [repeatAfterMs] geçtiğinde tekrar söylenir. */
class GuidanceThrottle(private val repeatAfterMs: Long = 7000) {
    private var last: Guide? = null
    private var lastTime = 0L

    fun shouldSpeak(guide: Guide, now: Long): Boolean {
        if (guide == last && now - lastTime < repeatAfterMs) return false
        last = guide
        lastTime = now
        return true
    }
}
