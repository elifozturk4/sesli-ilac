// Kamera açıkken her işlenen karede ne yapılacağına karar veren mantık.
//
// Konuşulan kurallar:
//  * Karekod bulunana kadar sesli yönlendirme (YOLO modelinin bulduğu konuma göre).
//  * Karekod okununca: bip + bilgiler; ilaç "İlaçlarım"a kaydedilir.
//  * Aynı kutu kameranın önünde durdukça tekrar okunmaz; farklı kutu gelince okunur.
//    (Aynı ilacın iki ayrı kutusu, karekoddaki seri numarasıyla ayırt edilir.)
//  * Telefon konuşurken araya girilmez: önce cümle biter, sonra yeni kutu okunur.
//  * Kutu görünüyor ama karekod uzun süre bulunamıyorsa kısa bir ipucu verilir.
package com.akilliilac.core

const val msgStuckHint = "Karekod görünmüyor. Kutuyu çevirin."
internal const val msgSeveralBoxes = "Görüntüde birden fazla kutu var. Lütfen tek bir kutu gösterin."

sealed class FrameAction {
    object None : FrameAction()
    data class Speak(val text: String) : FrameAction() // yönlendirme
    data class Hint(val text: String) : FrameAction()
    data class Result(val code: KarekodData) : FrameAction()
}

/** Zamanlar milisaniyedir. */
class ScanSession(
    now: Long,
    /** Okunan kutu bu süre boyunca hiç görülmezse "kaldırıldı" sayılır. */
    private val forgetAfter: Long = 3000,
    /** Bu süre içinde karekod okunamazsa ipucu verilir (iki katı aralıkla tekrarlanır). */
    private val hintAfter: Long = 8000,
    guidanceRepeat: Long = 4000,
) {
    private val throttle = GuidanceThrottle(guidanceRepeat)
    var lastKey: String? = null
        private set
    private var lastSeen = now
    private var searchStart = now
    private var lastHint: Long? = null
    private var boxFrames = 0
    private var noBoxSince: Long? = null
    private var lastNoBox: Long? = null

    /** Yeni bir tarama başlatır (ör. "İlaçlarım" ekranından kameraya dönünce). */
    fun restart(now: Long) {
        lastKey = null
        searchStart = now
        lastHint = null
        boxFrames = 0
        noBoxSince = null
        lastNoBox = null
    }

    /** [guidance]: model yoksa null. [codes]: bu karede çözülebilen karekodlar. */
    fun onFrame(now: Long, today: Day, guidance: Guidance?, codes: List<KarekodData>, speaking: Boolean): FrameAction {
        // Yalnızca SKT'si okunabilen geçerli ilaç karekodları dikkate alınır.
        val medicines = codes.filter { it.isMedicineCode && it.expiry(today) != null }
        val keys = medicines.map(::recordKey).toSet()
        // Tek karelik yanlış alarm konuşturmasın: karekodsuz kutu art arda 3 karede görülmeli.
        val boxOnly = guidance != null && guidance.code == null &&
            guidance.guide in setOf(Guide.TURN_BOX, Guide.BOX_CLOSER, Guide.FARTHER)
        boxFrames = if (boxOnly) boxFrames + 1 else 0
        noBoxSince = if (guidance?.guide == Guide.NO_PACKAGE && keys.isEmpty()) noBoxSince ?: now else null

        // Aynı anda iki farklı kutunun kodu varsa hangisinin kastedildiği belirsiz: bekle.
        if (keys.size > 1) return if (speaking) FrameAction.None else guide(now, msgSeveralBoxes, Guide.NO_PACKAGE)

        if (keys.size == 1) {
            val key = keys.first()
            if (key == lastKey) {
                lastSeen = now // aynı kutu hâlâ önde: sessiz kal
                return FrameAction.None
            }
            if (speaking) return FrameAction.None // cümle bitince bir sonraki karede okunur
            lastKey = key
            lastSeen = now
            searchStart = now
            lastHint = null
            return FrameAction.Result(medicines.first())
        }

        // Bu karede okunabilir kod yok.
        if (lastKey != null) {
            // Model hâlâ bir karekod görüyorsa büyük olasılıkla aynı kutu duruyor.
            if (guidance?.code != null) lastSeen = now
            if (now - lastSeen < forgetAfter) return FrameAction.None
            lastKey = null // kutu kaldırıldı -> yeni aramaya geç
            searchStart = now
            lastHint = null
        }
        if (speaking || (boxOnly && boxFrames < 3)) return FrameAction.None

        val hinted = lastHint
        // İpucu yalnız kutu görünürken (model yoksa her zaman): boşluğa tutulan telefona "karekod yan yüzde" denmez.
        val boxWithoutCode = guidance == null || (guidance.code == null && guidance.guide != Guide.NO_PACKAGE)
        if (boxWithoutCode && now - searchStart >= hintAfter && (hinted == null || now - hinted >= hintAfter * 2)) { // uzun cümle: tekrarı daha seyrek
            lastHint = now
            return FrameAction.Hint(msgStuckHint)
        }
        if (guidance == null) return FrameAction.None
        if (guidance.guide != Guide.NO_PACKAGE) return guide(now, guidance.message, guidance.guide)
        // Boş masa ya da başka nesne: 6 saniye kutu görülmezse haber verilir, sonra 8 saniyede birden sık tekrarlanmaz.
        val since = noBoxSince ?: return FrameAction.None
        val said = lastNoBox
        if (now - since < 6000 || (said != null && now - said < 8000)) return FrameAction.None
        lastNoBox = now
        return FrameAction.Speak(guidance.message)
    }

    private fun guide(now: Long, text: String, guide: Guide): FrameAction {
        // "Kamerada kutu görünmüyor" uyarısı sık tekrarlanırsa can sıkar: aramanın ilk saniyelerinde susulur.
        if (guide == Guide.NO_PACKAGE && now - searchStart < 4000) return FrameAction.None
        return if (throttle.shouldSpeak(guide, now)) FrameAction.Speak(text) else FrameAction.None
    }
}

// ---------------------------------------------------------------- küçük yardımcılar

/** Kamera karesinin Y (parlaklık) düzleminden seyrek örnekleme ile ortalama parlaklık, 0–255. */
fun meanLuma(y: ByteArray, step: Int = 211): Double {
    if (y.isEmpty()) return 255.0
    var sum = 0L
    var n = 0
    for (i in y.indices step step) {
        sum += y[i].toInt() and 255
        n++
    }
    return sum.toDouble() / n
}

/**
 * Art arda [needed] kare [threshold] altında kalırsa bir kez true döner.
 * shortcut: eşik gerçek telefonda ayarlanmadı (25, art arda 10 kare); karanlık odada denenip düzeltilmeli.
 */
class DarknessWatcher(private val threshold: Double = 25.0, private val needed: Int = 10) {
    private var dark = 0
    private var fired = false

    fun update(luma: Double): Boolean {
        if (fired) return false
        dark = if (luma < threshold) dark + 1 else 0
        if (dark < needed) return false
        fired = true
        return true
    }
}
