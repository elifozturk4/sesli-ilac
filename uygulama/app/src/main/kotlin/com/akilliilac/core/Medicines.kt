// "İlaçlarım" listesi: kayıt, sıralama ve sesli okunacak metinler. Telefonda saklama arayüz katmanında.
package com.akilliilac.core

const val soonDays = 30

data class MedicineRecord(
    /** Aynı kutuyu iki kez kaydetmemek için anahtar: GTIN + seri numarası (her kutuya özel). */
    val key: String,
    val gtin: String,
    val expiry: Day,
    val hasDay: Boolean,
    val scannedAt: Long, // milisaniye
    val serial: String? = null,
    val lot: String? = null,
    val name: String? = null, // TİTCK listesinde yoksa null
    val activeIngredient: String? = null,
) {
    companion object {
        /** Karekoddan kayıt oluşturur; SKT okunamadıysa null (tarihsiz kayıt tutulmaz). */
        fun fromKarekod(code: KarekodData, drugs: DrugList, today: Day, now: Long): MedicineRecord? {
            val gtin = code.gtin ?: return null
            val expiry = code.expiry(today) ?: return null
            return MedicineRecord(
                recordKey(code), gtin, expiry.date, expiry.hasDay, now,
                code.serial, code.lot, drugs.nameFor(gtin), drugs.activeIngredientFor(gtin),
            )
        }
    }
}

/** Kutuya özel anahtar. Seri numarası yoksa (nadir) GTIN + SKT + parti ile ayırt edilir. */
fun recordKey(c: KarekodData): String =
    if (c.serial != null) "${c.gtin}|${c.serial}" else "${c.gtin}|${c.fields["17"]}|${c.lot ?: ""}"

// ---------------------------------------------------------------- sıralama ve metinler
enum class MedStatus { EXPIRED, SOON, VALID }

fun daysLeft(r: MedicineRecord, today: Day): Long = r.expiry.toEpochDay() - today.toEpochDay()

fun statusOf(r: MedicineRecord, today: Day): MedStatus {
    val d = daysLeft(r, today)
    return if (d < 0) MedStatus.EXPIRED else if (d <= soonDays) MedStatus.SOON else MedStatus.VALID
}

/** İlaç kartındaki kısa durum yazısı. */
fun badgeText(r: MedicineRecord, today: Day): String {
    val d = daysLeft(r, today)
    return when (statusOf(r, today)) {
        MedStatus.EXPIRED -> "Tarihi geçmiş"
        MedStatus.SOON -> if (d == 0L) "Bugün doluyor" else "$d gün kaldı"
        MedStatus.VALID -> "Geçerli"
    }
}

/** Önce tarihi geçmişler, sonra yakında dolanlar, sonra diğerleri; her grupta en erken SKT önce. */
fun sortForListing(items: List<MedicineRecord>, today: Day): List<MedicineRecord> =
    items.sortedWith(compareBy<MedicineRecord> { statusOf(it, today) }.thenBy { it.expiry })

/** Kısaltmalar ve TİTCK listesinde Türkçe harfleri kaybolmuş sık kelimeler -> doğru okunuş. */
private val wordFix = mapOf(
    "MG" to "miligram", "MCG" to "mikrogram", "ML" to "mililitre", "G" to "gram", "GR" to "gram", "MM" to "milimetre",
    "IU" to "ünite", "IV" to "damar içi", "IM" to "kas içi", "SC" to "deri altı", "ENJ" to "enjeksiyon",
    "INF" to "infüzyon", "FILM" to "film", "KAPLI" to "kaplı", "KAPSUL" to "kapsül", "ICEREN" to "içeren",
    "IÇEREN" to "içeren", "ICIN" to "için", "IÇIN" to "için", "HAZIRLAMAK" to "hazırlamak", "HAZIR" to "hazır",
    "COZELTI" to "çözelti", "ÇÖZELTI" to "çözelti", "COZELTISI" to "çözeltisi", "COZ" to "çözelti",
    "ENJEKSIYONLUK" to "enjeksiyonluk", "ENJEKSIYON" to "enjeksiyon", "KULLANIMA" to "kullanıma",
    "SALIMLI" to "salımlı", "SETLI" to "setli", "SETSIZ" to "setsiz", "SUSPANSIYON" to "süspansiyon",
    "INFUZYON" to "infüzyon", "INFÜZYON" to "infüzyon", "DAMLASI" to "damlası", "INSULIN" to "insülin",
    "UZATILMIŞ" to "uzatılmış", "UZATILMIS" to "uzatılmış", "SURUP" to "şurup", "SOLUSYON" to "solüsyon",
    "INHALASYON" to "inhalasyon", "LIYOFILIZE" to "liyofilize", "IGNESI" to "iğnesi", "AROMALI" to "aromalı",
    "KLORUR" to "klorür", "ENTERIK" to "enterik", "SISE" to "şişe", "SUDAKI" to "sudaki", "UCU" to "ucu",
    "GOZ" to "göz", "AGIZ" to "ağız", "AGIZDA" to "ağızda", "DAGILAN" to "dağılan", "CIGNEME" to "çiğneme",
    "TABLETI" to "tableti", "KURU" to "kuru", "TOZ" to "toz", "VE" to "ve",
)

private fun trLower(w: String) = w.replace("İ", "i").replace("I", "ı").lowercase()

private val PERCENT = Regex("""%\s*""")
private val WORD = Regex("[A-Za-zÇĞİIÖŞÜçğıöşü]+")
private val TURKISH_UPPER = Regex("[ÇĞİÖŞÜ]")
private val SPACES = Regex("""\s+""")

/**
 * İlaç adını seslendirmeye uygun hale getirir:
 * "PAROL 500 MG FILM KAPLI TABLET" -> "Parol 500 miligram film kaplı tablet".
 * Türkçe harf içeren kelimelerde I -> ı; içermeyenlerde (marka adları: AUGMENTIN) I -> i.
 */
fun speakableName(name: String): String {
    val s = WORD.replace(name.replace(PERCENT, "yüzde ")) { m ->
        val w = m.value
        wordFix[w.uppercase()] ?: when {
            w != w.uppercase() -> w // zaten küçük harfli yazılmış
            TURKISH_UPPER.containsMatchIn(w) -> trLower(w)
            else -> w.lowercase()
        }
    }
    if (s.isEmpty()) return s
    val first = if (s[0] == 'i') "İ" else s.substring(0, 1).uppercase()
    return first + s.substring(1)
}

private val stopWords = setOf(
    "MG", "MCG", "ML", "G", "GR", "IU", "TABLET", "TABLETI", "KAPSUL", "FILM", "KAPLI", "SUSPANSIYON", "KREM",
    "KREMI", "MERHEM", "JEL", "AMPUL", "ENJEKSIYON", "ENJEKSIYONLUK", "SURUP", "DAMLA", "DAMLASI", "SOLUSYON",
    "COZELTI", "SPREY", "SPRAY", "SASE", "FLAKON", "ORAL", "VE",
)

private fun ascii(s: String) = s.map {
    when (it) {
        'İ', 'ı' -> 'I'
        'Ş', 'ş' -> 'S'
        'Ç', 'ç' -> 'C'
        'Ü', 'ü' -> 'U'
        'Ö', 'ö' -> 'O'
        'Ğ', 'ğ' -> 'G'
        else -> it
    }
}.joinToString("").uppercase()

private val NUMBER_TOKEN = Regex("""[\d%.,]+""")
private val STARTS_WITH_NUMBER = Regex("""^[\d%]""")

/**
 * Marka adını verir: doz, adet ve ilaç biçimi atılır ("PAROL 500 MG FILM KAPLI TABLET, 20 TABLET" -> "Parol").
 * shortcut: aynı markanın iki dozu aynı söylenir; ayırt etmek gerekirse doz eklenir (bkz. [displayName]).
 */
fun shortName(name: String): String {
    val tokens = name.trim().split(SPACES)
    val kept = mutableListOf<String>()
    for (token in tokens.dropWhile { NUMBER_TOKEN.matches(it) }) { // baştaki "% 0,4" gibi sayılar
        val t = token.replace(",", "")
        if (t.isEmpty() || STARTS_WITH_NUMBER.containsMatchIn(t) || ascii(t) in stopWords) break
        kept.add(t)
        if (token.endsWith(",")) break
    }
    return speakableName(if (kept.isEmpty()) name else kept.joinToString(" "))
}

private val doseUnits = mapOf(
    "MG" to "miligram", "MCG" to "mikrogram", "ML" to "mililitre", "G" to "gram", "GR" to "gram", "IU" to "ünite",
)
private val PERCENT_TOKEN = Regex("""%(\d[\d.]*)""")
private val PLAIN_NUMBER = Regex("""\d[\d.]*""")
private val AFTER_UNIT = Regex("""[,/].*""")

/**
 * İlk sayı ve birimi: "PAROL 500 MG TABLET" -> "500 miligram", "HAMETAN %25 MERHEM" -> "yüzde 25". Yoksa null.
 * shortcut: "200 MG/28,5 MG" gibi birleşik dozlarda yalnız ilk doz alınır.
 */
fun doseOf(name: String): String? {
    val tokens = name.trim().split(SPACES)
    for ((i, token) in tokens.withIndex()) {
        val t = token.replace(",", "")
        PERCENT_TOKEN.matchEntire(t)?.let { return "yüzde ${it.groupValues[1]}" }
        if (PLAIN_NUMBER.matches(t) && i + 1 < tokens.size) {
            doseUnits[tokens[i + 1].replace(AFTER_UNIT, "").uppercase()]?.let { return "$t $it" }
        }
    }
    return null
}

/** Listede aynı marka birden fazla ilaçta varsa doz da söylenir ("Beloc 50 miligram"); yoksa yalnız marka. */
fun displayName(r: MedicineRecord, all: List<MedicineRecord> = emptyList()): String {
    val name = r.name ?: return "Adı bilinmeyen ilaç"
    val short = shortName(name)
    val dose = doseOf(name)
    val clash = all.any { o -> o.key != r.key && o.name != null && shortName(o.name) == short }
    return if (clash && dose != null) "$short $dose" else short
}

private fun searchKey(s: String) = ascii(trLower(s))

/** İlaç arama: büyük/küçük harf ve Türkçe harf farkı gözetilmez. */
fun matchesSearch(name: String, query: String): Boolean = searchKey(name).contains(searchKey(query.trim()))

fun statusSentence(r: MedicineRecord, today: Day): String {
    val d = daysLeft(r, today)
    return when (statusOf(r, today)) {
        MedStatus.EXPIRED -> "Tarihi geçmiş."
        MedStatus.SOON -> if (d == 0L) "Tarihi bugün doluyor." else "Tarihine $d gün kaldı."
        MedStatus.VALID -> "Tarih henüz geçmemiştir."
    }
}

fun listSummary(items: List<MedicineRecord>, today: Day): String {
    if (items.isEmpty()) {
        return "Henüz kayıtlı ilacınız yok. Kutuları kameraya gösterdikçe ilaçlarınız buraya eklenecek."
    }
    val expired = items.count { statusOf(it, today) == MedStatus.EXPIRED }
    val soon = items.count { statusOf(it, today) == MedStatus.SOON }
    val parts = mutableListOf("Kayıtlı ${items.size} ilacınız var.")
    if (expired > 0) parts.add("Dikkat: $expired ilacın son kullanma tarihi geçmiş.")
    if (soon > 0) parts.add("$soon ilacın tarihi $soonDays gün içinde doluyor.")
    return parts.joinToString(" ")
}

/** "Sesli dinle": bir ilacın bütün bilgisi. Cümlelerin hepsinin ses kaydı vardır. */
fun detailSentence(r: MedicineRecord, group: String?, today: Day): String = listOfNotNull(
    r.name?.let { "İlaç: ${shortName(it)}." } ?: msgNameUnknown,
    group?.let { "İlaç grubu: $it." },
    "Son kullanma tarihi ${formatDateTr(r.expiry, r.hasDay)}.",
    statusSentence(r, today),
).joinToString(" ")

fun itemSentence(r: MedicineRecord, today: Day, all: List<MedicineRecord> = emptyList()) =
    "${displayName(r, all)}. " +
        "Son kullanma tarihi ${formatDateTr(r.expiry, r.hasDay)}. ${statusSentence(r, today)}"

/** [again]: onay için yapılacak hareket; kamera ekranında kaydırma ile silinir. */
fun deleteConfirmSentence(r: MedicineRecord, all: List<MedicineRecord> = emptyList(), again: String = "tekrar dokunun") =
    "${displayName(r, all)}. Listeden silinsin mi? Silmek için $again."

fun deletedSentence(r: MedicineRecord, remaining: Int, all: List<MedicineRecord> = emptyList()) =
    if (remaining == 0) "${displayName(r, all)}. Silindi. Listeniz şimdi boş."
    else "${displayName(r, all)}. Silindi. Kayıtlı $remaining ilacınız kaldı."
