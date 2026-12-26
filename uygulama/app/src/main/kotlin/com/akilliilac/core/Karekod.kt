// core/karekod.py + core/karekod_analysis.py + core/drug_list.py dosyalarının Kotlin karşılığı.
// Python sürümü REFERANSTIR; değişiklikler önce orada yapılıp test edilir.
package com.akilliilac.core

const val GS = '\u001d'

private val FIXED = mapOf(
    "00" to 18, "01" to 14, "02" to 14, "11" to 6, "12" to 6, "13" to 6, "15" to 6, "16" to 6, "17" to 6, "20" to 2,
)
private val VARIABLE: Map<String, Int> = mapOf(
    "10" to 20, "21" to 20, "22" to 20, "240" to 30, "241" to 30, "30" to 8, "37" to 8,
    "710" to 20, "711" to 20, "712" to 20, "713" to 20, "714" to 20, "90" to 30,
) + (91..99).associate { "$it" to 90 }

private val SYMBOLOGY_PREFIX = Regex("""^\][A-Za-z]\d""")
private val HRI = Regex("""\((\d{2,4})\)([^()]*)""")

private fun isDigits(s: String) = s.isNotEmpty() && s.all { it in '0'..'9' }

fun gtinIsValid(gtin: String): Boolean {
    if (!isDigits(gtin) || gtin.length !in listOf(8, 12, 13, 14)) return false
    val digits = gtin.map { it - '0' }
    val total = digits.dropLast(1).reversed().withIndex().sumOf { (i, d) -> d * if (i % 2 == 0) 3 else 1 }
    return (10 - total % 10) % 10 == digits.last()
}

/** Son geçerli gün ve günün karekodda belirtilip belirtilmediği. */
data class Expiry(val date: Day, val hasDay: Boolean)

fun parseGs1Date(yymmdd: String, today: Day): Expiry? {
    if (yymmdd.length != 6 || !isDigits(yymmdd)) return null
    val yy = yymmdd.substring(0, 2).toInt()
    val mm = yymmdd.substring(2, 4).toInt()
    val dd = yymmdd.substring(4).toInt()
    if (mm !in 1..12) return null
    var year = today.year / 100 * 100 + yy
    if (year - today.year >= 51) year -= 100 else if (year - today.year <= -50) year += 100
    val last = Day.daysInMonth(year, mm)
    if (dd == 0) return Expiry(Day(year, mm, last), false)
    if (dd > last) return null
    return Expiry(Day(year, mm, dd), true)
}

data class KarekodData(val raw: String, val fields: Map<String, String>, val error: String?) {
    val gtin: String? get() = fields["01"]?.takeIf(::gtinIsValid)
    val lot: String? get() = fields["10"]
    val serial: String? get() = fields["21"]
    val isMedicineCode: Boolean get() = gtin != null

    /** Geçerli GTIN yoksa (ilaç karekodu olduğundan emin değilsek) tarih kullanılmaz. */
    fun expiry(today: Day): Expiry? {
        val date = fields["17"]
        return if (gtin == null || date == null) null else parseGs1Date(date, today)
    }
}

private fun aiAt(data: String, i: Int): String? = (2..4).asSequence()
    .filter { i + it <= data.length }
    .map { data.substring(i, i + it) }
    .firstOrNull { it in FIXED || it in VARIABLE }

private fun parseRaw(data: String): Pair<Map<String, String>, String?> {
    val fields = LinkedHashMap<String, String>()
    var i = 0
    val n = data.length
    while (i < n) {
        if (data[i] == GS) {
            i++
            continue
        }
        val ai = aiAt(data, i) ?: return fields to "unknown_ai_at_$i"
        i += ai.length
        val fixed = FIXED[ai]
        val value: String
        if (fixed != null) {
            value = data.substring(i, minOf(i + fixed, n))
            if (value.length != fixed || !isDigits(value)) return fields to "bad_fixed_field_$ai"
            i += fixed
        } else {
            val end = data.indexOf(GS, i).let { if (it == -1) n else it }
            value = data.substring(i, end)
            if (value.isEmpty() || value.length > VARIABLE.getValue(ai)) return fields to "bad_variable_field_$ai"
            i = end
        }
        if (ai in fields && fields[ai] != value) return fields to "duplicate_ai_$ai"
        fields[ai] = value
    }
    return fields to null
}

/**
 * Ayırıcısı kaybolmuş kodu çözer: bulunan ilk tam ayrıştırmayı döndürür.
 *
 * Değişken uzunluklu bir alanın nerede bittiği GS olmadan belli değildir. Alan en kısadan
 * başlanarak denenir ve kalan metnin TAMAMI bilinen AI'lara oturuyorsa çözüm sayılır; yani
 * alan, kalanı okunabilir kılan ilk sınırda kesilir. (core/karekod.py ile birebir aynı.)
 */
private fun solve(data: String, i: Int, acc: Map<String, String>, budget: IntArray): Map<String, String>? {
    if (budget[0] <= 0) return null
    budget[0]--
    val n = data.length
    if (i >= n) return acc
    if (data[i] == GS) return solve(data, i + 1, acc, budget)
    for (k in 2..4) {
        if (i + k > n) break
        val ai = data.substring(i, i + k)
        val fixed = FIXED[ai]
        if (fixed == null && ai !in VARIABLE) continue
        val j = i + k
        if (fixed != null) {
            if (j + fixed > n) continue
            val value = data.substring(j, j + fixed)
            if (!isDigits(value) || (ai in acc && acc[ai] != value)) continue
            solve(data, j + fixed, acc + (ai to value), budget)?.let { return it }
            continue
        }
        val hardEnd = data.indexOf(GS, j).let { if (it == -1) n else it }
        for (length in 1..minOf(VARIABLE.getValue(ai), hardEnd - j)) {
            val value = data.substring(j, j + length)
            if (ai in acc && acc[ai] != value) continue
            solve(data, j + length, acc + (ai to value), budget)?.let { return it }
        }
    }
    return null
}

// Kotlin'in trim() işlevi grup ayırıcısını (U+001D) da boşluk sayar; Flutter sürümü saymıyordu.
private fun trimText(s: String) = s.trim { it.isWhitespace() && it !in '\u001c'..'\u001f' }

fun parseKarekod(raw: String): KarekodData {
    val s = trimText(raw).replace("<GS>", GS.toString()).replace("""\x1d""", GS.toString())
        .replaceFirst(SYMBOLOGY_PREFIX, "")
    if (s.startsWith("(") && HRI.matchAt(s, 0) != null) {
        val fields = LinkedHashMap<String, String>()
        for (m in HRI.findAll(s)) fields[m.groupValues[1]] = trimText(m.groupValues[2])
        var error = if (trimText(s.replace(HRI, "")).isEmpty()) null else "unparsed_text"
        if (fields.any { (ai, v) -> FIXED[ai]?.let { it != v.length } == true }) error = "bad_fixed_field"
        return KarekodData(raw, fields, error)
    }
    if (GS !in s) {
        // Bazı okuyucular (ör. Android ML Kit) grup ayırıcısını metinden düşürür. Ayırıcı hiç
        // yoksa alan sınırları en kısa geçerli okumayla bulunur; aksi halde değişken uzunluklu
        // alan metnin sonuna kadar her şeyi yutar ve son kullanma tarihi sessizce kaybolur.
        solve(s, 0, emptyMap(), intArrayOf(50_000))?.let { return KarekodData(raw, it, null) }
    }
    val (fields, error) = parseRaw(s)
    return KarekodData(raw, fields, error)
}

// --------------------------------------------------------------------------- ilaç listesi
fun normalizeGtin(code: String): String {
    val c = code.trim()
    return if (c.length == 14 && c.startsWith("0")) c.substring(1) else c
}

data class Drug(val name: String, val activeIngredient: String? = null, val group: String? = null)

class DrugList(drugs: Map<String, Drug> = emptyMap()) {
    private val map = drugs.mapKeys { normalizeGtin(it.key) }
    private fun find(gtin: String?) = gtin?.let { map[normalizeGtin(it)] }
    fun nameFor(gtin: String?) = find(gtin)?.name
    fun activeIngredientFor(gtin: String?) = find(gtin)?.activeIngredient
    fun groupFor(gtin: String?) = find(gtin)?.group
}

/** Barkod okuyucunun sonucunu çevirir. Grup ayırıcı (GS) metinde kaybolmuşsa ham baytlarla bir kez daha denenir. */
fun decodeBarcode(text: String?, bytes: ByteArray?, today: Day): KarekodData? {
    val fromText = text?.let(::parseKarekod)
    if (fromText?.expiry(today) != null) return fromText
    if (bytes != null && bytes.isNotEmpty()) {
        val fromBytes = parseKarekod(String(bytes, Charsets.ISO_8859_1))
        if (fromBytes.expiry(today) != null) return fromBytes
    }
    return fromText
}

// --------------------------------------------------------------------------- sesli mesaj
const val msgNameUnknown = "İlaç adı listede bulunamadı."

/** Okunan kutu için söylenecek cümleler; bip "okundu" demek olduğundan ayrıca söylenmez. */
fun resultSentences(code: KarekodData, expiry: Expiry, today: Day, drugs: DrugList): List<String> {
    val name = drugs.nameFor(code.gtin)?.let { "İlaç: ${shortName(it)}." } ?: msgNameUnknown
    val group = drugs.groupFor(code.gtin)?.let { "İlaç grubu: $it." }
    return listOfNotNull(name, group) + expiryMessages(expiry, today)
}
