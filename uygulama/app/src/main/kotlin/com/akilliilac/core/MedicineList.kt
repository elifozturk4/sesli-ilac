// Kayıtlı ilaç listesinin saklanacak metne çevrilmesi ve "İlaçlarım" ekranının mantığı.
package com.akilliilac.core

private const val FIELD = '\u001F'
private const val deleteConfirmWindow = 8000L

/** Aynı kutu (aynı anahtar) zaten varsa yenisiyle değiştirilir. */
fun upsert(items: List<MedicineRecord>, r: MedicineRecord): List<MedicineRecord> =
    if (items.any { it.key == r.key }) items.map { if (it.key == r.key) r else it } else items + r

/** Her satır bir kayıt. */
fun encodeRecords(items: List<MedicineRecord>): String = items.joinToString("\n") { r ->
    listOf(
        r.key, r.gtin, r.expiry.toString(), r.hasDay.toString(), r.scannedAt.toString(),
        r.serial, r.lot, r.name, r.activeIngredient,
    ).joinToString(FIELD.toString()) { value -> value.orEmpty().map { if (it < ' ') ' ' else it }.joinToString("") }
}

/** Bozuk satır atlanır; diğer kayıtlar korunur. */
fun decodeRecords(text: String): List<MedicineRecord> = text.split('\n').mapNotNull { line ->
    val f = line.split(FIELD)
    if (f.size != 9) return@mapNotNull null
    fun optional(i: Int) = f[i].ifEmpty { null }
    runCatching {
        MedicineRecord(
            f[0], f[1], Day.parse(f[2]), f[3].toBoolean(), f[4].toLong(),
            optional(5), optional(6), optional(7), optional(8),
        )
    }.getOrNull()
}

/** "İlaçlarım" ekranında gezinme ve silme. Her işlem söylenecek cümleyi döndürür. */
class MedicineBrowser(stored: List<MedicineRecord>, private val today: Day, private val remove: (String) -> Unit) {
    var items = sortForListing(stored, today)
        private set
    private var index = 0
    private var pendingKey: String? = null
    private var pendingAt = 0L

    val current: MedicineRecord? get() = items.getOrNull(index)

    private fun sentence() = itemSentence(items[index], today, items)

    /** İlk kaydırma: listenin başındaki ilaç. */
    fun first(): String {
        clearPending()
        return if (items.isEmpty()) listSummary(items, today) else sentence()
    }

    private fun clearPending() {
        pendingKey = null
    }

    fun previous(): String = step(-1)

    fun next(): String = step(1)

    /** Liste döner: ilk ilaçtan geriye gidince son ilaca geçilir. */
    private fun step(by: Int): String {
        clearPending()
        if (items.isEmpty()) return listSummary(items, today)
        index = (index + by + items.size) % items.size
        return sentence()
    }

    /** Silme iki dokunuş ister (yanlışlıkla silinmesin). */
    fun delete(now: Long, again: String = "tekrar dokunun"): String {
        val record = current ?: return listSummary(items, today)
        if (pendingKey != record.key || now - pendingAt >= deleteConfirmWindow) {
            pendingKey = record.key
            pendingAt = now
            return deleteConfirmSentence(record, items, again)
        }
        clearPending()
        val before = items
        remove(record.key)
        items = items.filter { it.key != record.key }
        index = index.coerceAtMost(maxOf(items.size - 1, 0))
        val message = deletedSentence(record, items.size, before)
        return if (items.isEmpty()) message else "$message ${sentence()}"
    }
}
