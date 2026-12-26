// Önceden kaydedilmiş cümleler (assets/lily). Klasör silinirse uygulama yalnız telefon sesiyle konuşur.
package com.akilliilac.core

// Cümle sonu, iki nokta ve "Son kullanma tarihi" ile tarih arası: ad, grup ve tarih tek tek kaydedilir, birleşimleri değil.
private val SENTENCE_END = Regex("""(?<=[.!?:])\s+|(?<=Son kullanma tarihi)\s+(?=(\d{1,2} )?\p{Lu}\p{L}+ \d{4}\.)""")

fun sentencesOf(text: String): List<String> = text.trim().split(SENTENCE_END)

/** Satır biçimi: dosya adı, sekme, cümle. */
fun parseClipList(text: String): Map<String, String> = text.lines().mapNotNull { line ->
    val parts = line.trimEnd().split('\t')
    if (parts.size == 2) parts[1] to parts[0] else null
}.toMap()

/** [text]'in bütün cümlelerinin kaydı varsa dosyalar; biri bile eksikse null (iki ses karışmasın). */
fun clipsFor(text: String, clips: Map<String, String>): List<String>? {
    val files = sentencesOf(text).map { clips[it] ?: return null }
    return files.ifEmpty { null }
}
