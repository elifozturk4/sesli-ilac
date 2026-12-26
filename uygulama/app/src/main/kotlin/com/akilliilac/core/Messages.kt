// core/speech.py ve core/expiry_check.py dosyalarının Kotlin karşılığı.
package com.akilliilac.core

val aylar = listOf(
    "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz",
    "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık",
)

const val msgNoTurkishVoice = "Telefonda Türkçe ses yüklü değil. Ayarlar, Erişilebilirlik, Metin okuma çıkışı " +
    "bölümünden Google Konuşma Hizmetleri için Türkçe sesi indirin."

fun formatDateTr(d: Day, hasDay: Boolean): String {
    val monthYear = "${aylar[d.month - 1]} ${d.year}"
    return if (hasDay) "${d.day} $monthYear" else monthYear
}

fun expiryMessages(expiry: Expiry, today: Day): List<String> {
    val daysLeft = expiry.date.toEpochDay() - today.toEpochDay()
    val date = "Son kullanma tarihi ${formatDateTr(expiry.date, expiry.hasDay)}."
    return when {
        daysLeft < 0 -> listOf("Dikkat! Bu ilacın son kullanma tarihi geçmiş.", date)
        daysLeft == 0L -> listOf(date, "Son kullanma tarihi bugün doluyor.")
        daysLeft <= soonDays -> listOf(date, "Son kullanma tarihine $daysLeft gün kaldı.")
        else -> listOf(date, "Tarih henüz geçmemiştir.")
    }
}
