package com.akilliilac.core

/** Saat içermeyen takvim günü. java.time Android 8.0 istediği için (uygulama 7.0'ı destekliyor) kendi tipimiz. */
data class Day(val year: Int, val month: Int, val day: Int) : Comparable<Day> {
    /** 1970-01-01'den bu yana geçen gün sayısı (Gregoryen takvim). */
    fun toEpochDay(): Long {
        val y = (if (month <= 2) year - 1 else year).toLong()
        val era = Math.floorDiv(y, 400L)
        val yoe = y - era * 400
        val mp = (month + 9) % 12
        val doy = (153 * mp + 2) / 5 + day - 1
        val doe = yoe * 365 + yoe / 4 - yoe / 100 + doy
        return era * 146097 + doe - 719468
    }

    override fun compareTo(other: Day): Int = toEpochDay().compareTo(other.toEpochDay())

    /** yyyy-MM-dd */
    override fun toString(): String =
        "${year.toString().padStart(4, '0')}-${month.toString().padStart(2, '0')}-${day.toString().padStart(2, '0')}"

    companion object {
        fun daysInMonth(year: Int, month: Int): Int = when (month) {
            2 -> if (year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)) 29 else 28
            4, 6, 9, 11 -> 30
            else -> 31
        }

        /** "yyyy-MM-dd" ile başlayan metni okur. */
        fun parse(iso: String): Day =
            Day(iso.substring(0, 4).toInt(), iso.substring(5, 7).toInt(), iso.substring(8, 10).toInt())
    }
}
