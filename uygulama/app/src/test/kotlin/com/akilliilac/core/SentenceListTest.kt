// Uygulamanın söyleyebileceği cümle parçalarını uygulamanın kendi koduyla üretir -> build/lily/cumleler.txt
// (Lily kayıtları bu dosyadan yapılır.)
package com.akilliilac.core

import com.akilliilac.app.msgBackToCamera
import com.akilliilac.app.msgCameraDenied
import com.akilliilac.app.msgCameraFailed
import com.akilliilac.app.msgDarkTorch
import com.akilliilac.app.msgIntroNoModel
import com.akilliilac.app.msgIntroScan
import com.akilliilac.app.msgNothingToRepeat
import com.akilliilac.app.msgSwipeDeleteFirst
import com.akilliilac.app.msgSwipeIntro
import com.google.gson.JsonParser
import org.junit.Assert.assertNotNull
import org.junit.Test
import java.io.File

class SentenceListTest {
    @Test
    fun writeSentenceList() {
        val out = LinkedHashSet<String>()
        fun say(text: String) = out.addAll(sentencesOf(text))
        val today = Day(2026, 12, 8)

        listOf(
            msgBackToCamera, msgCameraDenied, msgCameraFailed, msgDarkTorch, msgIntroNoModel, msgIntroScan,
            msgNothingToRepeat, msgSwipeIntro, msgSwipeDeleteFirst, msgStuckHint, msgSeveralBoxes, msgNameUnknown,
            listSummary(emptyList(), today),
            "Listeniz şimdi boş.",
        ).forEach(::say)
        Guide.values().forEach { say(it.message) }
        listOf("Tekrar söyle", "İlaçlarım", "Önceki ilaç", "Sonraki ilaç", "Kameraya dön")
            .forEach { say("$it.") }

        // Sayılı cümleler: 30 ilaca kadar listede, 30 güne kadar kalan süre
        fun record(expiry: Day, name: String? = null) = MedicineRecord("k", "g", expiry, true, 0, name = name)
        val past = Day(2025, 1, 1)
        val soon = Day(2026, 12, 20)
        for (n in 1..30) {
            val expired = List(n) { record(past) }
            say(listSummary(expired, today))
            say(listSummary(List(n) { record(soon) }, today))
            for (i in 0 until n) say(itemSentence(record(past), today))
            say(deletedSentence(record(past), n))
            val left = record(Day(2027, 1, 1))
            val day = Day(2027, 1, 1)
            val before = generateSequence(Day(2026, 12, 1)) { Day(it.year, it.month, it.day + 1) }.take(31)
                .first { day.toEpochDay() - it.toEpochDay() == n.toLong() }
            say(statusSentence(left, before))
            expiryMessages(Expiry(day, true), before).forEach(::say)
        }
        for (expiry in listOf(past, today, Day(2030, 1, 1))) {
            say(statusSentence(record(expiry), today))
            expiryMessages(Expiry(expiry, true), today).forEach(::say)
        }
        say(deleteConfirmSentence(record(past)))
        say(deleteConfirmSentence(record(past), again = "tekrar yukarı kaydırın"))

        // Tarihler: 2023-2033, günlü ve günsüz
        val lengths = intArrayOf(31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
        for (year in 2023..2033) for (month in 1..12) {
            say("Son kullanma tarihi ${formatDateTr(Day(year, month, 1), false)}.")
            for (d in 1..lengths[month - 1]) {
                if (month == 2 && d == 29 && year % 4 != 0) continue
                say("Son kullanma tarihi ${formatDateTr(Day(year, month, d), true)}.")
            }
        }

        // İlaç adları ve grupları
        val drugs = JsonParser.parseString(File("src/main/assets/ilac_listesi.json").readText())
            .asJsonObject.getAsJsonObject("ilaclar")
        for ((_, value) in drugs.entrySet()) {
            val name = if (value.isJsonObject) value.asJsonObject["ad"].asString else value.asString
            say("İlaç: ${shortName(name)}.")
            say("${shortName(name)}.")
            if (value.isJsonObject) value.asJsonObject["grup"]?.asString?.takeIf { it.isNotEmpty() }
                ?.let { say("İlaç grubu: $it.") }
        }

        File("build/lily").mkdirs()
        File("build/lily/cumleler.txt").writeText(out.joinToString("\n") + "\n")
        println("cümle parçası: ${out.size}")

        // Örnek okuma sonuçlarının her parçası listede olmalı
        val all = out.associateWith { it }
        val sample = Drug("PAROL 500 MG TABLET", "parasetamol", "ağrı kesici")
        say("İlaç grubu: ağrı kesici.")
        val list = DrugList(mapOf("8699999999994" to sample))
        val code = parseKarekod("(01)08699999999994(21)A(17)270831")
        val result = resultSentences(code, code.expiry(today)!!, today, list)
        assertNotNull(clipsFor(result.joinToString(" ").replace("İlaç grubu: ağrı kesici. ", ""), all))
        assertNotNull(clipsFor(itemSentence(record(Day(2027, 8, 31), sample.name), today), all))
        assertNotNull(clipsFor(detailSentence(record(Day(2027, 8, 31), sample.name), null, today), all))
        // Tanıtım kaydı eksikse açılışta telefon sesi konuşur
        val recorded = parseClipList(File("src/main/assets/lily/liste.tsv").readText())
        listOf(
            msgIntroScan, msgIntroNoModel, msgSwipeIntro, msgSwipeDeleteFirst, "Silmek için tekrar yukarı kaydırın.",
            "Tarih henüz geçmemiştir.",
        ).forEach { assertNotNull(clipsFor(it, recorded)) }
    }
}
