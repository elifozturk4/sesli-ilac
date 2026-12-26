// Flutter testlerinin Kotlin karşılığı.
package com.akilliilac.core

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

private val today = Day(2026, 11, 18)

private fun gtin(body: String): String {
    val total = body.map { it - '0' }.reversed().withIndex().sumOf { (i, d) -> d * if (i % 2 == 0) 3 else 1 }
    return body + (10 - total % 10) % 10
}

private val g1 = gtin("0869123456789")
private val g2 = gtin("0869999999999")
private fun code(g: String, serial: String, date: String = "270831") = parseKarekod("(01)$g(21)$serial(17)$date(10)LOT1")

private val box = Detection("karekod", 0.9, 0.0, 0.0, 10.0, 10.0)
private val codeGuide = Guidance(Guide.READY, box)
private val moveLeft = Guidance(Guide.MOVE_LEFT, box)
private val turnBox = Guidance(Guide.TURN_BOX)

private fun record(key: String, name: String?, expiry: Day, hasDay: Boolean = false) =
    MedicineRecord(key, "8690000000000", expiry, hasDay, 0, name = name)

class CoreTest {
    private fun ScanSession.frame(seconds: Double, guidance: Guidance?, codes: List<KarekodData> = emptyList(),
        speaking: Boolean = false) = onFrame((seconds * 1000).toLong(), today, guidance, codes, speaking)

    private fun read(action: FrameAction) = action is FrameAction.Result

    @Test
    fun epochDays() {
        assertEquals(0L, Day(1970, 1, 1).toEpochDay())
        assertEquals(11017L, Day(2000, 3, 1).toEpochDay())
        assertEquals(1L, Day(2028, 3, 1).toEpochDay() - Day(2028, 2, 29).toEpochDay())
    }

    @Test
    fun missingSeparatorStillReadsDate() {
        val c = parseKarekod("01${g1}21ABC123" + "17270831" + "10LOT42")
        assertEquals("270831", c.fields["17"])
        assertEquals("ABC123", c.serial)
        // Sondaki grup ayırıcısı kırpılmamalı: alan sınırı ondan anlaşılır
        assertEquals("AB", parseKarekod("01${g1}21AB$GS").serial)
    }

    @Test
    fun barcodeFallsBackToRawBytes() {
        val full = "01${g1}21AB${GS}17270831"
        val broken = full.replace(GS.toString(), "")
        assertEquals("270831", decodeBarcode(broken, full.toByteArray(Charsets.ISO_8859_1), today)!!.fields["17"])
        assertNull(decodeBarcode(null, null, today))
        assertNull(decodeBarcode("merhaba", ByteArray(0), today)!!.expiry(today))
    }

    @Test
    fun expiryMessagesValidAndPast() {
        assertEquals(
            listOf("Son kullanma tarihi Ağustos 2027.", "Tarih henüz geçmemiştir."),
            expiryMessages(Expiry(Day(2027, 8, 31), false), today),
        )
        assertEquals(
            "Dikkat! Bu ilacın son kullanma tarihi geçmiş.",
            expiryMessages(Expiry(Day(2025, 3, 31), false), today).first(),
        )
    }

    @Test
    fun sameBoxIsNotReadAgain() {
        val s = ScanSession(0)
        assertTrue(read(s.frame(1.0, codeGuide, listOf(code(g1, "A")))))
        for (i in 2..9) assertEquals(FrameAction.None, s.frame(i.toDouble(), codeGuide, listOf(code(g1, "A"))))
        assertTrue(read(s.frame(10.0, null, listOf(code(g2, "X")))))
        assertTrue(read(s.frame(11.0, null, listOf(code(g2, "Y", "250300")))))
    }

    @Test
    fun newBoxWaitsWhileSpeaking() {
        val s = ScanSession(0)
        s.frame(1.0, null, listOf(code(g1, "A")))
        assertEquals(FrameAction.None, s.frame(2.0, null, listOf(code(g2, "B")), speaking = true))
        assertTrue(read(s.frame(3.0, null, listOf(code(g2, "B")))))
    }

    @Test
    fun removedBoxIsReadAgainButVisibleBoxIsRemembered() {
        val s = ScanSession(0)
        s.frame(1.0, null, listOf(code(g1, "A")))
        s.frame(2.0, turnBox)
        s.frame(5.0, turnBox)
        assertNull(s.lastKey)
        assertTrue(read(s.frame(6.0, null, listOf(code(g1, "A")))))
        for (i in 7..17) s.frame(i.toDouble(), codeGuide)
        assertNotNull(s.lastKey)
        assertEquals(FrameAction.None, s.frame(18.0, codeGuide, listOf(code(g1, "A"))))
    }

    @Test
    fun guidanceIsThrottled() {
        val s = ScanSession(0)
        assertEquals(FrameAction.Speak(Guide.MOVE_LEFT.message), s.frame(1.0, moveLeft))
        assertEquals(FrameAction.None, s.frame(2.0, moveLeft))
        assertEquals(FrameAction.None, s.frame(4.5, moveLeft, speaking = true))
        assertEquals(FrameAction.None, s.frame(4.9, moveLeft))
        assertTrue(s.frame(5.0, moveLeft) is FrameAction.Speak)
    }

    @Test
    fun recordedClipsAreAllOrNothing() {
        val clips = parseClipList("000.wav\tBiraz sola.\r\n001.wav\tKutuyu çevirin.\nbozuk satır\n")
        assertEquals(listOf("000.wav", "001.wav"), clipsFor("Biraz sola. Kutuyu çevirin.", clips))
        assertNull(clipsFor("Biraz sola. Parol.", clips))
        assertNull(clipsFor("", clips))
    }

    @Test
    fun hintAfterEightSeconds() {
        val s = ScanSession(0)
        assertEquals(FrameAction.None, s.frame(1.0, turnBox)) // kutu 3 karede görülmeden konuşmaz
        assertEquals(FrameAction.None, s.frame(1.5, turnBox))
        assertTrue(s.frame(2.0, turnBox) is FrameAction.Speak)
        assertEquals(FrameAction.Hint(msgStuckHint), s.frame(9.0, turnBox))
        assertFalse(s.frame(20.0, turnBox) is FrameAction.Hint) // ipucu 16 saniyeden sık tekrarlanmaz
        assertTrue(s.frame(26.0, turnBox) is FrameAction.Hint)
    }

    @Test
    fun weakBoxCountsButWeakCodeDoesNot() {
        fun seen(name: String, conf: Double) = guideUser(listOf(Detection(name, conf, 25.0, 25.0, 75.0, 75.0)), 100.0, 100.0).guide
        assertEquals(Guide.TURN_BOX, seen("ilac_kutusu", 0.75))
        assertEquals(Guide.NO_PACKAGE, seen("ilac_kutusu", 0.2))
        assertEquals(Guide.NO_PACKAGE, seen("karekod", 0.3))
    }

    @Test
    fun boxWithoutCodeIsGuidedBySize() {
        fun boxOf(side: Double) = guideUser(
            listOf(Detection("ilac_kutusu", 0.9, 50 - side / 2, 50 - side / 2, 50 + side / 2, 50 + side / 2)), 100.0, 100.0,
        ).guide
        assertEquals(Guide.BOX_CLOSER, boxOf(20.0))
        assertEquals(Guide.TURN_BOX, boxOf(60.0))
        assertEquals(Guide.FARTHER, boxOf(95.0))
    }

    @Test
    fun infoQrIsNotGuidedTo() {
        val info = Detection("qr", 1.0, 35.0, 35.0, 65.0, 65.0)
        val onQr = Detection("karekod", 0.9, 45.0, 45.0, 55.0, 55.0)
        val real = Detection("karekod", 0.8, 5.0, 45.0, 15.0, 55.0)
        fun seen(vararg dets: Detection) = guideUser(dets.toList(), 100.0, 100.0, infoCodes = listOf(info))
        assertEquals(Guide.INFO_CODE, seen(onQr).guide)
        assertEquals(Guide.INFO_CODE, seen().guide)
        assertEquals(real, seen(onQr, real).code) // asıl karekod da görünüyorsa ona yönlendir
    }

    @Test
    fun noHintWithoutBox() {
        val s = ScanSession(0)
        assertFalse(s.frame(20.0, Guidance(Guide.NO_PACKAGE)) is FrameAction.Hint)
        val empty = Guidance(Guide.NO_PACKAGE)
        val says = FrameAction.Speak(Guide.NO_PACKAGE.message)
        assertEquals(says, s.frame(26.0, empty)) // 6 saniye kutu yoksa söyler
        assertEquals(FrameAction.None, s.frame(31.0, empty)) // 8 saniye dolmadan tekrarlamaz
        assertEquals(says, s.frame(35.0, empty))
        s.frame(50.0, turnBox)
        s.frame(50.5, turnBox)
        assertTrue(s.frame(51.0, turnBox) is FrameAction.Hint)
        assertTrue(ScanSession(0).frame(20.0, null) is FrameAction.Hint) // model yoksa
    }

    @Test
    fun codesWithoutDateAreIgnoredAndTwoBoxesWarn() {
        val s = ScanSession(0)
        val ignored = listOf(parseKarekod("(01)$g1(21)A"), parseKarekod("https://ornek.com"))
        assertEquals(FrameAction.None, s.frame(1.0, null, ignored))
        val two = s.frame(5.0, null, listOf(code(g1, "A"), code(g2, "B")))
        assertTrue((two as FrameAction.Speak).text.contains("birden fazla"))
    }

    @Test
    fun resultSentencesUseShortName() {
        val drugs = DrugList(mapOf(g1.substring(1) to Drug("PAROL 500 MG TABLET, 20 TABLET", "parasetamol")))
        val c = code(g1, "A")
        assertEquals(
            listOf("İlaç: Parol.", "Son kullanma tarihi 31 Ağustos 2027.", "Tarih henüz geçmemiştir."),
            resultSentences(c, c.expiry(today)!!, today, drugs),
        )
    }

    @Test
    fun medicineListSentences() {
        val parol = record("p", "PAROL 500 MG TABLET", Day(2027, 8, 31))
        val majezik = record("m", "MAJEZIK 100 MG", Day(2025, 3, 31))
        val augmentin = record("a", "AUGMENTIN 1000 MG", Day(2026, 11, 30), true)
        val unknown = record("x", null, Day(2028, 1, 31))
        assertEquals(listOf("m", "a", "p", "x"),
            sortForListing(listOf(parol, unknown, augmentin, majezik), today).map { it.key })
        assertEquals(
            "Kayıtlı 3 ilacınız var. Dikkat: 1 ilacın son kullanma tarihi geçmiş. 1 ilacın tarihi 30 gün içinde doluyor.",
            listSummary(listOf(parol, majezik, augmentin), today),
        )
        assertEquals("Majezik. Son kullanma tarihi Mart 2025. Tarihi geçmiş.",
            itemSentence(majezik, today))
        assertEquals("Augmentin. Son kullanma tarihi 30 Kasım 2026. Tarihine 12 gün kaldı.",
            itemSentence(augmentin, today))
        assertEquals("Majezik. Silindi. Listeniz şimdi boş.", deletedSentence(majezik, 0))
    }

    @Test
    fun recordsSurviveSaveAndLoad() {
        val a = record("a", "PAROL 500 MG TABLET", Day(2027, 8, 31)).copy(serial = "S1", hasDay = true)
        val b = record("b", null, Day(2025, 3, 31))
        assertEquals(listOf(a, b), decodeRecords(encodeRecords(listOf(a, b))))
        assertEquals(emptyList<MedicineRecord>(), decodeRecords(""))
        assertEquals(listOf(b), decodeRecords("bozuk satır\n" + encodeRecords(listOf(b))))
        assertEquals(listOf(a.copy(lot = "L"), b), upsert(listOf(a, b), a.copy(lot = "L")))
        assertEquals(2, upsert(listOf(a), b).size)
    }

    @Test
    fun detailSentenceSaysNameGroupDateAndStatus() {
        val r = record("p", "PAROL 500 MG TABLET", Day(2030, 8, 31))
        val text = detailSentence(r, "ağrı kesici", today)
        assertTrue(text, text.startsWith("İlaç: Parol. İlaç grubu: ağrı kesici. Son kullanma tarihi "))
        assertTrue(text, text.endsWith("Tarih henüz geçmemiştir."))
    }

    @Test
    fun searchIgnoresCaseAndTurkishLetters() {
        assertTrue(matchesSearch("İburamin", "ibu"))
        assertTrue(matchesSearch("Şurup", "SUR"))
        assertTrue(matchesSearch("Parol", ""))
        assertFalse(matchesSearch("Parol", "maj"))
    }

    @Test
    fun browsingAndTwoStepDelete() {
        val old = record("m", "MAJEZIK 100 MG", Day(2025, 3, 31))
        val ok = record("p", "PAROL 500 MG TABLET", Day(2027, 8, 31))
        val removed = mutableListOf<String>()
        val b = MedicineBrowser(listOf(ok, old), today) { removed.add(it) }
        assertTrue(b.first().startsWith("Majezik."))
        assertTrue(b.previous().startsWith("Parol.")) // başa dönerek
        assertTrue(b.next().startsWith("Majezik."))
        assertTrue(b.next().startsWith("Parol."))
        assertTrue(b.delete(0).contains("silinsin mi"))
        assertTrue(b.delete(9000).contains("silinsin mi")) // süre doldu: yeniden sorar
        b.previous() // başka düğme onayı iptal eder
        b.next()
        assertTrue(b.delete(10000, "tekrar yukarı kaydırın").endsWith("Silmek için tekrar yukarı kaydırın."))
        assertEquals(emptyList<String>(), removed)
        assertTrue(b.delete(11000).startsWith("Parol. Silindi. Kayıtlı 1 ilacınız kaldı. Majezik."))
        assertEquals(listOf("p"), removed)
        b.delete(12000)
        assertEquals("Majezik. Silindi. Listeniz şimdi boş.", b.delete(13000))
        assertNull(b.current)
    }

    @Test
    fun namesAreSpeakable() {
        assertEquals("Yüzde 0,4 lidodeks 5 mililitre damar içi", speakableName("% 0,4 LIDODEKS 5 ML IV"))
        assertEquals("Aklav bid 200 miligram/28,5 miligram pediyatrik süspansiyon hazırlamak için kuru toz",
            speakableName("AKLAV BID 200 MG/28,5 MG PEDİYATRİK SÜSPANSİYON HAZIRLAMAK İÇİN KURU TOZ"))
        assertEquals("Warfmadin 5 miligram tablet", speakableName("WARFMADİN 5 MG TABLET"))
        assertEquals("İnsülin kalem", speakableName("İNSÜLİN KALEM"))
        assertEquals("Parol", shortName("PAROL 500 MG FILM KAPLI TABLET, 20 TABLET"))
        assertEquals("Lidodeks",
            shortName("% 0,4 LIDODEKS %5 DEKSTROZ İÇİNDE I.V. İNFÜZYON İÇİN ÇÖZELTİ, 250 ML SETLİ"))
        assertEquals(speakableName("500 MG TABLET"), shortName("500 MG TABLET"))
        assertEquals("yüzde 25", doseOf("HAMETAN %25 MERHEM, 30 G"))
        assertNull(doseOf("INSULIN KALEM"))
        val b50 = record("b1", "BELOC 50 MG TABLET", Day(2027, 1, 31))
        val b100 = record("b2", "BELOC 100 MG TABLET", Day(2027, 1, 31))
        assertEquals("Beloc", displayName(b50))
        assertEquals("Beloc 50 miligram", displayName(b50, listOf(b50, b100)))
    }

    @Test
    fun lumaAndDarkness() {
        assertEquals(200.0, meanLuma(ByteArray(1000) { 200.toByte() }), 0.0)
        val watcher = DarknessWatcher(needed = 3)
        assertEquals(listOf(false, false, true, false), List(4) { watcher.update(5.0) })
    }

    @Test
    fun badgeAndFramePosition() {
        val today = Day(2026, 12, 4)
        fun record(expiry: Day) = MedicineRecord("k", "g", expiry, true, 0)
        assertEquals("10 gün kaldı", badgeText(record(Day(2026, 12, 14)), today))
        assertEquals("Bugün doluyor", badgeText(record(today), today))
        assertEquals("Tarihi geçmiş", badgeText(record(Day(2026, 12, 3)), today))
        assertEquals("Geçerli", badgeText(record(Day(2027, 8, 1)), today))
        // 720x1280 görüntü 720x640 görünümü doldurur: üstten ve alttan 320 piksel kırpılır
        val box = boxOnView(Detection("karekod", 0.9, 0.0, 320.0, 360.0, 640.0), 720.0, 1280.0, 720.0, 640.0)
        assertArrayEquals(doubleArrayOf(0.0, 0.0, 360.0, 320.0), box, 0.001)
    }
}
