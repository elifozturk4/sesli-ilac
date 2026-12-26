// Kotlin çekirdeğinin Python referansıyla (ve gerçek model çıktısıyla) aynı sonucu verdiğini doğrular.
// Vektörler mobile_app/test altındaki dosyaların kopyasıdır (python -m scripts.export_parity_vectors).
package com.akilliilac.core

import com.google.gson.JsonArray
import com.google.gson.JsonElement
import com.google.gson.JsonObject
import com.google.gson.JsonParser
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

private fun bytes(name: String) =
    object {}.javaClass.getResourceAsStream("/$name")!!.use { it.readBytes() }

private fun json(name: String): JsonElement = JsonParser.parseString(bytes(name).toString(Charsets.UTF_8))

private fun JsonElement.textOrNull(): String? = if (isJsonNull) null else asString
private fun JsonArray.strings() = map { it.asString }

private fun drug(value: JsonElement): Drug {
    if (!value.isJsonObject) return Drug(value.asString)
    val o: JsonObject = value.asJsonObject
    return Drug(o["ad"].asString, o["etkin"]?.textOrNull(), o["grup"]?.textOrNull())
}

class ParityTest {
    @Test
    fun karekodMatchesPython() {
        val data = json("karekod_vectors.json").asJsonObject
        val today = Day.parse(data["today"].asString)
        val drugs = DrugList(data["drugs"].asJsonObject.entrySet().associate { it.key to drug(it.value) })
        val vectors = data["vectors"].asJsonArray
        assertTrue(vectors.size() > 0)
        for (element in vectors) {
            val v = element.asJsonObject
            val codes = v["raws"].asJsonArray.strings().map(::parseKarekod)
            for ((i, code) in codes.withIndex()) {
                val expected = v["parsed"].asJsonArray[i].asJsonObject
                val fields = expected["fields"].asJsonObject.entrySet().associate { it.key to it.value.asString }
                assertEquals("$v", fields, code.fields)
                assertEquals("$v", expected["error"].textOrNull(), code.error)
                assertEquals("$v", expected["gtin"].textOrNull(), code.gtin)
            }
            val code = codes.singleOrNull() ?: continue
            val expiry = code.expiry(today)
            assertEquals("$v", v["status"].asString == "ok", expiry != null)
            if (expiry == null) continue
            // Uygulama marka adını kısaltır; "Karekod okundu." ve parti numarasını söylemez.
            val expected = v["messages"].asJsonArray.strings()
                .filter { it != "Karekod okundu." && !it.startsWith("Parti numarası") }
                .map { if (it.startsWith("İlaç: ")) "İlaç: ${shortName(drugs.nameFor(code.gtin)!!)}." else it }
            assertEquals("$v", expected, resultSentences(code, expiry, today, drugs))
        }
        println("karekod vektörü: ${vectors.size()}")
    }

    @Test
    fun guidanceMatchesPython() {
        val vectors = json("guidance_vectors.json").asJsonArray
        assertTrue(vectors.size() > 0)
        for (element in vectors) {
            val v = element.asJsonObject
            val dets = v["dets"].asJsonArray.map {
                val d = it.asJsonArray
                Detection(d[0].asString, d[1].asDouble, d[2].asDouble, d[3].asDouble, d[4].asDouble, d[5].asDouble)
            }
            // Python kuralıyla karşılaştırma onun kutu eşiğiyle yapılır; cümleler bilerek kısaltıldı, yalnız karar karşılaştırılır.
            val g = guideUser(dets, v["w"].asDouble, v["h"].asDouble, boxConf = minConf)
            // Kutu var, karekod yok: Kotlin sürümü kutu boyutuna göre yaklaştır/uzaklaştır da diyebilir (Python'da yok).
            val sizeAware = setOf("box_closer", "farther")
            val got = g.guide.name.lowercase()
            if (v["guide"].asString == "turn_box" && got in sizeAware) continue
            assertEquals("$v", v["guide"].asString, got)
        }
        println("yönlendirme vektörü: ${vectors.size()}")
    }

    /** Kayıtlar ilk (6 sınıflı) modelden alındı: çözücünün genel doğruluğunu sınar. */
    @Test
    fun decoderMatchesUltralytics() {
        val names = listOf("ilac_kutusu", "karekod", "skt_bolgesi", "ezik", "yirtik", "islak_deforme")
        for (element in json("fixture.json").asJsonArray) {
            val m = element.asJsonObject
            val buffer = ByteBuffer.wrap(bytes("${m["name"].asString}.bin")).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            val output = FloatArray(buffer.remaining()).also { buffer.get(it) }
            val w = m["w"].asInt
            val h = m["h"].asInt
            val dets = decodeYolo(output, m["n"].asInt, Letterbox(w, h, m["input"].asInt), w, h, names = names)
            val expected = m["expected"].asJsonArray
            assertEquals("kutu sayısı ${m["name"]}", expected.size(), dets.size)
            for (item in expected) {
                val e = item.asJsonArray
                val x1 = e[2].asDouble
                val y1 = e[3].asDouble
                val x2 = e[4].asDouble
                val y2 = e[5].asDouble
                val (best, overlap) = dets.filter { it.className == e[0].asString }.map { d ->
                    val inter = maxOf(0.0, minOf(d.x2, x2) - maxOf(d.x1, x1)) * maxOf(0.0, minOf(d.y2, y2) - maxOf(d.y1, y1))
                    d to inter / ((d.x2 - d.x1) * (d.y2 - d.y1) + (x2 - x1) * (y2 - y1) - inter)
                }.maxByOrNull { it.second }!!
                assertTrue("kutu örtüşmesi: $e", overlap > 0.95)
                assertEquals(e[1].asDouble, best.confidence, 0.02)
            }
        }
    }
}
