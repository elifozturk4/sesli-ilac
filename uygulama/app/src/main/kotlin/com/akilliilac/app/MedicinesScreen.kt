// "İlaçlarım": liste -> ilaç detayı -> silme onayı. Her adımda altta büyük dönüş düğmesi vardır.
package com.akilliilac.app

import android.content.Context
import android.graphics.Color
import android.media.AudioAttributes
import android.text.Editable
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.view.inputmethod.InputMethodManager
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import com.akilliilac.core.Day
import com.akilliilac.core.DrugList
import com.akilliilac.core.MedStatus
import com.akilliilac.core.MedicineRecord
import com.akilliilac.core.badgeText
import com.akilliilac.core.deletedSentence
import com.akilliilac.core.detailSentence
import com.akilliilac.core.displayName
import com.akilliilac.core.formatDateTr
import com.akilliilac.core.matchesSearch
import com.akilliilac.core.sortForListing
import com.akilliilac.core.statusOf
import com.akilliilac.core.statusSentence

internal const val GREEN = 0xFF185A40.toInt()
private const val PALE = 0xFFF4FAF7.toInt()
private const val MINT = 0xFFD6EDE2.toInt()
private const val DARK = 0xFF04342C.toInt()
private const val RED = 0xFFA32D2D.toInt()

private fun statusColor(s: MedStatus) = when (s) {
    MedStatus.EXPIRED -> RED
    MedStatus.SOON -> 0xFF854F0B.toInt()
    MedStatus.VALID -> GREEN
}

/** Silme düğmesi: tek kısa titreşim. Diğer düğmeler: iki kısa titreşim. Ses kapalı da olsa dokunuşun algılandığı hissedilir. */
@Suppress("DEPRECATION") // shortcut: API 26 öncesi için eski çağrı, minSdk 24
internal fun Context.buzz(run: Boolean) {
    val vibrator = getSystemService(Context.VIBRATOR_SERVICE) as? android.os.Vibrator ?: return
    // Erişilebilirlik titreşimi olarak işaretlenir: telefonun "dokunma titreşimi" ayarı bunu kısmasın.
    val usage = AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY).build()
    // Eski telefonların motoru 50 ms'lik darbeyi neredeyse hissettirmiyor.
    vibrator.vibrate(if (run) longArrayOf(0, 90, 80, 90) else longArrayOf(0, 90), -1, usage)
}

class MedicinesScreen(
    context: Context,
    private val store: MedicineStore,
    private val speech: Speech,
    private val drugs: DrugList,
    private val today: Day,
    private val toCamera: () -> Unit,
) : LinearLayout(context) {
    private var parent: (() -> Unit)? = null // telefonun geri tuşunun döneceği adım

    init {
        orientation = VERTICAL
        setBackgroundColor(PALE)
        isFocusableInTouchMode = true // açılışta arama kutusu odaklanıp klavyeyi açmasın
        showList()
    }

    /** Geri tuşu: bir önceki adıma döner; listedeyken false (kameraya dönülür). */
    fun back(): Boolean {
        val step = parent ?: return false
        step()
        return true
    }

    private fun showList() {
        parent = null
        val items = sortForListing(store.items, today)
        val rows = column().apply { setPadding(0, 0, 0, 0) }
        fun fill(query: String) {
            rows.removeAllViews()
            val found = items.filter { matchesSearch(displayName(it, items), query) }
            if (found.isEmpty()) {
                val empty = if (items.isEmpty()) "Kayıtlı ilaç yok" else "Bu adda ilaç yok"
                rows.addView(context.label(empty, 24f, DARK, true))
            }
            for (record in found) rows.addView(row(record, items), margins(bottom = 12))
        }
        val search = EditText(context).apply {
            hint = "🔍  İlaç ara..."
            textSize = 22f
            setTextColor(DARK)
            setHintTextColor(0xFF4A514E.toInt())
            setSingleLine()
            background = frame(Color.WHITE, 0xFFC5D6CE.toInt())
            setPadding(context.dp(16), context.dp(12), context.dp(16), context.dp(12))
            addTextChangedListener(object : TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
                override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
                override fun afterTextChanged(s: Editable) = fill(s.toString())
            })
        }
        fill("")
        val content = column().apply {
            addView(context.label("Kayıtlı ilaçlarınızı görüntüleyin.", 17f, DARK).apply { gravity = Gravity.CENTER })
            addView(search, margins(top = 10))
            addView(context.label("Kayıtlı ilaçlarım", 24f, DARK, true), margins(top = 14, bottom = 8))
            addView(rows)
        }
        val header = LinearLayout(context).apply {
            gravity = Gravity.CENTER_VERTICAL
            setPadding(context.dp(12), context.dp(12), context.dp(12), 0)
            val back = button("‹", MINT, GREEN, 34f) { toCamera() }
            back.background = rounded(MINT, context.dp(28))
            back.contentDescription = "Kameraya dön"
            back.setPadding(0, 0, 0, 0)
            addView(back, LayoutParams(context.dp(56), context.dp(56)))
            val title = context.label("İlaçlarım", 34f, DARK, true).apply { gravity = Gravity.CENTER }
            addView(title, LayoutParams(0, -2, 1f))
            val pill = context.label("💊", 26f, DARK).apply { // yalnız süs
                gravity = Gravity.CENTER
                background = rounded(MINT, context.dp(28))
                importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
            }
            addView(pill, LayoutParams(context.dp(56), context.dp(56)))
        }
        page(header, content, button("📷  KAMERAYA DÖN", GREEN, Color.WHITE) { toCamera() })
    }

    /** Listedeki ilaç: ada ya da oka dokununca detay, alttaki düğme sesli okur. */
    private fun row(r: MedicineRecord, all: List<MedicineRecord>): View {
        val status = statusOf(r, today)
        val name = displayName(r, all)
        val top = LinearLayout(context).apply {
            gravity = Gravity.CENTER_VERTICAL
            val left = column().apply {
                setPadding(0, 0, 0, 0)
                addView(context.label(name, 30f, DARK, true))
                if (status != MedStatus.VALID) addView(context.label(badgeText(r, today), 18f, statusColor(status), true))
            }
            val arrow = column().apply {
                setPadding(0, 0, 0, 0)
                gravity = Gravity.CENTER_HORIZONTAL
                addView(context.label("›", 36f, GREEN, true).apply { gravity = Gravity.CENTER })
                addView(context.label("Detayları gör", 15f, GREEN, true))
            }
            addView(left, LayoutParams(0, -2, 1f))
            addView(arrow, LayoutParams(-2, -2))
            contentDescription = "$name. ${statusSentence(r, today)} Detayları gör."
            isFocusable = true
            setOnClickListener {
                context.buzz(run = true)
                showDetail(r)
            }
        }
        return column().apply {
            background = frame(Color.WHITE, statusColor(status))
            addView(top)
            addView(
                button("🔊  Sesli dinle", MINT, DARK, 22f) { speak(r) }.apply { contentDescription = "$name. Sesli dinle" },
                margins(top = 8),
            )
        }
    }

    private fun showDetail(r: MedicineRecord) {
        parent = ::showList
        val status = statusOf(r, today)
        val card = column().apply {
            background = frame(Color.WHITE, statusColor(status))
            fun line(text: String, size: Float, color: Int = DARK, bold: Boolean = false) =
                addView(context.label(text, size, color, bold), margins(top = 8))
            line(displayName(r), 34f, bold = true)
            drugs.groupFor(r.gtin)?.let { line("İlaç grubu: $it", 22f) }
            line("Son kullanma tarihi: ${formatDateTr(r.expiry, r.hasDay)}", 22f)
            line(statusSentence(r, today), 22f, statusColor(status), true)
        }
        val content = column().apply { addView(card) }
        val delete = button("İLACI SİL", Color.WHITE, RED) { confirmDelete(r) }
        delete.background = frame(Color.WHITE, RED)
        page(titleBar("İlaç detayı"), content, delete, button("‹  LİSTEYE DÖN", GREEN, Color.WHITE) { showList() })
    }

    private fun confirmDelete(r: MedicineRecord) {
        parent = { showDetail(r) }
        val name = displayName(r)
        val content = column().apply {
            addView(context.label("$name silinsin mi?", 30f, DARK, true).apply { gravity = Gravity.CENTER })
            addView(button("EVET, SİL", RED, Color.WHITE, buzzRun = false) { delete(r) }, margins(top = 32, height = 96))
            addView(button("VAZGEÇ", MINT, DARK) { showDetail(r) }, margins(top = 32, height = 96))
        }
        page(titleBar("İlacı sil"), content)
        speech.say("$name. Listeden silinsin mi?")
    }

    private fun delete(r: MedicineRecord) {
        val before = store.items
        store.remove(r.key)
        showList()
        speech.say(deletedSentence(r, store.items.size, before))
    }

    private fun speak(r: MedicineRecord) = speech.say(detailSentence(r, drugs.groupFor(r.gtin), today))

    private fun titleBar(title: String) = context.label(title, 30f, Color.WHITE, true).apply {
        gravity = Gravity.CENTER
        setBackgroundColor(GREEN)
        setPadding(context.dp(16), context.dp(14), context.dp(16), context.dp(14))
    }

    /** Üstte başlık, ortada kayan içerik, altta sabit düğmeler. */
    private fun page(header: View, content: View, vararg bottom: View) {
        context.getSystemService(InputMethodManager::class.java).hideSoftInputFromWindow(windowToken, 0)
        removeAllViews()
        addView(header, LayoutParams(-1, -2))
        addView(ScrollView(context).apply { addView(content) }, LayoutParams(-1, 0, 1f))
        for (view in bottom) addView(view, margins(top = 4, bottom = 8, side = 12, height = 72))
    }

    private fun column() = LinearLayout(context).apply {
        orientation = VERTICAL
        setPadding(context.dp(12), context.dp(12), context.dp(12), context.dp(12))
    }

    private fun margins(top: Int = 0, bottom: Int = 0, side: Int = 0, height: Int = 0) =
        LayoutParams(-1, if (height == 0) -2 else context.dp(height)).apply {
            setMargins(context.dp(side), context.dp(top), context.dp(side), context.dp(bottom))
        }

    private fun frame(fill: Int, stroke: Int) = rounded(fill, context.dp(14)).apply { setStroke(context.dp(2), stroke) }

    private fun button(
        text: String, color: Int, textColor: Int, size: Float = 26f, buzzRun: Boolean = true, act: () -> Unit,
    ) = context.bigButton(text, size, color, textColor).apply {
        setOnClickListener {
            context.buzz(run = buzzRun)
            act()
        }
    }
}
