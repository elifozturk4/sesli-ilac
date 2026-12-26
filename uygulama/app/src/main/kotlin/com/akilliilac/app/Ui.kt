// İki ekranın ortak görünümü. Renk tek başına anlam taşımaz: her durumda başlık yazısı ve simge de vardır.
package com.akilliilac.app

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.view.Gravity
import android.text.SpannableString
import android.text.Spanned
import android.text.style.RelativeSizeSpan
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import com.akilliilac.core.Day
import com.akilliilac.core.MedStatus
import com.akilliilac.core.MedicineRecord
import com.akilliilac.core.badgeText
import com.akilliilac.core.displayName
import com.akilliilac.core.formatDateTr
import com.akilliilac.core.statusOf

const val NAVY = 0xFF10233F.toInt()
const val INK = 0xFF1A1A1A.toInt()

fun Context.dp(value: Int) = (value * resources.displayMetrics.density).toInt()

fun rounded(color: Int, radius: Int) = GradientDrawable().apply {
    setColor(color)
    cornerRadius = radius.toFloat()
}

fun Context.bigButton(label: CharSequence, size: Float, color: Int, textColor: Int = Color.BLACK) = Button(this).apply {
    text = label
    textSize = size
    setTextColor(textColor)
    typeface = Typeface.DEFAULT_BOLD
    isAllCaps = false
    stateListAnimator = null
    background = RippleDrawable(ColorStateList.valueOf(0x55000000), rounded(color, dp(20)), null)
}

/** İlk satır normal boyda, kalanı [scale] oranında. */
fun twoSizes(first: String, rest: String, scale: Float) = SpannableString("$first\n$rest").apply {
    setSpan(RelativeSizeSpan(scale), first.length + 1, length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
}

private fun toneColor(s: MedStatus) = when (s) {
    MedStatus.EXPIRED -> 0xFFC62828.toInt()
    MedStatus.SOON -> 0xFFFFB300.toInt()
    MedStatus.VALID -> 0xFF00794F.toInt()
}

private fun onTone(s: MedStatus) = if (s == MedStatus.SOON) INK else Color.WHITE

private fun toneTitle(s: MedStatus) = when (s) {
    MedStatus.EXPIRED -> "TARİHİ GEÇMİŞ"
    MedStatus.SOON -> "YAKINDA DOLUYOR"
    MedStatus.VALID -> "GEÇERLİ"
}

private fun toneIcon(s: MedStatus) = when (s) {
    MedStatus.EXPIRED -> "!"
    MedStatus.SOON -> "⏱\uFE0E"
    MedStatus.VALID -> "✓"
}

/** Okuma anında titreşim sayısı: geçmiş 3, yakında 2, geçerli 1. */
fun tonePulses(s: MedStatus?) = when (s) {
    MedStatus.EXPIRED -> 3
    MedStatus.SOON -> 2
    else -> 1
}

fun Context.label(value: CharSequence, size: Float, color: Int, bold: Boolean = false) = TextView(this).apply {
    text = value
    textSize = size
    setTextColor(color)
    if (bold) typeface = Typeface.DEFAULT_BOLD
}

private fun Context.column(color: Int, gravity: Int) = LinearLayout(this).apply {
    orientation = LinearLayout.VERTICAL
    this.gravity = gravity
    background = rounded(color, dp(18))
    setPadding(dp(18), dp(14), dp(18), dp(14))
}

/** Okuma sonucu kartı. Renk tek başına anlam taşımaz: her durumda simge ve başlık yazısı da vardır. */
fun Context.resultCard(r: MedicineRecord, group: String?, today: Day): LinearLayout {
    val status = statusOf(r, today)
    val color = onTone(status)
    return column(toneColor(status), Gravity.CENTER_HORIZONTAL).apply {
        val icon = label(toneIcon(status), 34f, toneColor(status), true).apply {
            gravity = Gravity.CENTER
            includeFontPadding = false
            background = rounded(color, dp(32))
        }
        addView(icon, LinearLayout.LayoutParams(dp(64), dp(64)))
        fun line(value: String, size: Float, bold: Boolean = false) =
            addView(label(value, size, color, bold).apply { gravity = Gravity.CENTER })
        line(toneTitle(status), 30f, true)
        line(listOfNotNull(if (r.name == null) "Adı listede yok" else displayName(r), group).joinToString(" • "), 22f)
        line("Son kullanma: ${formatDateTr(r.expiry, r.hasDay)}", 22f)
        if (status == MedStatus.SOON) line(badgeText(r, today), 22f, true)
    }
}

