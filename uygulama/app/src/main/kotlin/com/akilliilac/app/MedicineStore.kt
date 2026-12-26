// Kayıtlar YALNIZCA telefonda tutulur; internete gönderilmez.
package com.akilliilac.app

import android.content.Context
import com.akilliilac.core.MedicineRecord
import com.akilliilac.core.decodeRecords
import com.akilliilac.core.encodeRecords
import com.akilliilac.core.upsert

private const val KEY = "ilaclarim_v1"

class MedicineStore(context: Context) {
    private val prefs = context.getSharedPreferences("ilaclar", Context.MODE_PRIVATE)
    var items: List<MedicineRecord> = decodeRecords(prefs.getString(KEY, "").orEmpty())
        private set

    fun save(record: MedicineRecord) = replace(upsert(items, record))

    fun remove(key: String) = replace(items.filter { it.key != key })

    private fun replace(new: List<MedicineRecord>) {
        items = new
        prefs.edit().putString(KEY, encodeRecords(new)).apply()
    }
}
