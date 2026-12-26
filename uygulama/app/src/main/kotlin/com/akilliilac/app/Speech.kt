// Türkçe seslendirme, "okundu" bip sesi ve titreşim.
package com.akilliilac.app

import android.content.Context
import android.media.AudioAttributes
import android.media.MediaPlayer
import android.media.SoundPool
import android.os.Handler
import android.os.Looper
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.view.HapticFeedbackConstants
import android.view.View
import android.view.accessibility.AccessibilityManager
import com.akilliilac.core.clipsFor
import com.akilliilac.core.parseClipList
import java.util.Locale

private const val LILY_SPEED = 0.9f

/** Bütün çağrılar ana iş parçacığından yapılır. [onReady] ses motoru hazır olunca (ya da açılamayınca) çağrılır. */
class Speech(context: Context, private val view: View, onReady: () -> Unit) {
    /** Telefonda internetsiz çalışan bir Türkçe ses var mı? */
    var turkishReady = false
        private set
    var speaking = false
        private set

    /** Bir sonraki cümlenin başına eklenecek düğme adı. */
    var lead: String? = null

    private val accessibility = context.getSystemService(AccessibilityManager::class.java)

    /** TalkBack (ekran okuyucu) açık mı? */
    val screenReaderOn get() = accessibility.isTouchExplorationEnabled

    private val main = Handler(Looper.getMainLooper())
    private var lastId = 0
    private var whenDone: (() -> Unit)? = null
    private val sounds = SoundPool.Builder().setAudioAttributes(
        AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).build()
    ).build()
    private val beepId = context.assets.openFd("sounds/bip.wav").use { sounds.load(it, 1) }

    private lateinit var tts: TextToSpeech

    private val assets = context.assets
    private val clips = runCatching {
        parseClipList(assets.open("lily/liste.tsv").bufferedReader().use { it.readText() })
    }.getOrDefault(emptyMap())
    private val players = mutableListOf<MediaPlayer>()

    init {
        // Google motoru yüklü değilse Android telefonun varsayılan motoruna döner.
        tts = TextToSpeech(context, { status -> main.post { setUp(status); onReady() } }, "com.google.android.tts")
    }

    private fun setUp(status: Int) {
        if (status != TextToSpeech.SUCCESS) return
        val turkish = Locale("tr", "TR")
        val available = tts.isLanguageAvailable(turkish) >= TextToSpeech.LANG_AVAILABLE
        tts.language = turkish
        // İnternet gerektiren sesler seçilmez: internetsiz çalışmalı ve ilaç bilgisi telefondan çıkmamalı.
        val best = runCatching {
            tts.voices.orEmpty()
                .filter {
                    it.locale.toLanguageTag().startsWith("tr") && !it.isNetworkConnectionRequired &&
                        TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED !in it.features.orEmpty()
                }
                .maxByOrNull { it.quality * 10 - it.latency / 100 }
        }.getOrNull()
        if (best != null) tts.voice = best
        turkishReady = available && best != null
        tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(id: String) {}
            override fun onDone(id: String) = finished(id)
            @Deprecated("Deprecated in Java")
            override fun onError(id: String) = finished(id)
        })
    }

    private fun finished(id: String) {
        main.post {
            if (id != lastId.toString()) return@post // yerine yeni cümle başlamış
            speaking = false
            whenDone.also { whenDone = null }?.invoke()
        }
    }

    /**
     * Konuşan cümleyi kesip [text]'i söyler. [then] cümle bitince ya da yerine başka cümle gelince çalışır.
     * TalkBack açıksa mesaj ona iletilir: iki ses üst üste konuşmaz, kullanıcının ses/hız ayarı kullanılır.
     */
    @Suppress("DEPRECATION")
    fun say(message: String, then: (() -> Unit)? = null) {
        val text = lead?.let { "$it. $message" } ?: message
        lead = null
        val interrupted = whenDone
        whenDone = then
        speaking = true
        val id = (++lastId).toString()
        stopClips()
        val recorded = if (screenReaderOn) null else clipsFor(text, clips)
        if (recorded != null) {
            tts.stop()
            play(recorded, id)
        } else if (screenReaderOn) {
            tts.stop()
            view.announceForAccessibility(text)
            // TalkBack konuşmanın bittiğini bildirmez: süre metin uzunluğundan tahmin edilir.
            main.postDelayed({ finished(id) }, 600 + text.length * 70L)
        } else if (tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, id) != TextToSpeech.SUCCESS) {
            finished(id)
        }
        interrupted?.invoke()
    }

    /** Bütün parçalar önceden hazırlanıp birbirine bağlanır: cümleler arasında yükleme beklemesi olmaz. */
    private fun play(files: List<String>, id: String) {
        try {
            for (file in files) {
                val next = MediaPlayer()
                players += next
                assets.openFd("lily/$file").use { next.setDataSource(it.fileDescriptor, it.startOffset, it.length) }
                next.setOnErrorListener { _, _, _ -> finished(id); true }
                next.prepare()
            }
            // Hız ayarı hazır bir oynatıcıyı hemen başlatır; bu yüzden zincir yerine her parça bitince sıradaki başlatılır.
            players.forEachIndexed { i, player ->
                player.setOnCompletionListener { if (i == players.lastIndex) finished(id) else start(players[i + 1], id) }
            }
            start(players.first(), id)
        } catch (e: Exception) {
            finished(id) // bozuk kayıt konuşmayı kilitlemesin
        }
    }

    private fun start(player: MediaPlayer, id: String) {
        try {
            player.playbackParams = player.playbackParams.setSpeed(LILY_SPEED) // ses perdesi değişmez
            player.start()
        } catch (e: Exception) {
            finished(id)
        }
    }

    private fun stopClips() {
        players.forEach { it.release() }
        players.clear()
    }

    fun stop() {
        stopClips()
        lastId++
        whenDone = null
        speaking = false
        tts.stop()
    }

    /** Karekod okununca: bip ve [pulses] kez titreşim; bip bitince [then] çalışır. */
    fun beep(pulses: Int, then: () -> Unit) {
        speaking = true // cümle başlamadan araya yeni sonuç girmesin
        sounds.play(beepId, 1f, 1f, 1, 0, 1f)
        repeat(pulses) { main.postDelayed({ view.performHapticFeedback(HapticFeedbackConstants.CONTEXT_CLICK) }, it * 200L) }
        val expected = lastId
        main.postDelayed({ if (lastId == expected) then() }, 220)
    }

    fun close() {
        stop()
        tts.shutdown()
        sounds.release()
    }
}
