// Ana ekran: kamera sürekli açıktır. Her işlenen karede:
//   1) YOLO modeli karekodun yerini bulur -> sesli yönlendirme
//   2) ML Kit aynı karede karekodu çözmeyi dener -> okununca bip + bilgiler + kayıt
// Ne zaman ne söyleneceğine ScanSession karar verir.
package com.akilliilac.app

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Size
import android.view.Gravity
import android.view.MotionEvent
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.View
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.lifecycle.Lifecycle
import com.akilliilac.core.*
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.barcode.BarcodeScannerOptions
import com.google.mlkit.vision.barcode.BarcodeScanning
import com.google.mlkit.vision.barcode.common.Barcode
import com.google.mlkit.vision.common.InputImage
import org.json.JSONObject
import java.util.Calendar
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import kotlin.math.abs

/** Kamera karesi en fazla bu sıklıkta işlenir (pil ve ısınma için). */
private const val FRAME_INTERVAL_MS = 300L

internal const val msgIntroScan =
    "Kutuyu kameranın önünde yavaşça çevirin. Karekodu bulunca size yol göstereceğim."
internal const val msgIntroNoModel =
    "Kutuyu kameranın önünde yavaşça çevirin. Karekod okununca bip sesi duyacaksınız."
internal const val msgBackToCamera = "Kamera açık. Kutuyu kameranın önünde çevirin."
// Açılışta TalkBack açıkken söylenir; aşağı kaydırınca her zaman tekrar edilir.
internal const val msgSwipeIntro =
    "İlaçlarınızı dinlemek için iki parmağınızla kaydırın. Sağdan sola sonraki ilaç. Soldan sağa önceki ilaç. " +
        "Silmek için yukarı kaydırın. Bu anlatımı yeniden duymak için aşağı kaydırın."
internal const val msgSwipeDeleteFirst = "Silmek için önce sola ya da sağa kaydırıp bir ilacı dinleyin."
internal const val msgNothingToRepeat = "Henüz okunan ilaç yok. Kutuyu kameranın önünde çevirin."
internal const val msgDarkTorch = "Ortam karanlık, ışığı açtım."
internal const val msgCameraFailed = "Kamera açılamadı. Uygulamayı kapatıp yeniden açın."
internal const val msgCameraDenied =
    "Kamera izni verilmedi. Uygulamanın çalışması için telefonun ayarlarından bu uygulamaya kamera izni verin."

private fun today(): Day = Calendar.getInstance().let {
    Day(it.get(Calendar.YEAR), it.get(Calendar.MONTH) + 1, it.get(Calendar.DAY_OF_MONTH))
}

private fun now() = SystemClock.elapsedRealtime()

class MainActivity : ComponentActivity() {
    private val handler = Handler(Looper.getMainLooper())
    private val main = Executor { handler.post(it) }
    private val worker = Executors.newSingleThreadExecutor()
    private val scanner = BarcodeScanning.getClient(
        // QR yalnız bilgilendirme kodunu ayırt etmek için okunur; ilaç bilgisi DataMatrix'ten alınır.
        BarcodeScannerOptions.Builder().setBarcodeFormats(Barcode.FORMAT_DATA_MATRIX, Barcode.FORMAT_QR_CODE).build()
    )
    private lateinit var surface: SurfaceView
    private lateinit var card: FrameLayout
    private lateinit var codeFrame: CodeFrame
    private lateinit var techError: TextView
    private lateinit var speech: Speech
    private lateinit var store: MedicineStore
    private lateinit var root: FrameLayout
    private lateinit var cameraScreen: FrameLayout
    private lateinit var medicinesButton: Button
    private var medicines: MedicinesScreen? = null
    private var swipeBrowser: MedicineBrowser? = null // kamera ekranında kaydırarak gezinme; liste değişince sıfırlanır
    private var swipeStartX = 0f
    private var swipeStartY = 0f
    private var swiped = false
    private var lastSentences = emptyList<String>()
    private val backFromMedicines = object : OnBackPressedCallback(false) {
        override fun handleOnBackPressed() {
            if (medicines?.back() != true) closeMedicines()
        }
    }
    private val session = ScanSession(now())

    // Yalnız worker iş parçacığında kullanılır
    private var detector: Detector? = null
    @Volatile private var drugs = DrugList()
    private var planes = arrayOf(ByteArray(0), ByteArray(0), ByteArray(0))
    private var lastFrame = 0L
    private var errorCount = 0

    @Volatile private var scanning = false
    @Volatile private var darkness = DarknessWatcher()
    @Volatile private var camera: Camera? = null
    private var binding = false
    private var surfaceReady = false
    private var introSaid = false
    private var speechReady = false // ses motoru hazır olmadan kamera açılmaz

    private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) bindCamera() else {
            show(msgCameraDenied)
            speech.say(msgCameraDenied)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        surface = SurfaceView(this)
        card = FrameLayout(this)
        codeFrame = CodeFrame(this)
        techError = text(12f, 0xFFB71C1C.toInt()).apply { maxLines = 4 }
        store = MedicineStore(this)
        cameraScreen = buildCameraScreen()
        root = FrameLayout(this).apply {
            setBackgroundColor(NAVY)
            fitsSystemWindows = true // yeni Android sürümlerinde yazı sistem çubuklarının altında kalmasın
            addView(cameraScreen)
        }
        setContentView(root)
        onBackPressedDispatcher.addCallback(this, backFromMedicines)

        surface.holder.setFixedSize(1280, 720)
        surface.holder.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(holder: SurfaceHolder) {}
            override fun surfaceChanged(holder: SurfaceHolder, format: Int, w: Int, h: Int) {
                surfaceReady = w == 1280 && h == 720
                bindCamera()
            }
            override fun surfaceDestroyed(holder: SurfaceHolder) {
                surfaceReady = false
                scanning = false
                if (camera != null) ProcessCameraProvider.getInstance(this@MainActivity).get().unbindAll()
                camera = null
            }
        })

        // Kareler de aynı worker'da işlendiği için model ve liste yüklenmeden kare işlenmez.
        worker.execute {
            detector = Detector.load(assets)
            drugs = loadDrugs()
        }
        speech = Speech(this, root) {
            speechReady = true
            if (hasCameraPermission()) bindCamera() else askCamera.launch(Manifest.permission.CAMERA)
        }
    }

    private fun text(size: Float, background: Int) = TextView(this).apply {
        setTextColor(Color.WHITE)
        setBackgroundColor(background)
        textSize = size
        typeface = Typeface.DEFAULT_BOLD
        setPadding(32, 24, 32, 24)
        visibility = View.GONE
    }

    /** Üstte kamera ve sonuç kartı, altta "Tekrar söyle" ve büyük "İlaçlarım"; düğmelerin yeri hiç değişmez. */
    private fun buildCameraScreen(): FrameLayout {
        val cameraArea = FrameLayout(this).apply {
            addView(View(context).apply { contentDescription = "Kamera. Kutuyu kameranın önünde çevirin." })
            addView(codeFrame, FrameLayout.LayoutParams(-1, -1))
            addView(card, FrameLayout.LayoutParams(-1, -2, Gravity.BOTTOM).apply { setMargins(dp(16), 0, dp(16), dp(10)) })
            addView(techError, FrameLayout.LayoutParams(-1, -2, Gravity.TOP))
        }
        val repeatButton = bigButton("TEKRAR SÖYLE", 24f, Color.WHITE, NAVY)
        repeatButton.contentDescription = "Tekrar söyle"
        repeatButton.setOnClickListener {
            if (confirmed("Tekrar söyle")) {
                speech.say(if (lastSentences.isEmpty()) msgNothingToRepeat else lastSentences.joinToString(" "))
            }
        }
        medicinesButton = bigButton("", 34f, GREEN, Color.WHITE)
        medicinesButton.setOnClickListener { if (confirmed("İlaçlarım")) openMedicines() }
        refreshCount()

        // Alt alanların zemini opak: arkaya taşan kamera görüntüsünü örter
        fun panel(button: Button, height: Int, bottom: Int) = FrameLayout(this).apply {
            setBackgroundColor(NAVY)
            setPadding(dp(12), dp(10), dp(12), bottom)
            addView(button, FrameLayout.LayoutParams(-1, height))
        }
        val column = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(cameraArea, LinearLayout.LayoutParams(-1, 0, 3f))
            addView(panel(repeatButton, dp(60), 0), LinearLayout.LayoutParams(-1, -2))
            addView(panel(medicinesButton, -1, dp(12)), LinearLayout.LayoutParams(-1, 0, 1.3f))
        }

        // Görüntü kamera alanını kaplasın (taşan kenarlar kırpılır), oranı bozulmasın: 720x1280 dik kare
        cameraArea.addOnLayoutChangeListener { area, _, _, _, _, _, _, _, _ ->
            val height = maxOf(area.height, area.width * 16 / 9)
            val params = surface.layoutParams as FrameLayout.LayoutParams
            val top = (area.height - height) / 2
            if (params.height != height || params.topMargin != top) area.post {
                params.width = height * 9 / 16
                params.height = height
                params.topMargin = top
                surface.layoutParams = params
            }
        }
        return FrameLayout(this).apply {
            addView(surface, FrameLayout.LayoutParams(-1, -1, Gravity.TOP or Gravity.CENTER_HORIZONTAL))
            addView(column)
        }
    }

    /** Tek dokunuş çalıştırır. TalkBack kapalıysa adı sonucun başında söylenir; açıksa TalkBack zaten söyler. */
    private fun confirmed(name: String): Boolean {
        if (!speechReady) return false
        buzz(run = true)
        if (!speech.screenReaderOn) speech.lead = name
        return true
    }

    private fun refreshCount() {
        val count = "${store.items.size} kayıtlı ilaç"
        medicinesButton.text = twoSizes("İLAÇLARIM", count, 0.6f)
        medicinesButton.contentDescription = "İlaçlarım. $count."
    }

    // ---------------------------------------------------------------- İlaçlarım
    private fun openMedicines() {
        scanning = false
        codeFrame.show(null, null)
        speech.stop()
        cameraScreen.visibility = View.GONE
        surface.visibility = View.GONE // üst görünümü gizlemek yetmez: yüzey yok olunca kamera da kapanır
        medicines = MedicinesScreen(this, store, speech, drugs, today(), ::closeMedicines).also { root.addView(it) }
        backFromMedicines.isEnabled = true
    }

    // ---------------------------------------------------------------- kamera ekranında kaydırma
    // Ekranın her yerinde çalışır (kullanıcı ekranın sınırlarını göremez). TalkBack açıkken
    // iki parmakla kaydırma uygulamaya tek parmak kaydırması olarak gelir.
    override fun dispatchTouchEvent(ev: MotionEvent): Boolean {
        if (medicines != null || !speechReady) return super.dispatchTouchEvent(ev)
        when (ev.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                swipeStartX = ev.x
                swipeStartY = ev.y
                swiped = false
            }
            // UP de bakılır: yavaş telefonda hızlı kaydırmada ara MOVE gelmeyebilir, düğmeye basılmış sayılırdı
            MotionEvent.ACTION_MOVE, MotionEvent.ACTION_UP -> if (!swiped) {
                val dx = ev.x - swipeStartX
                val dy = ev.y - swipeStartY
                val far = dp(100) // yaklaşık 1,5 cm: kutuyu çevirirken başparmağın sürtmesi sayılmasın
                val act: (() -> Unit)? = when {
                    abs(dx) >= far && abs(dx) > abs(dy) * 1.5f ->
                        if (dx > 0) ({ swipeMedicines { it.previous() } }) else ({ swipeMedicines { it.next() } })
                    -dy >= far && abs(dy) > abs(dx) * 1.5f -> ::swipeDelete
                    dy >= far && abs(dy) > abs(dx) * 1.5f -> ({ buzz(run = true); speech.say(msgSwipeIntro) })
                    else -> null
                }
                if (act != null) {
                    swiped = true
                    // dokunuş başladığı düğmeye basılmış sayılmasın
                    val cancel = MotionEvent.obtain(ev).apply { action = MotionEvent.ACTION_CANCEL }
                    super.dispatchTouchEvent(cancel)
                    cancel.recycle()
                    act()
                }
            }
        }
        return if (swiped) true else super.dispatchTouchEvent(ev)
    }

    /** İlk kaydırma listenin özetini ve ilk ilacı söyler; sonrakiler [step] ile gezer. */
    private fun swipeMedicines(step: (MedicineBrowser) -> String) {
        val browser = swipeBrowser
        buzz(run = true)
        if (browser == null) {
            speech.say(MedicineBrowser(store.items, today(), store::remove).also { swipeBrowser = it }.first())
        } else {
            speech.say(step(browser))
        }
    }

    /** İlk yukarı kaydırma onay ister, 8 saniye içinde ikincisi siler. */
    private fun swipeDelete() {
        buzz(run = false)
        val browser = swipeBrowser
        if (browser?.current == null) {
            speech.say(msgSwipeDeleteFirst)
            return
        }
        speech.say(browser.delete(now(), "tekrar yukarı kaydırın"))
        refreshCount()
    }

    private fun closeMedicines() {
        speech.stop()
        root.removeView(medicines)
        medicines = null
        swipeBrowser = null // İlaçlarım'da silinmiş olabilir
        backFromMedicines.isEnabled = false
        refreshCount()
        cameraScreen.visibility = View.VISIBLE
        surface.visibility = View.VISIBLE
        speech.say(msgBackToCamera)
    }

    private fun showCard(content: View?) {
        card.removeAllViews()
        if (content != null) card.addView(content)
    }

    /** Yalnız hata ve uyarı mesajları için düz yazılı kart. */
    private fun show(message: String) = showCard(
        label(message, 22f, Color.WHITE, true).apply {
            background = rounded(NAVY, dp(18))
            setPadding(dp(18), dp(14), dp(18), dp(14))
        }
    )

    /** TİTCK listesi (~30.000 ilaç). Okunamazsa ad söylenmez, SKT yine okunur. */
    private fun loadDrugs(): DrugList = try {
        val list = JSONObject(assets.open("ilac_listesi.json").bufferedReader().use { it.readText() })
            .getJSONObject("ilaclar")
        val map = HashMap<String, Drug>(list.length() * 2)
        for (gtin in list.keys()) {
            val value = list.get(gtin)
            map[gtin] = if (value is JSONObject) Drug(
                value.getString("ad"),
                value.optString("etkin").ifEmpty { null },
                value.optString("grup").ifEmpty { null },
            ) else Drug(value.toString())
        }
        DrugList(map)
    } catch (e: Exception) {
        DrugList()
    }

    // ---------------------------------------------------------------- kamera
    private fun hasCameraPermission() =
        checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    private fun bindCamera(retry: Boolean = true) {
        if (binding || camera != null || !surfaceReady || !speechReady || !hasCameraPermission()) return
        binding = true
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            binding = false
            if (!surfaceReady || isDestroyed) return@addListener
            try {
                val provider = future.get()
                val size = ResolutionSelector.Builder().setResolutionStrategy(
                    ResolutionStrategy(Size(1280, 720), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)
                ).build()
                val preview = Preview.Builder().setResolutionSelector(size).build()
                preview.setSurfaceProvider(main) { request -> request.provideSurface(surface.holder.surface, main) {} }
                val analysis = ImageAnalysis.Builder().setResolutionSelector(size)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST).build()
                analysis.setAnalyzer(worker) { image -> image.use { onFrame(it) } }
                provider.unbindAll()
                camera = provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
                cameraOpened()
            } catch (e: Exception) {
                if (retry) handler.postDelayed({ bindCamera(retry = false) }, 1000) else {
                    show(msgCameraFailed)
                    speech.say(msgCameraFailed)
                }
            }
        }, main)
    }

    private fun cameraOpened() {
        showCard(null)
        restartScan()
        if (!speech.turkishReady) {
            show(msgNoTurkishVoice)
            speech.say(msgNoTurkishVoice)
            scanning = true
        } else if (!introSaid) {
            // tanıtım bitmeden tarama başlamasın; detector worker'da yüklendiği için ona orada bakılır
            worker.execute {
                val intro = if (detector != null) msgIntroScan else msgIntroNoModel
                main.execute {
                    // arka plana geçildiyse konuşma; dönüşte onResume taramayı açar
                    val text = if (speech.screenReaderOn) "$intro $msgSwipeIntro" else intro
                    if (lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) speech.say(text) { scanning = true }
                }
            }
        } else {
            scanning = true
        }
        introSaid = true
    }

    private fun restartScan() {
        darkness = DarknessWatcher() // fener yeni kamera açılışında yeniden değerlendirilir
        session.restart(now())
    }

    override fun onResume() {
        super.onResume()
        if (camera != null) {
            restartScan()
            scanning = true
        } else {
            bindCamera() // ör. izin telefon ayarlarından sonradan verildi
        }
    }

    override fun onPause() {
        super.onPause()
        scanning = false
        codeFrame.show(null, null)
        speech.stop()
    }

    override fun onDestroy() {
        super.onDestroy()
        speech.close()
        worker.shutdown()
    }

    // ---------------------------------------------------------------- kare işleme (worker)
    @androidx.annotation.OptIn(androidx.camera.core.ExperimentalGetImage::class)
    private fun onFrame(image: ImageProxy) {
        val time = now()
        if (!scanning || time - lastFrame < FRAME_INTERVAL_MS) return
        lastFrame = time
        try {
            for (i in 0..2) {
                val buffer = image.planes[i].buffer.duplicate() // ML Kit aynı tamponu baştan okur
                if (planes[i].size != buffer.remaining()) planes[i] = ByteArray(buffer.remaining())
                buffer.get(planes[i])
            }
            val frame = Yuv(
                planes[0], planes[1], planes[2], image.width, image.height,
                image.planes[0].rowStride, image.planes[1].rowStride, image.planes[1].pixelStride,
            )
            val rotation = image.imageInfo.rotationDegrees

            if (darkness.update(meanLuma(frame.y))) {
                camera?.cameraControl?.enableTorch(true)
                main.execute { if (scanning && !speech.speaking) speech.say(msgDarkTorch) }
            }

            val found = detector?.detect(frame, rotation)

            val today = today()
            val input = InputImage.fromMediaImage(image.image!!, rotation)
            val (qr, matrix) = Tasks.await(scanner.process(input)).partition { it.format == Barcode.FORMAT_QR_CODE }
            val codes = matrix.mapNotNull { decodeBarcode(it.rawValue, it.rawBytes, today) }
            // Barkod alanları da dik görüntü koordinatındadır (modelinkiyle aynı)
            val infoCodes = qr.mapNotNull { it.boundingBox }.map {
                Detection("qr", 1.0, it.left.toDouble(), it.top.toDouble(), it.right.toDouble(), it.bottom.toDouble())
            }
            val guidance = found?.let { guideUser(it.detections, it.width, it.height, infoCodes = infoCodes) }

            main.execute {
                if (scanning) codeFrame.show(found, guidance?.code)
                decide(today, guidance, codes)
            }
            errorCount = 0
        } catch (e: Exception) {
            // Tek karedeki hata taramayı durdurmasın; sürekli tekrarlıyorsa ekranda göster
            if (++errorCount >= 5) main.execute {
                techError.text = "Teknik hata: $e"
                techError.visibility = View.VISIBLE
            }
        }
    }

    private fun decide(today: Day, guidance: Guidance?, codes: List<KarekodData>) {
        if (!scanning) return
        when (val action = session.onFrame(now(), today, guidance, codes, speech.speaking)) {
            FrameAction.None -> {}
            is FrameAction.Speak -> guide(action.text)
            is FrameAction.Hint -> guide(action.text)
            is FrameAction.Result -> worker.execute {
                // ScanSession yalnız tarihi okunabilen ilaç karekodunu verir
                val expiry = action.code.expiry(today) ?: return@execute
                val sentences = resultSentences(action.code, expiry, today, drugs)
                val record = MedicineRecord.fromKarekod(action.code, drugs, today, System.currentTimeMillis())
                main.execute { announce(sentences, record, today) }
            }
        }
    }

    /** Yönlendirme yalnız sesle verilir; ekranda yalnız okuma sonucu ve hata mesajları görünür. */
    private fun guide(message: String) {
        showCard(null)
        speech.say(message)
    }

    private fun announce(sentences: List<String>, record: MedicineRecord?, today: Day) {
        if (record != null) {
            store.save(record)
            refreshCount()
            swipeBrowser = null // yeni ilaç listeye girsin
        }
        lastSentences = sentences
        if (!scanning) return
        val status = record?.let { statusOf(it, today) }
        if (record != null) showCard(resultCard(record, drugs.groupFor(record.gtin), today))
        else show(sentences.joinToString("\n"))
        speech.beep(tonePulses(status)) { speech.say(sentences.joinToString(" ")) }
    }
}

/** Karekodun köşe çerçevesini çizer. Yalnız görseldir; ekran okuyucuya görünmez. */
private class CodeFrame(context: android.content.Context) : View(context) {
    private var frame: FrameDetections? = null
    private var code: Detection? = null
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF22E0E0.toInt()
        style = Paint.Style.STROKE
        strokeWidth = context.dp(6).toFloat()
        strokeCap = Paint.Cap.ROUND
    }

    init {
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
    }

    fun show(frame: FrameDetections?, code: Detection?) {
        this.frame = frame
        this.code = code
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val frame = frame ?: return
        val code = code ?: return
        val box = boxOnView(code, frame.width, frame.height, width.toDouble(), height.toDouble())
        val pad = context.dp(14).toFloat()
        val l = box[0].toFloat() - pad
        val t = box[1].toFloat() - pad
        val r = box[2].toFloat() + pad
        val b = box[3].toFloat() + pad
        val arm = minOf(r - l, b - t) * 0.28f
        for ((x, dx) in listOf(l to arm, r to -arm)) for ((y, dy) in listOf(t to arm, b to -arm)) {
            canvas.drawLine(x, y, x + dx, y, paint)
            canvas.drawLine(x, y, x, y + dy, paint)
        }
    }
}
