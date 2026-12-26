// YOLO modelini (TensorFlow Lite) kamera karesi üzerinde çalıştırır.
package com.akilliilac.app

import android.content.res.AssetManager
import com.akilliilac.core.Detection
import com.akilliilac.core.Letterbox
import com.akilliilac.core.Yuv
import com.akilliilac.core.classNames
import com.akilliilac.core.decodeYolo
import com.akilliilac.core.fillModelInput
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder

class FrameDetections(val detections: List<Detection>, val width: Double, val height: Double) // dik görüntü boyutu

class Detector private constructor(private val interpreter: Interpreter) {
    private val inputSize = interpreter.getInputTensor(0).shape()[1] // [1, S, S, 3]
    private val candidates = interpreter.getOutputTensor(0).shape()[2] // [1, 4 + sınıf, aday]
    private val input = FloatArray(inputSize * inputSize * 3)
    private val output = FloatArray((4 + classNames.size) * candidates)
    private val inputBuffer = direct(input.size * 4)
    private val outputBuffer = direct(output.size * 4)

    fun detect(frame: Yuv, rotation: Int): FrameDetections {
        val rotated = rotation == 90 || rotation == 270
        val width = if (rotated) frame.height else frame.width
        val height = if (rotated) frame.width else frame.height
        val letterbox = Letterbox(width, height, inputSize)
        fillModelInput(frame, rotation, letterbox, input)
        inputBuffer.rewind()
        inputBuffer.asFloatBuffer().put(input)
        outputBuffer.rewind()
        interpreter.run(inputBuffer, outputBuffer)
        outputBuffer.rewind()
        outputBuffer.asFloatBuffer().get(output)
        return FrameDetections(decodeYolo(output, candidates, letterbox, width, height), width.toDouble(), height.toDouble())
    }

    companion object {
        private fun direct(size: Int) = ByteBuffer.allocateDirect(size).order(ByteOrder.nativeOrder())

        /** Model yoksa, açılamazsa ya da sınıf sayısı farklıysa null: uygulama yönlendirmesiz çalışır. */
        fun load(assets: AssetManager): Detector? = try {
            val bytes = assets.open("karekod_yolo.tflite").use { it.readBytes() }
            val interpreter = Interpreter(direct(bytes.size).put(bytes), Interpreter.Options().setNumThreads(4))
            if (interpreter.getOutputTensor(0).shape()[1] - 4 == classNames.size) Detector(interpreter)
            else null.also { interpreter.close() }
        } catch (e: Exception) {
            null
        }
    }
}
