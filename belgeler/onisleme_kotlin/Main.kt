import com.akilliilac.core.*
import java.io.*
import java.nio.*
// girdi: <ad>.yuv (I420), liste satiri: ad genislik yukseklik donus ; cikti: <ad>.f32 (416x416x3)
fun main(a: Array<String>) {
    val dir = File(a[0]); val input = FloatArray(416 * 416 * 3); val out = ByteBuffer.allocate(input.size * 4).order(ByteOrder.LITTLE_ENDIAN)
    for (line in File(dir, "liste.txt").readLines()) {
        val (name, ws, hs, rs) = line.split(" "); val w = ws.toInt(); val h = hs.toInt(); val r = rs.toInt()
        val b = File(dir, "$name.yuv").readBytes(); val n = w * h; val c = n / 4
        val f = Yuv(b.copyOfRange(0, n), b.copyOfRange(n, n + c), b.copyOfRange(n + c, n + 2 * c), w, h, w, w / 2, 1)
        val (uw, uh) = if (r == 90 || r == 270) h to w else w to h
        fillModelInput(f, r, Letterbox(uw, uh, 416), input)
        out.clear(); out.asFloatBuffer().put(input); File(dir, "$name.f32").writeBytes(out.array())
    }
}
