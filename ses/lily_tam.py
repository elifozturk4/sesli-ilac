"""cumleler.txt içindeki her satırı Lily (Supertonic F2) sesiyle okutur -> /kaggle/working/lily.zip"""
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from supertonic import TTS

cumleler = (Path(__file__).resolve().parent / "cumleler.txt").read_text(encoding="utf-8").split("\n")
cumleler = [c for c in cumleler if c.strip()]
out = Path("/kaggle/working/lily")
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True)

tts = TTS(auto_download=True)
lily = tts.get_voice_style(voice_name="F2")
liste, atlanan, basla = [], [], time.time()
for i, cumle in enumerate(cumleler):
    try:
        wav, _ = tts.synthesize(cumle, voice_style=lily, lang="tr")
        tts.save_audio(wav, "/tmp/p.wav")
        x, hiz = sf.read("/tmp/p.wav")
        sesli = np.where(np.abs(x) > 0.01)[0]  # baştaki ve sondaki sessizliği kırp
        if len(sesli):
            x = x[max(sesli[0] - hiz // 20, 0):sesli[-1] + hiz // 7]
        sf.write("/tmp/k.wav", x, hiz, subtype="PCM_16")
        ad = f"{i:05d}.mp3"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "/tmp/k.wav", "-ac", "1", "-ar", "22050",
                        "-b:a", "24k", str(out / ad)], check=True)
        liste.append(f"{ad}\t{cumle}")
    except Exception as hata:  # okunamayan cümlede uygulama telefon sesine döner
        atlanan.append(f"{cumle}\t{hata}")
    if i == 20 or i % 500 == 0:
        kalan = (time.time() - basla) / (i + 1) * (len(cumleler) - i - 1) / 60
        print(f"{i + 1}/{len(cumleler)}  kalan yaklaşık {kalan:.0f} dakika  atlanan {len(atlanan)}", flush=True)

(out / "liste.tsv").write_text("\n".join(liste) + "\n", encoding="utf-8")
Path("/kaggle/working/atlanan.txt").write_text("\n".join(atlanan), encoding="utf-8")
shutil.make_archive("/kaggle/working/lily", "zip", out)
shutil.rmtree(out)  # çıktıda 15.000 ayrı dosya kalmasın
print(f"Bitti: {len(liste)} ses, {len(atlanan)} atlandı -> lily.zip")
