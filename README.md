
# Gesture Live Frames Prototype

Prototype ini dibuat untuk meniru pola visual dari video:
- dua tangan membuat frame preview,
- jempol dan telunjuk terbuka menentukan area,
- gesture capture mengunci frame,
- capture berikutnya menambahkan frame baru,
- isi frame tetap live dari kamera dan diberi filter.

## Install

```bash
pip install -r requirements.txt
```

## Cek kamera

Karena Anda memakai kamera eksternal, jalankan:

```bash
python gesture_live_frames.py --list-cameras
```

Biasanya:
- kamera laptop = 0
- kamera eksternal = 1 atau 2

## Jalankan

```bash
python gesture_live_frames.py --camera 1
```

Kalau belum muncul:

```bash
python gesture_live_frames.py --camera 2
```

## Kontrol keyboard

- `ESC` atau `q`: keluar
- `c`: hapus semua frame yang sudah di-capture
- `d`: nyalakan/matikan debug overlay
- `1`: style berikutnya quadtree
- `2`: style berikutnya poster blue
- `3`: style berikutnya cyan points
- `4`: style berikutnya normal

## Gesture

1. Tampilkan dua tangan.
2. Buka jempol dan telunjuk di kedua tangan.
3. Jarak antar dua tangan membentuk preview box.
4. Dekatkan jempol dan telunjuk di kedua tangan untuk capture.
5. Lepaskan gesture, lalu buat frame baru di lokasi lain.

## Tuning gesture

Jika capture terlalu mudah aktif:

```bash
python gesture_live_frames.py --camera 1 --pinch-ratio 0.25
```

Jika capture susah aktif:

```bash
python gesture_live_frames.py --camera 1 --pinch-ratio 0.38
```

Jika preview box sulit muncul:

```bash
python gesture_live_frames.py --camera 1 --open-ratio 0.35
```

Jika preview terlalu mudah muncul:

```bash
python gesture_live_frames.py --camera 1 --open-ratio 0.55
```
# Gesture-Live-Frames-Prototype
