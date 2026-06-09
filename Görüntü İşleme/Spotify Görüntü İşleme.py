"""
BL242 Görüntü İşleme - Ödev 4
Kesin El Arkası (Tersi) Filtreli ve Kilitli Müzik Kontrolu

FİLTRELEME ÖZELLİKLERİ:
  - Avuç içi dönükse ASLA algılamaz. Sadece ELİN ARKASI (TERSİ) kameraya bakıyorsa çalışır.
  - El kameraya girer girmez komut algılanmaz, 0.2 saniye boyunca durup beklenir.
  - Herhangi bir komut tetiklendikten sonra diğer komutlar için 2 saniye kilit uygulanır.

KONTROLLER (Elin Arkası Kameraya Dönükken):
  [SOL EL] -> 1 Parmak: Oynat/Duraklat | 2 Parmak: Durdur
           -> 3 Parmak: Saniyede bir Ses Aç | 4 Parmak: Saniyede bir Ses Kıs
  [SAĞ EL] -> 1 Parmak: 1 Şarkı İleri
           -> 2 Parmak: 2 Şarkı Geri (Ekrandaki yazıda "1 Sarki Geri" yazar)
"""

import cv2
import mediapipe as mp
import numpy as np
import time

# Küresel medya tuşları için keyboard kütüphanesi
try:
    import keyboard
    KEYBOARD_VAR = True
except ImportError:
    KEYBOARD_VAR = False
    print("[UYARI] keyboard kütüphanesi bulunamadı: pip install keyboard")

# ─── MediaPipe Ayarları ───────────────────────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)

# ─── Renkler ──────────────────────────────────────────────────────────────
BEYAZ   = (255, 255, 255)
YESIL   = (0,   230, 100)
SARI    = (0,   220, 255)
KIRMIZI = (50,  50,  255)
MOR     = (255, 80,  200)
MAVI    = (255, 150, 0  )
GRI     = (160, 160, 160)

# ─── Anatomi ve Vektör Filtre Fonksiyonları ────────────────────────────────

def elin_arkasi_kameraya_donuk_mu(lm, el_etiketi):
    """
    Vektörel dış çarpım (Cross Product) kullanarak elin arkasının (tersinin)
    kameraya dönük olup olmadığını kesin olarak doğrular.
    """
    # 0: Bilek, 5: İşaret kökü, 17: Serçe kökü
    p0 = np.array([lm[0].x, lm[0].y, lm[0].z])
    p5 = np.array([lm[5].x, lm[5].y, lm[5].z])
    p17 = np.array([lm[17].x, lm[17].y, lm[17].z])
    
    # El yüzeyinden iki adet yön vektörü türetiyoruz
    v1 = p5 - p0
    v2 = p17 - p0
    
    # İki vektörün dik kesişiminden el yüzey normalini hesaplıyoruz
    normal = np.cross(v1, v2)
    
    # İşaretleri tam tersine çevirdik:
    # Artık elin arkası (tersi) kameraya dönükken burası True dönecek.
    if el_etiketi == "Right":
        return normal[2] > 0  # Sağ el arkası için pozitif kontrolü
    else:
        return normal[2] < 0  # Sol el arkası için negatif kontrolü

def parmak_say(lm, el_etiketi):
    """Kameraya göre sol veya sağ eldeki açık parmakları sayar."""
    s = 0
    # Baş parmak kontrolü
    if el_etiketi == "Right":
        if lm[4].x < lm[3].x: s += 1
    else:
        if lm[4].x > lm[3].x: s += 1
        
    # Diğer parmaklar (İşaret, Orta, Yüzük, Serçe)
    for tip, pip in [(8,6),(12,10),(16,14),(20,18)]:
        if lm[tip].y < lm[pip].y: s += 1
    return s

def el_merkezi(lm, w, h):
    x = int(((lm[0].x + lm[9].x) / 2) * w)
    y = int(((lm[0].y + lm[9].y) / 2) * h)
    return x, y

# ─── Komut Gönderici ──────────────────────────────────────────────────────

def komut_gonder(komut):
    if not KEYBOARD_VAR: return
    try:
        if   komut == "play_pause": keyboard.send("play/pause media")
        elif komut == "stop":       keyboard.send("stop media")
        elif komut == "next":       keyboard.send("next track")
        elif komut == "prev_double":
            keyboard.send("previous track")
            time.sleep(0.15)
            keyboard.send("previous track")
        elif komut == "vol_up":     keyboard.send("volume up")
        elif komut == "vol_down":   keyboard.send("volume down")
    except Exception as e:
        print(f"  [HATA] {e}")

# ─── Durum Yönetimi ve Zamanlama Ayarları ─────────────────────────────────
EL_GIRIS_GECIKMESI = 0.2   # El kameraya girdikten sonra beklenecek süre (0.2 sn)
GLOBAL_KILIT_SURESI = 2.0  # Bir komut alındıktan sonra beklenecek süre (2 sn)
SES_ARALIK         = 0.4  # 3 ve 4 parmak açıkken kaç saniyede bir ses tetiklensin?

# Zamanlayıcı Takip Değişkenleri
global_kilit_bitis_t = 0
sol_son_ses_t = 0

# Her el için kamerada ilk görülme zamanı
el_ilk_gorulme_t = {"Right": 0, "Left": 0}
el_kamerada_mi   = {"Right": False, "Left": False}

# Arayüz Bildirimleri
bildirim_metin = ""
bildirim_renk = BEYAZ
bildirim_t = 0

KOMUT_BILGI = {
    "play_pause":  ("▶ / ⏸  Oynat / Duraklat (Sol El)", YESIL),
    "stop":        ("⏹  Muzik Durduruldu (Sol El)", KIRMIZI),
    "vol_up":      ("🔊  Ses Artirildi (Sol El)", YESIL),
    "vol_down":    ("🔉  Ses Kisildi (Sol El)", MOR),
    "next":        ("⏭  1 Sarki Ileri (Sag El)", SARI),
    "prev_double": ("⏮  1 Sarki Geri", MAVI),
}

def tetikle(komut, el, surekli=False):
    global bildirim_metin, bildirim_renk, bildirim_t, global_kilit_bitis_t
    su_an = time.time()
    
    # Sürekli komutlar (Ses açma/kısma)
    if surekli:
        if su_an - sol_son_ses_t >= SES_ARALIK:
            komut_gonder(komut)
            if komut in KOMUT_BILGI:
                bildirim_metin, bildirim_renk = KOMUT_BILGI[komut]
                bildirim_t = su_an
            return su_an
        return sol_son_ses_t

    # Tek seferlik komutlar için 2 saniyelik global kilit kontrolü
    if su_an < global_kilit_bitis_t:
        return sol_son_ses_t

    # Komutu gönder ve 2 saniyelik kilidi başlat
    komut_gonder(komut)
    global_kilit_bitis_t = su_an + GLOBAL_KILIT_SURESI
    
    if komut in KOMUT_BILGI:
        bildirim_metin, bildirim_renk = KOMUT_BILGI[komut]
        bildirim_t = su_an
        
    return sol_son_ses_t

# ─── Kamera Döngüsü ───────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1) # Sağ/Sol simetrisi için aynalama
    h_f, w_f, _ = frame.shape
    su_an = time.time()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    görünen_eller = []

    if results.multi_hand_landmarks and results.multi_handedness:
        for idx, hand_handedness in enumerate(results.multi_handedness):
            el_etiketi = hand_handedness.classification[0].label # "Right" veya "Left"
            lm_obj = results.multi_hand_landmarks[idx]
            
            lm = lm_obj.landmark
            merkez = el_merkezi(lm, w_f, h_f)
            
            # ── KRİTİK FİLTRE: Sadece Elin Arkası (Tersi) mi Görünüyor? ───────
            if not elin_arkasi_kameraya_donuk_mu(lm, el_etiketi):
                # Avuç içi dönerse sistemi engelle ve ekrana kırmızı uyarı bas
                cv2.putText(frame, "Elinizin Arkasini Donun!", (merkez[0]-80, merkez[1]), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, KIRMIZI, 2)
                el_kamerada_mi[el_etiketi] = False
                continue
                
            # Elin arkası kameraya bakıyorsa çizimleri aktifleştir
            mp_drawing.draw_landmarks(frame, lm_obj, mp_hands.HAND_CONNECTIONS)
            p_sayisi = parmak_say(lm, el_etiketi)
            görünen_eller.append(el_etiketi)

            # ── El Algılama Giriş Kontrolü (0.2 Saniye Durma) ───────────────
            if not el_kamerada_mi[el_etiketi]:
                el_kamerada_mi[el_etiketi] = True
                el_ilk_gorulme_t[el_etiketi] = su_an

            el_aktif_sure = su_an - el_ilk_gorulme_t[el_etiketi]

            if el_aktif_sure < EL_GIRIS_GECIKMESI:
                cv2.putText(frame, "El Arkasi Analiz Ediliyor...", (merkez[0]-60, merkez[1]-30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, GRI, 2)
                continue

            # El tamamen kararlıysa bilgileri ekrana yazdır
            cv2.putText(frame, f"{'SAG' if el_etiketi == 'Right' else 'SOL'} TERS ({p_sayisi} Parmak)", 
                        (merkez[0]-40, merkez[1]-30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, SARI, 2)

            # ──────────────────────────────────────────────────────────────
            # JEST TETİKLEME ALANLARI
            # ──────────────────────────────────────────────────────────────
            
            # [SOL EL KONTROLLERİ]
            if el_etiketi == "Left":
                if p_sayisi == 1:
                    sol_son_ses_t = tetikle("play_pause", "Left", surekli=False)
                elif p_sayisi == 2:
                    sol_son_ses_t = tetikle("stop", "Left", surekli=False)
                elif p_sayisi == 3:
                    sol_son_ses_t = tetikle("vol_up", "Left", surekli=True)
                elif p_sayisi == 4:
                    sol_son_ses_t = tetikle("vol_down", "Left", surekli=True)

            # [SAĞ EL KONTROLLERİ]
            elif el_etiketi == "Right":
                if p_sayisi == 1:
                    sol_son_ses_t = tetikle("next", "Right", surekli=False)
                elif p_sayisi == 2:
                    sol_son_ses_t = tetikle("prev_double", "Right", surekli=False)

    # Kameradan tamamen çıkan ellerin durum bilgilerini sıfırla
    for el in ["Right", "Left"]:
        if el not in görünen_eller:
            el_kamerada_mi[el] = False
            el_ilk_gorulme_t[el] = 0

    # ══════════════════════════════════════════════════════════════════
    # KULLANICI ARAYÜZÜ VE KILAVUZ EKRANI
    # ══════════════════════════════════════════════════════════════════
    
    # Üst Şerit Paneli
    cv2.rectangle(frame, (0,0), (w_f, 60), (25, 25, 25), -1)
    cv2.putText(frame, "BL242 | Kesin El Arkasi (Tersi) Filtreli Muzik Kontrolu", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, SARI, 2)

    # Kilit İlerleme Çubuğu (2sn Kilit Aktifse Gösterilir)
    if su_an < global_kilit_bitis_t:
        kalan_kilit = max(0.0, global_kilit_bitis_t - su_an)
        oran = kalan_kilit / GLOBAL_KILIT_SURESI
        cv2.rectangle(frame, (20, 70), (320, 85), (50, 50, 50), -1)
        cv2.rectangle(frame, (20, 70), (20 + int(300 * oran), 85), KIRMIZI, -1)
        cv2.putText(frame, "Sistem Kilitli (2sn)", (25, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.5, KIRMIZI, 1)

    # Ortadaki Komut Bildirim Kutusu
    if bildirim_metin and (su_an - bildirim_t) < 1.3:
        cv2.rectangle(frame, (w_f//2 - 300, h_f//2 - 40), (w_f//2 + 300, h_f//2 + 40), (15,15,15), -1)
        cv2.putText(frame, bildirim_metin, (w_f//2 - 260, h_f//2 + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.0, bildirim_renk, 2)
    else:
        bildirim_metin = ""

    # Sağ Alt Köşedeki Kılavuz Listesi
    kilavuz = [
        ("Kesin Kural: Avuc ici REDDEDILIR, elin arkasi sarttir", KIRMIZI),
        ("Sistem Kilidi: Komut sonrasi 2 sn bekler", KIRMIZI),
        ("El Koruma: El girisinde 0.2 sn durur", GRI),
        ("SOL EL 1 Parmak -> Oynat / Durdur", YESIL),
        ("SOL EL 2 Parmak -> Muzigi Durdur", KIRMIZI),
        ("SOL EL 3 Parmak -> Her Saniye Ses Ac", YESIL),
        ("SOL EL 4 Parmak -> Her Saniye Ses Kis", MOR),
        ("SAG EL 1 Parmak -> 1 Sarki Ileri", SARI),
        ("SAG EL 2 Parmak -> 1 Sarki Geri", MAVI)
    ]
    for i, (m, r) in enumerate(kilavuz):
        cv2.putText(frame, m, (w_f - 480, h_f - 290 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, r, 1)

    cv2.imshow("BL242 - El Muzik Kontrolu", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
hands.close()