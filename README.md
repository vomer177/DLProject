# FET312 Derin Öğrenme Final Projesi — Kötücül QR Kod Tespiti (DeepHub)

**Ders:** FET312 — Deep Learning (Derin Öğrenme) Final Projesi  
**Grup:** DeepHub  
**GitHub Deposu:** [https://github.com/vomer177/DLProject](https://github.com/vomer177/DLProject)  
**Sunum Videosu:** [YouTube](https://youtu.be/VJkmb9A2hqU) · MP4 dosyası: [FET312_Sunum_Videosu.mp4](./FET312_Sunum_Videosu.mp4)  
**Üyeler:**
- **Furkan Anıl Kaya** (`24040301036`)
- **Yasin Ömer Vural** (`24040301022`)

**Katkılar:**
- **Furkan Anıl Kaya:** Veri bütünlüğü taraması, MD5 kontrolü, keşifsel analiz, temel sınıflandırıcılar (Defter 1); Model A mimari/ablation/hiperparametre denemeleri (Defter 2) ve yöntem bölümleri.

---

## 1. Proje Özeti ve Araştırma Sorusu

QR kodlar ödeme, kimlik doğrulama ve hızlı web yönlendirmelerinde yaygın olarak kullanılmaktadır. Ancak kötü niyetli bağlantılar içeren QR kodlar (*Quishing / QR Phishing*) kullanıcıları oltalama veya zararlı yazılım sayfalarına yönlendirebilmektedir.

Bu projede, URL çözümlemesi yapmadan **doğrudan QR kod görselleri üzerinden** ikili sınıflandırma (`0 = Benign`, `1 = Malicious`) yapan modeller sistematik, veri sızıntısından arındırılmış ve tekrarlanabilir bir deney protokolüyle karşılaştırılmıştır:

- **Temel Modeller (Baselines):** Majority Class Baseline ve `32×32` piksel + train-only `StandardScaler` kullanan Logistic Regression.
- **Model A (`SmallCNN` — Sıfırdan CNN):** 3 evrişim bloklu (`16 → 32 → 64`, `23,826` eğitilebilir parametre) hafif CNN; eğitim öncesi sanity check, 5 varyantlı mimari ablation (`V1–V5`), LR Range Test, 5 denemeli Random Search (yalnızca Validation) ve 3 tohumlu (`seeds=[0, 1, 2]`) eğitim.
- **Model B (`ResNet-18` — Aktarım Öğrenmesi):** `ResNet18_Weights.IMAGENET1K_V1` ağırlıklarından ve Week 9 `set_bn_eval()` protokolünden başlayarak 3 strateji (her biri 3 tohum, aynı 20 epoch / `patience=5` bütçesiyle):
  - **B1 (Öznitelik Çıkarma):** Yalnızca `fc` (`1,026` param.).
  - **B2 (Kısmi İnce Ayar):** `layer4 + fc` (`8,394,754` param., `set_bn_eval()` ile `conv1–layer3` BN'leri `eval()` modunda).
  - **B3 (Tam İnce Ayar):** Tüm katmanlar (`11,177,538` param., düşük ayrımlı LR `backbone=1e-5`, `fc=1e-4`).

> **Araştırma Sorusu:** *İkili (siyah-beyaz) yüksek frekanslı QR kod görsellerinde **Sıfırdan CNN (`Model A`)** ile **ImageNet Ön-Eğitimli Aktarım Öğrenmesi (`Model B1/B2/B3`)** yaklaşımları doğruluk, Macro-F1, siber güvenlik açısından kritik Malicious Recall ve eğitim maliyeti bakımından nasıl karşılaştırılır?*

---

## 2. Veri Seti (Kaggle)

- **Veri Seti Adı:** Benign and Malicious QR Codes
- **Kaggle Linki:** [https://www.kaggle.com/datasets/samahsadiq/benign-and-malicious-qr-codes](https://www.kaggle.com/datasets/samahsadiq/benign-and-malicious-qr-codes)
- **İçerik:** Toplam **200.000** adet 1-bit siyah-beyaz (`mode=1`) PNG QR kod görseli (`100.000` Benign, `100.000` Malicious).
- **Veri Denetimi (Not Defteri 1):** `0` bozuk dosya, `0` MD5 sınıf-içi/sınıflar-arası yinelenen görsel; `200.000` benzersiz görsel.
- **Sabit Katmanlı Bölünme (`seed=42`, sıfır `filepath` & `MD5` kesişimi):**
  - `splits/train.csv`: **140.000** (%70 — 70.000 Benign / 70.000 Malicious)
  - `splits/val.csv`: **30.000** (%15 — 15.000 Benign / 15.000 Malicious)
  - `splits/test.csv`: **30.000** (%15 — 15.000 Benign / 15.000 Malicious; **yalnızca Not Defteri 4'te bir kez kullanılmıştır**)

### Veri Setini İndirme

**Seçenek A — Kaggle CLI:**
```bash
pip install kaggle
mkdir -p data/qr_codes
kaggle datasets download -d samahsadiq/benign-and-malicious-qr-codes -p data/qr_codes --unzip
```

**Seçenek B — Manuel İndirme:**  
[Kaggle veri seti sayfasından](https://www.kaggle.com/datasets/samahsadiq/benign-and-malicious-qr-codes) arşivi indirip `./data/qr_codes/` içine çıkarın. Beklenen dizin yapısı:

```text
data/
└── qr_codes/
    ├── benign/
    │   └── benign/        # 100.000 PNG
    └── malicious/
        └── malicious/     # 100.000 PNG
```

**Seçenek C — GitHub Release (yedek/mirror):**  
Veri setinin tamamı bu depoda bir [GitHub Release](https://github.com/vomer177/DLProject/releases/tag/v1.0-dataset) olarak da (`qr_dataset.zip`) yedeklenmiştir. Doğrudan indirme linki: [qr_dataset.zip](https://github.com/vomer177/DLProject/releases/download/v1.0-dataset/qr_dataset.zip)

---

## 3. Proje Klasör Yapısı

```text
FET312-DeepHub-QR/
├── FurkanAnilKaya_24040301036_YasinOmerVural_24040301022_DeepHub_FET312_1.ipynb  # Aşama 1: Veri Kalitesi, MD5, EDA, Split, Normalleştirme, Baselines
├── FurkanAnilKaya_24040301036_YasinOmerVural_24040301022_DeepHub_FET312_2.ipynb  # Aşama 2: Model A (SmallCNN), Sanity Check, Ablation, Hparam Search, 3 Tohum
├── FurkanAnilKaya_24040301036_YasinOmerVural_24040301022_DeepHub_FET312_3.ipynb  # Aşama 3: Model B (ResNet-18) B1/B2/B3 + set_bn_eval(), 3 Tohum
├── FurkanAnilKaya_24040301036_YasinOmerVural_24040301022_DeepHub_FET312_4.ipynb  # Aşama 4: Tek Seferlik Final Test Değerlendirmesi, Tablo ve Hata Analizi
├── src/
│   ├── __init__.py
│   └── qr_dataset.py                     # Windows multiprocessing uyumlu tekrar kullanılabilir PyTorch Dataset
├── splits/                               # Tüm modellerin paylaştığı sabit katmanlı CSV bölünmeleri
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── results/                              # Tüm figürler, metrik JSON'ları ve CSV tabloları
│   ├── config.json                       # Train-only RGB/Grayscale mean & std + veri kalitesi raporu
│   ├── baseline_results.json             # Majority Class & Logistic Regression (32×32) metrikleri
│   ├── model_a_ablation.csv              # Model A mimari ablation (V1–V5, Val) sonuçları
│   ├── model_a_hparam_search.csv         # Model A 5 denemeli Random Search (Val) sonuçları
│   ├── model_a_results.json              # Model A 3 tohum Validation metrikleri (ort ± SS)
│   ├── model_b_results.json              # Model B1/B2/B3 3 tohum Validation metrikleri (ort ± SS)
│   ├── final_test_results.json           # Tüm modellerin tek seferlik Test metrikleri
│   ├── final_comparison_table.csv        # Tüm modellerin nihai karşılaştırma tablosu
│   ├── error_analysis_summary.json       # En iyi Model A vs. Model B hata örtüşmesi özeti
│   ├── research_question_answer.md       # Araştırma sorusuna metrik destekli yanıt
│   ├── fig1_sample_qr.png                # Her sınıftan 5'er örnek QR görseli
│   ├── fig2_class_dist.png               # Ham vs. temiz sınıf dağılımı
│   ├── fig2b_class_mean_diff.png         # Sınıf ortalama görüntü farkı (veri kısayolu analizi)
│   ├── fig3a_lr_range_test.png           # Model A LR Range Test eğrisi
│   ├── fig3a_model_a_curves.png          # Model A 3 tohum öğrenme eğrileri
│   ├── fig3b_b1_curves.png               # Model B1 3 tohum öğrenme eğrileri
│   ├── fig3b_b2_curves.png               # Model B2 3 tohum öğrenme eğrileri
│   ├── fig3b_b3_curves.png               # Model B3 3 tohum öğrenme eğrileri
│   ├── fig3b_comparison_curves.png       # B1 vs. B2 vs. B3 karşılaştırma grafiği
│   ├── fig5_confusion_matrices.png       # En iyi Model A vs. Model B test karışıklık matrisleri
│   └── fig6_error_examples.png           # Yanlış Negatif (Malicious → Benign) ve sınır örnekleri
├── checkpoints/                          # Eğitilen 17 model ağırlığı (.gitignore kapsamında)
├── data/                                 # Ham Kaggle görselleri (.gitignore kapsamında)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 4. Kurulum ve Çalıştırma Adımları

### Yerel Kurulum (Python 3.12 + CUDA 12.6)

```bash
# 1. Sanal ortam oluşturun ve etkinleştirin
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

# 2. Bağımlılıkları kurun
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 3. Jupyter çekirdeğini kaydedin ve JupyterLab'ı başlatın
python -m ipykernel install --sys-prefix --name fet312-deephub --display-name "Python 3.12 (FET312 DeepHub)"
python -m jupyterlab
```

> **Not (CPU veya Farklı CUDA Sürümü):** Farklı bir CUDA sürümü veya CPU kullanıyorsanız `torch` ve `torchvision` paketlerini [pytorch.org](https://pytorch.org/get-started/locally/) üzerinden sisteminize uygun tekerleklerle kurup kalan paketleri yükleyebilirsiniz.

### Google Colab Üzerinde Çalıştırma
Her not defterinin başındaki *Google Colab Kurulumu* hücresi Colab ortamında otomatik olarak [https://github.com/vomer177/DLProject.git](https://github.com/vomer177/DLProject) deposunu klonlar, eksik yardımcı paketleri kurar ve veri setini `kagglehub` ile indirip `data/qr_codes/` altına bağlar. GPU çalışma zamanı (`T4`) seçip not defterlerini aynı oturumda **`1 → 2 → 3 → 4`** sırasıyla çalıştırın.

---

## 5. Not Defterlerinin Çalışma Sırası (`1 → 2 → 3 → 4`)

| Sıra | Not Defteri | Kapsam | Temel Çıktılar |
| :---: | :--- | :--- | :--- |
| **1** | `..._DeepHub_FET312_1.ipynb` | Ortam & `set_seed(42)`, bozuk görsel & MD5 temizliği, EDA, sınıf ortalama farkı analizi, Stratified `%70/%15/%15` bölünme, train-only `compute_dataset_stats()`, Majority & Logistic Regression (32×32) baseline'ları | `splits/{train,val,test}.csv`, `results/config.json`, `results/baseline_results.json`, `results/fig1_sample_qr.png`, `results/fig2_class_dist.png`, `results/fig2b_class_mean_diff.png` |
| **2** | `..._DeepHub_FET312_2.ipynb` | RGB `224×224` yükleyiciler, QR-güvenli hafif Train artırması, `SmallCNN` (`23,826` param.), başlangıç kaybı (`0.6932`) & tek batch ezberleme sanity check, 5 varyantlı ablation (`V1–V5`), `lr_range_test()`, 5 denemeli `random_search()` (Val), 3 tohumlu (`[0,1,2]`) eğitim *(Test kullanılmaz)* | `results/model_a_ablation.csv`, `results/model_a_hparam_search.csv`, `results/model_a_results.json`, `results/fig3a_*.png`, `checkpoints/model_a_*.pt` |
| **3** | `..._DeepHub_FET312_3.ipynb` | `ResNet18_Weights.IMAGENET1K_V1` ve ImageNet ön işlemesi, Week 9 `set_bn_eval()`, aynı bütçeyle (`20 epoch`, `patience=5`, `bs=64`, `seeds=[0,1,2]`) **B1**, **B2** (`layer4+fc`), **B3** (tüm katmanlar) eğitimi *(Test kullanılmaz)* | `results/model_b_results.json`, `results/fig3b_*.png`, `checkpoints/model_b{1,2,3}_*.pt`, `checkpoints/model_b_best.pt` |
| **4** | `..._DeepHub_FET312_4.ipynb` | Kaydedilmiş tüm ağırlıkların `splits/test.csv` üzerinde **yalnızca bir kez** (`model.eval()` + `torch.no_grad()`) değerlendirilmesi, birleşik tablo, 2×2 Confusion Matrix, Yanlış Negatif & hata örtüşmesi analizi, araştırma sorusu yanıtı | `results/final_comparison_table.csv`, `results/final_test_results.json`, `results/error_analysis_summary.json`, `results/fig5_confusion_matrices.png`, `results/fig6_error_examples.png`, `results/research_question_answer.md` |

---

## 6. Özet Sonuçlar (`results/` Gerçek Çıktıları)

### A. Nihai Model Karşılaştırma Tablosu ([results/final_comparison_table.csv](results/final_comparison_table.csv))

| Model | Eğitilebilir Param. | Toplam Param. | Dönem (en iyi/eğitilen, tohum 0/1/2) | Dondurulan Katmanlar | Ort. Süre (sn) | Val Macro-F1 (ort±SS) | Test Accuracy (ort±SS) | Test Macro-F1 (ort±SS) | Test Malicious Recall (ort±SS) | Test Malicious Precision (ort±SS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline 1: Majority Class (Benign) | 0 | 0 | - | Yok (Kural tabanlı) | 0.0 | 0.3333 (tek) | 0.5000 (tek) | 0.3333 (tek) | 0.0000 (tek) | 0.0000 (tek) |
| Baseline 2: Logistic Regression (32×32) | 1,025 | 1,025 | - (lbfgs, 108 iter.) | Yok (Doğrusal model) | 8.8 | 0.9981 (tek) | 0.9974 (tek) | 0.9974 (tek) | 0.9968 (tek) | 0.9979 (tek) |
| Model A: SmallCNN (Sıfırdan, 3 tohum) | 23,826 | 23,826 | 12/17, 7/12, 20/20 | Yok (Sıfırdan) | 1793.9 | 0.8469 ± 0.0154 | 0.8511 ± 0.0143 | 0.8503 ± 0.0140 | 0.8793 ± 0.0818 | 0.8393 ± 0.0660 |
| Model B1: ResNet-18 Öznitelik Çıkarma (3 tohum) | 1,026 | 11,177,538 | 19/20, 20/20, 20/20 | Tüm omurga (conv1–layer4, BN eval) | 151.9 | 0.7921 ± 0.0009 | 0.7912 ± 0.0008 | 0.7911 ± 0.0008 | 0.7895 ± 0.0183 | 0.7923 ± 0.0095 |
| Model B2: ResNet-18 Kısmi İnce Ayar (3 tohum) | 8,394,754 | 11,177,538 | 3/8, 7/12, 7/12 | conv1–layer3 (BN eval) | 918.3 | 0.9997 ± 0.0003 | 0.9996 ± 0.0005 | 0.9996 ± 0.0005 | 0.9996 ± 0.0007 | 0.9996 ± 0.0003 |
| Model B3: ResNet-18 Tam İnce Ayar (3 tohum) | 11,177,538 | 11,177,538 | 20/20, 7/12, 6/11 | Yok (Tüm katmanlar açık) | 2616.7 | **0.9999 ± 0.0001 ★** | **0.9998 ± 0.0001 ★** | **0.9998 ± 0.0001 ★** | **0.9998 ± 0.0001 ★** | **0.9997 ± 0.0001 ★** |

### B. Model A Mimari Ablation Özeti ([results/model_a_ablation.csv](results/model_a_ablation.csv), Yalnızca Validation)

| Varyant | Açıklama | Eğitilebilir Param. | Val Loss | Val Accuracy | Val Macro-F1 | Val Malicious Recall |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| V1 | 2 blok (16→32), BN yok, GAP | 5,154 | 0.6921 | 0.5248 | 0.4213 | 0.1020 |
| V2 | 3 blok (16→32→64), BN yok, GAP | 23,714 | 0.6906 | 0.5289 | 0.4360 | 0.1230 |
| V3 | 3 blok + BatchNorm, GAP (`= SmallCNN`) | 23,826 | 0.6491 | 0.6639 | 0.6634 | 0.6250 |
| V4 | 4 blok (16→32→64→128) + BN, GAP | 97,938 | 0.7041 | 0.6287 | 0.5720 | 0.2647 |
| **V5** | **3 blok + BN, `AdaptiveAvgPool(4×4)`** | **25,746** | **0.3327** | **0.8619** | **0.8614** | **0.9247** |

### C. Temel Bilimsel Çıkarımlar
1. **Donuk Aktarım vs. İnce Ayar:** Donuk ImageNet öznitelikleri (`B1`, Test Macro-F1 `0.7911 ± 0.0008`) doğal görüntü–QR kod alan farkı (*domain gap*) nedeniyle sıfırdan eğitilen `SmallCNN`'in (`0.8503 ± 0.0140`) gerisinde kalmıştır. Buna karşın yalnızca `layer4` bloğunun `set_bn_eval()` ile açılması (`B2`) Test Macro-F1'i **`0.9996 ± 0.0005`** seviyesine (+20.85 puan) taşımış, tam ince ayar (`B3`) ise **`0.9998 ± 0.0001`** ile en yüksek doğruluğa ulaşmıştır.
2. **Maliyet–Başarım Dengesi:** `B2` (kısmi ince ayar), `B3`'e neredeyse denk başarıma (`0.9996` vs. `0.9998`) **~2.8× daha kısa eğitim süresiyle** (`918.3 sn` vs. `2616.7 sn`) ulaşmaktadır.
3. **Hata Analizi ve Siber Güvenlik ([results/error_analysis_summary.json](results/error_analysis_summary.json)):** En iyi `Model A` (`Seed 0`) 30.000 test örneğinde `4,088` hata (`2,958` Yanlış Negatif, `1,130` Yanlış Pozitif) yaparken, en iyi `Model B` (`B3 Seed 0`) **sıfır Yanlış Negatif (`0 / 15,000`)** ve yalnızca **`3` Yanlış Pozitif** üretmiştir (`1` ortak hata: `benign_81323.png`). Model B'nin 3 hatasından 2'si veri setinin yalnızca `%0.012`'sini oluşturan nadir `450×450` yüksek-sürüm QR kodlarıdır.
4. **Veri Kısayolu ve Genellenebilirlik Sınırlılığı:** `32×32` Logistic Regression'ın (`0.9974`) `SmallCNN`'i geçmesi, iki sınıfın belirli sabit konumlu QR modüllerinde sistematik ayrışmasından (`results/fig2b_class_mean_diff.png`, maks. fark `≈ 0.78`) ve `SmallCNN`'in `AdaptiveAvgPool2d(1)` katmanının konum bilgisini atmasından (V5 ablation doğrulaması) kaynaklanmaktadır. Bu nedenle gerçek dünya dağıtımı öncesinde farklı QR üreticileri ve dış kaynaklı URL'ler ile harici doğrulama önerilir.
