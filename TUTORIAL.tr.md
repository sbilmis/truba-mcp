# Kılavuz: TRUBA işlerinizi bir yapay zekâ asistanına sorun

Bu kılavuz Slurm'e ya da yapay zekâ asistanlarına yeni başlayan TRUBA
kullanıcıları içindir. Yaklaşık 15 dakikada bir asistanı kendi TRUBA
hesabınıza bağlarsınız. Burada Claude Code kullanılıyor; Codex ve Antigravity
de aynı şekilde çalışır. Ardından sade bir dille şunları sorabilirsiniz:

* Kaç çekirdek-saatim kaldı?
* Bu iş betiği kabul edilir mi, ne zaman başlar?
* İşim neden hâlâ bekliyor?
* Son işimde ne ters gitti?
* İşlerim kullandığından fazla çekirdek ayırıyor mu?

Asistan **truba-mcp** adlı küçük bir program kullanır. Program sizin
bilgisayarınızda çalışır ve TRUBA'ya SSH ile, sizin hesabınızla bakar.
Yalnızca **bakar**: iş göndermez, iptal etmez, hiçbir şeyi silmez ya da
değiştirmez, root olarak asla bağlanmaz. Bir işi çalıştırmaya hazır olduğunuzda
onu siz gönderirsiniz. Asistanın iş göndermesi sonradan, sizin koyduğunuz
sınırlar içinde açılabilir; bkz.
[README](README.md#submitting-and-cancelling-off-by-default).

truba-mcp resmî bir TRUBA aracı değildir: TRUBA tarafından değil, bir TRUBA
kullanıcısı tarafından yazılmıştır. Ayrıntılı başvuru belgesi
[README.md](README.md)'dir (İngilizce). English: [TUTORIAL.md](TUTORIAL.md).

## 1. Gerekenler

1. **Bir TRUBA hesabı ve TRUBA VPN.** VPN'i kullandığınız bilgisayarda
   bağlayın. Bir VPN oturumu aynı anda tek yerde çalışır. Bağlantınız
   dakikada bir kopuyorsa, aynı VPN oturumu büyük olasılıkla başka bir
   bilgisayarda ya da telefonda da açıktır.
2. **Giriş sunucusuna SSH anahtarıyla giriş.** Aşağıdaki komut parola
   sormadan çalışmalıdır (`USERNAME` yerine TRUBA kullanıcı adınızı yazın):

   ```bash
   ssh USERNAME@172.16.6.11
   ```

   Parola soruyorsa bir anahtar oluşturup TRUBA'ya bir kez kopyalayın:

   ```bash
   ssh-keygen -t ed25519            # varsayılanlar için Enter'a basın
   ssh-copy-id USERNAME@172.16.6.11 # TRUBA parolanızı son kez sorar
   ```

3. **uv**: truba-mcp'yi indirip çalıştırır.

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

4. **Claude Code** ya da MCP sunucularını destekleyen başka bir asistan:
   Codex, Antigravity (`agy`), Claude Desktop. Bunların komutları
   [README](README.md#install)'de.

## 2. Asistanı TRUBA'ya bağlayın

Kullanıcı adınızla bir kez çalıştırın:

```bash
claude mcp add truba --scope user \
  -e TRUBA_HOST=USERNAME@172.16.6.11 \
  -- uvx --from git+https://github.com/sbilmis/truba-mcp truba-mcp
```

Kontrol edin:

```bash
claude mcp list        # truba için ✔ Connected görünmeli
```

Şimdi herhangi bir klasörde `claude` komutunu başlatıp sorun:

> TRUBA'ya bağlı mıyım?

Asistan kullanıcı adınızı, giriş sunucusunu, varsayılan Slurm hesabınızı ve
Slurm sürümünü söyler. Bunun yerine bir hata bildirirse
[Sorun giderme](#6-sorun-giderme) bölümüne bakın.

Codex ya da Antigravity mi kullanıyorsunuz? Komutları
[README](README.md#install)'de; aşağıdakilerin hepsi aynı şekilde çalışır.

Projenizin ARF-ACC'ye (kolyoz-cuda, H100 ve H200 GPU'lar) erişimi var mı?
Önce bir kez `ssh USERNAME@172.16.6.16` ile bağlanın, sonra yukarıdaki komuta
`-e TRUBA_ACC_HOST=USERNAME@172.16.6.16` ekleyin. Asistan iki kümeyi birlikte
kapsar ve her işin hangisinde olduğunu söyler. ARF-ACC'nin kendi kuralları
vardır (GPU başına 16 çekirdek, `-N` zorunlu, `-C H100` ya da `-C H200`);
asistan bunları bilir.

**İsteğe bağlı: TRUBA kuralları proje klasörünüzde.** Asistanlar Slurm'ü genel
olarak bilir, TRUBA ise birkaç noktada ondan ayrılır:
- düğüm başına çekirdek sayısı belirli değerlerden biri olmalıdır;
- GPU'lar ve çekirdekler birlikte sayılır;
- işler `/arf/scratch` altından çalışmalıdır.

truba-mcp bağlıyken asistanlar bu kuralları kendileri okuyabilir. Kuralların
iş betiği yazdığınız bir klasörde, truba-mcp olmadan da bulunması için onları
oraya bir kez kaydedin:

```bash
uvx --from git+https://github.com/sbilmis/truba-mcp truba-mcp agents-md > AGENTS.md
```

Codex ve Antigravity `AGENTS.md` dosyasını kendiliğinden okur. Claude Code
için klasördeki `CLAUDE.md` dosyasına `@AGENTS.md` satırını ekleyin. Dosya
İngilizcedir; asistanlar size Türkçe yanıt verir.

## 3. İlk gezinti

Bu soruları sırayla deneyin. İstediğiniz gibi, Türkçe ya da İngilizce
sorabilirsiniz. Asistanın kullandığı araç parantez içinde.

**TRUBA duyuruları** (`announcements`)

> TRUBA'nın benim için bir duyurusu var mı?

TRUBA önemli duyurularını, terminalle giriş yaptığınızda açılan bir pencerede
gösterir; hesabınızla ilgili uyarıları da (örneğin hesabın askıya alınması ya
da çekirdeklerini verimsiz kullanan işler) girişte yazar. Pek çok SSH
uygulaması ve editör bu pencereyi hiç göstermez; asistan onu sizin için okur
ve çoğu zaman kendiliğinden söyler.

**Sınırlarınız** (`quota`)

> TRUBA kotamdan ne kadar kaldı?

Kullanılan ve kalan çekirdek-saati, hesabınızın aynı anda kaç çekirdek
kullanabileceğini, QOS'unuzu, disk ve dosya kotanızı görürsünüz.

**Kümenin şu anki durumu** (`partitions`)

> Hangi kuyruklar var, ne kadar dolular?

> Planlı bir bakım var mı?

Süre sınırı planlı bir bakıma denk gelen iş, bakım bitene kadar bekler;
`check_job_script` ve `why_pending` bunu, bakımdan önce çalışabilmesi için süre
sınırının ne kadar kısa olması gerektiğiyle birlikte söyler. Bu yalnızca
ARF-ACC'de işler: ARF, kullanıcılara yalnızca kullanabilecekleri rezervasyonları
gösterir, bu yüzden oradaki bir bakım görünmez ve yanıt bunu belirtir.
`check_job_script`'in başlama tahmini bakımı yine de hesaba katar.

**Yazılımlar** (`find_module`)

> GROMACS kurulu mu? Hangi sürümleri var?

Bir programı kendiniz derlemeden önce buna bakın.

**Dosyalarınız** (`list_files`, `read_file`)

> Scratch klasörümde neler var?

Asistan ev klasörünüzdeki ve `/arf/scratch/USERNAME` altındaki metin
dosyalarını okuyabilir, başka hiçbir yeri okuyamaz. SSH anahtarlarını,
parolaları ve kabuk geçmişini okumayı reddeder.

## 4. Göndermeden önce: iş betiğini kontrol edin

Asistanın en çok yardımcı olduğu yer burasıdır. Şu `md.slurm` dosyasını
yazdığınızı düşünün:

```bash
#!/bin/bash
#SBATCH -p hamsi
#SBATCH -n 4
#SBATCH -t 5-00:00:00
module load gromacs
gmx mdrun -deffnm md
```

Sorun:

> Göndermeden önce /arf/scratch/USERNAME/md/md.slurm dosyasını kontrol et.

Asistan (`check_job_script`) betiği TRUBA'nın kurallarına göre denetler ve
hiçbir şey göndermeden Slurm'e işi kabul edip etmeyeceğini sorar. Bu betikte
üç sorun bulur:

* hamsi kesin bir düğüm sayısı ister, örneğin `--nodes=1` (`-N 1`).
  `--nodes` yoksa TRUBA, düğüm başına çekirdek sayısı doğru olsa bile işi
  reddeder.
* hamsi düğüm başına yalnızca 56 çekirdek kabul eder; bu betik 4 istiyor. Tek
  çekirdekli işler ve kısa denemeler debug kuyruğuna gider.
* `--time=5-00:00:00` 3 günü aşıyor. 3 gün TRUBA'daki en uzun süredir ve
  uzatılmaz. Ara kayıt (checkpoint) yazın ve işleri `--dependency` ile
  birbirine bağlayın.

Asistandan betiği düzeltmesini isteyin ya da kendiniz düzeltin:

```bash
#!/bin/bash
#SBATCH -p hamsi
#SBATCH -N 1
#SBATCH --ntasks-per-node=56
#SBATCH -t 2-00:00:00
module load gromacs
gmx mdrun -deffnm md
```

Yeniden kontrol ettirin. Bu kez yanıt "kabul edildi" olur. Yanında Slurm'ün
işin ne zaman başlayacağına ve en geç ne zaman biteceğine dair tahmini
gelir. Bu tahmin kuyruğun şu anki hâline göre yapılır, başka işler gelip
gittikçe değişir. Küçük ve kısa işler tahminden çok daha önce başlayabilir,
çünkü Slurm onları takvimdeki boşluklara yerleştirir. 22 Aralık 2026'da bir
dakikalık deneme işleri yedi kuyruğun beşinde bir dakika içinde başladı;
tahminler ise günlerden haftalara kadar uzanıyordu.

Bu iş iki gün sürdüğü için yanıt, önce 15 dakikalık bir deneme de önerir:
debug kuyruğunda, hamsi düğümlerinde (`-p debug -C hamsi -t 00:15:00`), küçük
bir girdiyle. Uzun bir işin başlaması günler sürebilir; yanlış bir yol ya da
modül ancak bu beklemeden sonra ortaya çıkar, deneme ise aynı gün gösterir.
debug kuyruğu olmayan smp ve ARF-ACC işlerinde deneme, aynı işin `-t 00:15:00`
ile çalıştırılmasıdır.

### GPU işleri: çekirdekler ve GPU'lar birlikte

GPU kuyruklarında TRUBA bir işin çekirdeklerini ve GPU'larını birlikte
denetler:

| Kuyruk | Düğüm başına GPU | GPU başına çekirdek | Düğüm başına kabul edilen |
| --- | --- | --- | --- |
| akya-cuda | 4 | tam 10 | 1 GPU + 10 çekirdek, 2 + 20, 3 + 30, 4 + 40 |
| barbun-cuda | 2 | tam 20 | 1 GPU + 20 çekirdek, 2 + 40 |
| debug (GPU'lu düğümleri de var) | en çok 4 | herhangi | en çok 4 saatlik denemeler için |

```bash
#!/bin/bash
#SBATCH -p akya-cuda
#SBATCH -N 1
#SBATCH --ntasks-per-node=10     # ya da: -n 1 ile -c 10
#SBATCH --gres=gpu:1
#SBATCH -t 1-00:00:00
```

Doğru görünen ama reddedilenler:

* `--gpus=1` ya da `--gpus-per-task=1`: TRUBA GPU'ları yalnızca
  `--gres=gpu:N` ya da `--gpus-per-node=N` ile sayar ve işi GPU'suz sayar.
* `--gres=gpu:v100:1`: TRUBA'nın GPU'larının tür adı yoktur;
  `--gres=gpu:1` yazın.
* Tek başına `--cpus-per-gpu=10`: TRUBA bunu saymaz, iş tek çekirdekli kalır.
  Çekirdekleri `--ntasks-per-node` ya da `-c` ile isteyin.
* hamsi, orfoz, barbun ya da smp'de GPU: bu kuyruklarda GPU yoktur.

Belleğe de dikkat edin. GPU kuyruklarında her çekirdekle en çok 9500 MB bellek
gelir. Bu yüzden 1 GPU ile en çok yaklaşık 92 GB (akya-cuda, 10 çekirdek) ya da
185 GB (barbun-cuda, 20 çekirdek) bellek gelir. Daha fazlasını isteyen bir iş
(`--mem=200G`) kabul edilir, ama Slurm ona 10 yerine 30 çekirdek verir ve
bunların bedelini düşer; düğümdeki diğer GPU'lar da çekirdeksiz kalır. Daha
fazla belleğe ihtiyacınız varsa GPU'ları ve çekirdekleri birlikte artırın.
`check_job_script` bu durumda uyarır ve işin kaç çekirdek alacağını söyler.
Aynı şey diğer kuyruklar için de, kendi çekirdek başına bellek sınırlarıyla
geçerlidir.

### İş ayırdığını kullanacak mı?

Ayırdığınız GPU, programınız kullansa da kullanmasa da sizindir ve bedeli
düşülür. Farkına varmadan GPU harcamanın sık rastlanan yolları:
* programın ya da PyTorch'un yalnızca CPU ile çalışan bir sürümü;
* `--nv` olmadan başlatılan bir konteyner;
* istediğiniz iki GPU'dan yalnızca ilkini kullanan bir program.

Betikte bunun izleri varsa kontrol ipuçları verir. Örneğin betik bir GPU
ayırıyor, ama içinde GPU kullanımına işaret eden hiçbir şey yok (CUDA modülü
yok, `--nv` yok, çalıştırdığı Python dosyalarında GPU kütüphanesi yok). Böyle
bir ipucu aldığınızda programınız GPU'yu gerçekten kullanıyorsa bunu söyleyip
devam edin. Emin değilseniz işi bir kez çalıştırıp aşağıdaki
[GPU örneğindeki](#örnek-akya-cudada-bir-gpu-işi) gibi sorun.

Betikten memnun kaldığınızda onu bir TRUBA terminalinden kendiniz gönderin:

```bash
cd /arf/scratch/USERNAME/md      # TRUBA işleri /arf/scratch altından çalışmalı
sbatch md.slurm
```

## 5. Gönderdikten sonra

**Çalışıyor mu?** (`my_jobs`)

> İşlerimi göster.

**Neden bekliyor?** (`why_pending`)

> 1234567 numaralı iş neden hâlâ bekliyor?

Nedeni sade bir dille alırsınız, örneğin:

* *Priority*: sırasını bekliyor; önünde önceliği daha yüksek işler var.
* *Resources*: sıradaki iş o, ama istediği düğümler henüz boş değil.
* *JobHeldUser*: sizin tarafınızdan bekletiliyor (`sbatch --hold`). TRUBA şu
  anda kullanıcıların `scontrol release` komutunu reddediyor. İşi iptal edin
  (`scancel 1234567`) ve `--hold` olmadan yeniden gönderin.
* Bir hesap sınırı (*AssocGrp...*): hesabınız sınırlarından birine ulaştı,
  örneğin aynı anda kullanabileceği çekirdek sayısına. Hangisi olduğunu görmek
  için kotanızı sorun.

**Ne oldu?** (`why_failed`, `read_file`, `job_history`, `job_efficiency`)

> 1234567 numaralı iş neden başarısız oldu?

Asistan işin durumunu ve çıktı dosyalarının son satırlarını okur, nedeni
söyler ve TRUBA'ya göre nasıl düzeltileceğini anlatır. Birkaç örnek:
- bellek yetmemesi: bellek çekirdekle birlikte gelir, daha çok çekirdek isteyin;
- süre sınırı;
- olmayan bir modül adı;
- işin kullandığı ortamda kurulu olmayan bir Python paketi.

> Bu hafta hangi işlerim başarısız oldu, neden?

> İşimin çıktısının son 50 satırını göster.

> 1234567 numaralı iş çekirdeklerini ne kadar verimli kullandı?

TRUBA, ayırdığından çok daha az çekirdek kullanan işlerin sahiplerini uyarır.
Bu yüzden son soru her yeni iş türünden sonra sorulmaya değer. Son işlerinizin
hepsi için birden (`efficiency_summary`):

> Son bir aydaki işlerim doğru boyutlandırılmış mı?

İşlerinizin ayırıp boşta bıraktığı çekirdek-saatleri görürsünüz. En çok
israf eden işler başta gelir, her biri için de bir öneri verilir. Etkileşimli
oturumlar (Open OnDemand'da Jupyter ya da MATLAB, `srun --pty bash`) çoğu zaman
listenin başındadır: siz okurken ya da yazarken de çekirdekleri ayrılmış
kalır.

**GPU işim GPU'larını kullanıyor mu?** (`job_usage`)

> 1234567 numaralı iş GPU'larını kullanıyor mu?

Bunu iş çalışırken de, bittikten sonra da sorabilirsiniz. ARF'de (akya-cuda,
barbun-cuda, debug'ın GPU düğümleri) de, ARF-ACC'de de çalışır.
[Aşağıdaki örnek](#örnek-akya-cudada-bir-gpu-işi) adım adım gösterir.

**İşlerim gerçekte ne kadar bekliyor?** (`wait_times`)

> Bu ay işlerim her kuyrukta ne kadar bekledi?

Slurm'ün başlama tahminleri küçük ve kısa işler için çoğu zaman fazla
karamsardır. Kendi geçmişiniz daha iyi bir yol göstericidir.

**Belgelerde ne yazıyor?** (`search_docs`: docs.truba.gov.tr'yi ilk aramada
bilgisayarınıza kopyalar, haftada bir yeniler, `myquota` ipuçlarını da arar)

> /arf/scratch'teki dosyalarım belli bir süre sonra siliniyor mu?

Yanıt isabet etmezse başka sözcüklerle yeniden sorun: arama sözcükleri
eşleştirir. Belgelerin çoğu Türkçedir. Bazı bölümleri TRUBA'nın bugün
uyguladığı kurallardan eskidir. İkisi ayrıştığında güncel yanıt
`check_job_script`'tedir.

### Örnek: akya-cuda'da bir GPU işi

Diyelim ki akya-cuda'da tek GPU ile PyTorch kullanarak bir model eğitiyorsunuz.
Betiğiniz `/arf/scratch/USERNAME/train/train.slurm`:

```bash
#!/bin/bash
#SBATCH -p akya-cuda
#SBATCH -J train
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 10                  # akya-cuda: her GPU için tam 10 çekirdek
#SBATCH --gres=gpu:1
#SBATCH -t 04:00:00
#SBATCH -o train-%j.out

# truba-mcp: log GPU use every 30 s; print a summary when the script ends
TRUBA_MCP_GPU_LOG="$PWD/gpu-usage-$SLURM_JOB_ID.csv"
TRUBA_MCP_GPU_PID=$(nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -l 30 > "$TRUBA_MCP_GPU_LOG" 2>/dev/null & echo $!)
truba_mcp_gpu_summary() {
  kill "$TRUBA_MCP_GPU_PID" 2>/dev/null
  awk -F', *' '$3 ~ /^[0-9]+$/ { if (!($2 in n)) k++; n[$2]++; s[$2] += $3; if ($4 > m[$2]) m[$2] = $4; t[$2] = $5 }
    END { for (g in n) { a = s[g] / n[g]; printf "truba-mcp: GPU %s was busy %.0f%% on average (%d looks, every 30 s), memory up to %.1f of %.0f GiB%s\n", g, a, n[g], m[g] / 1024, t[g] / 1024, (m[g] < 100 ? " - nothing ran on it" : (a < 10 ? " - it sat mostly idle" : "")) }
          if (!k) print "truba-mcp: no GPU use was recorded" }' "$TRUBA_MCP_GPU_LOG" 2>/dev/null
}
trap truba_mcp_gpu_summary EXIT

# PyTorch kurulu Python ortamınızı burada yükleyin.
python train.py
```

`# truba-mcp:` satırından `trap` satırına kadar olanlar **GPU kayıt
satırlarıdır**. TRUBA bir GPU'nun ne kadar meşgul olduğunu kaydetmez; bu
satırlar işiniz için bunu kaydeder:
* GPU kullanımını 30 saniyede bir işin klasöründeki `gpu-usage-JOBID.csv`
  dosyasına yazarlar;
* iş bitince çıktısına tek satırlık bir özet eklerler.

Onları buradan kopyalayın ya da asistandan isteyin ("GPU kayıt satırlarını
ver"). `#SBATCH` satırlarının hemen arkasına gelirler. İşi asistan
gönderiyorsa (`submit_job`) onları kendisi ekler.

**1. Göndermeden önce**

> /arf/scratch/USERNAME/train/train.slurm dosyasını göndermeden önce kontrol et.

Kontrol TRUBA kurallarının yanında işin GPU'sunu kullandığına dair izlere de
bakar; hem betikte hem `train.py`'de. `train.py` `torch`'u içe aktarıyorsa
bu yeterlidir. Hiçbir şey GPU'ya işaret etmiyorsa asistan bunu gönderimden
önce söyler.

**2. Çalışırken**

Program hazırlık aşamasını geçsin diye birkaç dakika bekleyip sorun:

> 1234567 numaralı iş GPU'sunu kullanıyor mu?

Asistan işinizin içinde `nvidia-smi` çalıştırır ve örneğin şöyle yanıt verir:

> 1234567 numaralı iş akya9'da 1 GPU ve 10 çekirdekle çalışıyor. GPU 0 %0
> meşgul ve üzerinde hiçbir programın belleği yok: GPU'da hiçbir şey
> çalışmıyor. İş kullanmadığı bir GPU'yu ayırıyor.

Üzerinde hiçbir programın belleği olmayan bir GPU'da hiçbir şey çalışmıyordur.
Tek bir bakışta meşgul görünmeyen bir GPU veri bekliyor olabilir; bir dakika
sonra yeniden sorun.

**3. Bittikten sonra**

`train-1234567.out` dosyasının son satırı (4 saatlik bir iş, yani 480 bakış):

```text
truba-mcp: GPU 0 was busy 0% on average (480 looks, every 30 s), memory up to 0.0 of 16 GiB - nothing ran on it
```

Sorun:

> 1234567 numaralı iş GPU'sunu kullandı mı?

Asistan `gpu-usage-1234567.csv` dosyasını okur ve uyarır: GPU'da hiçbir
programın belleği olmadı, yani iş GPU'yu kullanmadı.

**4. Nedeni bulun**

| Gördüğünüz | Olası neden | Yapılacak |
| --- | --- | --- |
| GPU %0 meşgul, üzerinde bellek yok | CUDA desteği olmayan bir PyTorch, ya da model ve veri hiç GPU'ya taşınmıyor | İşin içinde `python -c "import torch; print(torch.cuda.is_available())"` komutu `True` yazmalı. Modeli ve veriyi `.to("cuda")` ile GPU'ya taşıyın |
| Aynısı, bir konteynerle | Konteyner `--nv` olmadan başlatılmış, GPU'yu göremiyor | `apptainer exec --nv IMAGE ...` |
| İki GPU: biri meşgul, diğerinde bellek yok | Program yalnızca ilk GPU'yu kullanıyor | Her GPU için bir süreç başlatın (`torchrun --nproc_per_node=2 train.py`) ya da 1 GPU ve 10 çekirdek isteyin |
| GPU'da bellek var, kullanım düşük | Veri yükleme yetişemiyor | Daha çok veri yükleyici işçisi (`num_workers`); veriyi düğümün yerel `/tmp` alanına alın |

**Kayıt satırları olmadan** da asistan, biten bir akya-cuda işinin GPU'su
olduğunu bilir. Orada her GPU ile tam 10 çekirdek gelir, yani 20 çekirdekli bir
işin 2 GPU'su vardı; barbun-cuda'da GPU başına 20 çekirdektir. Çekirdeklerin ne
kadar meşgul olduğunu gösterebilir, ama GPU'larınkini gösteremez. Hem CPU hem
GPU işlerinin çalıştığı debug'da ise iş bittikten sonra GPU sayısı bile
bilinmez.

Bir GPU işinde düşük çekirdek kullanımı olağandır: çekirdekler GPU ile gelir,
bu yüzden asistan onları azaltmanızı istemez. ARF-ACC'de (kolyoz-cuda) her
şey aynı şekilde çalışır, yalnızca GPU başına 16 çekirdekle.

## 6. Sorun giderme

| Asistan şunu söylüyor | Yapılacak |
| --- | --- |
| Cannot reach the TRUBA login node. Is the TRUBA VPN connected? | Bu bilgisayarda VPN'i bağlayıp yeniden sorun. |
| Çağrılar çalışıyor, ama bir dakika kadar sonra kopuyor ve bu sürekli yineleniyor | VPN oturumunuz büyük olasılıkla başka bir yerde de (başka bir bilgisayar, telefon) açık. Orada kapatın. |
| The login node closed the connection during login | O giriş sunucusunda bir sorun var. Başka birini kullanın: `claude mcp add` komutunda `172.16.6.11` yerine `172.16.6.12` (ya da .13 ile .15 arası) yazın. |
| SSH was refused: the key was not accepted | 1.2. adım: SSH anahtarını kurun, sonra terminalden bir kez `ssh USERNAME@172.16.6.11` ile bağlanın. |
| SSH does not know the host key | Terminalden bir kez `ssh USERNAME@172.16.6.11` çalıştırıp `yes` yanıtını verin. |
| Hiç `truba` aracı yok | `claude mcp list` çalıştırın; `truba` yoksa 2. adımı yineleyip Claude Code'u yeniden başlatın. |
| The login shell ended before the command ran | TRUBA'nın giriş betikleri, askıya alınmış ya da kapatılmış bir hesabın oturumunu sonlandırır; ileti nedenini TRUBA'nın kendi sözleriyle verir. İstenileni yapın ya da trubadestek@tubitak.gov.tr adresine yazın. |

Bir ayarı değiştirmek için sunucuyu kaldırıp yeniden ekleyin:

```bash
claude mcp remove truba -s user
```

## Asistanın yapmayacakları

* İş göndermek, iptal etmek ya da değiştirmek. Bunu siz açarsanız yapar, o
  zaman da yalnızca sınırlarınız içinde, kontrolden sonra ve her biri için
  sizin onayınızla. Sizin çalıştırmanız için `sbatch` ya da `scancel`
  komutunu yazabilir.
* Ev klasörünüz ve `/arf/scratch/USERNAME` dışındaki dosyaları, SSH
  anahtarlarını, parola dosyalarını ve kabuk geçmişini okumak.
* root olarak ya da sizden başka biri olarak bağlanmak.

truba-mcp resmî bir TRUBA aracı değildir. Hesabınızla ya da kümeyle ilgili
sorunlar için trubadestek@tubitak.gov.tr adresine yazın.
