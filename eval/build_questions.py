"""Source of eval/questions.jsonl (kept as Python for readable Turkish and comments).

Fields
  id        stable question id
  type      direct | definition | xref | multihop | unanswerable
  question  as a user would ask it
  gold      article ids that answer it ([] for unanswerable)
  match     "all": every gold article is needed (multi-hop); "any": one is enough
            (the same rule appears in a law and its regulation)
  facts     facts the answer must state; "a|b" are alternatives. Numbers are
            compared as values, so "14" also matches "on dört".
  note      why the gold is what it is

Every gold id and fact is checked against the parsed corpus by
``python -m mevzuat_rag.evaluate check``; each question was then read against
the article text by hand.

    python eval/build_questions.py   # writes eval/questions.jsonl
"""

import json
from pathlib import Path

Q = []


def q(type_, question, gold, facts=(), match="all", note=""):
    Q.append(
        {
            "id": f"q{len(Q) + 1:03d}",
            "type": type_,
            "question": question,
            "gold": list(gold),
            "match": match,
            "facts": list(facts),
            "note": note,
        }
    )


# --------------------------------------------------------------- KVKK (6698)
q("definition", "KVKK'ya göre açık rıza ne demektir?", ["kvkk/m3"], ["özgür irade"])
q(
    "definition",
    "Kişisel veri kavramı kanunda nasıl tanımlanıyor?",
    ["kvkk/m3"],
    ["kimliği belirli veya belirlenebilir"],
)
q("definition", "Veri sorumlusu kime denir?", ["kvkk/m3", "kvkk-imha/m4"], ["amaçlarını ve vasıtalarını"], "any")
q("direct", "Kişisel veriler hangi hallerde ilgili kişinin açık rızası olmadan işlenebilir?", ["kvkk/m5"],
  ["kanunlarda açıkça öngörül", "sözleşme"])  # fmt: skip
q("direct", "Sağlık verisi özel nitelikli kişisel veri sayılır mı?", ["kvkk/m6"], ["sağlık"])
q("direct", "Veri sorumlusu, kişisel verileri elde ederken ilgili kişiye hangi konularda bilgi vermek zorundadır?",
  ["kvkk/m10"], ["işlenme amacı|hangi amaçla"])  # fmt: skip
q("direct", "Kişisel verileri işlenen biri, veri sorumlusundan hangi haklarını talep edebilir?", ["kvkk/m11"],
  ["öğrenme"])  # fmt: skip
q("direct", "Veri sorumlusu ilgili kişinin başvurusunu en geç ne kadar sürede sonuçlandırmalıdır?", ["kvkk/m13"],
  ["30|otuz"])  # fmt: skip
q("direct", "Başvurusu reddedilen ilgili kişi Kurula kaç gün içinde şikâyet edebilir?", ["kvkk/m14"], ["30|otuz"])
q("direct", "İşlenen kişisel veriler kanuni olmayan yollarla başkalarınca elde edilirse veri sorumlusu ne yapmalıdır?",
  ["kvkk/m12"], ["Kurul"])  # fmt: skip
q("direct", "Kişisel Verileri Koruma Kurulu kaç üyeden oluşur?", ["kvkk/m21"], ["9|dokuz"])
q("direct", "Veri sorumluları siciline kaydolma yükümlülüğü hangi maddede düzenlenmiştir?", ["kvkk/m16"], ["sicil"])
q("direct", "Kişisel veriler yalnızca bir kişinin kendisi veya aynı konutta yaşayan aile bireyleri için işleniyorsa KVKK uygulanır mı?",
  ["kvkk/m28"], ["uygulanmaz"])  # fmt: skip
q("direct", "Kişisel veriler hangi şartlarda yurt dışına aktarılabilir?", ["kvkk/m9"], ["yeterlilik kararı"])
q("xref", "İlgili kişi, kişisel verilerinin silinmesini hangi şartlar çerçevesinde isteyebilir?", ["kvkk/m11", "kvkk/m7"],
  ["ortadan kalk"], note="m11(1)(e) refers to 'the conditions in article 7'")  # fmt: skip
q("xref", "Silme ve İmha Yönetmeliğine göre veri sorumlusu kişisel verileri hangi durumda resen siler; bu durum Kanunun hangi şartlarına bağlıdır?",
  ["kvkk-imha/m7", "kvkk/m5"], ["işlenme şartlarının tamamının ortadan kalkması"],
  note="Regulation art. 7 refers to arts. 5 and 6 of the Law")  # fmt: skip
q("direct", "Kişisel veri saklama ve imha politikası hazırlamakla kimler yükümlüdür?", ["kvkk-imha/m5"], ["sicil"])
q("direct", "Periyodik imha işlemi en fazla kaç ayda bir yapılmalıdır?", ["kvkk-imha/m11"], ["6|altı"])
q("direct", "İlgili kişi verilerinin silinmesini talep ettiğinde veri sorumlusu talebi en geç kaç gün içinde sonuçlandırır?",
  ["kvkk-imha/m12", "kvkk/m13"], ["30|otuz"], "any")  # fmt: skip
q("definition", "Kişisel verilerin anonim hale getirilmesi ne demektir?", ["kvkk/m3", "kvkk-imha/m10"],
  ["ilişkilendirilemeyecek"], "any")  # fmt: skip
q("direct", "KVKK'daki veri sorumlusuna başvuru hakkı ne zaman yürürlüğe girdi?", ["kvkk/m32"],
  ["altı ay|6 ay"], note="art. 32: arts. 8,9,11,13-18 six months after publication")  # fmt: skip

# ---------------------------------------------------------------- TKHK (6502)
q("definition", "Tüketici mevzuatında ayıplı mal nedir?", ["tkhk/m8"], ["sözleşmeye aykırı"])
q("direct", "Ayıplı mal alan tüketicinin seçimlik hakları nelerdir?", ["tkhk/m11"], ["onarım", "indirim"])
q("direct", "Ayıplı maldan doğan sorumluluk için zamanaşımı süresi ne kadardır?", ["tkhk/m12"], ["2|iki yıl"])
q("direct", "Ayıplı hizmetlerde tüketici hangi hakları kullanabilir?", ["tkhk/m15"], ["yeniden"])
q("definition", "Haksız şart ne demektir?", ["tkhk/m5"], ["müzakere edilmeden"])
q("direct", "Tüketicinin siparişi olmadan gönderilen mal için tüketici bir yükümlülük altında mıdır?",
  ["tkhk/m7", "tbk/m7"], ["yükümlü"], "any")  # fmt: skip
q("direct", "Tüketici kredisi sözleşmesinde tüketicinin cayma hakkı kaç gündür?", ["tkhk/m24"], ["14|on dört"])
q("direct", "Ön ödemeli konut satışında tüketici sözleşmeden kaç gün içinde cayabilir?", ["tkhk/m43"], ["14|on dört"])
q("direct", "İnternetten yapılan alışverişte tüketicinin cayma hakkı süresi nedir?", ["tkhk/m48", "mesafeli/m9"],
  ["14|on dört"], "any")  # fmt: skip
q("direct", "Abonelik sözleşmesini tüketici nasıl sona erdirebilir?", ["tkhk/m52"], ["fesih"])
q("direct", "Garanti belgesinde belirtilen garanti süresi en az ne kadardır?", ["garanti/m6", "tkhk/m56"],
  ["2|iki yıl"], "any")  # fmt: skip
q("direct", "Garanti süresi içinde malın tamirde geçen süresi garanti süresine eklenir mi?", ["garanti/m6"],
  ["eklenir"])  # fmt: skip
q("direct", "Garanti belgesini düzenleyip tüketiciye vermekle kimler yükümlüdür?", ["garanti/m5"],
  ["üretici|ithalatçı"])  # fmt: skip
q("direct", "Değiştirilen malın garanti süresi nasıl hesaplanır?", ["garanti/m10"], ["kalan"])
q("direct", "Yenilenmiş ürün satışı tüketici kanununda nerede düzenlenmiştir?", ["tkhk/m57a"], ["yenilenmiş"])

# ---------------------------------------------------- Mesafeli Sözleşmeler Yön.
q("direct", "Mal satışında cayma hakkı süresi hangi tarihten itibaren başlar?", ["mesafeli/m9"],
  ["teslim"])  # fmt: skip
q("direct", "Tüketici cayma hakkını kullandığında satıcı ödenen bedeli kaç gün içinde iade etmelidir?",
  ["mesafeli/m12", "tkhk/m48"], ["14|on dört"], "any")  # fmt: skip
q("direct", "Cayma hakkını kullanan tüketici malı kaç gün içinde geri göndermelidir?", ["mesafeli/m13"],
  ["10|on gün"])  # fmt: skip
q("direct", "Hangi ürünlerde mesafeli satışta cayma hakkı kullanılamaz?", ["mesafeli/m15"],
  ["kişisel ihtiyaç|çabuk bozulabilen"])  # fmt: skip
q("direct", "Satıcı internetten verilen siparişi en geç kaç gün içinde teslim etmek zorundadır?", ["mesafeli/m16"],
  ["30|otuz"])  # fmt: skip
q("direct", "Cayma hakkı konusunda tüketici gerektiği gibi bilgilendirilmezse cayma süresi ne olur?", ["mesafeli/m10"],
  ["1|bir yıl"])  # fmt: skip
q("multihop", "Mesafeli bir satışta tüketicinin cayma süresi ve cayma halinde satıcının bedeli iade süresi nedir?",
  ["mesafeli/m9", "mesafeli/m12"], ["14|on dört"])  # fmt: skip

# ----------------------------------------------------------- İş Kanunu (4857)
q("direct", "Deneme süresi en fazla ne kadar olabilir?", ["is/m15"], ["2|iki ay"])
q("direct", "Belirsiz süreli iş sözleşmesiyle iki yıldır çalışan işçi için bildirim süresi kaç haftadır?",
  ["is/m17"], ["6|altı hafta"], note="1.5-3 years of service -> six weeks")  # fmt: skip
q("direct", "Haftalık normal çalışma süresi en çok kaç saattir?", ["is/m63"], ["45|kırk beş"])
q("direct", "Fazla çalışma ücreti normal saat ücretinin ne kadar artırılmasıyla ödenir?", ["is/m41"],
  ["50|yüzde elli"])  # fmt: skip
q("direct", "Bir yılda yapılabilecek toplam fazla çalışma süresi en çok kaç saattir?", ["is/m41"], ["270"])
q("direct", "Yedi buçuk saatten fazla süren günlük çalışmada ara dinlenmesi ne kadardır?", ["is/m68"],
  ["1|bir saat"])  # fmt: skip
q("direct", "Yıllık ücretli izne hak kazanmak için en az ne kadar çalışmış olmak gerekir?", ["is/m53"],
  ["1|bir yıl"])  # fmt: skip
q("direct", "Hizmet süresi beş yıldan fazla on beş yıldan az olan işçinin yıllık izni kaç günden az olamaz?",
  ["is/m53", "yillik-izin/m9"], ["20|yirmi"], "any")  # fmt: skip
q("direct", "On sekiz yaşından küçük işçilere verilecek yıllık izin süresi kaç günden az olamaz?",
  ["is/m53", "yillik-izin/m9"], ["20|yirmi"], "any")  # fmt: skip
q("direct", "Yıllık izin bölünerek kullandırılabilir mi?", ["is/m56", "yillik-izin/m6"], ["10|on gün"], "any")
q("direct", "Yıllık izin süresine hafta tatili ve genel tatil günleri dahil edilir mi?", ["is/m56"],
  ["sayılmaz"])  # fmt: skip
q("direct", "İşçinin kullanmadığı yıllık izin ücreti iş sözleşmesi sona erdiğinde ne olur?", ["is/m59"],
  ["ödenir"])  # fmt: skip
q("direct", "Kadın işçinin doğumdan önce ve sonra toplam kaç hafta çalıştırılmaması gerekir?", ["is/m74"],
  ["16|on altı"])  # fmt: skip
q("direct", "Kadın işçilere bir yaşından küçük çocukları için verilen süt izni günde ne kadardır?", ["is/m74"],
  ["1,5|bir buçuk"])  # fmt: skip
q("direct", "İşveren haklı nedenle derhal fesih hakkını öğrendiği günden itibaren ne kadar süre içinde kullanmalıdır?",
  ["is/m26"], ["6|altı iş günü"])  # fmt: skip
q("direct", "İş güvencesinden yararlanmak için işçinin en az ne kadar kıdemi olmalıdır?", ["is/m18"], ["6|altı ay"])
q("direct", "Fesih bildirimine itiraz eden işçinin işe başlatılmaması halinde işveren en az kaç aylık ücret tutarında tazminat öder?",
  ["is/m21"], ["4|dört ay"])  # fmt: skip
q("direct", "Ücret en geç ne kadar sürede bir ödenir?", ["is/m32"], ["1|bir ay|ayda"])
q("direct", "Hafta tatilinde işçiye kesintisiz en az ne kadar dinlenme verilir?", ["is/m46"], ["24|yirmi dört"])
q("direct", "Bildirim süresine uymayan işveren işçiye ne öder?", ["is/m17"], ["ücret tutarında tazminat"])
q("direct", "Yıllık izin kayıt belgesinde hangi bilgiler bulunur?", ["yillik-izin/m20"], ["izin"])

# ------------------------------------------------------- Türk Borçlar Kanunu
q("direct", "Konut kiralarında yenilenen dönemde kira artışı neye göre sınırlandırılır?", ["tbk/m344"],
  ["tüketici fiyat endeksi"])  # fmt: skip
q("direct", "Kiraya verenin kiracıdan isteyebileceği güvence bedeli en fazla kaç aylık kira tutarındadır?",
  ["tbk/m342"], ["3|üç aylık"])  # fmt: skip
q("direct", "Kiracı belirli süreli konut kirasını süre bitiminden ne kadar önce bildirerek uzamayı önleyebilir?",
  ["tbk/m347"], ["15|onbeş"])  # fmt: skip
q("direct", "Kiraya veren hangi durumlarda ihtiyaç nedeniyle kira sözleşmesini sona erdirebilir?", ["tbk/m350"],
  ["gereksinim|ihtiyaç"])  # fmt: skip
q("direct", "Borçlar Kanununda genel zamanaşımı süresi kaç yıldır?", ["tbk/m146"], ["10|on yıl"])
q("direct", "Kira alacakları kaç yıllık zamanaşımına tabidir?", ["tbk/m147"], ["5|beş yıl"])
q("direct", "Haksız fiilden doğan tazminat istemi hangi sürede zamanaşımına uğrar?", ["tbk/m72"], ["2|iki yıl"])
q("direct", "Kefalet sözleşmesinin geçerliliği için hangi şekil şartları aranır?", ["tbk/m583"], ["yazılı"])
q("direct", "Evli bir kişinin kefil olabilmesi için eşinin rızası gerekir mi?", ["tbk/m584"], ["rıza"])
q("direct", "Sözleşmeyle kararlaştırılacak temerrüt faizi oranı en fazla ne kadar olabilir?", ["tbk/m120"],
  ["100|yüzde yüz"])  # fmt: skip
q("direct", "Aşırı yararlanma durumunda zarar gören sözleşmeyle bağlı olmadığını ne kadar süre içinde bildirebilir?",
  ["tbk/m28"], ["1|bir yıl"])  # fmt: skip
q("multihop", "İşyeri devredildiğinde devreden işverenin önceki borçlardan sorumluluğu ne kadar süreyle sınırlıdır?",
  ["is/m6", "tbk/m428"], ["2|iki yıl"], "any")  # fmt: skip
q("multihop", "Ücretsiz onarım hakkını seçen tüketiciden işçilik ya da parça ücreti istenebilir mi ve tamirde geçen süre garanti süresine eklenir mi?",
  ["garanti/m8", "garanti/m6"], ["hiçbir ücret talep etmeksizin", "eklenir"])  # fmt: skip
q("direct", "Kiracı kira bedelini ödemezse kiraya veren hangi süreyi vererek sözleşmeyi feshedebilir?",
  ["tbk/m315"], ["30|otuz"])  # fmt: skip


# ------------------------------------------- cross-references and multi-hop
q("xref", "Veri sorumlusu aydınlatma yükümlülüğü kapsamında ilgili kişiye hangi haklarını bildirmelidir?",
  ["kvkk/m10", "kvkk/m11"], ["öğrenme"], note="art. 10(1)(d): 'the other rights listed in article 11'")  # fmt: skip
q("xref", "Kişisel veriler açık rıza olmadan üçüncü kişilere hangi şartlarla aktarılabilir?", ["kvkk/m8", "kvkk/m5"],
  ["sözleşme"], note="art. 8(2)(a) refers to the conditions of art. 5(2)")  # fmt: skip
q("xref", "Kurula şikâyet etmeden önce hangi yol tüketilmelidir ve bu yolda veri sorumlusunun cevap süresi nedir?",
  ["kvkk/m14", "kvkk/m13"], ["başvur", "30|otuz"], note="art. 14(2) requires the art. 13 application first")  # fmt: skip
q("xref", "Garanti Belgesi Yönetmeliğindeki ücretsiz onarım hakkı Kanunun hangi seçimlik haklarından biridir; diğer seçimlik haklar nelerdir?",
  ["garanti/m8", "tkhk/m11"], ["indirim"], note="Regulation art. 8 refers to art. 11 of Law 6502")  # fmt: skip
q("xref", "Yıllık izin bölünerek kullanılacaksa, bölünen sürelerin kendisi hizmet süresine göre kaç gündür?",
  ["is/m56", "is/m53"], ["10|on gün", "14|on dört"], note="art. 56 refers to the durations of art. 53")  # fmt: skip
q("xref", "İş güvencesi için gereken altı aylık kıdemin hesabında hangi süreler çalışılmış sayılır?",
  ["is/m18", "is/m66"], ["yolda geçen"], note="art. 18 refers to the periods of art. 66")  # fmt: skip
q("multihop", "Bildirim süresi içinde işçiye verilmesi gereken iş arama izni günde kaç saattir ve iki yıldır çalışan işçinin bildirim süresi ne kadardır?",
  ["is/m27", "is/m17"], ["2|iki saat", "6|altı hafta"])  # fmt: skip
q("multihop", "Konut kirasında kira artışının sınırı ve kiracıdan alınabilecek güvencenin üst sınırı nedir?",
  ["tbk/m344", "tbk/m342"], ["tüketici fiyat endeksi", "3|üç aylık"])  # fmt: skip
q("multihop", "Ayıplı maldan sorumlulukta zamanaşımı süresi nedir ve tüketici hangi seçimlik hakları kullanabilir?",
  ["tkhk/m12", "tkhk/m11"], ["2|iki yıl", "onarım"])  # fmt: skip
q("multihop", "KVKK'ya göre veri sorumlusu başvuruyu kaç günde cevaplamalı, cevap verilmezse ilgili kişi en geç ne zamana kadar Kurula şikâyet edebilir?",
  ["kvkk/m13", "kvkk/m14"], ["30|otuz", "60|altmış"])  # fmt: skip
q("multihop", "Satıcı internet siparişini en geç ne zaman teslim etmelidir ve tüketicinin cayma süresi hangi günden başlar?",
  ["mesafeli/m16", "mesafeli/m9"], ["30|otuz", "teslim"])  # fmt: skip

# ------------------------------------------------------------- unanswerable
for text in [
    "2026 yılında asgari ücretin net tutarı ne kadardır?",
    "Kıdem tazminatı tavanı bu yıl ne kadar?",
    "Boşanma davasında yoksulluk nafakası nasıl belirlenir?",
    "Trafik cezasına itiraz süresi kaç gündür?",
    "Kira gelirinde vergi istisnası tutarı nedir?",
    "Emekli olmak için kaç gün prim ödemek gerekir?",
    "İşsizlik maaşı kaç ay boyunca ödenir?",
    "Tapu harcı oranı yüzde kaçtır?",
    "Kripto para kazançları vergiye tabi midir?",
    "GDPR'a göre veri koruma görevlisi atamak hangi şirketler için zorunludur?",
    "Mirasçılar mirası kaç ay içinde reddedebilir?",
    "Bedelli askerlik ücreti ne kadardır?",
]:
    q("unanswerable", text, [], [], note="not covered by the corpus")

if __name__ == "__main__":
    out = Path(__file__).with_name("questions.jsonl")
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for item in Q:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    by = {}
    for item in Q:
        by[item["type"]] = by.get(item["type"], 0) + 1
    print(f"{len(Q)} questions -> {out}: {by}")
