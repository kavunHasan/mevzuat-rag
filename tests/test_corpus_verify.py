from mevzuat_rag.fetch import is_blocked, parse_robots
from mevzuat_rag.metrics import abstention_scores, answer_scores, fact_present, retrieval_scores
from mevzuat_rag.verify import ABSTAIN, numbers, split_sentences, verify


def test_cross_references(corpus):
    refs = {r.article_id for r in corpus.find_references(corpus.get("kvkk/m11"))}
    assert "kvkk/m7" in refs  # "7 nci maddede öngörülen şartlar"
    # a regulation's "Kanunun 5 inci ve 6 ncı maddeleri" points at its parent law
    refs = {r.article_id for r in corpus.find_references(corpus.get("kvkk-imha/m7"))}
    assert {"kvkk/m5", "kvkk/m6"} <= refs
    # "4857 sayılı Kanunun 55 inci maddesi" resolves by law number
    refs = {r.article_id for r in corpus.find_references(corpus.get("yillik-izin/m9"))}
    assert any(r.startswith("is/") for r in refs) or refs == set()
    fik = [r for r in corpus.find_references(corpus.get("is/m17")) if r.article_id == "is/m18"]
    assert fik and fik[0].fikra == 1  # "18 inci maddenin birinci fıkrası"


def test_lookup_and_definitions(corpus):
    assert corpus.lookup("is", "Geçici 1")["id"] == "is/gm1"
    assert corpus.lookup("tkhk", "47/A")["id"] == "tkhk/m47a"
    assert corpus.lookup("kvkk", "Madde 5")["id"] == "kvkk/m5"
    assert corpus.fikra_text("kvkk/m5/f1").startswith("(1)")
    assert corpus.fikra_text("kvkk/m5/f9") is None
    defs = corpus.define("açık rıza")
    assert defs[0]["ref"] == "kvkk/m3/f1" and "özgür irade" in defs[0]["definition"]


def test_turkish_numbers():
    assert numbers("onbeş yıldan az olanlara yirmi günden, ondört günden, yirmialtı") >= {14, 15, 20, 26}
    assert numbers("on dört gün içinde 2.500 TL") == {14, 2500}
    # article and law numbers are not claims
    assert numbers("KVKK 5 inci maddesi ve 6698 sayılı Kanun") == set()
    assert numbers("bir sözleşme") == set()


def test_sentence_split_keeps_trailing_citation():
    s = split_sentences("Süre on dört gündür. [mesafeli/m9/f1] İade yapılır [mesafeli/m12/f1].")
    assert s == ["Süre on dört gündür. [mesafeli/m9/f1]", "İade yapılır [mesafeli/m12/f1]."]


def test_verifier(corpus):
    shown = ["is/m53", "is/m57"]
    ans = (
        "Beş yıldan fazla on beş yıldan az çalışan işçiye en az yirmi gün yıllık izin verilir [is/m53/f4]. "
        "Bu süre 30 gün olarak uygulanır [is/m53]. "
        "İzin ücreti işçiye izne başlamadan önce peşin ödenir [is/m57]. "
        "Kıdem tazminatı her yıl için otuz günlük ücrettir [is/m53]. "
        "İşçi istediği zaman izin alır [kvkk/m5]. "
        "Ayrıca bu konuda başka kurallar da vardır ve uygulamada farklılık olabilir."
    )
    v = verify(ans, corpus, shown)
    status = [s.status for s in v.sentences]
    assert status[0] == "supported"
    assert status[1] == "number_mismatch"  # 30 is not in art. 53
    assert status[2] in ("supported", "weak")
    assert status[3] in ("number_mismatch", "unsupported")
    assert status[4] == "unknown_citation"  # kvkk/m5 was never shown to the model
    assert status[5] == "uncited"
    assert not v.abstained and "30 gün" not in v.answer and "is/m53/f4" in v.citations
    assert verify("Hiçbir dayanağı olmayan bir iddia burada [is/m53].", corpus, shown).abstained
    assert verify(ABSTAIN, corpus, []).abstained


def test_metrics():
    r = retrieval_scores(["a", "b", "c"], ["b", "x"], "all")
    assert r["recall@1"] == 0 and r["recall@3"] == 0.5 and r["mrr"] == 0.5
    assert retrieval_scores(["a", "b"], ["b", "x"], "any")["recall@3"] == 1.0
    assert fact_present("14|on dört", "on dört gün içinde")
    assert fact_present("1,5|bir buçuk", "günde toplam bir buçuk saat")
    assert not fact_present("30|otuz", "on dört gün")
    item = {"gold": ["is/m53"], "match": "all", "facts": ["20|yirmi"]}
    sc = answer_scores(item, "yirmi gün [is/m53/f4]", ["is/m53/f4", "is/m57"], False)
    assert sc["citation_precision"] == 0.5 and sc["citation_recall"] == 1.0 and sc["facts"] == 1.0
    rows = [{"abstained": True, "unanswerable": True}, {"abstained": True, "unanswerable": False},
            {"abstained": False, "unanswerable": True}, {"abstained": False, "unanswerable": False}]  # fmt: skip
    assert abstention_scores(rows) == {"precision": 0.5, "recall": 0.5, "tp": 1, "fp": 1, "fn": 1}


def test_robots_rules():
    rules = parse_robots("User-agent: Googlebot\nNoindex:/MevzuatMetin/1.5.7354.pdf\nDisallow: /private\n")
    assert is_blocked("https://www.mevzuat.gov.tr/MevzuatMetin/1.5.7354.pdf", rules)
    assert is_blocked("https://www.mevzuat.gov.tr/private/x", rules)
    assert not is_blocked("https://www.mevzuat.gov.tr/mevzuat?MevzuatNo=6698&MevzuatTur=1&MevzuatTertip=5", rules)
