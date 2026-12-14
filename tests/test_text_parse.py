from mevzuat_rag.chunk import build_chunks, chunk_article, load_articles
from mevzuat_rag.parse import decode, parse_document
from mevzuat_rag.sources import Document
from mevzuat_rag.text import fold, tokens, tr_lower

DOC = Document("test", "Test Kanunu", "Test (1)", "kanun", 1, 1)


def test_turkish_case_and_fold():
    assert tr_lower("İŞÇİ ILIK") == "işçi ılık"
    assert fold("İŞÇİ ılık Çağrı") == "isci ilik cagri"


def test_tokens_stem_and_stop_words():
    assert tokens("İşçinin yıllık izni ve işçiye") == ["iscin", "yilli", "izni", "isciy"]
    assert "ve" not in tokens("ve ile için")


def test_decode_repairs_stray_cp1254_bytes():
    raw = "MADDE 1- Kişi ".encode() + "şart".encode("cp1254")
    assert decode(raw) == "MADDE 1- Kişi şart"


HTML = """<html><body>
<p>TEST KANUNU</p>
<p>BİRİNCİ BÖLÜM</p><p>Genel Hükümler</p>
<p>Amaç</p>
<p>MADDE 1- (1) Bu Kanunun amacı testtir.</p>
<p>(2) İkinci fıkra şunlardır:</p>
<p>a) birinci bent,</p>
<p>b) ikinci bent.</p>
<p>Tanımlar</p>
<h2>MADDE 2 – (1) Bu Kanunda geçen;</h2>
<p>a) Kurum: Test Kurumunu,</p>
<p>ifade eder.</p>
<p>A. Kira sözleşmesi</p>
<p>1. Genel olarak</p>
<p>MADDE 3- Kiraya veren teslim eder.</p>
<p>Kiracı öder.</p>
<p>Aşağıdaki alacaklar beş yıllık zamanaşımına tabidir:</p>
<p>1. Kira bedelleri.</p>
<p>2. Faizler.</p>
<p>MADDE 4- (Mülga: 1/1/2020-7000/1 md.)</p>
<p>GEÇİCİ MADDE 1- (1) Geçiş hükmü.</p>
<p>[1] Bir dipnot.</p>
</body></html>"""


def test_parse_structure_and_ids():
    info, arts = parse_document(DOC, HTML)
    ids = [a.id for a in arts]
    assert ids == ["test/m1", "test/m2", "test/m3", "test/m4", "test/gm1"]
    m1, m2, m3, m4, gm1 = arts
    assert m1.title == "Amaç" and m1.section == "BİRİNCİ BÖLÜM — Genel Hükümler"
    assert len(m1.fikralar) == 2 and m1.fikralar[1].endswith("b) ikinci bent.")
    assert m2.title == "Tanımlar" and "ifade eder." in m2.text  # article start inside <h2>
    # unnumbered (old-style) fıkras: each paragraph is one; list items stay with their fıkra
    assert m3.title == "1. Genel olarak" and m3.path == "Kira sözleşmesi › Genel olarak"
    assert len(m3.fikralar) == 3 and "1. Kira bedelleri." in m3.fikralar[2]
    assert m4.repealed and m4.amendments
    assert gm1.kind == "gecici" and "dipnot" not in gm1.text  # footnotes end the text


def test_chunking_keeps_fikras_whole():
    article = {
        "id": "x/m1", "doc_id": "x", "law": "X", "number": "1", "title": "T", "section": "", "path": "",
        "fikralar": [f"({i}) " + "kelime " * 120 for i in range(1, 6)],
    }  # fmt: skip
    chunks = chunk_article(article)
    assert len(chunks) > 1
    assert [c.fikra_start for c in chunks][0] == 1 and chunks[-1].fikra_end == 5
    assert all(c.text.startswith("(") for c in chunks)
    assert chunks[0].chunk_id.startswith("x/m1#f1-")


def test_real_corpus_is_consistent():
    arts = load_articles()
    ids = [a["id"] for a in arts]
    assert len(arts) > 950 and len(ids) == len(set(ids))
    by = {a["id"]: a for a in arts}
    assert by["kvkk/m5"]["title"] == "Kişisel verilerin işlenme şartları"
    assert len(by["kvkk/m5"]["fikralar"]) == 2
    assert "Kira bedelleri" in by["tbk/m147"]["text"]  # numbered list items are kept
    assert by["is/m87"]["repealed"]
    chunks = build_chunks(arts)
    assert {c.article_id for c in chunks} == {a["id"] for a in arts if not a["repealed"] and a["fikralar"]}
