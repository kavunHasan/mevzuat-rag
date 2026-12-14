"""The documents in the corpus.

Every text comes from the official legislation database of the Presidency of
Türkiye (mevzuat.gov.tr). Official legislative texts are not protected by
copyright (Law No. 5846 on Intellectual and Artistic Works, art. 31), so the
raw pages are cached in ``data/raw`` and redistributed with the repository.
"""

from __future__ import annotations

from dataclasses import dataclass

BASE = "https://www.mevzuat.gov.tr"


@dataclass(frozen=True)
class Document:
    doc_id: str  # short stable id used in every citation, e.g. "kvkk"
    name: str  # official title
    short: str  # display name, e.g. "KVKK (6698)"
    kind: str  # "kanun" | "yonetmelik"
    mevzuat_no: int
    mevzuat_tur: int  # 1 = kanun, 7 = kurum ve kuruluş yönetmeliği
    tertip: int = 5

    @property
    def page_url(self) -> str:
        return f"{BASE}/mevzuat?MevzuatNo={self.mevzuat_no}&MevzuatTur={self.mevzuat_tur}&MevzuatTertip={self.tertip}"

    @property
    def text_url(self) -> str:
        # The page above embeds this iframe, which holds the consolidated text.
        return (
            f"{BASE}/anasayfa/MevzuatFihristDetayIframe?MevzuatTur={self.mevzuat_tur}"
            f"&MevzuatNo={self.mevzuat_no}&MevzuatTertip={self.tertip}"
        )

    @property
    def raw_name(self) -> str:
        return f"{self.mevzuat_tur}.{self.tertip}.{self.mevzuat_no}.html.gz"


DOCUMENTS: tuple[Document, ...] = (
    Document("kvkk", "Kişisel Verilerin Korunması Kanunu", "KVKK (6698)", "kanun", 6698, 1),
    Document("tkhk", "Tüketicinin Korunması Hakkında Kanun", "TKHK (6502)", "kanun", 6502, 1),
    Document("is", "İş Kanunu", "İş Kanunu (4857)", "kanun", 4857, 1),
    Document("tbk", "Türk Borçlar Kanunu", "TBK (6098)", "kanun", 6098, 1),
    Document(
        "kvkk-imha",
        "Kişisel Verilerin Silinmesi, Yok Edilmesi veya Anonim Hale Getirilmesi Hakkında Yönetmelik",
        "Silme ve İmha Yönetmeliği",
        "yonetmelik",
        24038,
        7,
    ),
    Document("mesafeli", "Mesafeli Sözleşmeler Yönetmeliği", "Mesafeli Sözleşmeler Yön.", "yonetmelik", 20237, 7),
    Document("garanti", "Garanti Belgesi Yönetmeliği", "Garanti Belgesi Yön.", "yonetmelik", 19782, 7),
    Document("yillik-izin", "Yıllık Ücretli İzin Yönetmeliği", "Yıllık İzin Yön.", "yonetmelik", 5451, 7),
)

BY_ID = {d.doc_id: d for d in DOCUMENTS}
