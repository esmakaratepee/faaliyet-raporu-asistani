import warnings
warnings.filterwarnings("ignore")
import os
import pdfplumber
from langchain_core.documents import Document
import streamlit as st
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

load_dotenv()


# --- PDF Okuma Fonksiyonu (Sayfa Sayfa) ---
def pdf_metnine_donustur_ve_bol(pdf_yolu):
    tum_sayfalar = []
    with pdfplumber.open(pdf_yolu) as pdf:
        for i, sayfa in enumerate(pdf.pages):
            metin = sayfa.extract_text()
            if metin and metin.strip():
                tum_sayfalar.append(
                    Document(
                        page_content=metin.strip(),
                        metadata={"sayfa": i + 1, "kaynak": pdf_yolu}
                    )
                )
    return tum_sayfalar


# --- Semantic search için uygun embedding modeli ---
def vektor_veri_tabani_olustur(parcalanmis_metinler):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    )
    db = FAISS.from_documents(parcalanmis_metinler, embeddings)
    return db


# --- Komşu Sayfaları Genişleten Özel Fonksiyon (KRİTİK NOKTA) ---
def komsu_sayfalari_ekle(bulunan_dokumanlar, tum_pdf_dokumanlari):
    genisletilmis_dokumanlar = []
    eklenen_sayfalar = set()

    # Hızlı erişim için tüm sayfaları bir sözlüğe haritalayalım
    pdf_haritasi = {doc.metadata["sayfa"]: doc for doc in tum_pdf_dokumanlari}

    for doc in bulunan_dokumanlar:
        mevcut_sayfa = doc.metadata["sayfa"]

        # Eğer bu sayfa daha önce eklenmediyse ekle
        if mevcut_sayfa not in eklenen_sayfalar:
            genisletilmis_dokumanlar.append(doc)
            eklenen_sayfalar.add(mevcut_sayfa)

        # GELECEK SAYFAYI ZORLA EKLE (Örn: 55 bulunduysa, 56'yı da ekle)
        sonraki_sayfa = mevcut_sayfa + 1
        if sonraki_sayfa in pdf_haritasi and sonraki_sayfa not in eklenen_sayfalar:
            genisletilmis_dokumanlar.append(pdf_haritasi[sonraki_sayfa])
            eklenen_sayfalar.add(sonraki_sayfa)

    # Sayfa numarasına göre sıralayalım ki LLM'e kronolojik gitsin
    genisletilmis_dokumanlar.sort(key=lambda x: x.metadata["sayfa"])
    return genisletilmis_dokumanlar


# --- Hibrit Arama ve Zincir Yapısı ---
def soru_cevap_zinciri_olustur(vektor_db, parcalanmis_metinler):
    llm = ChatGroq(temperature=0.0, model_name="llama-3.3-70b-versatile")

    sistem_promptu = (
        "Sen profesyonel bir finansal ve operasyonel analistsin.\n"
        "Aşağıdaki bağlam metinlerine dayanarak soruyu yanıtla.\n\n"
        "KURALLAR:\n"
        "1. Bağlam metni içerisinde sorulan kavramla ilgili (başlık, tablo, açıklama vb.) herhangi bir bilgi "
        "geçiyorsa, bunları sentezleyerek soruyu yanıtla. Metin sayfalar arasında bölünüyor olabilir, dikkatlice birleştir.\n"
        "2. Bağlamda kesin bilgi veya ipucu yoksa 'Bu bilgiye raporda ulaşamadım.' de.\n"
        "3. Bilgiyi hangi sayfalardan aldığını (örn: Sayfa 55-56) yanıtının içinde mutlaka belirt.\n\n"
        "Bağlam:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", sistem_promptu),
        ("human", "{input}")
    ])

    dokuman_zinciri = create_stuff_documents_chain(llm, prompt)

    # İlk aşamada en alakalı 5 sayfayı buluyoruz
    faiss_retriever = vektor_db.as_retriever(search_kwargs={"k": 2})
    bm25_retriever = BM25Retriever.from_documents(parcalanmis_metinler, k=2)

    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, faiss_retriever],
        weights=[0.5, 0.5]
    )

    return ensemble_retriever, dokuman_zinciri


# --- STREAMLIT ARAYÜZÜ ---
st.set_page_config(page_title="Faaliyet Raporu Analisti", page_icon="📊", layout="wide")

st.title("📊 Yapay Zeka Destekli Faaliyet Raporu Analiz Asistanı")
st.markdown(
    "Şirketlerin uzun PDF formatındaki faaliyet raporlarını yükleyin, yapay zeka saniyeler içinde analiz etsin.")

with st.sidebar:
    st.header("📁 Doküman Yükleme")
    yuklenen_dosya = st.file_uploader("Bir faaliyet raporu (PDF) seçiniz", type=["pdf"])

    if yuklenen_dosya is not None:
        dosya_adi = yuklenen_dosya.name
        if "retriever" not in st.session_state or st.session_state.get("yuklenen_dosya") != dosya_adi:
            with st.spinner("PDF okunuyor ve yapay zeka hafızasına alınıyor..."):
                gecici_pdf_yolu = "gecici_rapor.pdf"
                with open(gecici_pdf_yolu, "wb") as f:
                    f.write(yuklenen_dosya.getbuffer())

                # Ham sayfaları hafızada tutuyoruz (Komşu sayfaları çekebilmek için)
                st.session_state.tum_parcalar = pdf_metnine_donustur_ve_bol(gecici_pdf_yolu)
                st.info(f"📄 {len(st.session_state.tum_parcalar)} sayfa başarıyla yüklendi.")

                vektor_db = vektor_veri_tabani_olustur(st.session_state.tum_parcalar)

                retriever, dokuman_zinciri = soru_cevap_zinciri_olustur(vektor_db, st.session_state.tum_parcalar)
                st.session_state.retriever = retriever
                st.session_state.dokuman_zinciri = dokuman_zinciri
                st.session_state.yuklenen_dosya = dosya_adi

                if os.path.exists(gecici_pdf_yolu):
                    os.remove(gecici_pdf_yolu)

            st.success("✅ Doküman başarıyla analiz edildi!")

if "retriever" in st.session_state:
    st.subheader("🤖 Asistana Sorun")
    kullanici_sorusu = st.text_input(
        "Örn: Şirketin bu yılki AR-GE yatırımları ne kadar?",
        placeholder="Raporla ilgili merak ettiğiniz finansal veya operasyonel bir soru yazın..."
    )

    if kullanici_sorusu:
        with st.spinner("Yapay zeka raporu inceliyor..."):
            # 1. Adım: Arama motoru standart aramayı yapar (Örn: Sayfa 55'i bulur)
            ilk_dokumanlar = st.session_state.retriever.invoke(kullanici_sorusu)

            # 2. Adım: Bulunan sayfaların bir sonraki sayfalarını zorunlu olarak listeye ekleriz (Sayfa 55 yanına 56 gelir)
            final_dokumanlar = komsu_sayfalari_ekle(ilk_dokumanlar, st.session_state.tum_parcalar)

            # 3. Adım: LLM'e bu genişletilmiş listeyi göndeririz
            yanit = st.session_state.dokuman_zinciri.invoke({
                "input": kullanici_sorusu,
                "context": final_dokumanlar
            })

            st.markdown("### 📝 Analiz Sonucu:")
            st.info(yanit)

            with st.expander("📎 Kullanılan kaynaklar (Genişletilmiş Sayfalar)"):
                for doc in final_dokumanlar:
                    sayfa = doc.metadata.get("sayfa", "?")
                    st.caption(f"**Sayfa {sayfa}:** {doc.page_content[:200]}...")
else:
    st.info("👈 Başlamak için lütfen sol taraftaki panelden bir faaliyet raporu (PDF) yükleyin.")