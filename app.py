# =====================================================================
# Shiny App: Segmentasi Pelanggan Telco dengan K-Prototypes
# Jalankan:  shiny run --reload app.py
# =====================================================================
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from kmodes.kprototypes import KPrototypes
from scipy.spatial.distance import cdist
from shiny import App, reactive, render, ui
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

APP_DIR = Path(__file__).parent
DEFAULT_CSV = APP_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
NUMERIK = ["tenure", "MonthlyCharges", "TotalCharges"]
REQUIRED = NUMERIK + ["customerID", "Churn", "SeniorCitizen"]

KETERANGAN = """
**ID Pelanggan** — `customerID`: ID unik setiap pelanggan.

**Variabel Numerik**
- `tenure`: lama berlangganan (bulan)
- `MonthlyCharges`: biaya berlangganan per bulan
- `TotalCharges`: total biaya selama berlangganan

**Variabel Kategorik**
- `gender`, `SeniorCitizen` (0 = Tidak, 1 = Ya), `Partner`, `Dependents`
- `PhoneService`, `MultipleLines`, `InternetService`
- `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`
- `StreamingTV`, `StreamingMovies`
- `Contract`, `PaperlessBilling`, `PaymentMethod`

**Variabel Label** — `Churn`: status pelanggan berhenti berlangganan (Yes/No).
"""


def jarak_kproto(data1, data2, numerik, nama_kategorik, gamma):
    """Ketidakmiripan K-Prototypes: sqeuclidean (numerik) + gamma * mismatch (kategorik)."""
    jarak_num = cdist(
        data1[numerik].astype(float),
        data2[numerik].astype(float),
        metric="sqeuclidean",
    )
    jarak_kat = np.zeros(jarak_num.shape)
    for kolom in nama_kategorik:
        jarak_kat += np.not_equal.outer(data1[kolom].values, data2[kolom].values)
    return jarak_num + gamma * jarak_kat


def tabel(df, index_name="Variabel"):
    """Siapkan DataFrame agar tampil rapi di render.table (index jadi kolom)."""
    out = df.copy()
    out.columns = [str(c) for c in out.columns]
    out = out.reset_index()
    out = out.rename(columns={out.columns[0]: index_name})
    return out


# ============================== UI ===================================
app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.h5("Data"),
        ui.input_file("file", "Upload CSV Telco Churn", accept=[".csv"]),
        ui.p(
            "Jika tidak ada file yang diupload, aplikasi memakai file "
            "WA_Fn-UseC_-Telco-Customer-Churn.csv di folder aplikasi.",
            class_="text-muted small",
        ),
        ui.hr(),
        ui.h5("Parameter Model"),
        ui.input_slider("gamma", "Gamma (bobot kategorik)", 0.1, 5.0, 0.5, step=0.1),
        ui.input_numeric("n_init", "n_init", 5, min=1, max=20),
        ui.input_numeric("seed", "random_state", 42, min=0),
        ui.hr(),
        ui.h5("Elbow Method"),
        ui.input_numeric("kmax", "K maksimum", 10, min=3, max=15),
        ui.input_action_button("run_elbow", "Hitung Elbow", class_="btn-secondary w-100"),
        ui.hr(),
        ui.h5("Pemodelan"),
        ui.input_numeric("k", "Jumlah cluster (K)", 3, min=2, max=10),
        ui.input_action_button("run_model", "Jalankan K-Prototypes", class_="btn-primary w-100"),
        ui.hr(),
        ui.h5("Evaluasi"),
        ui.input_slider("sampel", "Ukuran sampel Silhouette", 500, 3000, 1500, step=100),
        width=320,
    ),
    ui.navset_card_tab(
        ui.nav_panel(
            "Data",
            ui.layout_columns(
                ui.value_box("Jumlah baris (setelah dibersihkan)", ui.output_text("n_rows")),
                ui.value_box("Jumlah variabel clustering", ui.output_text("n_vars")),
                ui.value_box("Baris dibuang (NaN)", ui.output_text("n_dropped")),
                ui.value_box("Baris duplikat", ui.output_text("n_dup")),
            ),
            ui.h5("Data (100 baris pertama)"),
            ui.output_data_frame("df_head"),
            ui.h5("Statistik Deskriptif"),
            ui.output_table("df_desc"),
            ui.accordion(
                ui.accordion_panel("Keterangan Variabel", ui.markdown(KETERANGAN)),
                open=False,
            ),
        ),
        ui.nav_panel(
            "Preprocessing",
            ui.markdown(
                "- `TotalCharges` diubah ke numerik (nilai tak valid → NaN lalu dibuang).\n"
                "- `SeniorCitizen` diubah ke kategorik (string).\n"
                "- `customerID` dan `Churn` tidak diikutkan dalam clustering.\n"
                "- Variabel numerik distandarisasi dengan `StandardScaler`."
            ),
            ui.h5("Missing value per kolom (sebelum dibuang)"),
            ui.output_table("na_table"),
            ui.h5("Data clustering setelah standarisasi (head)"),
            ui.output_table("kproto_head"),
        ),
        ui.nav_panel(
            "Elbow Method",
            ui.p("Klik tombol **Hitung Elbow** di sidebar (proses bisa memakan waktu)."),
            ui.layout_columns(
                ui.output_plot("elbow_plot"),
                ui.output_table("elbow_table"),
                col_widths=(8, 4),
            ),
        ),
        ui.nav_panel(
            "Hasil Clustering",
            ui.p("Klik **Jalankan K-Prototypes** di sidebar."),
            ui.layout_columns(
                ui.value_box("Nilai Cost", ui.output_text("cost")),
                ui.value_box("Jumlah Iterasi", ui.output_text("n_iter")),
            ),
            ui.layout_columns(
                ui.output_plot("count_plot"),
                ui.output_table("count_table"),
                col_widths=(7, 5),
            ),
            ui.h5("Pusat Cluster (skala asli)"),
            ui.output_table("centroid_table"),
        ),
        ui.nav_panel(
            "Evaluasi",
            ui.p("Evaluasi dihitung setelah model dijalankan."),
            ui.layout_columns(
                ui.value_box("Silhouette Score", ui.output_text("sil")),
                ui.value_box("Davies-Bouldin Index (adaptasi)", ui.output_text("dbi")),
                ui.value_box("Adjusted Rand Index", ui.output_text("ari")),
                ui.value_box("Normalized Mutual Info", ui.output_text("nmi")),
            ),
            ui.markdown(
                "**Intrinsik:** Silhouette (dihitung pada sampel acak, jarak K-Prototypes) "
                "dan DBI adaptasi — semakin tinggi Silhouette & semakin rendah DBI semakin baik.  \n"
                "**Ekstrinsik:** ARI & NMI terhadap label Churn — nilai rendah wajar karena "
                "clustering berbasis kemiripan karakteristik, bukan label churn."
            ),
        ),
        ui.nav_panel(
            "Profiling",
            ui.h5("Rata-rata variabel numerik per cluster"),
            ui.output_table("prof_num"),
            ui.h5("Modus variabel kategorik per cluster"),
            ui.output_table("prof_kat"),
            ui.h5("Boxplot variabel numerik"),
            ui.output_plot("box_plot", height="380px"),
        ),
        ui.nav_panel(
            "Churn per Cluster",
            ui.layout_columns(
                ui.output_plot("churn_plot"),
                ui.div(
                    ui.h6("Jumlah pelanggan"),
                    ui.output_table("churn_count"),
                    ui.h6("Persentase (%)"),
                    ui.output_table("churn_pct"),
                ),
                col_widths=(7, 5),
            ),
        ),
        ui.nav_panel("Kesimpulan", ui.output_ui("kesimpulan")),
        id="tabs",
    ),
    title="Segmentasi Pelanggan Telco — K-Prototypes",
    fillable=False,
)


# ============================ SERVER =================================
def server(input, output, session):
    # ---------- Data ----------
    @reactive.calc
    def raw():
        f = input.file()
        if f:
            df = pd.read_csv(f[0]["datapath"])
        elif DEFAULT_CSV.exists():
            df = pd.read_csv(DEFAULT_CSV)
        else:
            raise ValueError("Upload file CSV Telco Customer Churn terlebih dahulu.")
        faltan = [c for c in REQUIRED if c not in df.columns]
        if faltan:
            raise ValueError(f"Kolom wajib tidak ditemukan: {', '.join(faltan)}")
        return df

    @reactive.calc
    def prep():
        df = raw().copy()
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
        n_awal = len(df)
        df = df.dropna().reset_index(drop=True)

        y = df["Churn"]
        X = df.drop(columns=["customerID", "Churn"]).copy()
        scaler = StandardScaler()
        X[NUMERIK] = scaler.fit_transform(X[NUMERIK])

        kat_idx = [i for i, c in enumerate(X.columns) if c not in NUMERIK]
        nama_kat = X.columns[kat_idx].tolist()
        return dict(
            df=df, y=y, X=X, scaler=scaler, kat_idx=kat_idx,
            nama_kat=nama_kat, dropped=n_awal - len(df),
            dup=int(df.duplicated().sum()),
        )

    # ---------- Tab Data ----------
    @render.text
    def n_rows():
        return f"{len(prep()['df']):,}"

    @render.text
    def n_vars():
        return str(prep()["X"].shape[1])

    @render.text
    def n_dropped():
        return str(prep()["dropped"])

    @render.text
    def n_dup():
        return str(prep()["dup"])

    @render.data_frame
    def df_head():
        return render.DataGrid(raw().head(100))

    @render.table
    def df_desc():
        return tabel(raw().describe(include="all").T.round(2), "Variabel")

    @render.table
    def na_table():
        df = raw().copy()
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        na = df.isnull().sum().rename("Jumlah NaN").to_frame()
        return tabel(na[na["Jumlah NaN"] > 0] if na["Jumlah NaN"].sum() else na, "Kolom")

    @render.table
    def kproto_head():
        return prep()["X"].head(10).round(3)

    # ---------- Elbow ----------
    @reactive.calc
    @reactive.event(input.run_elbow)
    def elbow():
        d = prep()
        Ks = list(range(1, int(input.kmax()) + 1))
        costs = []
        with ui.Progress(min=1, max=len(Ks)) as p:
            p.set(message="Menghitung Elbow Method...")
            for k in Ks:
                m = KPrototypes(
                    n_clusters=k, gamma=input.gamma(), init="Cao",
                    n_init=int(input.n_init()), random_state=int(input.seed()),
                )
                m.fit(d["X"], categorical=d["kat_idx"])
                costs.append(m.cost_)
                p.set(k, detail=f"K = {k}")
        return pd.DataFrame({"K": Ks, "Cost": costs})

    @render.plot
    def elbow_plot():
        e = elbow()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(e["K"], e["Cost"], marker="o", color="crimson")
        ax.set_xlabel("Jumlah Cluster (K)")
        ax.set_ylabel("Cost")
        ax.set_title("Elbow Method K-Prototypes")
        ax.set_xticks(e["K"])
        ax.grid(True)
        return fig

    @render.table
    def elbow_table():
        return elbow().round(2)

    # ---------- Model ----------
    @reactive.calc
    @reactive.event(input.run_model)
    def hasil():
        d = prep()
        with ui.Progress() as p:
            p.set(message="Menjalankan K-Prototypes...")
            model = KPrototypes(
                n_clusters=int(input.k()), gamma=input.gamma(), init="Cao",
                n_init=int(input.n_init()), random_state=int(input.seed()),
            )
            labels = model.fit_predict(d["X"], categorical=d["kat_idx"])
        df = d["df"].copy()
        df["Cluster"] = labels
        centroids = pd.DataFrame(
            model.cluster_centroids_, columns=NUMERIK + d["nama_kat"]
        )
        return dict(model=model, df=df, centroids=centroids, gamma=input.gamma(),
                    sampel=int(input.sampel()), seed=int(input.seed()))

    @render.text
    def cost():
        return f"{hasil()['model'].cost_:,.2f}"

    @render.text
    def n_iter():
        return str(hasil()["model"].n_iter_)

    @render.plot
    def count_plot():
        df = hasil()["df"]
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=df, x="Cluster", color="steelblue", ax=ax)
        ax.set_title("Jumlah Anggota Setiap Cluster")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Jumlah Pelanggan")
        return fig

    @render.table
    def count_table():
        c = hasil()["df"]["Cluster"].value_counts().sort_index()
        out = pd.DataFrame({
            "Jumlah": c,
            "Persentase (%)": (c / c.sum() * 100).round(2),
        })
        return tabel(out, "Cluster")

    @render.table
    def centroid_table():
        h = hasil()
        pusat = h["centroids"].copy()
        pusat[NUMERIK] = prep()["scaler"].inverse_transform(
            pusat[NUMERIK].astype(float)
        )
        pusat[NUMERIK] = pusat[NUMERIK].astype(float).round(2)
        t = pusat.T.astype(str)
        t.columns = [f"Cluster {i}" for i in t.columns]
        return tabel(t, "Variabel")

    # ---------- Evaluasi ----------
    @reactive.calc
    def evaluasi():
        h, d = hasil(), prep()
        model, df, X = h["model"], h["df"], d["X"]
        nama_kat = d["nama_kat"]

        def jarak(a, b):
            return jarak_kproto(a, b, NUMERIK, nama_kat, model.gamma)

        # Silhouette (sampel)
        n = min(h["sampel"], len(X))
        sampel = X.sample(n=n, random_state=h["seed"])
        J = jarak(sampel, sampel)
        np.fill_diagonal(J, 0)
        label = df.loc[sampel.index, "Cluster"]
        sil = (
            silhouette_score(J, label, metric="precomputed")
            if label.nunique() > 1 else np.nan
        )

        # Davies-Bouldin (adaptasi)
        K = model.n_clusters
        sigma = np.array([
            jarak(X[df["Cluster"] == i], h["centroids"].iloc[[i]]).mean()
            for i in range(K)
        ])
        jp = jarak(h["centroids"], h["centroids"])
        np.fill_diagonal(jp, np.inf)
        dbi = np.max((sigma[:, None] + sigma[None, :]) / jp, axis=1).mean()

        ari = adjusted_rand_score(d["y"], df["Cluster"])
        nmi = normalized_mutual_info_score(d["y"], df["Cluster"])
        return dict(sil=sil, dbi=dbi, ari=ari, nmi=nmi)

    @render.text
    def sil():
        return f"{evaluasi()['sil']:.4f}"

    @render.text
    def dbi():
        return f"{evaluasi()['dbi']:.4f}"

    @render.text
    def ari():
        return f"{evaluasi()['ari']:.4f}"

    @render.text
    def nmi():
        return f"{evaluasi()['nmi']:.4f}"

    # ---------- Profiling ----------
    @render.table
    def prof_num():
        df = hasil()["df"]
        return tabel(df.groupby("Cluster")[NUMERIK].mean().round(2), "Cluster")

    @render.table
    def prof_kat():
        df, d = hasil()["df"], prep()
        p = df.groupby("Cluster")[d["nama_kat"]].agg(lambda x: x.mode()[0]).T
        p.columns = [f"Cluster {i}" for i in p.columns]
        return tabel(p, "Variabel")

    @render.plot
    def box_plot():
        df = hasil()["df"]
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        for i, kol in enumerate(NUMERIK):
            sns.boxplot(data=df, x="Cluster", y=kol, ax=ax[i])
            ax[i].set_title(kol)
        fig.tight_layout()
        return fig

    # ---------- Churn ----------
    @reactive.calc
    def churn_tables():
        df = hasil()["df"]
        cnt = pd.crosstab(df["Cluster"], df["Churn"])
        pct = (pd.crosstab(df["Cluster"], df["Churn"], normalize="index") * 100).round(2)
        return cnt, pct

    @render.plot
    def churn_plot():
        _, pct = churn_tables()
        fig, ax = plt.subplots(figsize=(7, 4))
        warna = ["steelblue", "salmon"][: pct.shape[1]]
        pct.plot(kind="bar", stacked=True, color=warna, ax=ax)
        ax.set_title("Persentase Churn Setiap Cluster")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Persentase (%)")
        ax.tick_params(axis="x", rotation=0)
        ax.legend(title="Churn")
        return fig

    @render.table
    def churn_count():
        return tabel(churn_tables()[0], "Cluster")

    @render.table
    def churn_pct():
        return tabel(churn_tables()[1], "Cluster")

    # ---------- Kesimpulan ----------
    @render.ui
    def kesimpulan():
        h = hasil()
        df = h["df"]
        _, pct = churn_tables()
        prof = df.groupby("Cluster")[NUMERIK].mean()
        ev = evaluasi()

        baris = []
        for c in prof.index:
            ch = pct.loc[c, "Yes"] if "Yes" in pct.columns else float("nan")
            baris.append(
                f"- **Cluster {c}** ({(df['Cluster'] == c).sum():,} pelanggan): "
                f"rata-rata tenure {prof.loc[c, 'tenure']:.1f} bulan, "
                f"MonthlyCharges {prof.loc[c, 'MonthlyCharges']:.2f}, "
                f"TotalCharges {prof.loc[c, 'TotalCharges']:.2f}, churn {ch:.2f}%."
            )
        top = pct["Yes"].idxmax() if "Yes" in pct.columns else None
        teks = (
            f"### Kesimpulan\n\n"
            f"K-Prototypes dengan K = {h['model'].n_clusters} (gamma = {h['gamma']}) "
            f"menghasilkan nilai cost {h['model'].cost_:,.2f} dengan "
            f"{h['model'].n_iter_} iterasi.\n\n"
            + "\n".join(baris)
            + f"\n\nEvaluasi: Silhouette = {ev['sil']:.4f}, DBI adaptasi = {ev['dbi']:.4f}, "
            f"ARI = {ev['ari']:.4f}, NMI = {ev['nmi']:.4f}. "
            "Kesesuaian dengan label Churn (ARI/NMI) rendah karena pengelompokan "
            "didasarkan pada kemiripan karakteristik pelanggan.\n\n"
        )
        if top is not None:
            teks += (
                f"**Cluster {top}** memiliki persentase churn tertinggi "
                f"({pct.loc[top, 'Yes']:.2f}%), sehingga dapat menjadi prioritas "
                f"perusahaan dalam strategi retensi pelanggan."
            )
        return ui.markdown(teks)


app = App(app_ui, server)
