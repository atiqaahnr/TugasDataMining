# Streamlit App: Segmentasi Pelanggan Telco dengan K-Prototypes
# Jalankan lokal: streamlit run app.py
from pathlib import Path
from io import BytesIO
from hashlib import sha256

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from kmodes.kprototypes import KPrototypes
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler

APP_DIR = Path(__file__).parent
DEFAULT_CSV = APP_DIR / 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
NUMERIK = ['tenure', 'MonthlyCharges', 'TotalCharges']
REQUIRED = NUMERIK + ['customerID', 'Churn', 'SeniorCitizen']
KETERANGAN = '''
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
'''


def jarak_kproto(data1, data2, numerik, nama_kategorik, gamma):
    jarak_num = cdist(data1[numerik].to_numpy(dtype=float),
                     data2[numerik].to_numpy(dtype=float), metric='sqeuclidean')
    jarak_kat = np.zeros(jarak_num.shape)
    for kolom in nama_kategorik:
        jarak_kat += np.not_equal.outer(data1[kolom].to_numpy(), data2[kolom].to_numpy())
    return jarak_num + gamma * jarak_kat


@st.cache_data(show_spinner=False)
def prepare(data_bytes):
    raw = pd.read_csv(BytesIO(data_bytes))
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError('Kolom wajib tidak ditemukan: ' + ', '.join(missing))
    df = raw.copy()
    for c in NUMERIK:
        df[c] = pd.to_numeric(df[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
    na = df.isna().sum().rename('Jumlah NaN').to_frame()
    df = df.dropna().reset_index(drop=True)
    if len(df) < 2:
        raise ValueError('Data valid harus memiliki minimal dua baris.')
    df['SeniorCitizen'] = df['SeniorCitizen'].astype(str)
    X = df.drop(columns=['customerID', 'Churn']).copy()
    nama_kat = [c for c in X.columns if c not in NUMERIK]
    if not nama_kat:
        raise ValueError('K-Prototypes membutuhkan variabel kategorik.')
    for c in nama_kat:
        X[c] = X[c].astype(str)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(X[NUMERIK])
    for i, c in enumerate(NUMERIK):
        X[c] = scaled[:, i]
    kat_idx = [X.columns.get_loc(c) for c in nama_kat]
    return dict(raw=raw, df=df, X=X, y=df['Churn'], scaler=scaler,
                nama_kat=nama_kat, kat_idx=kat_idx, na=na,
                dropped=len(raw)-len(df), dup=int(df.duplicated().sum()))


def fit_model(d, k, gamma, n_init, seed):
    model = KPrototypes(n_clusters=k, gamma=gamma, init='Cao',
                        n_init=n_init, random_state=seed)
    labels = model.fit_predict(d['X'].to_numpy(dtype=object), categorical=d['kat_idx'])
    return model, labels


def calculate_model(d, k, gamma, n_init, seed):
    model, labels = fit_model(d, k, gamma, n_init, seed)
    df = d['df'].copy()
    df['Cluster'] = labels
    centers = pd.DataFrame(model.cluster_centroids_, columns=NUMERIK + d['nama_kat'])
    return dict(df=df, centroids=centers, gamma=float(model.gamma), k=int(model.n_clusters),
                cost=float(model.cost_), n_iter=int(model.n_iter_), seed=seed, n_init=n_init)


def evaluate(d, h, sample_size):
    X, df = d['X'], h['df']
    def jarak(a, b):
        return jarak_kproto(a, b, NUMERIK, d['nama_kat'], h['gamma'])
    sample = X.sample(n=min(sample_size, len(X)), random_state=h['seed'])
    labels = df.loc[sample.index, 'Cluster']
    sil = np.nan
    if 1 < labels.nunique() < len(labels):
        J = jarak(sample, sample)
        np.fill_diagonal(J, 0)
        sil = silhouette_score(J, labels, metric='precomputed')
    K = h['k']
    sigma = np.array([jarak(X[df['Cluster'] == i], h['centroids'].iloc[[i]]).mean()
                      if (df['Cluster'] == i).any() else np.nan for i in range(K)])
    jp = jarak(h['centroids'], h['centroids'])
    np.fill_diagonal(jp, np.inf)
    dbi = np.nan
    if K > 1 and np.isfinite(sigma).all():
        with np.errstate(divide='ignore', invalid='ignore'):
            ratios = np.divide(sigma[:, None] + sigma[None, :], jp,
                               out=np.full_like(jp, np.inf), where=jp != 0)
        np.fill_diagonal(ratios, 0)
        dbi = np.max(ratios, axis=1).mean()
    return dict(sil=sil, dbi=dbi, ari=adjusted_rand_score(d['y'], df['Cluster']),
                nmi=normalized_mutual_info_score(d['y'], df['Cluster']))


def fmt(x):
    if np.isnan(x):
        return 'Tidak terdefinisi'
    if np.isinf(x):
        return '∞'
    return f'{x:.4f}'


def show_plot(fig):
    st.pyplot(fig)
    plt.close(fig)


def show_table(df):
    # Arrow cannot serialize some mixed-type summary columns; normalize those only.
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object or isinstance(df[c].dtype, pd.StringDtype):
            df[c] = df[c].map(lambda x: '' if pd.isna(x) else str(x))
    st.dataframe(df)


def main():
    st.set_page_config(page_title='Segmentasi Pelanggan Telco — K-Prototypes', layout='wide')
    st.title('Segmentasi Pelanggan Telco — K-Prototypes')
    with st.sidebar:
        st.header('Data')
        upload = st.file_uploader('Upload CSV Telco Churn', type=['csv'])
        st.caption('Jika tidak ada file yang diupload, aplikasi menggunakan dataset CSV di folder aplikasi.')
        st.divider()
        st.header('Parameter Model')
        gamma = st.slider('Gamma (bobot kategorik)', 0.1, 5.0, 0.5, 0.1)
        n_init = int(st.number_input('n_init', 1, 20, 5))
        seed = int(st.number_input('random_state', 0, 4294967295, 42))
        st.divider()
        st.header('Elbow Method')
        kmax = int(st.number_input('K maksimum', 3, 15, 10))
        run_elbow = st.button('Hitung Elbow')
        st.divider()
        st.header('Pemodelan')
        k = int(st.number_input('Jumlah cluster (K)', 2, 10, 3))
        run_model = st.button('Jalankan K-Prototypes', type='primary')
        st.divider()
        st.header('Evaluasi')
        sampel = st.slider('Ukuran sampel Silhouette', 500, 3000, 1500, 100)
    try:
        data_bytes = upload.getvalue() if upload is not None else DEFAULT_CSV.read_bytes()
        d = prepare(data_bytes)
    except Exception as e:
        st.error(f'Data belum dapat dibaca: {e}. Upload CSV Telco Customer Churn yang sesuai.')
        st.stop()
    signature = sha256(data_bytes).hexdigest()
    if st.session_state.get('dataset_signature') != signature:
        for key in ['hasil', 'elbow', 'evaluasi']:
            st.session_state.pop(key, None)
        st.session_state['dataset_signature'] = signature
    if run_elbow:
        st.session_state.pop('elbow', None)
        try:
            if kmax > len(d['X']) or kmax > len(d['X'].drop_duplicates()):
                raise ValueError('K maksimum melebihi jumlah observasi unik.')
            costs = []
            progress = st.progress(0, text='Menghitung Elbow Method...')
            try:
                for kval in range(1, kmax+1):
                    m, _ = fit_model(d, kval, gamma, n_init, seed)
                    costs.append(m.cost_)
                    progress.progress(kval/kmax, text=f'Menghitung Elbow: K = {kval}')
            finally:
                progress.empty()
            st.session_state['elbow'] = dict(table=pd.DataFrame({'K': range(1, kmax+1), 'Cost': costs}),
                                             params=(kmax, gamma, n_init, seed))
        except Exception as e:
            st.error(f'Elbow Method gagal: {e}')
    if run_model:
        st.session_state.pop('hasil', None)
        st.session_state.pop('evaluasi', None)
        try:
            if k > len(d['X'].drop_duplicates()):
                raise ValueError('Jumlah cluster melebihi jumlah observasi unik.')
            with st.spinner('Menjalankan K-Prototypes...'):
                st.session_state['hasil'] = calculate_model(d, k, gamma, n_init, seed)
        except Exception as e:
            st.error(f'K-Prototypes gagal: {e}')
    h = st.session_state.get('hasil')
    ev = None
    if h is not None:
        if (h['k'], h['gamma'], h['n_init'], h['seed']) != (k, gamma, n_init, seed):
            st.info('Parameter model telah berubah. Klik Jalankan K-Prototypes untuk memperbarui hasil.')
        try:
            saved_ev = st.session_state.get('evaluasi')
            if saved_ev is None or saved_ev[0] != sampel:
                with st.spinner('Menghitung evaluasi clustering...'):
                    ev = evaluate(d, h, sampel)
                st.session_state['evaluasi'] = (sampel, ev)
            else:
                ev = saved_ev[1]
        except Exception as e:
            st.warning(f'Evaluasi belum dapat dihitung: {e}')
        df = h['df']
        counts = pd.crosstab(df['Cluster'], df['Churn'])
        pct = (counts.div(counts.sum(axis=1), axis=0)*100).round(2)
        prof = df.groupby('Cluster')[NUMERIK].mean()
    tabs = st.tabs(['Data', 'Preprocessing', 'Elbow Method', 'Hasil Clustering',
                    'Evaluasi', 'Profiling', 'Churn per Cluster', 'Kesimpulan'])
    with tabs[0]:
        metrics = st.columns(4)
        for col, label, value in zip(metrics,
                ['Jumlah baris (setelah dibersihkan)', 'Jumlah variabel clustering', 'Baris dibuang (NaN)', 'Baris duplikat'],
                [len(d['df']), d['X'].shape[1], d['dropped'], d['dup']]):
            col.metric(label, f'{value:,}')
        st.subheader('Data (100 baris pertama)')
        show_table(d['raw'].head(100))
        st.subheader('Statistik Deskriptif')
        show_table(d['raw'].describe(include='all').T.round(2))
        with st.expander('Keterangan Variabel'):
            st.markdown(KETERANGAN)
    with tabs[1]:
        st.markdown('''- `TotalCharges` diubah ke numerik; nilai tidak valid dibuang bersama baris dengan missing value.
- `SeniorCitizen` diubah ke kategorik (string).
- `customerID` dan `Churn` tidak diikutkan dalam clustering.
- Variabel numerik distandarisasi dengan `StandardScaler`.''')
        st.subheader('Missing value per kolom (sebelum dibuang)')
        na = d['na']
        show_table(na[na['Jumlah NaN'] > 0] if na['Jumlah NaN'].sum() else na)
        st.subheader('Data clustering setelah standarisasi (head)')
        show_table(d['X'].head(10).round(3))
    with tabs[2]:
        elbow = st.session_state.get('elbow')
        if elbow is None:
            st.info('Klik Hitung Elbow di sidebar.')
        else:
            if elbow['params'] != (kmax, gamma, n_init, seed):
                st.info('Parameter berubah. Klik Hitung Elbow untuk memperbarui hasil.')
            e = elbow['table']
            a, b = st.columns([2, 1])
            with a:
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.plot(e['K'], e['Cost'], marker='o', color='crimson')
                ax.set(xlabel='Jumlah Cluster (K)', ylabel='Cost', title='Elbow Method K-Prototypes', xticks=e['K'])
                ax.grid(True)
                fig.tight_layout()
                show_plot(fig)
            with b:
                show_table(e.round(2))
    with tabs[3]:
        if h is None:
            st.info('Klik Jalankan K-Prototypes di sidebar.')
        else:
            a, b = st.columns(2)
            a.metric('Nilai Cost', f"{h['cost']:,.2f}")
            b.metric('Jumlah Iterasi', h['n_iter'])
            a, b = st.columns([2, 1])
            with a:
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.countplot(data=df, x='Cluster', color='steelblue', ax=ax)
                ax.set(title='Jumlah Anggota Setiap Cluster', xlabel='Cluster', ylabel='Jumlah Pelanggan')
                fig.tight_layout()
                show_plot(fig)
            with b:
                c = df['Cluster'].value_counts().sort_index()
                show_table(pd.DataFrame({'Jumlah': c, 'Persentase (%)': (c/c.sum()*100).round(2)}))
            st.subheader('Pusat Cluster (skala asli)')
            pusat = h['centroids'].copy()
            restored = d['scaler'].inverse_transform(pusat[NUMERIK].astype(float)).round(2)
            for i, c in enumerate(NUMERIK):
                pusat[c] = restored[:, i]
            t = pusat.T.astype(str)
            t.columns = [f'Cluster {i}' for i in t.columns]
            show_table(t)
    with tabs[4]:
        if ev is None:
            st.info('Evaluasi tersedia setelah model berhasil dijalankan.')
        else:
            for col, label, key in zip(st.columns(4), ['Silhouette Score', 'Davies-Bouldin Index (adaptasi)', 'Adjusted Rand Index', 'Normalized Mutual Info'], ['sil', 'dbi', 'ari', 'nmi']):
                col.metric(label, fmt(ev[key]))
        st.markdown('**Intrinsik:** Silhouette pada sampel acak menggunakan ketidakmiripan K-Prototypes dan DBI adaptasi; semakin tinggi Silhouette dan semakin rendah DBI semakin baik.\n\n**Ekstrinsik:** ARI dan NMI terhadap label Churn. Nilai rendah dapat terjadi karena clustering berdasarkan karakteristik pelanggan, bukan label churn.')
    with tabs[5]:
        if h is None:
            st.info('Jalankan K-Prototypes terlebih dahulu.')
        else:
            st.subheader('Rata-rata variabel numerik per cluster')
            show_table(prof.round(2))
            st.subheader('Modus variabel kategorik per cluster')
            p = df.groupby('Cluster')[d['nama_kat']].agg(lambda x: x.mode().iloc[0]).T
            p.columns = [f'Cluster {i}' for i in p.columns]
            show_table(p)
            st.subheader('Boxplot variabel numerik')
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            for ax, c in zip(axes, NUMERIK):
                sns.boxplot(data=df, x='Cluster', y=c, ax=ax)
                ax.set_title(c)
            fig.tight_layout()
            show_plot(fig)
    with tabs[6]:
        if h is None:
            st.info('Jalankan K-Prototypes terlebih dahulu.')
        else:
            a, b = st.columns([2, 1])
            with a:
                fig, ax = plt.subplots(figsize=(7, 4))
                pct.plot(kind='bar', stacked=True, color=['steelblue' if str(c).lower() == 'no' else 'salmon' for c in pct.columns], ax=ax)
                ax.set(title='Persentase Churn Setiap Cluster', xlabel='Cluster', ylabel='Persentase (%)')
                ax.tick_params(axis='x', rotation=0)
                ax.legend(title='Churn')
                fig.tight_layout()
                show_plot(fig)
            with b:
                st.subheader('Jumlah pelanggan')
                show_table(counts)
                st.subheader('Persentase (%)')
                show_table(pct)
    with tabs[7]:
        if h is None:
            st.info('Jalankan K-Prototypes terlebih dahulu.')
        else:
            st.subheader('Kesimpulan')
            st.write(f"K-Prototypes dengan K = {h['k']} (gamma = {h['gamma']}) menghasilkan cost {h['cost']:,.2f} dengan {h['n_iter']} iterasi.")
            for c in prof.index:
                ch = f"{pct.loc[c, 'Yes']:.2f}%" if 'Yes' in pct.columns else 'tidak tersedia'
                st.markdown(f"- **Cluster {c}** ({(df['Cluster']==c).sum():,} pelanggan): rata-rata tenure {prof.loc[c,'tenure']:.1f} bulan, MonthlyCharges {prof.loc[c,'MonthlyCharges']:.2f}, TotalCharges {prof.loc[c,'TotalCharges']:.2f}, churn {ch}.")
            if ev is not None:
                st.write(f"Evaluasi: Silhouette = {fmt(ev['sil'])}, DBI adaptasi = {fmt(ev['dbi'])}, ARI = {fmt(ev['ari'])}, NMI = {fmt(ev['nmi'])}. ARI dan NMI mengukur kesesuaian cluster dengan label Churn yang tidak digunakan saat clustering.")
            if 'Yes' in pct.columns:
                top = pct['Yes'].idxmax()
                st.markdown(f"**Cluster {top}** memiliki persentase churn tertinggi ({pct.loc[top,'Yes']:.2f}%), sehingga dapat dipertimbangkan sebagai prioritas strategi retensi pelanggan.")


if __name__ == '__main__':
    main()
