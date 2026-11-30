# =====================================================================
# Shiny App (R): Segmentasi Pelanggan Telco dengan K-Prototypes
# Paket : shiny, bslib, DT, ggplot2, clustMixType, cluster
# Jalankan: shiny::runApp("folder_aplikasi")   (file ini harus bernama app.R)
# =====================================================================
# install.packages(c("shiny","bslib","DT","ggplot2","clustMixType","cluster"))

library(shiny)
library(bslib)
library(DT)
library(ggplot2)
library(clustMixType)
library(cluster)

DEFAULT_CSV <- "WA_Fn-UseC_-Telco-Customer-Churn.csv"
NUMERIK     <- c("tenure", "MonthlyCharges", "TotalCharges")
REQUIRED    <- c("customerID", "Churn", "SeniorCitizen", NUMERIK)

KETERANGAN <- "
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
"

# ----------------------------- Fungsi bantu -----------------------------

# Ketidakmiripan K-Prototypes: sqeuclidean (numerik) + lambda * mismatch (kategorik)
jarak_kproto <- function(A, B, num, kat, lambda) {
  An <- as.matrix(A[, num, drop = FALSE])
  Bn <- as.matrix(B[, num, drop = FALSE])
  D  <- outer(rowSums(An^2), rowSums(Bn^2), "+") - 2 * An %*% t(Bn)
  D[D < 0] <- 0
  for (k in kat) {
    D <- D + lambda * outer(as.character(A[[k]]), as.character(B[[k]]), "!=")
  }
  D
}

adjusted_rand <- function(a, b) {
  tab <- table(a, b)
  n   <- sum(tab)
  sc  <- function(x) sum(choose(x, 2))
  sij <- sc(tab); sa <- sc(rowSums(tab)); sb <- sc(colSums(tab))
  ex  <- sa * sb / choose(n, 2)
  (sij - ex) / ((sa + sb) / 2 - ex)
}

nmi_score <- function(a, b) {
  tab <- table(a, b)
  n   <- sum(tab)
  p   <- tab / n
  pa  <- rowSums(p); pb <- colSums(p)
  e   <- outer(pa, pb)
  mi  <- sum(p[p > 0] * log(p[p > 0] / e[p > 0]))
  ha  <- -sum(pa[pa > 0] * log(pa[pa > 0]))
  hb  <- -sum(pb[pb > 0] * log(pb[pb > 0]))
  mi / ((ha + hb) / 2)
}

modus <- function(x) names(which.max(table(x)))

# Cost untuk K = 1 (satu cluster: pusat = mean numerik & modus kategorik)
cost_k1 <- function(X, kat, lambda) {
  num_part <- sum(sapply(NUMERIK, function(v) sum((X[[v]] - mean(X[[v]]))^2)))
  kat_part <- sum(sapply(kat, function(v) nrow(X) - max(table(X[[v]]))))
  num_part + lambda * kat_part
}

# Data frame (pusat cluster dll.) transpos -> tabel rapi dengan kolom "Variabel"
tabel_transpos <- function(m, nama = "Variabel") {
  out <- data.frame(rownames(m), m, check.names = FALSE, stringsAsFactors = FALSE)
  names(out)[1] <- nama
  out
}

# ------------------------------- UI --------------------------------------
ui <- page_sidebar(
  title = "Segmentasi Pelanggan Telco — K-Prototypes",
  sidebar = sidebar(
    width = 320,
    h5("Data"),
    fileInput("file", "Upload CSV Telco Churn", accept = ".csv"),
    helpText("Jika tidak ada file yang diupload, aplikasi memakai",
             DEFAULT_CSV, "di folder aplikasi."),
    hr(),
    h5("Parameter Model"),
    sliderInput("lambda", "Lambda (bobot kategorik)", 0.1, 5, 0.5, step = 0.1),
    numericInput("nstart", "nstart (jumlah inisialisasi)", 5, min = 1, max = 20),
    selectInput("init", "Inisialisasi", c("nbayes", "random")),
    numericInput("seed", "Seed", 42, min = 0),
    hr(),
    h5("Elbow Method"),
    numericInput("kmax", "K maksimum", 10, min = 3, max = 15),
    actionButton("run_elbow", "Hitung Elbow", class = "btn-secondary w-100"),
    hr(),
    h5("Pemodelan"),
    numericInput("k", "Jumlah cluster (K)", 3, min = 2, max = 10),
    actionButton("run_model", "Jalankan K-Prototypes", class = "btn-primary w-100"),
    hr(),
    h5("Evaluasi"),
    sliderInput("sampel", "Ukuran sampel Silhouette", 500, 3000, 1500, step = 100)
  ),
  navset_card_tab(
    nav_panel(
      "Data",
      layout_columns(
        value_box("Jumlah baris (setelah dibersihkan)", textOutput("n_rows")),
        value_box("Jumlah variabel clustering", textOutput("n_vars")),
        value_box("Baris dibuang (NA)", textOutput("n_dropped")),
        value_box("Baris duplikat", textOutput("n_dup"))
      ),
      h5("Data (tabel interaktif)"),
      DTOutput("df_head"),
      h5("Ringkasan Data"),
      verbatimTextOutput("df_summary"),
      accordion(
        open = FALSE,
        accordion_panel("Keterangan Variabel", markdown(KETERANGAN))
      )
    ),
    nav_panel(
      "Preprocessing",
      markdown(paste(
        "- `TotalCharges` diubah ke numerik (nilai tak valid menjadi NA lalu dibuang).",
        "- `SeniorCitizen` diubah ke kategorik.",
        "- `customerID` dan `Churn` tidak diikutkan dalam clustering.",
        "- Variabel numerik distandarisasi (z-score, sd populasi seperti `StandardScaler`).",
        sep = "\n"
      )),
      h5("Jumlah NA per kolom (sebelum dibuang)"),
      tableOutput("na_table"),
      h5("Data clustering setelah standarisasi (10 baris pertama)"),
      tableOutput("kproto_head")
    ),
    nav_panel(
      "Elbow Method",
      p("Klik tombol ", strong("Hitung Elbow"), " di sidebar (proses bisa memakan waktu)."),
      layout_columns(
        col_widths = c(8, 4),
        plotOutput("elbow_plot", height = "380px"),
        tableOutput("elbow_table")
      )
    ),
    nav_panel(
      "Hasil Clustering",
      p("Klik ", strong("Jalankan K-Prototypes"), " di sidebar."),
      layout_columns(
        value_box("Nilai Cost (tot.withinss)", textOutput("cost")),
        value_box("Jumlah Iterasi", textOutput("n_iter"))
      ),
      layout_columns(
        col_widths = c(7, 5),
        plotOutput("count_plot", height = "350px"),
        tableOutput("count_table")
      ),
      h5("Pusat Cluster (skala asli)"),
      tableOutput("centroid_table")
    ),
    nav_panel(
      "Evaluasi",
      p("Evaluasi dihitung setelah model dijalankan."),
      layout_columns(
        value_box("Silhouette Score", textOutput("sil")),
        value_box("Davies-Bouldin Index (adaptasi)", textOutput("dbi")),
        value_box("Adjusted Rand Index", textOutput("ari")),
        value_box("Normalized Mutual Info", textOutput("nmi"))
      ),
      markdown(paste0(
        "**Intrinsik:** Silhouette (pada sampel acak, jarak K-Prototypes) dan DBI adaptasi ",
        "— semakin tinggi Silhouette dan semakin rendah DBI semakin baik.  \n",
        "**Ekstrinsik:** ARI & NMI terhadap label Churn — nilai rendah wajar karena clustering ",
        "berbasis kemiripan karakteristik, bukan label churn."
      ))
    ),
    nav_panel(
      "Profiling",
      h5("Rata-rata variabel numerik per cluster"),
      tableOutput("prof_num"),
      h5("Modus variabel kategorik per cluster"),
      tableOutput("prof_kat"),
      h5("Boxplot variabel numerik"),
      plotOutput("box_plot", height = "380px")
    ),
    nav_panel(
      "Churn per Cluster",
      layout_columns(
        col_widths = c(7, 5),
        plotOutput("churn_plot", height = "380px"),
        div(
          h6("Jumlah pelanggan"), tableOutput("churn_count"),
          h6("Persentase (%)"),   tableOutput("churn_pct")
        )
      )
    ),
    nav_panel("Kesimpulan", uiOutput("kesimpulan"))
  )
)

# ----------------------------- SERVER ------------------------------------
server <- function(input, output, session) {

  # ---------- Data ----------
  raw <- reactive({
    if (!is.null(input$file)) {
      df <- read.csv(input$file$datapath, stringsAsFactors = FALSE)
    } else {
      validate(need(file.exists(DEFAULT_CSV),
                    "Upload file CSV Telco Customer Churn terlebih dahulu."))
      df <- read.csv(DEFAULT_CSV, stringsAsFactors = FALSE)
    }
    hilang <- setdiff(REQUIRED, names(df))
    validate(need(length(hilang) == 0,
                  paste("Kolom wajib tidak ditemukan:", paste(hilang, collapse = ", "))))
    df
  })

  prep <- reactive({
    df <- raw()
    df$TotalCharges  <- suppressWarnings(as.numeric(df$TotalCharges))
    df$SeniorCitizen <- as.character(df$SeniorCitizen)
    n_awal <- nrow(df)
    df <- df[complete.cases(df), , drop = FALSE]
    rownames(df) <- NULL

    y <- df$Churn
    X <- df[, setdiff(names(df), c("customerID", "Churn")), drop = FALSE]

    # standarisasi numerik (sd populasi, sama seperti StandardScaler)
    mu <- sapply(X[NUMERIK], mean)
    sdv <- sapply(X[NUMERIK], function(v) sqrt(mean((v - mean(v))^2)))
    for (v in NUMERIK) X[[v]] <- (X[[v]] - mu[[v]]) / sdv[[v]]

    nama_kat <- setdiff(names(X), NUMERIK)
    for (v in nama_kat) X[[v]] <- factor(X[[v]])

    list(df = df, y = y, X = X, mu = mu, sdv = sdv, nama_kat = nama_kat,
         dropped = n_awal - nrow(df), dup = sum(duplicated(df)))
  })

  # ---------- Tab Data ----------
  output$n_rows    <- renderText(format(nrow(prep()$df), big.mark = ","))
  output$n_vars    <- renderText(ncol(prep()$X))
  output$n_dropped <- renderText(prep()$dropped)
  output$n_dup     <- renderText(prep()$dup)

  output$df_head    <- renderDT(datatable(raw(), options = list(pageLength = 10, scrollX = TRUE)))
  output$df_summary <- renderPrint(summary(raw()))

  output$na_table <- renderTable({
    df <- raw()
    df$TotalCharges <- suppressWarnings(as.numeric(df$TotalCharges))
    na <- colSums(is.na(df))
    data.frame(Kolom = names(na), Jumlah_NA = as.integer(na))
  })

  output$kproto_head <- renderTable(head(prep()$X, 10), digits = 3)

  # ---------- Elbow ----------
  elbow <- eventReactive(input$run_elbow, {
    d    <- prep()
    kmax <- as.integer(input$kmax)
    lam  <- input$lambda
    costs <- numeric(kmax)

    withProgress(message = "Menghitung Elbow Method...", value = 0, {
      costs[1] <- cost_k1(d$X, d$nama_kat, lam)
      incProgress(1 / kmax, detail = "K = 1")
      for (k in 2:kmax) {
        set.seed(input$seed)
        m <- kproto(d$X, k = k, lambda = lam, nstart = input$nstart,
                    init = input$init, iter.max = 100, verbose = FALSE)
        costs[k] <- m$tot.withinss
        incProgress(1 / kmax, detail = paste("K =", k))
      }
    })
    data.frame(K = 1:kmax, Cost = costs)
  })

  output$elbow_plot <- renderPlot({
    e <- elbow()
    ggplot(e, aes(K, Cost)) +
      geom_line(color = "crimson") + geom_point(color = "crimson", size = 3) +
      scale_x_continuous(breaks = e$K) +
      labs(title = "Elbow Method K-Prototypes", x = "Jumlah Cluster (K)", y = "Cost") +
      theme_minimal(base_size = 14)
  })
  output$elbow_table <- renderTable({ e <- elbow(); e$Cost <- round(e$Cost, 2); e })

  # ---------- Model ----------
  hasil <- eventReactive(input$run_model, {
    d <- prep()
    withProgress(message = "Menjalankan K-Prototypes...", value = 0.5, {
      set.seed(input$seed)
      m <- kproto(d$X, k = as.integer(input$k), lambda = input$lambda,
                  nstart = input$nstart, init = input$init,
                  iter.max = 100, verbose = FALSE)
    })
    df <- d$df
    df$Cluster <- factor(m$cluster)
    list(model = m, df = df, lambda = input$lambda,
         sampel = input$sampel, seed = input$seed, k = as.integer(input$k))
  })

  output$cost   <- renderText(format(round(hasil()$model$tot.withinss, 2), big.mark = ","))
  output$n_iter <- renderText(hasil()$model$iter)

  output$count_plot <- renderPlot({
    ggplot(hasil()$df, aes(Cluster)) +
      geom_bar(fill = "steelblue") +
      labs(title = "Jumlah Anggota Setiap Cluster", y = "Jumlah Pelanggan") +
      theme_minimal(base_size = 14)
  })

  output$count_table <- renderTable({
    tb <- table(Cluster = hasil()$df$Cluster)
    data.frame(Cluster = names(tb), Jumlah = as.integer(tb),
               `Persentase (%)` = round(as.numeric(tb) / sum(tb) * 100, 2),
               check.names = FALSE)
  })

  output$centroid_table <- renderTable({
    h <- hasil(); d <- prep()
    cen <- h$model$centers
    for (v in NUMERIK) cen[[v]] <- round(cen[[v]] * d$sdv[[v]] + d$mu[[v]], 2)
    cen[] <- lapply(cen, as.character)
    m <- t(as.matrix(cen))
    colnames(m) <- paste("Cluster", seq_len(ncol(m)))
    tabel_transpos(m)
  })

  # ---------- Evaluasi ----------
  evaluasi <- reactive({
    h <- hasil(); d <- prep()
    X <- d$X; cl <- h$df$Cluster
    cen <- h$model$centers
    jarak <- function(a, b) jarak_kproto(a, b, NUMERIK, d$nama_kat, h$lambda)

    # Silhouette (sampel)
    set.seed(h$seed)
    idx <- sample(nrow(X), min(h$sampel, nrow(X)))
    Xs  <- X[idx, , drop = FALSE]
    J   <- jarak(Xs, Xs); diag(J) <- 0
    lab <- as.integer(cl[idx])
    sil <- if (length(unique(lab)) > 1) {
      mean(silhouette(lab, as.dist(J))[, "sil_width"])
    } else NA_real_

    # Davies-Bouldin (adaptasi)
    K <- h$k
    sigma <- sapply(seq_len(K), function(i) {
      mean(jarak(X[cl == i, , drop = FALSE], cen[i, , drop = FALSE]))
    })
    jp <- jarak(cen, cen); diag(jp) <- Inf
    rasio <- outer(sigma, sigma, "+") / jp
    dbi <- mean(apply(rasio, 1, max))

    list(sil = sil, dbi = dbi,
         ari = adjusted_rand(d$y, cl), nmi = nmi_score(d$y, cl))
  })

  output$sil <- renderText(sprintf("%.4f", evaluasi()$sil))
  output$dbi <- renderText(sprintf("%.4f", evaluasi()$dbi))
  output$ari <- renderText(sprintf("%.4f", evaluasi()$ari))
  output$nmi <- renderText(sprintf("%.4f", evaluasi()$nmi))

  # ---------- Profiling ----------
  output$prof_num <- renderTable({
    df <- hasil()$df
    out <- aggregate(df[NUMERIK], by = list(Cluster = df$Cluster), FUN = mean)
    out[NUMERIK] <- round(out[NUMERIK], 2)
    out$Cluster <- as.character(out$Cluster)
    out
  })

  output$prof_kat <- renderTable({
    df <- hasil()$df; d <- prep()
    cls <- levels(df$Cluster)
    m <- sapply(cls, function(c) {
      sapply(d$nama_kat, function(v) modus(df[df$Cluster == c, v]))
    })
    colnames(m) <- paste("Cluster", cls)
    tabel_transpos(m)
  })

  output$box_plot <- renderPlot({
    df <- hasil()$df
    long <- do.call(rbind, lapply(NUMERIK, function(v) {
      data.frame(Cluster = df$Cluster, Variabel = v, Nilai = df[[v]])
    }))
    ggplot(long, aes(Cluster, Nilai, fill = Cluster)) +
      geom_boxplot(show.legend = FALSE) +
      facet_wrap(~Variabel, scales = "free_y") +
      theme_minimal(base_size = 14)
  })

  # ---------- Churn ----------
  churn_tab <- reactive({
    df <- hasil()$df
    cnt <- table(Cluster = df$Cluster, Churn = df$Churn)
    pct <- round(prop.table(cnt, 1) * 100, 2)
    list(cnt = cnt, pct = pct)
  })

  output$churn_plot <- renderPlot({
    pct <- as.data.frame(churn_tab()$pct, responseName = "Persen")
    ggplot(pct, aes(Cluster, Persen, fill = Churn)) +
      geom_col() +
      scale_fill_manual(values = c(No = "steelblue", Yes = "salmon")) +
      labs(title = "Persentase Churn Setiap Cluster", y = "Persentase (%)") +
      theme_minimal(base_size = 14)
  })

  output$churn_count <- renderTable({
    x <- as.data.frame.matrix(churn_tab()$cnt)
    cbind(Cluster = rownames(x), x)
  })
  output$churn_pct <- renderTable({
    x <- as.data.frame.matrix(churn_tab()$pct)
    cbind(Cluster = rownames(x), x)
  })

  # ---------- Kesimpulan ----------
  output$kesimpulan <- renderUI({
    h <- hasil(); df <- h$df
    ev <- evaluasi(); pct <- churn_tab()$pct
    prof <- aggregate(df[NUMERIK], by = list(Cluster = df$Cluster), FUN = mean)

    baris <- vapply(seq_len(nrow(prof)), function(i) {
      c <- as.character(prof$Cluster[i])
      ch <- if ("Yes" %in% colnames(pct)) pct[c, "Yes"] else NA
      sprintf("- **Cluster %s** (%s pelanggan): rata-rata tenure %.1f bulan, MonthlyCharges %.2f, TotalCharges %.2f, churn %.2f%%.",
              c, format(sum(df$Cluster == c), big.mark = ","),
              prof$tenure[i], prof$MonthlyCharges[i], prof$TotalCharges[i], ch)
    }, character(1))

    teks <- paste0(
      "### Kesimpulan\n\n",
      sprintf("K-Prototypes dengan K = %d (lambda = %s) menghasilkan cost %s dengan %d iterasi.\n\n",
              h$k, h$lambda, format(round(h$model$tot.withinss, 2), big.mark = ","),
              h$model$iter),
      paste(baris, collapse = "\n"), "\n\n",
      sprintf("Evaluasi: Silhouette = %.4f, DBI adaptasi = %.4f, ARI = %.4f, NMI = %.4f. ",
              ev$sil, ev$dbi, ev$ari, ev$nmi),
      "Kesesuaian dengan label Churn (ARI/NMI) rendah karena pengelompokan didasarkan ",
      "pada kemiripan karakteristik pelanggan.\n\n"
    )
    if ("Yes" %in% colnames(pct)) {
      top <- rownames(pct)[which.max(pct[, "Yes"])]
      teks <- paste0(teks, sprintf(
        "**Cluster %s** memiliki persentase churn tertinggi (%.2f%%), sehingga dapat menjadi prioritas perusahaan dalam strategi retensi pelanggan.",
        top, max(pct[, "Yes"])))
    }
    markdown(teks)
  })
}

shinyApp(ui, server)
