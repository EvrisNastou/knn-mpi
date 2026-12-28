# Session 09: Plotting Script

- **Conversation ID**: `47ea5069-1b7c-4dfe-8c05-cdcdd5be6639`
- **Assistant**: Google Antigravity
- **Period (UTC)**: 2026-12-27 18:06:41 — 2026-12-27 19:30:34
- **Messages**: 6 user prompts, 5 assistant answers

---

## User (2026-12-27 18:06:41 UTC)

θελω να φτιαξεις ενα script σε python το οποιο να φτιαχνει
- συγκριση των 3 παρτ
- το comminication overlap και το trade of στους 128 πυρινες
- διαγραμμα που να δειχνει την κλιμακωση και το κερδος του παραλληλισμου
- την μνημη που αξιοποιειται αννα διεργασια και για τα 3 παρτς και για τα 3 data set
- ενα διαγραμμα που να δεχνει την μνημη για τα 3 παρτ

---

## Assistant (2026-12-27 18:09:49 UTC)

Έφτιαξα το Python script [plot_results.py](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/plot_results.py), το οποίο διαβάζει τα δεδομένα από το [times.csv](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/times.csv) και το [memory_summary.txt](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/results/exp_20261227_115646/memory_summary.txt) και παράγει όλα τα ζητούμενα διαγράμματα και πίνακες στον φάκελο `knn-mpi/plots/`.

### Τι παράγει το script

1. **Σύγκριση των 3 Parts** — [01_parts_comparison.png](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/plots/01_parts_comparison.png)
   - Συγκρίνει τους χρόνους εκτέλεσης των Part 1, Part 2 και Part 3 σε `MNIST`, `Personal` και `SIFT1M` ($p=64$, 2 πυρήνες/διεργασία, `thread=1`, `overlap`, `tile=256`), με το speedup ως προς το Part 1 (`1.67x`–`1.91x`) και τη γραμμή αναφοράς του FAISS (`1.9 s` σε MNIST, `171.0 s` σε SIFT1M).
2. **Communication Overlap & Tradeoff στους 128 πυρήνες** — [02_overlap_and_128core_tradeoff.png](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/plots/02_overlap_and_128core_tradeoff.png)
   - **Αριστερά (Tradeoff στους 128 πυρήνες, Personal, Part 1):** Συγκρίνει `64x2 (thread=1)` (`22.07 s`), `64x2 (thread=0)` (`19.75 s`, `1.12x`) και `128x1 (thread=0)` (`13.17 s`, `1.67x`) σε `overlap`, `no-overlap` και `comm-only`. Δείχνει ότι η χρήση του 2ου πυρήνα για επιπλέον MPI διεργασία (`128x1`) είναι σημαντικά ταχύτερη από την αφιέρωσή του στο progress thread, γιατί ο υπολογισμός κυριαρχεί της επικοινωνίας.
   - **Δεξιά (Overlap Effectiveness):** Συγκρίνει `comm-only`, `no-overlap (max_wait)` και `overlap (max_wait)` με το ποσοστό επικοινωνίας που κρύβεται (`94%`–`95%` σε MNIST/Personal με `thread=1`, ενώ χωρίς progress thread το overlap δεν μειώνει το `max_wait` σε σχέση με το `no-overlap`).
3. **Κλιμάκωση & Κέρδος Παραλληλισμού** — [03_scaling_and_speedup.png](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/plots/03_scaling_and_speedup.png)
   - **Αριστερά:** Strong scaling (χρόνος εκτέλεσης vs $p \in \{8, 16, 32, 64\}$ σε `Personal`, log-log κλίμακα με ιδανική καμπύλη $1/p$).
   - **Δεξιά:** Speedup σχετικά με $p=8$ ($T_8 / T_p$) vs ιδανικό γραμμικό speedup (`Part 1: 7.45x / 93.2%`, `Part 2: 7.09x / 88.6%`, `Part 3: 7.20x / 90.0%`).
4. **Μνήμη ανά διεργασία (Πίνακας & CSV για 3 Parts × 3 Datasets)** — [memory_per_process.csv](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/plots/memory_per_process.csv)
   - Υπολογίζει την ακριβή αναλυτική heap μνήμη ανά διεργασία από τις δεσμεύσεις των [part_1.c](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/src/part_1.c), [part_2.c](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/src/part_2.c) και [part_3.c](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/src/part_3.c) (για $p=64, \text{tile}=256$) και τη συγκρίνει με το `MaxRSS` του Slurm:

| Dataset | Part | Data (MiB) | kNN (MiB) | Scratch (MiB) | Σύνολο Heap (MiB) | Slurm MaxRSS |
|---|---:|---:|---:|---:|---:|---:|
| `mnist` | 1 | 19.63 | 0.17 | 0.52 | **20.31** | 3.0 MiB* |
| `mnist` | 2 | 19.63 | 10.85 | 0.52 | **31.00** | 3.0 MiB* |
| `mnist` | 3 | 19.63 | 0.67 | 0.52 | **20.82** | 3.0 MiB* |
| `personal` | 1 | 12.00 | 1.25 | 0.62 | **13.88** | 3.0 MiB* |
| `personal` | 2 | 12.00 | 81.25 | 0.63 | **93.88** | 3.0 MiB* |
| `personal` | 3 | 12.00 | 5.00 | 0.63 | **17.63** | 3.0 MiB* |
| `sift1m` | 1 | 45.78 | 2.38 | 0.74 | **48.90** | **86.8 MiB** |
| `sift1m` | 2 | 45.78 | 154.97 | 0.74 | **201.49** | **237.6 MiB** |
| `sift1m` | 3 | 45.78 | 9.54 | 0.74 | **56.05** | **94.3 MiB** |

*\*Σημείωση: Το Slurm δειγματοληπτεί το `MaxRSS` ανά 30s, οπότε σε σύντομα runs (<30s, όπως `mnist` και `personal` σε $p=64$) καταγράφει μόνο το αρχικό ~3 MiB. Στα μεγαλύτερα runs (`sift1m` $p=64$, `personal` $p=8,16$), το μετρημένο `MaxRSS` επιβεβαιώνει πλήρως το αναλυτικό μοντέλο (+ ~36 MiB σταθερό overhead MPI/OpenBLAS).*

5. **Διάγραμμα Μνήμης για τα 3 Parts** — [04_memory_comparison.png](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/plots/04_memory_comparison.png)
   - **Αριστερά:** Αναλυτική heap μνήμη ανά διεργασία για τα 3 Parts και στα 3 datasets ($p=64$), αναδεικνύοντας την εξοικονόμηση του Part 3 έναντι του Part 2 (`3.6x` λιγότερη μνήμη σε SIFT1M, `5.3x` σε Personal).
   - **Δεξιά:** Επαλήθευση με το μετρημένο Slurm `MaxRSS` σε `SIFT1M (p=64)` και `Personal (p=16, p=8)`.

### Εκτέλεση
```bash
python3 "knn-mpi/plot_results.py"
```
(Προαιρετικά δέχεται `--csv`, `--mem-file` και `--out-dir`.)

---

## User (2026-12-27 18:22:23 UTC)

στο plot 1 και στο plot 2 θα επρεπε να υπαρχουν και τα διαγραμματα για το gist1m. προσθεσσε τα στο script

---

## Assistant (2026-12-27 18:23:54 UTC)

Ενημέρωσα το [plot_results.py](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/plots/plot_results.py) (ρυθμίζοντας και τα paths ώστε να τρέχει απευθείας από τον φάκελο `plots/`) και ξαναπαρήγαγα τα διαγράμματα με το `GIST1M`:

- **Plot 1** — [01_parts_comparison.png](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/plots/01_parts_comparison.png): Προστέθηκε 4ο subplot για το `GIST1M (n=1M, d=960)` με το Part 3 (`486.28 s`), τη γραμμή αναφοράς του FAISS (`381.0 s`, `0.78x vs FAISS`) και `N/A` στα Part 1 & 2 (που δεν εκτελέστηκαν).
- **Plot 2** — [02_overlap_and_128core_tradeoff.png](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/plots/02_overlap_and_128core_tradeoff.png): Στο δεξί panel προστέθηκε το `GIST1M* (64p, t=1)` στην ενότητα `Progress Thread ON`, δείχνοντας το `Overlap (max_wait) = 2.22 s` (`0.5%` του συνολικού χρόνου `486.3 s`) με σχετική υποσημείωση ότι για το `GIST1M` έτρεξε μόνο το Part 3 σε mode `overlap`.

---

## User (2026-12-27 18:25:19 UTC)

στο plot 4 εννοουσα

---

## User (2026-12-27 18:50:54 UTC)

αφαιρεσαι το απο το plot 2 τελικα δεν βγαινει καλα δεν εχει με κατι να συγκριθει

---

## Assistant (2026-12-27 18:51:59 UTC)

Έγινε! Ενημέρωσα το [plot_results.py](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/plots/plot_results.py) και ξαναπαρήγαγα τα διαγράμματα:

- **Plot 2** — [02_overlap_and_128core_tradeoff.png](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/plots/02_overlap_and_128core_tradeoff.png): Αφαιρέθηκε το `GIST1M`, επιστρέφοντας στην καθαρή σύγκριση των 5 πλήρων περιπτώσεων (`MNIST`, `Personal`, `SIFT1M` με `t=1` και `Personal` 64p/128p με `t=0`).
- **Plot 4** — [04_memory_comparison.png](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/plots/04_memory_comparison.png) & [memory_per_process.csv](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/plots/memory_per_process.csv): Προστέθηκε το `GIST1M (n=1M, d=960)` τόσο στο αριστερό διάγραμμα (αναλυτική heap μνήμη σε $p=64$: `Part 1 = 346.5 MiB`, `Part 2 = 499.0 MiB`, `Part 3 = 353.6 MiB`) όσο και στο δεξί διάγραμμα επαλήθευσης με Slurm `MaxRSS` (`393.6 MiB` μετρημένο για το Part 3, σε πλήρη συμφωνία με τα `353.6 MiB` heap + ~40 MiB overhead MPI/OpenBLAS).
- **Plot 1** — [01_parts_comparison.png](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/plots/01_parts_comparison.png): Διατηρήθηκε με το 4ο subplot του `GIST1M`.

---

## User (2026-12-27 19:26:24 UTC)

στο plot 2 πηγαινε και φτιαξε στο ενα διαγραμμα σαν το αριστερο για το mnist θελω να δειξω οτι οταν ο χρονος επικοινωνιας ποιανει μεγαλο μερος του χρονου τοτε αξιζει το 2 thread

---

## Assistant (2026-12-27 19:27:24 UTC)

Ενημέρωσα το [plot_results.py](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/plots/plot_results.py) και ξαναπαρήγαγα το [02_overlap_and_128core_tradeoff.png](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/plots/02_overlap_and_128core_tradeoff.png) με την ίδια μορφή (μπάρες `Overlap`, `No-Overlap`, `Comm-Only`) και στα δύο panels:

- **Αριστερά (`Personal`, Part 1 — 128-Core Tradeoff):** Το `Comm-Only` είναι μόλις `3.5%` του χρόνου (`0.78 s` σε `22.07 s`), οπότε η απόκρυψη επικοινωνίας δίνει ελάχιστο όφελος και συμφέρει ο 2ος πυρήνας να γίνει επιπλέον MPI διεργασία (`128x1, t=0` → `13.17 s`, `1.67x` ταχύτερο).
- **Δεξιά (`MNIST`, $p=64$, `thread=1`, Parts 1–3):** Επειδή το `Comm-Only` καταλαμβάνει `~28%` του συνολικού χρόνου (`1.20 s`, `0.64 s`, `0.63 s`), το overlap με το progress thread μειώνει αισθητά τον συνολικό χρόνο και στα 3 parts: **`-7.3%`** στο Part 1 (`4.62 s → 4.28 s`), **`-4.9%`** στο Part 2 (`2.46 s → 2.33 s`) και **`-8.8%`** στο Part 3 (`2.45 s → 2.24 s`).

---

## User (2026-12-27 19:30:01 UTC)

γυρνα το οπως ηταν πριν

---

## Assistant (2026-12-27 19:30:34 UTC)

Το επανέφερα όπως ήταν πριν στο [plot_results.py](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/plots/plot_results.py) και ξαναπαρήγαγα το [02_overlap_and_128core_tradeoff.png](file:///home/evripidisnastou/Documents/University/parallel%20computing/knn-mpi/plots/02_overlap_and_128core_tradeoff.png) (128-Core Tradeoff αριστερά & Exposed Communication Wait vs. Pure Comm δεξιά).

---
