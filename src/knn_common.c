/* knn_common.c -- Implementations of shared kNN kernels and MPI utilities. */
#include "knn_common.h"
#include "knnio.h"
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if __has_include(<cblas.h>)
  #include <cblas.h>
#elif __has_include(<openblas/cblas.h>) 
  #include <openblas/cblas.h>
#else
  #include <cblas.h>
#endif

const char *knn_mode_name(enum run_mode mode) {
  switch (mode) {
    case MODE_OVERLAP:    return "overlap";
    case MODE_NO_OVERLAP: return "no-overlap";
    case MODE_COMM_ONLY:  return "comm-only";
  }
  return "unknown";
}

static void print_usage(const char *prog) {
  fprintf(stderr,
          "usage: %s (file.mat | personal AEM) [-o out.mat] [-t tile] "
          "[--no-overlap | --comm-only]\n",
          prog);
}

void knn_parse_args(int argc, char **argv, int rank, struct knn_args *args) {
  args->data = NULL;
  args->aem = 0;
  args->is_personal = 0;
  args->out = NULL;
  args->tile = DEFAULT_TILE;
  args->mode = MODE_OVERLAP;

  const char *pos[4];
  int npos = 0;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-o") && i + 1 < argc) {
      args->out = argv[++i];
    } else if (!strcmp(argv[i], "-t") && i + 1 < argc) {
      args->tile = strtoll(argv[++i], NULL, 10);
      if (args->tile <= 0 || args->tile > MAX_TILE) {
        if (!rank) {
          fprintf(stderr, "error: tile size must be in [1, %d] (got %lld)\n",
                  MAX_TILE, (long long)args->tile);
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
      }
    } else if (!strcmp(argv[i], "--no-overlap")) {
      args->mode = MODE_NO_OVERLAP;
    } else if (!strcmp(argv[i], "--comm-only")) {
      args->mode = MODE_COMM_ONLY;
    } else if (argv[i][0] == '-') {
      if (!rank) {
        fprintf(stderr, "unknown option: %s\n", argv[i]);
        print_usage(argv[0]);
      }
      MPI_Abort(MPI_COMM_WORLD, 1);
    } else if (npos < 4) {
      pos[npos++] = argv[i];
    }
  }

  if (npos < 1) {
    if (!rank) print_usage(argv[0]);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }

  args->data = pos[0];
  if (!strcmp(pos[0], "personal")) {
    if (npos < 2) {
      if (!rank) print_usage(argv[0]);
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    args->is_personal = 1;
    args->aem = strtoull(pos[1], NULL, 10);
  }
}

void knn_load_data(const struct knn_args *args, int rank, int p,
                   int64_t *n, int64_t *d, int64_t *first, int64_t *m,
                   double **X) {
  if (args->is_personal) {
    *n = 1 << 19;
    *d = 64;
    *first = rank_first(*n, p, rank);
    *m = rank_count(*n, p, rank);
    *X = personal_share(args->aem, *n, *d, *first, *m);
    if (!*X) {
      fprintf(stderr, "rank %d: out of memory in personal_share\n", rank);
      MPI_Abort(MPI_COMM_WORLD, 2);
    }
  } else if (read_share(args->data, rank, p, n, d, first, m, X)) {
    MPI_Abort(MPI_COMM_WORLD, 2);
  }

  if (*n <= KNN_K) {
    if (!rank)
      fprintf(stderr, "error: need n > %d (got n = %lld)\n", KNN_K, (long long)*n);
    MPI_Abort(MPI_COMM_WORLD, 3);
  }
}

void compute_norms(const double *pts, int64_t m, int64_t d, double *norms) {
  for (int64_t i = 0; i < m; i++) {
    const double *row = pts + i * d;
    double sum = 0.0;
    for (int64_t t = 0; t < d; t++) {
      sum += row[t] * row[t];
    }
    norms[i] = sum;
  }
}

void update_knn_block(const double *X, const double *x_norm,
                      int64_t x_first, int64_t mx,
                      const double *Y, const double *y_norm,
                      int64_t y_first, int64_t my,
                      int64_t d, int64_t tile_x, int64_t tile_y,
                      double *D, int64_t *best_idx, double *best_dist) {
  const int same_block = (x_first == y_first);

  for (int64_t i0 = 0; i0 < mx; i0 += tile_x) {
    int64_t bx = (i0 + tile_x <= mx) ? tile_x : (mx - i0);

    for (int64_t j0 = 0; j0 < my; j0 += tile_y) {
      int64_t by = (j0 + tile_y <= my) ? tile_y : (my - j0);

      /* D = -2 * X_sub * Y_sub^T  (dimensions: bx x by, row-major) */
      cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                  (int)bx, (int)by, (int)d,
                  -2.0, X + i0 * d, (int)d,
                  Y + j0 * d, (int)d,
                  0.0, D, (int)by);

      const double *yn = y_norm + j0;
      const int64_t y_base = y_first + j0;

      /* Update top-K for each query point in the X tile */
      for (int64_t ii = 0; ii < bx; ii++) {
        int64_t local_i = i0 + ii;
        double xi_norm = x_norm[local_i];

        double *d_row = D + ii * by;
        if (same_block && local_i >= j0 && local_i < j0 + by) {
          d_row[local_i - j0] = INFINITY; /* skip self without branching in jj loop */
        }

        double *kd = best_dist + local_i * KNN_K;
        int64_t *ki = best_idx + local_i * KNN_K;
        double thresh = kd[KNN_K - 1] - xi_norm;

        for (int64_t jj = 0; jj < by; jj++) {
          double partial = yn[jj] + d_row[jj];
          if (partial < thresh) {
            double sqdist = xi_norm + partial;
            if (sqdist < 0.0) sqdist = 0.0; /* guard floating-point rounding */

            /* Insertion into sorted top-K array (size KNN_K = 10) */
            int pos = KNN_K - 1;
            while (pos > 0 && sqdist < kd[pos - 1]) {
              kd[pos] = kd[pos - 1];
              ki[pos] = ki[pos - 1];
              pos--;
            }
            kd[pos] = sqdist;
            ki[pos] = y_base + jj;
            thresh = kd[KNN_K - 1] - xi_norm;
          }
        }
      }
    }
  }
}

void knn_list_init(knn_list_t *lists, int64_t count) {
  for (int64_t i = 0; i < count; i++) {
    for (int t = 0; t < KNN_K; t++) {
      lists[i].dist[t] = INFINITY;
      lists[i].idx[t] = -1;
    }
  }
}

static inline void knn_list_insert(knn_list_t *list, double sqdist, int64_t idx) {
  double *kd = list->dist;
  int64_t *ki = list->idx;
  int pos = KNN_K - 1;
  while (pos > 0 && sqdist < kd[pos - 1]) {
    kd[pos] = kd[pos - 1];
    ki[pos] = ki[pos - 1];
    pos--;
  }
  kd[pos] = sqdist;
  ki[pos] = idx;
}

void update_knn_self_sym(const double *X, const double *x_norm,
                         int64_t x_first, int64_t mx,
                         int64_t d, int64_t tile,
                         double *D, double *y_thresh, knn_list_t *x_knn) {
  for (int64_t i0 = 0; i0 < mx; i0 += tile) {
    int64_t bx = (i0 + tile <= mx) ? tile : (mx - i0);

    /* Only visit upper-triangular tiles (j0 >= i0) */
    for (int64_t j0 = i0; j0 < mx; j0 += tile) {
      int64_t by = (j0 + tile <= mx) ? tile : (mx - j0);

      const double *yn = x_norm + j0;
      const int64_t y_base = x_first + j0;

      /* Cache y thresholds in a contiguous L1-friendly array */
      for (int64_t jj = 0; jj < by; jj++) {
        y_thresh[jj] = x_knn[j0 + jj].dist[KNN_K - 1] - yn[jj];
      }

      if (j0 == i0) {
        /* Diagonal tile: D = -2 * X_i * X_i^T (upper triangle only via dsyrk) */
        cblas_dsyrk(CblasRowMajor, CblasUpper, CblasNoTrans,
                    (int)bx, (int)d,
                    -2.0, X + i0 * d, (int)d,
                    0.0, D, (int)bx);

        /* Strictly upper triangle (jj > ii) */
        for (int64_t ii = 0; ii < bx; ii++) {
          int64_t local_i = i0 + ii;
          int64_t global_i = x_first + local_i;
          double xi_norm = x_norm[local_i];
          double *d_row = D + ii * bx;
          double x_thresh = x_knn[local_i].dist[KNN_K - 1] - xi_norm;

          for (int64_t jj = ii + 1; jj < bx; jj++) {
            double d_ij = d_row[jj];
            double partial_x = yn[jj] + d_ij;
            if (partial_x < x_thresh) {
              double sqdist = xi_norm + partial_x;
              if (sqdist < 0.0) sqdist = 0.0;
              knn_list_insert(&x_knn[local_i], sqdist, y_base + jj);
              x_thresh = x_knn[local_i].dist[KNN_K - 1] - xi_norm;
            }
            if (xi_norm + d_ij < y_thresh[jj]) {
              double sqdist = xi_norm + partial_x;
              if (sqdist < 0.0) sqdist = 0.0;
              knn_list_insert(&x_knn[j0 + jj], sqdist, global_i);
              y_thresh[jj] = x_knn[j0 + jj].dist[KNN_K - 1] - yn[jj];
            }
          }
        }
      } else {
        /* Off-diagonal upper tile: D = -2 * X_i * X_j^T (full bx x by via dgemm) */
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (int)bx, (int)by, (int)d,
                    -2.0, X + i0 * d, (int)d,
                    X + j0 * d, (int)d,
                    0.0, D, (int)by);

        /* All pairs (ii, jj) */
        for (int64_t ii = 0; ii < bx; ii++) {
          int64_t local_i = i0 + ii;
          int64_t global_i = x_first + local_i;
          double xi_norm = x_norm[local_i];
          double *d_row = D + ii * by;
          double x_thresh = x_knn[local_i].dist[KNN_K - 1] - xi_norm;

          for (int64_t jj = 0; jj < by; jj++) {
            double d_ij = d_row[jj];
            double partial_x = yn[jj] + d_ij;
            if (partial_x < x_thresh) {
              double sqdist = xi_norm + partial_x;
              if (sqdist < 0.0) sqdist = 0.0;
              knn_list_insert(&x_knn[local_i], sqdist, y_base + jj);
              x_thresh = x_knn[local_i].dist[KNN_K - 1] - xi_norm;
            }
            if (xi_norm + d_ij < y_thresh[jj]) {
              double sqdist = xi_norm + partial_x;
              if (sqdist < 0.0) sqdist = 0.0;
              knn_list_insert(&x_knn[j0 + jj], sqdist, global_i);
              y_thresh[jj] = x_knn[j0 + jj].dist[KNN_K - 1] - yn[jj];
            }
          }
        }
      }
    }
  }
}

void update_knn_block_bidir(const double *X, const double *x_norm,
                            int64_t x_first, int64_t mx,
                            const double *Y, const double *y_norm,
                            int64_t y_first, int64_t my,
                            int64_t d, int64_t tile_x, int64_t tile_y,
                            double *D, double *y_thresh,
                            knn_list_t *x_knn, knn_list_t *y_knn) {
  if (mx <= 0 || my <= 0) return;

  for (int64_t i0 = 0; i0 < mx; i0 += tile_x) {
    int64_t bx = (i0 + tile_x <= mx) ? tile_x : (mx - i0);

    for (int64_t j0 = 0; j0 < my; j0 += tile_y) {
      int64_t by = (j0 + tile_y <= my) ? tile_y : (my - j0);

      /* D = -2 * X_sub * Y_sub^T  (bx x by, row-major) */
      cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                  (int)bx, (int)by, (int)d,
                  -2.0, X + i0 * d, (int)d,
                  Y + j0 * d, (int)d,
                  0.0, D, (int)by);

      const double *yn = y_norm + j0;
      const int64_t y_base = y_first + j0;

      for (int64_t jj = 0; jj < by; jj++) {
        y_thresh[jj] = y_knn[j0 + jj].dist[KNN_K - 1] - yn[jj];
      }

      for (int64_t ii = 0; ii < bx; ii++) {
        int64_t local_i = i0 + ii;
        int64_t global_i = x_first + local_i;
        double xi_norm = x_norm[local_i];
        double *d_row = D + ii * by;
        double x_thresh = x_knn[local_i].dist[KNN_K - 1] - xi_norm;

        for (int64_t jj = 0; jj < by; jj++) {
          double d_ij = d_row[jj];
          double partial_x = yn[jj] + d_ij;
          if (partial_x < x_thresh) {
            double sqdist = xi_norm + partial_x;
            if (sqdist < 0.0) sqdist = 0.0;
            knn_list_insert(&x_knn[local_i], sqdist, y_base + jj);
            x_thresh = x_knn[local_i].dist[KNN_K - 1] - xi_norm;
          }
          if (xi_norm + d_ij < y_thresh[jj]) {
            double sqdist = xi_norm + partial_x;
            if (sqdist < 0.0) sqdist = 0.0;
            knn_list_insert(&y_knn[j0 + jj], sqdist, global_i);
            y_thresh[jj] = y_knn[j0 + jj].dist[KNN_K - 1] - yn[jj];
          }
        }
      }
    }
  }
}

void knn_mpi_merge_op(void *invec, void *inoutvec, int *len,
                      MPI_Datatype *datatype) {
  (void)datatype;
  const knn_list_t *in = (const knn_list_t *)invec;
  knn_list_t *inout = (knn_list_t *)inoutvec;
  int count = *len;

  for (int e = 0; e < count; e++) {
    const knn_list_t *a = &in[e];
    knn_list_t *b = &inout[e];

    /* Fast paths: empty input or no element in a can improve b */
    if (a->idx[0] == -1) continue;
    if (b->idx[0] == -1) {
      *b = *a;
      continue;
    }
    if (a->dist[0] >= b->dist[KNN_K - 1]) continue;

    /* Standard O(K) merge of two sorted top-K lists */
    knn_list_t merged;
    int ia = 0, ib = 0;
    for (int t = 0; t < KNN_K; t++) {
      if (a->dist[ia] <= b->dist[ib]) {
        merged.dist[t] = a->dist[ia];
        merged.idx[t] = a->idx[ia];
        ia++;
      } else {
        merged.dist[t] = b->dist[ib];
        merged.idx[t] = b->idx[ib];
        ib++;
      }
    }
    *b = merged;
  }
}

void knn_sqrt_dists(double *dists, int64_t count) {
  for (int64_t i = 0; i < count; i++) {
    dists[i] = sqrt(dists[i]);
  }
}

/* Extract clean dataset name: strip directory path and trailing ".mat" */
static void knn_dataset_name(const char *path, char *buf, size_t buf_size) {
  const char *slash = strrchr(path, '/');
  const char *base = slash ? slash + 1 : path;
  size_t len = strlen(base);
  if (len > 4 && !strcmp(base + len - 4, ".mat")) {
    len -= 4;
  }
  if (len >= buf_size) len = buf_size - 1;
  memcpy(buf, base, len);
  buf[len] = '\0';
}

void knn_report_times(int part, const struct knn_args *args,
                      int64_t n, int64_t d, int p, int provided, int rank,
                      double t_local_total, double t_comp, double t_wait,
                      double t_reduce) {
  double max_total = 0.0, max_comp = 0.0, max_wait = 0.0, sum_wait = 0.0;
  double max_reduce = 0.0;
  MPI_Reduce(&t_local_total, &max_total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&t_comp, &max_comp, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&t_wait, &max_wait, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&t_wait, &sum_wait, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(&t_reduce, &max_reduce, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

  if (rank == 0) {
    const char *async_env = getenv("MPIR_CVAR_ASYNC_PROGRESS");
    int thread_on = (async_env && atoi(async_env) != 0) ? 1 : 0;
    const char *job_id = getenv("SLURM_JOB_ID");
    const char *step_id = getenv("SLURM_STEP_ID");

    char data_name[128];
    knn_dataset_name(args->data, data_name, sizeof(data_name));

    printf("part_%d [%s] | data=%s n=%lld d=%lld p=%d tile=%lld thread=%d (provided=%d)\n",
           part, knn_mode_name(args->mode), data_name,
           (long long)n, (long long)d, p, (long long)args->tile,
           thread_on, provided);
    printf("  total=%.4f s | max_comp=%.4f s | max_wait=%.4f s | max_reduce=%.4f s | avg_wait=%.4f s\n",
           max_total, max_comp, max_wait, max_reduce, sum_wait / p);
    printf("CSV: %s,%s,%s,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%s,%lld\n",
           job_id ? job_id : "local", step_id ? step_id : "0",
           data_name, part, p, thread_on, max_total, max_comp, max_wait,
           max_reduce, knn_mode_name(args->mode), (long long)args->tile);
  }
}

void knn_gather_and_write(const char *out, int64_t n, int64_t m,
                          int rank, int p,
                          const int64_t *local_idx, const double *local_dist) {
  int64_t *all_idx = NULL;
  double *all_dist = NULL;
  int *recvcounts = NULL;
  int *displs = NULL;

  if (rank == 0) {
    all_idx = malloc(sizeof(int64_t) * n * KNN_K);
    all_dist = malloc(sizeof(double) * n * KNN_K);
    recvcounts = malloc(sizeof(int) * p);
    displs = malloc(sizeof(int) * p);
    if (!all_idx || !all_dist || !recvcounts || !displs) {
      fprintf(stderr, "rank 0: out of memory for gather\n");
      MPI_Abort(MPI_COMM_WORLD, 5);
    }
    for (int r = 0; r < p; r++) {
      recvcounts[r] = (int)(rank_count(n, p, r) * KNN_K);
      displs[r] = (int)(rank_first(n, p, r) * KNN_K);
    }
  }

  MPI_Gatherv(local_idx, (int)(m * KNN_K), MPI_INT64_T,
              all_idx, recvcounts, displs, MPI_INT64_T,
              0, MPI_COMM_WORLD);
  MPI_Gatherv(local_dist, (int)(m * KNN_K), MPI_DOUBLE,
              all_dist, recvcounts, displs, MPI_DOUBLE,
              0, MPI_COMM_WORLD);

  if (rank == 0) {
    if (!write_knn(out, n, KNN_K, all_idx, all_dist))
      printf("  wrote %s\n", out);
    free(all_idx);
    free(all_dist);
    free(recvcounts);
    free(displs);
  }
}
