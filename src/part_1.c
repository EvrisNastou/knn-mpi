/* part_1.c -- Brute-force all-kNN in MPI with ring communication and
 * computation/communication overlap (double buffering + progress thread). */
#include "knn_common.h"
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
  int provided, rank, p; /* MPI's progress thread needs MPI_THREAD_MULTIPLE */
  MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &p);

  struct knn_args args;
  knn_parse_args(argc, argv, rank, &args);

  int64_t n, d, first, m;
  double *X = NULL;
  knn_load_data(&args, rank, p, &n, &d, &first, &m, &X);

  /* Maximum points held by any process (n may not be divisible by p) */
  int64_t max_m = (n + p - 1) / p;

  /* Local top-K buffers and reusable BLAS tile buffer */
  int64_t *local_idx = malloc(sizeof(int64_t) * m * KNN_K);
  double *local_dist = malloc(sizeof(double) * m * KNN_K);
  double *x_norm = malloc(sizeof(double) * m);
  double *y_norm_buf = malloc(sizeof(double) * max_m);
  double *D = malloc(sizeof(double) * args.tile * args.tile);

  /* Double buffers for ring transfers (never overwrite X) */
  double *Y_buf0 = (p > 1) ? malloc(sizeof(double) * max_m * d) : NULL;
  double *Y_buf1 = (p > 1) ? malloc(sizeof(double) * max_m * d) : NULL;

  if (!local_idx || !local_dist || !x_norm || !y_norm_buf || !D ||
      (p > 1 && (!Y_buf0 || !Y_buf1))) {
    fprintf(stderr, "rank %d: out of memory\n", rank);
    MPI_Abort(MPI_COMM_WORLD, 4);
  }

  for (int64_t i = 0; i < m * KNN_K; i++) {
    local_dist[i] = INFINITY;
    local_idx[i] = -1;
  }

  int next = (rank + 1) % p;
  int prev = (rank - 1 + p) % p;

  /* Synchronize before starting the computation timer */
  MPI_Barrier(MPI_COMM_WORLD);
  double t_start = MPI_Wtime();
  double t_comp = 0.0;
  double t_wait = 0.0;

  if (args.mode != MODE_COMM_ONLY) {
    double tc0 = MPI_Wtime();
    compute_norms(X, m, d, x_norm);
    t_comp += MPI_Wtime() - tc0;
  }

  double *Y_calc = X;      /* Step 0 computes X against X */
  double *Y_recv = Y_buf0; /* Step 0 receives step 1's block into Y_buf0 */

  /* Ring loop: p computation phases, p - 1 communication transfers */
  for (int s = 0; s < p; s++) {
    int cur_owner = (rank - s + p) % p;
    int64_t cur_first = rank_first(n, p, cur_owner);
    int64_t cur_m = rank_count(n, p, cur_owner);

  
    MPI_Request reqs[2];
    int has_comm = (s < p - 1);
    int next_owner = (rank - (s + 1) + p) % p;
    int64_t next_m = has_comm ? rank_count(n, p, next_owner) : 0;

    /* Overlap mode: post non-blocking receive & send BEFORE computing */
    if (has_comm && args.mode == MODE_OVERLAP) {
      MPI_Irecv(Y_recv, (int)(next_m * d), MPI_DOUBLE, prev, s,
                MPI_COMM_WORLD, &reqs[0]);
      MPI_Isend(Y_calc, (int)(cur_m * d), MPI_DOUBLE, next, s,
                MPI_COMM_WORLD, &reqs[1]);
    }

    /* Local computation (skipped in --comm-only) */
    if (args.mode != MODE_COMM_ONLY) {
      double tc0 = MPI_Wtime();
      const double *cur_y_norm = x_norm;
      if (s > 0) {
        compute_norms(Y_calc, cur_m, d, y_norm_buf);
        cur_y_norm = y_norm_buf;
      }
      update_knn_block(X, x_norm, first, m, Y_calc, cur_y_norm, cur_first,
                       cur_m, d, args.tile, args.tile, D, local_idx, local_dist);
      t_comp += MPI_Wtime() - tc0;
    }

    /* Finish / perform communication, then swap buffers */
    if (has_comm) {
      double tw0 = MPI_Wtime();
      if (args.mode == MODE_OVERLAP) {
        MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);
      } else {
        MPI_Sendrecv(Y_calc, (int)(cur_m * d), MPI_DOUBLE, next, s,
                     Y_recv, (int)(next_m * d), MPI_DOUBLE, prev, s,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      }
      t_wait += MPI_Wtime() - tw0;

      if (s == 0) {
        Y_calc = Y_buf0;
        Y_recv = Y_buf1;
      } else {
        double *tmp = Y_calc;
        Y_calc = Y_recv;
        Y_recv = tmp;
      }
    }
  }

  if (args.mode != MODE_COMM_ONLY) {
    double tc0 = MPI_Wtime();
    knn_sqrt_dists(local_dist, m * KNN_K);
    t_comp += MPI_Wtime() - tc0;
  }

  double t_local_total = MPI_Wtime() - t_start;
  knn_report_times(1, &args, n, d, p, provided, rank,
                   t_local_total, t_comp, t_wait, 0.0);

  if (args.out && args.mode != MODE_COMM_ONLY) {
    knn_gather_and_write(args.out, n, m, rank, p, local_idx, local_dist);
  }

  free(Y_buf0);
  free(Y_buf1);
  free(D);
  free(y_norm_buf);
  free(x_norm);
  free(local_dist);
  free(local_idx);
  free(X);

  MPI_Finalize();
  return 0;
}
