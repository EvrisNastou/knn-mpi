/* part_2.c -- Symmetric all-kNN in MPI: computes every pairwise distance
 * exactly once using p/2 ring shifts, updates top-K lists for all n points
 * locally, and merges via MPI_Reduce_scatter with a custom MPI_Op. */
#include "knn_common.h"
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

  /* Global top-K buffer (all n points), final local top-K, norms, BLAS tile */
  knn_list_t *all_knn = malloc(sizeof(knn_list_t) * n);
  knn_list_t *local_knn = malloc(sizeof(knn_list_t) * m);
  int *recvcounts = malloc(sizeof(int) * p);
  double *x_norm = malloc(sizeof(double) * m);
  double *y_norm_buf = malloc(sizeof(double) * max_m);
  double *D = malloc(sizeof(double) * args.tile * args.tile);
  double *y_thresh = malloc(sizeof(double) * args.tile);

  /* Double buffers for ring transfers (never overwrite X) */
  double *Y_buf0 = (p > 1) ? malloc(sizeof(double) * max_m * d) : NULL;
  double *Y_buf1 = (p > 1) ? malloc(sizeof(double) * max_m * d) : NULL;

  if (!all_knn || !local_knn || !recvcounts || !x_norm || !y_norm_buf ||
      !D || !y_thresh || (p > 1 && (!Y_buf0 || !Y_buf1))) {
    fprintf(stderr, "rank %d: out of memory\n", rank);
    MPI_Abort(MPI_COMM_WORLD, 4);
  }

  knn_list_init(all_knn, n);
  for (int r = 0; r < p; r++) {
    recvcounts[r] = (int)rank_count(n, p, r);
  }

  MPI_Datatype knn_type;
  MPI_Type_contiguous((int)sizeof(knn_list_t), MPI_BYTE, &knn_type);
  MPI_Type_commit(&knn_type);

  MPI_Op knn_op;
  MPI_Op_create(knn_mpi_merge_op, 1 /* commute */, &knn_op);

  int next = (rank + 1) % p;
  int prev = (rank - 1 + p) % p;

  /* Synchronize before starting the computation timer */
  MPI_Barrier(MPI_COMM_WORLD);
  double t_start = MPI_Wtime();
  double t_comp = 0.0;
  double t_wait = 0.0;
  double t_reduce = 0.0;

  if (args.mode != MODE_COMM_ONLY) {
    double tc0 = MPI_Wtime();
    compute_norms(X, m, d, x_norm);
    t_comp += MPI_Wtime() - tc0;
  }

  double *Y_calc = X;      /* Step 0 computes X against X (upper triangle) */
  double *Y_recv = Y_buf0; /* Step 0 receives step 1's block into Y_buf0 */

  /* Symmetric ring loop: p/2 + 1 computation phases, p/2 ring transfers */
  int steps = p / 2 + 1;
  for (int s = 0; s < steps; s++) {
    int cur_owner = (rank - s + p) % p;
    int64_t cur_first = rank_first(n, p, cur_owner);
    int64_t cur_m = rank_count(n, p, cur_owner);

    MPI_Request reqs[2];
    int has_comm = (s < steps - 1);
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
      if (s == 0) {
        /* Self block: upper triangle only, bidirectional update */
        update_knn_self_sym(X, x_norm, first, m, d, args.tile, D, y_thresh,
                            all_knn + first);
      } else if ((p % 2 == 0) && (s == p / 2)) {
        /* Final step for even p: split the lower-rank block 50-50 across
         * the opposite pair (r, r + p/2) so every pair is computed once. */
        if (rank < p / 2) {
          int64_t half_x = m / 2;
          compute_norms(Y_calc, cur_m, d, y_norm_buf);
          update_knn_block_bidir(X, x_norm, first, half_x,
                                 Y_calc, y_norm_buf, cur_first, cur_m,
                                 d, args.tile, args.tile, D, y_thresh,
                                 all_knn + first, all_knn + cur_first);
        } else {
          int64_t half_y = cur_m / 2;
          int64_t rem_y = cur_m - half_y;
          compute_norms(Y_calc + half_y * d, rem_y, d, y_norm_buf);
          update_knn_block_bidir(X, x_norm, first, m,
                                 Y_calc + half_y * d, y_norm_buf,
                                 cur_first + half_y, rem_y,
                                 d, args.tile, args.tile, D, y_thresh,
                                 all_knn + first, all_knn + cur_first + half_y);
        }
      } else {
        /* Intermediate off-diagonal block: full X x Y, bidirectional update */
        compute_norms(Y_calc, cur_m, d, y_norm_buf);
        update_knn_block_bidir(X, x_norm, first, m,
                               Y_calc, y_norm_buf, cur_first, cur_m,
                               d, args.tile, args.tile, D, y_thresh,
                               all_knn + first, all_knn + cur_first);
      }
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

  /* Final reduction: merge all partial top-K lists and scatter each rank's share */
  {
    double tr0 = MPI_Wtime();
    if (p > 1) {
      MPI_Reduce_scatter(all_knn, local_knn, recvcounts, knn_type, knn_op,
                         MPI_COMM_WORLD);
    } else {
      memcpy(local_knn, all_knn, sizeof(knn_list_t) * m);
    }
    t_reduce = MPI_Wtime() - tr0;
  }

  if (args.mode != MODE_COMM_ONLY) {
    double tc0 = MPI_Wtime();
    for (int64_t i = 0; i < m; i++) {
      knn_sqrt_dists(local_knn[i].dist, KNN_K);
    }
    t_comp += MPI_Wtime() - tc0;
  }

  double t_local_total = MPI_Wtime() - t_start;
  knn_report_times(2, &args, n, d, p, provided, rank,
                   t_local_total, t_comp, t_wait, t_reduce);

  if (args.out && args.mode != MODE_COMM_ONLY) {
    int64_t *local_idx = malloc(sizeof(int64_t) * m * KNN_K);
    double *local_dist = malloc(sizeof(double) * m * KNN_K);
    if (!local_idx || !local_dist) {
      fprintf(stderr, "rank %d: out of memory for output unpack\n", rank);
      MPI_Abort(MPI_COMM_WORLD, 5);
    }
    for (int64_t i = 0; i < m; i++) {
      memcpy(local_idx + i * KNN_K, local_knn[i].idx, sizeof(int64_t) * KNN_K);
      memcpy(local_dist + i * KNN_K, local_knn[i].dist, sizeof(double) * KNN_K);
    }
    knn_gather_and_write(args.out, n, m, rank, p, local_idx, local_dist);
    free(local_dist);
    free(local_idx);
  }

  MPI_Op_free(&knn_op);
  MPI_Type_free(&knn_type);

  free(Y_buf0);
  free(Y_buf1);
  free(y_thresh);
  free(D);
  free(y_norm_buf);
  free(x_norm);
  free(recvcounts);
  free(local_knn);
  free(all_knn);
  free(X);

  MPI_Finalize();
  return 0;
}
