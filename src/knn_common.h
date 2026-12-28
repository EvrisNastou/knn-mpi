/* knn_common.h -- Shared utilities and computational kernels for all-kNN (MPI).
 *
 * Includes:
 *   - Data distribution helpers (rank_first, rank_count)
 *   - CLI argument parsing & dataset loading (knn_parse_args, knn_load_data)
 *   - Distance computation kernels (compute_norms, update_knn_block, knn_sqrt_dists)
 *   - Timing / CSV reporting (knn_report_times)
 *   - Result gathering & .mat output (knn_gather_and_write)
 */
#ifndef HW2_KNN_COMMON_H
#define HW2_KNN_COMMON_H

#include <mpi.h>
#include <stdint.h>

#define KNN_K 10
#define DEFAULT_TILE 256
#define MAX_TILE 8192  /* cap tile buffer D at 512 MB to prevent accidental OOM */

/* Top-K neighbor list for a single point (used in Part 2 & Part 3) */
typedef struct {
  double dist[KNN_K];
  int64_t idx[KNN_K];
} knn_list_t;

/* Execution modes for Part 1 overlap measurements */
enum run_mode {
  MODE_OVERLAP = 0,     /* non-blocking MPI_Irecv/Isend overlapped with BLAS */
  MODE_NO_OVERLAP = 1,  /* compute first, then blocking MPI_Sendrecv */
  MODE_COMM_ONLY = 2    /* ring communication only (measures pure T_comm) */
};

/* Parsed command-line arguments */
struct knn_args {
  const char *data;     /* path to .mat file, or "personal" */
  uint64_t aem;         /* student ID seed (used when is_personal == 1) */
  int is_personal;      /* 1 if personal dataset, 0 if .mat file */
  const char *out;      /* optional output .mat path (-o), or NULL */
  int64_t tile;         /* tile size for tiled dgemm (-t), default 1024 */
  enum run_mode mode;   /* overlap / no-overlap / comm-only */
};

/* Global starting point index for process r out of p */
static inline int64_t rank_first(int64_t n, int p, int r) {
  return n * r / p;
}

/* Number of points owned by process r out of p */
static inline int64_t rank_count(int64_t n, int p, int r) {
  return n * (r + 1) / p - n * r / p;
}

/* Human-readable mode name ("overlap", "no-overlap", "comm-only") */
const char *knn_mode_name(enum run_mode mode);

/* Parse CLI arguments into *args; aborts MPI on invalid usage */
void knn_parse_args(int argc, char **argv, int rank, struct knn_args *args);

/* Load this rank's share of X (from personal_share or read_share); aborts on error */
void knn_load_data(const struct knn_args *args, int rank, int p,
                   int64_t *n, int64_t *d, int64_t *first, int64_t *m,
                   double **X);

/* Compute squared Euclidean norms ||pts[i]||^2 for m points in R^d */
void compute_norms(const double *pts, int64_t m, int64_t d, double *norms);

/* Compute squared distances between X (mx points) and Y (my points) using
 * tiled BLAS dgemm and update the sorted top-K neighbors for each point in X. */
void update_knn_block(const double *X, const double *x_norm,
                      int64_t x_first, int64_t mx,
                      const double *Y, const double *y_norm,
                      int64_t y_first, int64_t my,
                      int64_t d, int64_t tile_x, int64_t tile_y,
                      double *D, int64_t *best_idx, double *best_dist);

/* Initialize an array of count knn_list_t entries to (INFINITY, -1) */
void knn_list_init(knn_list_t *lists, int64_t count);

/* Symmetric self-block kernel (X vs X): computes only the upper triangle
 * (j > i) and updates both i and j in x_knn.
 * y_thresh is a caller-provided scratch buffer of at least tile doubles. */
void update_knn_self_sym(const double *X, const double *x_norm,
                         int64_t x_first, int64_t mx,
                         int64_t d, int64_t tile,
                         double *D, double *y_thresh, knn_list_t *x_knn);

/* Bidirectional off-diagonal block kernel (X vs Y, disjoint blocks):
 * computes each distance once and updates both x_knn and y_knn.
 * y_thresh is a caller-provided scratch buffer of at least tile_y doubles. */
void update_knn_block_bidir(const double *X, const double *x_norm,
                            int64_t x_first, int64_t mx,
                            const double *Y, const double *y_norm,
                            int64_t y_first, int64_t my,
                            int64_t d, int64_t tile_x, int64_t tile_y,
                            double *D, double *y_thresh,
                            knn_list_t *x_knn, knn_list_t *y_knn);

/* MPI_User_function for merging sorted knn_list_t top-K lists */
void knn_mpi_merge_op(void *invec, void *inoutvec, int *len,
                      MPI_Datatype *datatype);

/* Replace count squared distances in-place with their square roots */
void knn_sqrt_dists(double *dists, int64_t count);

/* Reduce and print timing summary + CSV line on rank 0 */
void knn_report_times(int part, const struct knn_args *args,
                      int64_t n, int64_t d, int p, int provided, int rank,
                      double t_local_total, double t_comp, double t_wait,
                      double t_reduce);

/* Gather local top-K results to rank 0 via MPI_Gatherv and write out.mat */
void knn_gather_and_write(const char *out, int64_t n, int64_t m,
                          int rank, int p,
                          const int64_t *local_idx, const double *local_dist);

#endif
