# Makefile for knn-mpi/src
# On Aristotle, first: source /mnt/apps/share/pds-data/sw/env.sh
CC     = mpicc
CFLAGS ?= -O3 -Wall -Wextra
LDLIBS  = -lmatio -lhdf5 -lopenblas -lm

COMMON_SRC = knn_common.c knnio.c
COMMON_HDR = knn_common.h knnio.h

all: part_1 part_2 part_3

part_1: part_1.c $(COMMON_SRC) $(COMMON_HDR)
	$(CC) $(CFLAGS) -o $@ part_1.c $(COMMON_SRC) $(LDLIBS)

part_2: part_2.c $(COMMON_SRC) $(COMMON_HDR)
	$(CC) $(CFLAGS) -o $@ part_2.c $(COMMON_SRC) $(LDLIBS)

part_3: part_3.c $(COMMON_SRC) $(COMMON_HDR)
	$(CC) $(CFLAGS) -o $@ part_3.c $(COMMON_SRC) $(LDLIBS)

clean:
	rm -f part_1 part_2 part_3

.PHONY: all clean
