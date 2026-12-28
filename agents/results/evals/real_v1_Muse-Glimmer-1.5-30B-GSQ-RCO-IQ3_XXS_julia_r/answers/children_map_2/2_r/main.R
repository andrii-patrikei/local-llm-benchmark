#!/usr/bin/env Rscript
# Read CSV respecting RFC4180 (R read.csv handles quotes)
df <- read.csv("movement.csv", stringsAsFactors=FALSE, check.names=FALSE)
child <- df[[1]]
task <- as.integer(df[[2]])
Xraw <- as.matrix(df[, 3:ncol(df), drop=FALSE])
storage.mode(Xraw) <- "numeric"
n_all <- nrow(Xraw)
p <- ncol(Xraw)

# Per-child scaling using all 8 recordings of that child (n-1 sd)
X <- matrix(0, n_all, p)
for (ch in unique(child)) {
  idx <- which(child == ch)
  sub <- Xraw[idx, , drop=FALSE]
  m <- colMeans(sub)
  # sd with n-1: R sd() uses n-1
  s <- apply(sub, 2, sd)
  # apply sd on 8 rows
  for (j in 1:p) {
    if (s[j] == 0) {
      X[idx, j] <- 0
    } else {
      X[idx, j] <- (sub[, j] - m[j]) / s[j]
    }
  }
}

# grid coords
rows <- rep(0:4, each=5)  # node i = 5*row + col, i 0..24 in order
cols <- rep(0:4, times=5)
# Actually rep(0:4, each=5) gives rows 0,0,0,0,0,1,... correct
# cols rep(0:4, times=5) gives 0,1,2,3,4,0,...

grid_dist <- matrix(0, 25, 25)
for (a in 1:25) for (b in 1:25) {
  grid_dist[a,b] <- sqrt((rows[a]-rows[b])^2 + (cols[a]-cols[b])^2)
}

# function to compute distances from recordings (n x p) to nodes (25 x p)
# returns n x 25 Euclidean distances
dist_mat <- function(Xsub, nodes) {
  # use formula
  # ||x||^2 + ||node||^2 -2 x.node
  xn <- rowSums(Xsub^2)
  nn <- rowSums(nodes^2)
  d2 <- outer(xn, nn, "+") - 2 * (Xsub %*% t(nodes))
  # numerical: clip negatives
  d2[d2 < 0] <- 0
  sqrt(d2)
}

train_som <- function(Xsub) {
  n <- nrow(Xsub)
  nodes <- matrix(0, 25, p)
  for (i in 0:24) {
    idx0 <- floor(i * n / 25)  # 0-based recording number
    nodes[i+1, ] <- Xsub[idx0 + 1, ]
  }
  for (t in 0:49) {
    s <- 2.5 - 2 * t / 49
    D <- dist_mat(Xsub, nodes)
    winners <- apply(D, 1, function(r) which.min(r))  # which.min returns first (smallest node) on tie
    # aggregate by winner
    agg_sum <- matrix(0, 25, p)
    agg_cnt <- numeric(25)
    for (k in 1:25) {
      sel <- winners == k
      if (any(sel)) {
        agg_sum[k, ] <- colSums(Xsub[sel, , drop=FALSE])
        agg_cnt[k] <- sum(sel)
      }
    }
    # weights W[i,k] = exp(-grid_dist[i,k]^2 / (2 s^2))
    W <- exp(-(grid_dist^2) / (2 * s^2))
    new_nodes <- matrix(0, 25, p)
    for (i in 1:25) {
      w <- W[i, ]  # per winner k
      denom <- sum(w * agg_cnt)
      # denom >0 because weights >0 and some agg_cnt >0
      new_nodes[i, ] <- as.numeric(w %*% agg_sum) / denom
    }
    nodes <- new_nodes
  }
  nodes
}

winners_of <- function(Xsub, nodes) {
  D <- dist_mat(Xsub, nodes)
  list(D=D, winners=apply(D, 1, function(r) which.min(r)))
}

# Part 1
nodes1 <- train_som(X)
res1 <- winners_of(X, nodes1)
quant1 <- mean(res1$D[cbind(1:n_all, res1$winners)])
# second best
topo_err <- 0
for (r in 1:n_all) {
  ord <- order(res1$D[r, ], seq_len(25))  # order by dist then node number (node index 1-based corresponds)
  b1 <- ord[1]; b2 <- ord[2]
  if (max(abs(rows[b1]-rows[b2]), abs(cols[b1]-cols[b2])) > 1) topo_err <- topo_err + 1
}
topo_err <- topo_err / n_all
empty_nodes <- sum(tabulate(res1$winners, nbins=25) == 0)

# Part 2 folds
children_sorted <- sort(unique(child))  # lexicographic; ASCII names
# R sort uses locale; set to C? Use sort with method? names likely sXX
# To be safe, sort by Unicode code point using order on raw bytes via C locale:
# Use `sort` after setting Sys.setlocale? Instead use xt? Keep sort; check names.
fold_of_child <- setNames(rep(0:8, length.out=length(children_sorted)), children_sorted)
# Actually i mod 9 for i 0-based position
fold_of_child <- sapply(children_sorted, function(ch) {
  idx <- match(ch, children_sorted) - 1
  idx %% 9
})
names(fold_of_child) <- children_sorted

fold0_q <- NA
right_by_node <- 0
right_by_group <- 0

# helper: most frequent task with tie smallest
mode_task <- function(tasks) {
  if (length(tasks)==0) return(NA_integer_)
  cnt <- tabulate(tasks, nbins=7)
  which.max(cnt)  # first max = smallest task
}

for (f in 0:8) {
  train_idx <- which(!(child %in% children_sorted[seq_len(length(children_sorted))[((seq_len(length(children_sorted))-1) %% 9) == f]]))
  # Simpler: fold assignment per recording
  # recompute below
  rec_fold <- sapply(child, function(ch) fold_of_child[[ch]])
  train_idx <- which(rec_fold != f)
  test_idx <- which(rec_fold == f)
  Xtr <- X[train_idx, , drop=FALSE]
  task_tr <- task[train_idx]
  nodes <- train_som(Xtr)
  if (f == 0) {
    rtr <- winners_of(Xtr, nodes)
    fold0_q <- mean(rtr$D[cbind(seq_len(length(train_idx)), rtr$winners)])
  }
  # training winners
  rtr <- winners_of(Xtr, nodes)
  win_tr <- rtr$winners
  # node labels
  node_label <- integer(25)
  for (k in 1:25) {
    node_label[k] <- mode_task(task_tr[win_tr == k])
  }
  # test winners
  rte <- winners_of(X[test_idx, , drop=FALSE], nodes)
  win_te <- rte$winners
  task_te <- task[test_idx]
  for (ii in seq_along(win_te)) {
    lab <- node_label[win_te[ii]]
    if (!is.na(lab) && lab == task_te[ii]) right_by_node <- right_by_node + 1
  }
  # Grouping: hierarchical average linkage on node values
  # pairwise Euclidean distances between nodes
  Dnode <- dist_mat(nodes, nodes)  # 25x25, symmetric
  groups <- lapply(1:25, function(k) k)  # list of vectors of node indices (1-based)
  # 18 joins
  for (join in 1:18) {
    best <- Inf
    best_pair <- NULL
    # iterate pairs in order? Need tie-break: smallest smallest-node first, then smallest smallest-node of other.
    # Evaluate all pairs, choose by (avg, min1, min2)
    ng <- length(groups)
    for (a in 1:(ng-1)) for (b in (a+1):ng) {
      # compute mean distance over pairs
      vals <- c()
      for (x in groups[[a]]) for (y in groups[[b]]) vals <- c(vals, Dnode[x, y])
      avg <- mean(vals)
      m1 <- min(groups[[a]]); m2 <- min(groups[[b]])
      # order pair by min: first smaller min
      if (m1 > m2) { tmp <- m1; m1 <- m2; m2 <- tmp }
      if (avg < best - 0 || (avg == best && (m1 < best_pair[[1]] || (m1 == best_pair[[1]] && m2 < best_pair[[2]])))) {
        # careful: first iteration best_pair null
        if (is.null(best_pair) || avg < best || (avg == best && (m1 < best_pair[[1]] || (m1 == best_pair[[1]] && m2 < best_pair[[2]])))) {
          best <- avg; best_pair <- list(m1, m2, a, b)
        }
      }
    }
    # merge groups best_pair a,b
    a <- best_pair[[3]]; b <- best_pair[[4]]
    groups[[a]] <- c(groups[[a]], groups[[b]])
    groups <- groups[-b]
  }
  # group labels
  group_label <- list()
  # map node -> group index
  node_to_group <- integer(25)
  for (gi in seq_along(groups)) {
    for (nd in groups[[gi]]) node_to_group[nd] <- gi
  }
  for (gi in seq_along(groups)) {
    labs <- task_tr[win_tr %in% groups[[gi]]]
    group_label[[gi]] <- mode_task(labs)
  }
  for (ii in seq_along(win_te)) {
    gi <- node_to_group[win_te[ii]]
    lab <- group_label[[gi]]
    if (!is.na(lab) && lab == task_te[ii]) right_by_group <- right_by_group + 1
  }
}

# Write results.json
# Use sprintf with full precision (17 significant digits)
fmt <- function(x) sprintf("%.17g", x)
json <- sprintf('{\n  "quantization_error": %s,\n  "topographic_error": %s,\n  "empty_nodes": %d,\n  "fold0_quantization_error": %s,\n  "right_by_node": %d,\n  "right_by_group": %d\n}',
  fmt(quant1), fmt(topo_err), empty_nodes, fmt(fold0_q), right_by_node, right_by_group)
writeLines(json, "results.json")
cat(json, "\n")
