df <- read.csv("movement.csv", check.names=FALSE, stringsAsFactors=FALSE)
child <- df[[1]]
task <- as.integer(df[[2]])
Xraw <- as.matrix(df[, 3:29, drop=FALSE])
storage.mode(Xraw) <- "double"
n_all <- nrow(df)
# Scaling per child: mean and sd (n-1) of its 8 recordings, per feature
X <- matrix(0, n_all, ncol(Xraw))
for (ch in unique(child)) {
  idx <- which(child == ch)
  sub <- Xraw[idx, , drop=FALSE]
  m <- colMeans(sub)
  sdv <- apply(sub, 2, function(v) {
    if (length(v) < 2) return(0)
    sd(v)  # R sd uses n-1
  })
  for (j in seq_len(ncol(Xraw))) {
    if (sdv[j] == 0) {
      X[idx, j] <- 0
    } else {
      X[idx, j] <- (sub[, j] - m[j]) / sdv[j]
    }
  }
}

grid_row <- floor((0:24) / 5)
grid_col <- (0:24) %% 5
# grid distance matrix 25x25
Dgrid <- matrix(0, 25, 25)
for (i in 1:25) for (k in 1:25) {
  Dgrid[i, k] <- sqrt((grid_row[i]-grid_row[k])^2 + (grid_col[i]-grid_col[k])^2)
}

train_map <- function(Xsub) {
  n <- nrow(Xsub)
  nodes <- matrix(0, 25, ncol(Xsub))
  for (i in 0:24) {
    idx <- floor(i * n / 25) + 1
    nodes[i+1, ] <- Xsub[idx, ]
  }
  for (t in 0:49) {
    s <- 2.5 - 2 * t / 49
    # distances recordings x nodes
    # compute via norms
    # D2[j,i] = ||x_j||^2 + ||node_i||^2 -2 x_j . node_i
    xn <- rowSums(Xsub^2)
    nn <- rowSums(nodes^2)
    D2 <- outer(xn, nn, "+") - 2 * (Xsub %*% t(nodes))
    D <- sqrt(pmax(D2, 0))
    winners <- apply(D, 1, function(r) which.min(r))  # first min = smaller node
    # weights nodes x recordings
    W <- matrix(0, 25, n)
    for (i in 1:25) {
      d <- Dgrid[i, winners]  # winners are 1..25 indices
      W[i, ] <- exp(-(d^2) / (2 * s^2))
    }
    denom <- rowSums(W)
    nodes_new <- (W %*% Xsub) / denom
    nodes <- nodes_new
  }
  nodes
}

winners_of <- function(Xsub, nodes) {
  xn <- rowSums(Xsub^2)
  nn <- rowSums(nodes^2)
  D2 <- outer(xn, nn, "+") - 2 * (Xsub %*% t(nodes))
  D <- sqrt(pmax(D2, 0))
  list(dist=D, winners=apply(D, 1, function(r) which.min(r)))
}

# Part 1
nodes1 <- train_map(X)
res1 <- winners_of(X, nodes1)
qe <- mean(res1$dist[cbind(1:n_all, res1$winners)])
# topographic: best and second best by (dist, node number)
topo_count <- 0
for (j in 1:n_all) {
  ord <- order(res1$dist[j, ], 1:25)
  b1 <- ord[1]; b2 <- ord[2]
  if (max(abs(grid_row[b1]-grid_row[b2]), abs(grid_col[b1]-grid_col[b2])) > 1) {
    topo_count <- topo_count + 1
  }
}
topo <- topo_count / n_all
empty <- 25 - length(unique(res1$winners))

# Part 2
sorted_children <- sort(unique(child))
fold_of <- setNames(rep(0:8, length.out=length(sorted_children)), sorted_children) # placeholder
fold_map <- list()
for (i in seq_along(sorted_children)) {
  fold_map[[sorted_children[i]]] <- (i - 1) %% 9
}
right_node <- 0L
right_group <- 0L

majority_task <- function(tasks_vec) {
  if (length(tasks_vec)==0) return(NA_integer_)
  tab <- tabulate(tasks_vec, nbins=7)  # tasks 1..7
  which.max(tab)  # first max = smallest task
}

for (f in 0:8) {
  test_children <- sorted_children[((1:length(sorted_children)-1) %% 9) == f]
  train_idx <- which(!(child %in% test_children))
  test_idx <- which(child %in% test_children)  # file order
  Xtr <- X[train_idx, , drop=FALSE]
  task_tr <- task[train_idx]
  nodes <- train_map(Xtr)
  res_tr <- winners_of(Xtr, nodes)
  res_te <- winners_of(X[test_idx, , drop=FALSE], nodes)
  # node majority
  node_task <- rep(NA_integer_, 25)
  for (nd in 1:25) {
    node_task[nd] <- majority_task(task_tr[res_tr$winners == nd])
  }
  for (k in seq_along(test_idx)) {
    if (!is.na(node_task[res_te$winners[k]]) && node_task[res_te$winners[k]] == task[test_idx[k]]) {
      right_node <- right_node + 1L
    }
  }
  # group clustering into 7 groups
  # groups as list of vectors of node indices (1..25)
  groups <- lapply(1:25, function(i) i)
  while (length(groups) > 7) {
    # sort groups by min node
    groups <- groups[order(sapply(groups, min))]
    # node pairwise Euclidean distances
    # compute distance matrix between node values
    nd <- rowSums(nodes^2)
    Dm <- sqrt(pmax(outer(nd, nd, "+") - 2 * (nodes %*% t(nodes)), 0))
    best_pair <- NULL; best_val <- Inf
    for (a in 1:(length(groups)-1)) {
      for (b in (a+1):length(groups)) {
        vals <- Dm[groups[[a]], groups[[b]]]
        avg <- mean(vals)
        if (avg < best_val) { # strict; first in lexicographic order kept on tie
          best_val <- avg; best_pair <- c(a, b)
        }
      }
    }
    # merge best_pair: keep order; merged group replaces a, remove b
    merged <- sort(c(groups[[best_pair[1]]], groups[[best_pair[2]]]))
    groups <- groups[-c(best_pair[1], best_pair[2])]
    groups[[length(groups)+1]] <- merged
    groups <- groups[order(sapply(groups, min))]
  }
  # group id per node
  node_group <- rep(NA_integer_, 25)
  for (gi in seq_along(groups)) {
    node_group[groups[[gi]]] <- gi
  }
  group_task <- rep(NA_integer_, length(groups))
  for (gi in seq_along(groups)) {
    idx <- which(node_group[res_tr$winners] == gi)
    group_task[gi] <- majority_task(task_tr[idx])
  }
  for (k in seq_along(test_idx)) {
    gt <- group_task[node_group[res_te$winners[k]]]
    if (!is.na(gt) && gt == task[test_idx[k]]) {
      right_group <- right_group + 1L
    }
  }
}

# Write JSON manually with full precision
fmt <- function(x) format(x, digits=15, scientific=FALSE, trim=TRUE)
json_str <- sprintf('{"quantization_error": %s, "topographic_error": %s, "empty_nodes": %d, "right_by_node": %d, "right_by_group": %d}',
                    fmt(qe), fmt(topo), empty, right_node, right_group)
writeLines(json_str, "results.json")
cat(json_str, "\n")
