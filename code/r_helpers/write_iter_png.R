# write_iter_png.R
# Tested helper (written during review, not by the model) to save an integer
# iteration grid as a PNG from R without any full-size floating-point array.
#
# it    : integer vector, row-major, length W*H, first row = TOP of the image
# maxit : points with it >= maxit are treated as interior (drawn black)
#
# Uses png::writePNG with an integer nativeRaster (16 MB for 2000 x 2000),
# a log colour scale, and explicit orientation (byrow = TRUE).
write_iter_png <- function(it, W, H, maxit, path) {
  pal  <- grDevices::colorRampPalette(c("#000764", "#206BCB", "#EDFFFF",
                                        "#FFAA00", "#310230"))(256)
  rgb  <- grDevices::col2rgb(pal)
  natv <- as.integer(rgb[1, ] + rgb[2, ] * 256 + rgb[3, ] * 65536 - 16777216)  # opaque
  idx  <- 1L + as.integer(floor(255 * log(pmax(it, 1)) / log(maxit)))         # log scale
  col  <- natv[idx]
  col[it >= maxit] <- -16777216L                                                # interior black
  nr   <- matrix(col, nrow = H, ncol = W, byrow = TRUE)                         # rows = image rows
  class(nr) <- "nativeRaster"
  attr(nr, "channels") <- 4L
  png::writePNG(nr, path)
}

# Orientation self-test: 3 rows x 4 cols, top-left low count, bottom-right interior
if (sys.nframe() == 0L) {
  it <- as.integer(c(1, 2, 3, 4, 10, 20, 30, 40, 100, 200, 300, 1000))
  f <- tempfile(fileext = ".png")
  write_iter_png(it, 4L, 3L, 1000L, f)
  a <- png::readPNG(f)
  stopifnot(dim(a)[1] == 3, dim(a)[2] == 4, all(a[3, 4, 1:3] == 0))
  cat("write_iter_png self-test OK\n")
}
