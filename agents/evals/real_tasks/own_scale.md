Does it help to compare every child with itself?

movement.csv has 432 recordings of 54 children who did 7 movement tasks with a sensor on the back. Each line is one recording: the name of the child (child), the task from 1 to 7 (task), then 27 features. Every child has 8 recordings, because task 2 was recorded twice. The names of some features contain commas or quotation marks, the first line follows the usual CSV rules (RFC 4180).

I want to recognise the task of children that the method has never seen, once with the usual scaling and once with every child compared with itself.

1. Sort the names of the children and number them from 0. Child number i belongs to fold i mod 9. Each fold is the test part once, the other children are the training part.
2. Common scale: from every feature subtract the mean of the training recordings and divide by their standard deviation (n - 1). The test recordings are scaled with the same training numbers.
3. Own scale: from every feature subtract the mean of the 8 recordings of the same child and divide by their standard deviation (n - 1). If this standard deviation is 0, all scaled values of this child in this feature are 0. The common scale is not used here.
4. The method: for each task take the mean of its scaled training recordings. A test recording gets the task whose mean is closest (Euclidean distance, all 27 features). If two are equally close, the smaller task number.

Give these results, with exactly these names:
- right_common: how many of the 432 test recordings get the right task with the common scale
- right_own: the same with the own scale
- children_better: how many children have more right recordings with the own scale than with the common scale
- children_worse: how many children have fewer
- mixed_up: with the common scale, the pair of tasks that is mixed up most often, as a list [smaller task, larger task, how often]. Both directions count together. If two pairs are equal, the one with the smaller first task, then the smaller second task.
