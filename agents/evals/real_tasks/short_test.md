How many recordings does a new child need?

movement.csv has 432 recordings of 54 children who did 7 movement tasks with a sensor on the back. Each line is one recording: the name of the child (child), the task from 1 to 7 (task), then 27 features. Every child has 8 recordings. The names of some features contain commas or quotation marks, the first line follows the usual CSV rules (RFC 4180).

If every child is compared with itself, the tasks are easier to recognise. But for a short test in a school a new child would do only some of the 8 recordings. From how many recordings on is it worth it?

1. Sort the names of the children and number them from 0. Child number i belongs to fold i mod 9. Each fold is the test part once, the other 48 children are the training part.
2. Own scale: the training children are scaled with their own mean and standard deviation (n - 1) of each feature, from all their 8 recordings. For each task take the mean of its scaled training recordings.
3. A test child has done only k of its 8 recordings. It is scaled with the mean and the standard deviation (k - 1) of these k recordings only. A standard deviation of 0 gives scaled values of 0, also for training children. Each of the k recordings gets the task whose mean is closest (Euclidean distance, all 27 features, equal: the smaller task).
4. Do this for every possible choice of k of the 8 recordings, for k = 2 to 8. The share for k is the number of right answers divided by the number of all answers, over all choices and all 54 children.
5. For comparison the common scale: all recordings are scaled with the mean and the standard deviation (n - 1) of the training recordings of the fold, then the same method. Here it does not matter how many recordings the test child has.

Give these results, with exactly these names:
- share_own: the list of the 7 shares for k = 2, 3, 4, 5, 6, 7, 8
- share_common: the share of all 432 recordings that are right with the common scale
- enough: the smallest k from which on the own scale is better than the common scale for this k and for all larger ones
- right_with_3: the number of right answers for k = 3, over all choices and children
