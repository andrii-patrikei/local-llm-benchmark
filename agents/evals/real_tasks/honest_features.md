Five features instead of 27: how much do we fool ourselves if we choose them with the test children?

movement.csv has 432 recordings of 54 children who did 7 movement tasks with a sensor on the back. Each line is one recording: the name of the child (child), the task from 1 to 7 (task), then 27 features. Every child has 8 recordings. The names of some features contain commas or quotation marks, the first line follows the usual CSV rules (RFC 4180). The features are numbered from 0 in the order of the file.

Scaling, always: from every feature subtract the mean of the 8 recordings of the same child and divide by their standard deviation (n - 1). If this standard deviation is 0, the scaled values are 0.

The method, always: for each task take the mean of its scaled training recordings. A test recording gets the task whose mean is closest (Euclidean distance, only the chosen features, equal: the smaller task).

Choosing five features with a group of children: sort their names, number them from 0, child number j belongs to part j mod 8. Each part is tested once with the means from the other parts of this group, and the right answers of all parts are added. Begin without features. Five times add the feature that gives the most right answers together with those already chosen (equal: the smaller feature number).

Honest way: sort the names of all 54 children and number them from 0, child number i belongs to fold i mod 9. For each fold choose five features with the other 48 children only, take the means of the tasks from these 48 children, and test on the 6 children of the fold.

Convenient way: choose five features once with all 54 children. Then test exactly these five features with the same 9 folds: the means of the tasks from the other 48 children, tested on the 6 children of the fold.

Give these results, with exactly these names:
- right_honest: how many of the 432 recordings are right in the honest way
- right_convenient: how many are right in the convenient way
- features_all: the five feature numbers of the convenient way, in the order in which they were chosen
- features_fold_0: the five feature numbers that the honest way chooses for fold 0, in the order in which they were chosen
- always_chosen: how many features are among the five in all 9 folds of the honest way
