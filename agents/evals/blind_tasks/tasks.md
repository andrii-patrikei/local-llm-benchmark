# lakes | 11
Count islands and lakes on a map.

1. The map has 240 rows (0 to 239) and 360 columns (0 to 359). Fill it row by row, every row from column 0 to 359, with one random number for each cell: the cell is land if r mod 100 < 58, otherwise water.
2. The left and the right edge of the map are joined: column 0 and column 359 lie side by side. The top and the bottom edge are not joined.
3. Two land cells are neighbours if they lie directly side by side in a row or directly one above the other. Two water cells are neighbours in the same way and also diagonally. The joined edge counts for both.
4. An island is all the land that hangs together over neighbours, a water area is all the water that hangs together over neighbours. A single cell can be one too.
5. A lake is a water area that has no cell in row 0 and none in row 239.

results.json: islands = number of islands, largest = number of cells of the largest island, lakes = number of lakes, lake_cells = number of cells of all lakes together

# cells | 12
Let a small world of cells live for 100 steps.

1. The world has 60 rows and 60 columns. Fill it row by row, every row from left to right, with one random number for each cell: the cell is alive if r mod 10 < 4, otherwise dead. Everything outside of the world is dead for ever.
2. Every living cell has an age. The living cells of the start have age 1.
3. In a step all cells change at the same time, by the state before the step. Every cell has up to 8 neighbours, also diagonally.
4. A living cell of age 5 dies, no matter how many neighbours it has. In this step it still counts as a living neighbour of the others.
5. Every other living cell stays alive if it has 2 or 3 living neighbours, and its age goes up by 1. Otherwise it dies.
6. A dead cell becomes alive with age 1 if it has exactly 3 or exactly 6 living neighbours.

results.json: alive = number of living cells after step 100, age_sum = sum of their ages, births = how often in all 100 steps together a dead cell has become alive, most = the largest number of living cells at the start or after any step

# bank | 13
Follow 2000 customers through a bank.

1. The customers have the numbers 1 to 2000. For every customer, in this order, take two random numbers: he arrives (first number mod 5) minutes after the customer before him, customer 1 arrives (first number mod 5) minutes after time 0. His service takes 3 + (second number mod 12) minutes.
2. There are three counters with the numbers 1, 2 and 3 and one queue for all. The customers are served in the order of their numbers.
3. As soon as a counter is free the next customer goes there. If several counters are free he takes the one with the smallest number. A counter whose service ends at time t can begin the next service at time t.
4. After every 4th customer that a counter has served (its 4th, 8th, 12th and so on) this counter is closed for 2 minutes. Then it is free again.
5. A customer who has waited 12 minutes and is still not being served goes home. If his service can begin exactly 12 minutes after he has arrived, he is still served.

results.json: served = number of customers served, wait_sum = the minutes that the served customers have waited, all together, busy_2 = all minutes of service at counter 2 without its closed times, end = the time when the last service ends

# calendar | 0
Count days in the calendar that we use today (the Gregorian calendar), from January 1, 1900 to December 31, 2399, both included.

1. A year is a leap year if it can be divided by 4, but not if it can be divided by 100, except if it can be divided by 400.
2. January 1, 1900 was a Monday.

results.json: friday_13 = number of Fridays that are the 13th of a month and whose month comes directly after a month with 31 days (January 1900 comes after December 1899), five_sundays = number of months with five Sundays, week_53 = number of years from 1900 to 2399 that have a week 53 by ISO 8601 (weeks begin on Monday, week 1 is the week with the first Thursday of the year), longest_gap = the largest number of days from one Friday the 13th to the next one, for all Fridays the 13th in this time, no matter which month comes before

# meetings | 15
Look at 400 meetings in one long plan.

1. For every meeting take two random numbers: it begins in minute (first number mod 5000) and takes 1 + (second number mod 40) minutes. A meeting that begins in minute 10 and takes 3 minutes uses the minutes 10, 11 and 12.
2. A minute is free if no meeting uses it.
3. Two meetings belong to the same block if there are fewer than 3 free minutes between them, also over other meetings: a block ends only where at least 3 free minutes follow one after the other, or after the last meeting.

results.json: covered = number of minutes that are used by at least one meeting, exactly_two = number of minutes that are used by exactly two meetings, blocks = number of blocks, longest_free = the largest number of free minutes one after the other between the first used and the last used minute, most = the largest number of meetings in the same minute, last_most = the last minute with so many meetings

# league | 16
Work out the table of a league with 20 teams.

1. The teams have the numbers 1 to 20. Every team plays once against every other team. The games come in this order: 1 against 2, 1 against 3, ... 1 against 20, 2 against 3, and so on until 19 against 20.
2. For every game take two random numbers: the goals of the team with the smaller number are (first number mod 5), those of the other team (second number mod 5).
3. A win brings 3 points, but 4 points if the winner has at least 3 goals more than the loser. A draw brings 1 point for both teams, but 2 points for both if they have 3 or more goals each. A loss brings no point, but 1 point if the loser has exactly 1 goal less than the winner.
4. The order of the table: more points first. With the same points the better goal difference (goals shot minus goals received) comes first, then the team that has received fewer goals, then the team with the larger number.

results.json: winner = number of the team in place 1, winner_points = its points, last = number of the team in place 20, points = points of all teams together, same_points = number of teams that have the same points as at least one other team, check = the sum of (place x number of the team) over all 20 teams

# letters | 17
Look for patterns in a long word.

1. The word has 3000 letters. Take one random number for each letter, from the first to the last: r mod 3 = 0 is an a, 1 is a b, 2 is a c.
2. A palindrome reads the same from both sides. Here only palindromes with an odd length of at least 3 count.
3. A run is a longest possible piece of equal letters: in abbba the runs are a, bbb and a.

results.json: places = number of palindromes at all places of the word (the same palindrome at two places counts twice, and palindromes inside of others count too), different = number of different palindromes, runs_3 = number of runs with exactly 3 letters, aba = how often you find aba if you go from left to right and go on after the last letter of every aba that you have found (they do not overlap), longest = the length of the longest palindrome

# recurrence | 18
Look how often a signal comes back to an old place.

1. The signal has 400 values s(0) to s(399). Take one random number for each: s(i) = r mod 50.
2. The places are pairs of values: v(i) = (s(i), s(i+3)) for i = 0 to 396.
3. The point (i, j) is a recurrence if |s(i) - s(j)| <= 6 and |s(i+3) - s(j+3)| <= 6. Both i and j go from 0 to 396, and (i, j) and (j, i) are two points. Points with |i - j| <= 2 are left out: they are never a recurrence.
4. A diagonal line is a longest possible row of recurrences (i, j), (i+1, j+1), (i+2, j+2) and so on. Its length is the number of its points. A single recurrence is a line of length 1.

results.json: points = number of recurrences, lines = number of diagonal lines with a length of at least 2, line_points = number of points in these lines, longest = the largest length of a line, column = the largest number of recurrences with the same i

# robot | 0
Let a robot walk on a field of 50 rows and 50 columns.

1. Every cell has the colour 0, 1 or 2. At the start all cells have colour 0. The robot stands in row 0, column 0 and looks up (up is the direction of smaller row numbers).
2. The opposite edges are joined: if the robot walks out at one edge it comes in at the opposite one, in the same row or column.
3. A move: the robot looks at the colour of its cell. With 0 it turns right by 90 degrees, with 1 it turns left by 90 degrees, with 2 it does not turn. Then the colour of this cell changes: 0 becomes 1, 1 becomes 2, 2 becomes 0. Then the robot goes one cell forward.
4. It makes 20000 moves.

results.json: row and column = where it stands at the end, colour_1 = number of cells with colour 1 at the end, visited = number of different cells on which it has stood, the first and the last one included, most = how often it has stood on the cell on which it has stood most often (the start counts as once, the end too)

# stock | 20
Keep the books of a small store that sells one kind of thing.

1. There are 1500 events. For every event take three random numbers, also if not all of them are needed: the kind is (first number mod 10), the amount is 1 + (second number mod 20) pieces, the price is 100 + (third number mod 400) cents for one piece.
2. Kind 0 to 4, purchase: the store buys the amount for the price.
3. Kind 5 to 8, sale: a customer wants the amount for the price. If there are fewer pieces in the store he takes all that are there, also none. The pieces that were bought first are sold first.
4. If a customer takes 10 pieces or more he pays 5 percent less for this sale. What he pays is rounded down to whole cents.
5. Kind 9, damage: the amount is thrown away, or all pieces if there are fewer. Here the pieces that were bought last are thrown away first. The price does not matter.

results.json: profit = what all customers have paid minus what the store has paid for the sold pieces, in cents, damage = what the store has paid for the pieces that were thrown away, in cents, left = number of pieces in the store at the end, value = what the store has paid for them, in cents, missing = number of pieces that customers wanted and did not get

# chains | 0
Follow the numbers 1 to 100000 down to 1.

1. The chain of a number n: an even number is followed by its half, an odd number m by 3 * m + 1. The chain ends as soon as it reaches 1. The chain of 1 is only 1.
2. The odd count of n is the number of odd numbers larger than 1 in its chain. n itself counts if it is odd and larger than 1. The chain of 3 is 3, 10, 5, 16, 8, 4, 2, 1, so its odd count is 2.

results.json: best_count = the largest odd count of all n from 1 to 100000, best = the largest n with this odd count, twins = number of n from 1 to 99999 where n and n + 1 have the same odd count, total = sum of the odd counts of all n from 1 to 100000, top = the largest number in all these chains, top_n = the smallest n whose chain reaches it

# filter | 22
Clean and smooth a signal.

1. The signal has 5000 values v(0) to v(4999). Take one random number for each: v(i) = r mod 200. After that, add 1000 to every value whose i can be divided by 97 (also i = 0).
2. Clean it from left to right. The cleaned values c(0) to c(4) are v(0) to v(4), without any test. For every i from 5 on, m is the median of the five cleaned values c(i-5) to c(i-1). If |v(i) - m| > 80 then c(i) = m, otherwise c(i) = v(i).
3. Smooth the cleaned signal: y(i) is the sum of c(i-2) to c(i+2), divided by the number of these values and rounded down. At both ends only the values that exist are used, for y(0) these are c(0), c(1) and c(2).
4. A peak is an i from 1 to 4998 with y(i) > y(i-1) and y(i) >= y(i+1).

results.json: replaced = number of i from 5 on with |v(i) - m| > 80, clean_sum = sum of all c, smooth_sum = sum of all y, peaks = number of peaks, largest = the largest y(i) with i from 10 on, where = the last i from 10 on with this value
