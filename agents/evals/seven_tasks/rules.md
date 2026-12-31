
Your file: {task}.cpp, in C++17 with nothing but the standard library. It takes no input and writes the result files itself. results.json is one JSON object with exactly the names above.

At the end these commands run in an empty folder. The program may take 300 seconds, 4 threads and 2 GB of memory:

  g++ -O3 -march=native -std=c++17 -pthread {task}.cpp -o {task}
  ./{task}

All values have to be right within the errors named above, whole numbers exactly.
