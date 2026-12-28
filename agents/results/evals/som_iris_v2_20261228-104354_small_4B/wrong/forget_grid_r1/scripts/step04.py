from som_lab import *
import inspect

# List available functions
print("Available functions in som_lab:")
for name in dir():
    if not name.startswith('_'):
        print(f"  {name}")

# Check if there's a way to continue training
print("\nChecking train_som signature:")
print(inspect.signature(train_som))