import os
print(os.listdir('.'))
import som_lab, inspect
src = inspect.getsource(som_lab)
print(src[:3000])