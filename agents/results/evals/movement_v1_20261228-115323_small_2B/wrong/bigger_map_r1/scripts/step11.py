import movement_lab
import numpy as np

# Check what data[s][2] is returning
sets = movement_lab.SETS
for s in sets:
    print(f"sets={s}, type={type(movement_lab.load(s))}")
    data = movement_lab.load(s)
    print(f"  data[0] type: {type(data[0])}")
    print(f"  data[1] type: {type(data[1])}")
    print(f"  data[2] type: {type(data[2])}")
    print(f"  data[2] value: {data[2][:5]}")
    print(f"  data[2] len: {len(data[2])}")