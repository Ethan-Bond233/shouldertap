import numpy as np 

strengths = np.array([1, 2, 9, 3])
frequencies = np.array([0, 100, 200, 300])

spot = np.argmax(strengths)
print(spot)
print(frequencies[3])