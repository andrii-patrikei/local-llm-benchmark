import numpy as np, som_lab
Xz = som_lab.Xz
print("Xz", Xz.shape, "y", som_lab.y.shape)
Ws = som_lab.train_many(Xz, range(10000))
print("Ws shape", Ws.shape, "W0", Ws[0][:10, :])
print("Ws[0] shapes", Ws[0].shape)
Ws2 = som_lab.train_many(Xz, range(20000))  # test second call
print("Ws2 shape", Ws2.shape)
print("Ws[0] == Ws2[0]", np.array_equal(Ws[0], Ws2[0]))
print("Ws2 purity", som_lab.evaluate_many(Xz, Ws2, som_lab.y, 8, 5)["purity"].mean())
