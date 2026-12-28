import som_lab
import inspect
print(inspect.signature(som_lab.train_many))
print(inspect.signature(som_lab.evaluate_many))
X,Xz,y=som_lab.load_iris()
seeds=list(range(10))
Ws=som_lab.train_many(Xz, seeds)
print(Ws)
print(type(Ws))
print("qe mean",Ws["qe"].mean(), "te mean",Ws["te"].mean())
