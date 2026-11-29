# %% Imports 
import numpy as np
from combin import perfect_hash

# %% 
keys = [14, 38, 107, 256, 411]
mphf = perfect_hash(keys, arity=2, seed=4)

# %% 
[mphf(k) for k in keys]
mphf(keys)

# %% Bigger example
x = np.random.choice(range(1000), size=250, replace=False)
f = perfect_hash(x)
assert np.equal(f(x), np.arange(len(x))).all()

# %% Application
keys = ["computation","recursion","iteration","complexity","decidability","computability","determinism","data structure","graph traversal","dynamic programming","backtracking","memoization","hashing","permutation","enumeration","optimization","constraint satisfaction","Formal language","algorithm","abstraction","automaton","grammar","compiler","interpreter","syntax","semantics","type system","polymorphism","lambda calculus","combinator","concurrency","parallelism","synchronization","distributed computing","serialization","virtualization","encapsulation","composition","modularity","immutability","information theory","entropy","compression","cryptography","formal verification","boolean satisfiability","computational geometry","numerical analysis","machine learning","artificial intelligence"]

f = perfect_hash(keys)

f(keys)